"""
Tests for the pyodide `_zarrFile` implementation of `FileAbstraction`
(`brimfile.file_abstraction`, the `if "pyodide" in sys.modules:` branch).

Unlike the native zarr backend, this branch can only be exercised inside a
real pyodide runtime wrapping the real `ZarrFile` class from
`src/js/zarr_file.js`. These tests drive that combination via a small Node.js
script (`tests/js/pyodide_driver.mjs`) that loads pyodide (npm package,
pinned to the exact version shipped with `panel convert` -- see
tests/js/package.json), mounts the repo's `src/`
directory into it, and executes a list of operations against
`_AbstractFile(zarr_js, ...)`. All assertions happen here in Python.

Requires a one-time `npm install` under tests/js (see tests/README.md).
Tests are skipped automatically if Node.js or the installed dependencies are
not available.
"""
import ast
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pytest
import zarr

import brimfile as brim
from brimfile.file_abstraction import sync as native_sync

REPO_ROOT = Path(__file__).resolve().parents[1]
JS_DIR = REPO_ROOT / "tests" / "js"
ZARR_FILE_JS = REPO_ROOT / "src" / "js" / "zarr_file.js"
DRIVER = JS_DIR / "pyodide_driver.mjs"
RESULT_MARKER = "<<<RESULT>>>\n"


def _node_env_available() -> bool:
    return shutil.which("node") is not None and (JS_DIR / "node_modules").exists()


pytestmark = [
    pytest.mark.pyodide,
    pytest.mark.skipif(
        not _node_env_available(),
        reason="Node.js + `npm install` under tests/js are required for pyodide "
        "_zarrFile tests (see tests/README.md)",
    ),
]


def run_ops(base_url: str | None, ops: list[dict], timeout: float = 180) -> list[dict]:
    """Run `ops` against the real pyodide `_zarrFile` (wrapping the real JS
    `ZarrFile`) and return the list of per-op results/errors."""
    proc = subprocess.run(
        ["node", str(DRIVER), str(ZARR_FILE_JS), str(REPO_ROOT / "src")],
        input=json.dumps({"base_url": base_url, "ops": ops}),
        capture_output=True,
        text=True,
        cwd=JS_DIR,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"pyodide driver failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    idx = proc.stdout.rfind(RESULT_MARKER)
    if idx == -1:
        raise RuntimeError(
            f"pyodide driver produced no result marker:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout[idx + len(RESULT_MARKER):])


def _extract_pyodide_version_from_convert_py(source: str) -> str:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PYODIDE_VERSION":
                    val = ast.literal_eval(node.value)
                    if isinstance(val, str):
                        return val.lstrip("v")
    raise RuntimeError("Could not locate PYODIDE_VERSION in panel/io/convert.py")


def _get_latest_panel_pyodide_version() -> tuple[str, str] | None:
    """Return `(panel_version, pyodide_version)` for the latest published `panel`
    release by reading `panel/io/convert.py` from GitHub raw content.

    Returns `None` if PyPI or GitHub raw content cannot be reached.
    """
    try:
        with urllib.request.urlopen("https://pypi.org/pypi/panel/json", timeout=10) as resp:
            pypi_data = json.load(resp)
        latest_panel = str(pypi_data["info"]["version"])

        raw_url = (
            f"https://raw.githubusercontent.com/holoviz/panel/"
            f"v{latest_panel}/panel/io/convert.py"
        )
        with urllib.request.urlopen(raw_url, timeout=10) as resp:
            convert_src = resp.read().decode("utf-8")
        return latest_panel, _extract_pyodide_version_from_convert_py(convert_src)
    except (urllib.error.URLError, TimeoutError, KeyError, RuntimeError) as exc:
        warnings.warn(
            f"Could not query latest panel PYODIDE_VERSION from GitHub raw content: {exc}",
            UserWarning,
            stacklevel=2,
        )
        return None


class TestPyodideVersionSync:
    """Checks that the local Pyodide runtime matches `tests/js/package.json`
    and warns (without failing the suite) if a newer `panel` release ships a
    different `PYODIDE_VERSION`."""

    def test_pyodide_version_matches_panel_convert(self):
        pkg_json = json.loads((JS_DIR / "package.json").read_text(encoding="utf-8"))
        declared = pkg_json["devDependencies"]["pyodide"]

        installed_pkg = json.loads(
            (JS_DIR / "node_modules" / "pyodide" / "package.json").read_text(
                encoding="utf-8"
            )
        )
        installed = installed_pkg["version"]

        results = run_ops(None, [{"target": "pyodide_version"}])
        assert results[0]["ok"] is True, results[0]
        runtime = results[0]["value"]

        assert installed == declared and runtime == declared, (
            f"Loaded Pyodide runtime ({runtime!r}, installed package {installed!r}) "
            f"does not match tests/js/package.json ({declared!r}). "
            f"Run `npm install` in tests/js."
        )

        panel_info = _get_latest_panel_pyodide_version()
        if panel_info is not None:
            panel_ver, expected = panel_info
            if runtime != expected or declared != expected:
                warnings.warn(
                    f"tests/js uses Pyodide {runtime!r} (package.json: {declared!r}), "
                    f"while latest panel v{panel_ver} ships {expected!r}. "
                    f"Consider updating 'pyodide' in tests/js/package.json.",
                    UserWarning,
                    stacklevel=1,
                )


@pytest.fixture
def brim_file_url(simple_brim_file, zarr_http_server):
    """URL at which the `simple_brim_file` fixture is reachable, for the real
    JS `ZarrFile.init_from_url()` to read from."""
    return f"{zarr_http_server}/{os.path.basename(simple_brim_file)}"


class TestPyodideZarrFileParity:
    """Cross-checks the pyodide `_zarrFile` (wrapping the real zarr_file.js
    `ZarrFile`, run inside an actual pyodide/Node runtime) against the native
    zarr `_zarrFile` reading the identical on-disk file, so both backends are
    verified against each other rather than only against themselves."""

    def test_get_attr_root_brim_version(self, simple_brim_file, brim_file_url):
        results = run_ops(
            brim_file_url, [{"method": "get_attr", "args": ["/", "brim_version"]}]
        )
        assert results[0]["ok"] is True

        f = brim.File(simple_brim_file)
        expected = native_sync(f._file.get_attr("/", "brim_version"))
        f.close()

        assert results[0]["value"] == expected

    def test_object_exists(self, brim_file_url):
        results = run_ops(
            brim_file_url,
            [
                {"method": "object_exists", "args": ["Brillouin_data"]},
                {"method": "object_exists", "args": ["does_not_exist"]},
            ],
        )
        assert [r["value"] for r in results] == [True, False]

    def test_list_objects(self, simple_brim_file, brim_file_url):
        results = run_ops(
            brim_file_url,
            [{"method": "list_objects", "args": ["Brillouin_data"], "post": "sorted_list"}],
        )
        assert results[0]["ok"] is True

        f = brim.File(simple_brim_file)
        expected = sorted(native_sync(f._file.list_objects("Brillouin_data")))
        f.close()

        assert results[0]["value"] == expected

    def test_list_attributes(self, simple_brim_file, brim_file_url):
        results = run_ops(
            brim_file_url,
            [
                {
                    "method": "list_attributes",
                    "args": ["Brillouin_data/Data_0"],
                    "post": "sorted_list",
                }
            ],
        )
        assert results[0]["ok"] is True

        f = brim.File(simple_brim_file)
        expected = sorted(native_sync(f._file.list_attributes("Brillouin_data/Data_0")))
        f.close()

        assert results[0]["value"] == expected

    def test_open_dataset_shape_and_data(self, simple_brim_file, brim_file_url):
        results = run_ops(
            brim_file_url,
            [
                {"method": "open_dataset", "args": ["Brillouin_data/Data_0/PSD"], "post": "shape"},
                {"method": "open_dataset", "args": ["Brillouin_data/Data_0/PSD"], "post": "to_list"},
            ],
        )
        assert results[0]["ok"] is True
        assert results[1]["ok"] is True

        f = brim.File(simple_brim_file)
        ds = native_sync(f._file.open_dataset("Brillouin_data/Data_0/PSD"))
        expected_shape = list(ds.shape)
        expected_data = np.asarray(ds).tolist()
        f.close()

        assert results[0]["value"] == expected_shape
        assert results[1]["value"] == expected_data

    def test_get_attr_missing_raises_keyerror(self, brim_file_url):
        results = run_ops(
            brim_file_url,
            [
                {
                    "method": "get_attr",
                    "args": ["Brillouin_data/Data_0", "nonexistent_attr_xyz"],
                }
            ],
        )
        assert results[0]["ok"] is False
        assert results[0]["error"].startswith("KeyError")

    def test_is_read_only_always_true(self, brim_file_url):
        # the JS ZarrFile backend is fetch-based and always read-only,
        # regardless of the underlying store's actual mode.
        results = run_ops(brim_file_url, [{"method": "is_read_only", "args": []}])
        assert results[0]["value"] is True
        assert results[0]["js_leaks"] == []


class TestPyodideNoJsProxyLeaks:
    """Verifies that no `pyodide.ffi.JsProxy` (including `JsException`) or
    `pyodide.ffi.JsNull` leaks across the Pyodide/Python boundary into Python
    values, NumPy arrays, attributes, or raised exception chains."""

    def test_null_and_nested_null_attributes_convert_to_none(
        self, tmp_path, zarr_http_server
    ):
        store_path = tmp_path / "null_attrs.zarr"
        root = zarr.open_group(str(store_path), mode="w")
        root.attrs["top_null"] = None
        root.attrs["element_size"] = [None, 0.5, 0.4]
        root.attrs["nested"] = {"a": None, "b": [1, {"c": None, "d": "ok"}]}

        url = f"{zarr_http_server}/{store_path.name}"
        results = run_ops(
            url,
            [
                {"method": "get_attr", "args": ["/", "top_null"]},
                {"method": "get_attr", "args": ["/", "element_size"]},
                {"method": "get_attr", "args": ["/", "nested"]},
            ],
        )

        for r in results:
            assert r["ok"] is True
            assert r["js_leaks"] == []
        assert results[0]["value"] is None
        assert results[1]["value"] == [None, 0.5, 0.4]
        assert results[2]["value"] == {"a": None, "b": [1, {"c": None, "d": "ok"}]}

    def test_array_dtypes_and_slicing_do_not_leak_jsproxy(
        self, tmp_path, zarr_http_server
    ):
        store_path = tmp_path / "dtypes.zarr"
        root = zarr.open_group(str(store_path), mode="w")
        root.create_array(
            "bool_arr", data=np.array([[True, False], [False, True]], dtype=bool)
        )
        root.create_array(
            "f16_arr", data=np.array([1.5, -2.25, 3.0], dtype=np.float16)
        )
        root.create_array("i64_arr", data=np.array([-10, 20, 30], dtype=np.int64))
        root.create_array("u64_arr", data=np.array([10, 20, 30], dtype=np.uint64))
        root.create_array(
            "str_arr", data=np.array(["alpha", "beta"], dtype=np.dtypes.StringDType())
        )

        url = f"{zarr_http_server}/{store_path.name}"
        results = run_ops(
            url,
            [
                {
                    "method": "open_dataset",
                    "args": ["bool_arr"],
                    "post": "dtype_and_list",
                },
                {
                    "method": "open_dataset",
                    "args": ["bool_arr"],
                    "post": "dtype_and_list",
                    "slice": [0, 1],
                },
                {
                    "method": "open_dataset",
                    "args": ["f16_arr"],
                    "post": "dtype_and_list",
                },
                {
                    "method": "open_dataset",
                    "args": ["i64_arr"],
                    "post": "dtype_and_list",
                    "slice": [[1, 3]],
                },
                {
                    "method": "open_dataset",
                    "args": ["u64_arr"],
                    "post": "dtype_and_list",
                },
                {
                    "method": "open_dataset",
                    "args": ["str_arr"],
                    "post": "dtype_and_list",
                },
            ],
        )

        for r in results:
            assert r["ok"] is True, r
            assert r["js_leaks"] == []
            assert r["value"]["shape_is_tuple"] is True

        assert results[0]["value"]["dtype"] == "bool"
        assert results[0]["value"]["values"] == [[True, False], [False, True]]
        assert results[1]["value"]["dtype"] == "bool"
        assert results[1]["value"]["values"] is False
        assert results[2]["value"]["dtype"] == "float16"
        assert results[2]["value"]["values"] == [1.5, -2.25, 3.0]
        assert results[3]["value"]["dtype"] == "int64"
        assert results[3]["value"]["values"] == [20, 30]
        assert results[4]["value"]["dtype"] == "uint64"
        assert results[4]["value"]["values"] == [10, 20, 30]
        assert results[5]["value"]["values"] == ["alpha", "beta"]

    def test_errors_do_not_leak_jsexception_proxy(self, brim_file_url):
        results = run_ops(
            brim_file_url,
            [
                {
                    "method": "get_attr",
                    "args": ["Brillouin_data/Data_0", "nonexistent_attr"],
                },
                {"method": "open_group", "args": ["nonexistent_group"]},
                {"method": "open_dataset", "args": ["nonexistent_dataset"]},
                {"method": "list_attributes", "args": ["nonexistent_object"]},
                {"target": "file_with_raw_jsproxy"},
            ],
        )

        for r in results[:4]:
            assert r["ok"] is False
            assert r["error"].startswith("KeyError:")
            assert r["js_leaks"] == []

        assert results[4]["ok"] is False
        assert results[4]["error"].startswith("TypeError:")
        assert results[4]["js_leaks"] == []

    def test_jsproxy_to_py_edge_cases_and_init_sanitization(self, brim_file_url):
        results = run_ops(
            brim_file_url,
            [
                {"target": "jsproxy_to_py", "args": ["null_val"]},
                {"target": "jsproxy_to_py", "args": ["nested_nulls"]},
                {"target": "jsproxy_to_py", "args": ["boxed_primitives"]},
                {"target": "jsproxy_to_py", "args": ["bigint_vals"]},
                {"target": "jsproxy_to_py", "args": ["opaque_fn"]},
                {"target": "init_abstract_file_from_js"},
            ],
        )

        assert results[0]["ok"] is True, results[0]
        assert results[0]["value"] is None
        assert results[0]["js_leaks"] == []

        assert results[1]["ok"] is True, results[1]
        assert results[1]["value"] == {
            "arr": [None, 0.5, 0.4],
            "inner": {"x": None, "y": "ok"},
            "u": None,
        }
        assert results[1]["js_leaks"] == []

        assert results[2]["ok"] is True, results[2]
        assert results[2]["value"] == ["hello", 42, True, 7]
        assert results[2]["js_leaks"] == []

        assert results[3]["ok"] is True, results[3]
        assert results[3]["value"] == {"small": 42, "large": 9007199254740993}
        assert results[3]["js_leaks"] == []

        # Opaque JS objects (e.g. functions) must fail conversion rather than leaking JsProxy
        assert results[4]["ok"] is False, results[4]
        assert results[4]["error"].startswith("TypeError:")
        assert results[4]["js_leaks"] == []

        assert results[5]["ok"] is True, results[5]
        assert results[5]["js_leaks"] == []
        assert results[5]["value"] == {
            "null_filename": "",
            "null_version": None,
            "boxed_filename": "hello",
            "arr_version": [0, 2, 0],
            "arr_version_is_tuple": True,
        }

    @pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
    def test_high_level_file_workflow_no_jsproxy_leaks(
        self,
        sparse,
        simple_brim_file,
        simple_brim_file_sparse,
        zarr_http_server,
    ):
        brim_path = simple_brim_file_sparse if sparse else simple_brim_file
        if not sparse:
            # Attach calibration and an unused (`None` -> JSON `null`) pixel-size axis
            f_edit = brim.File(brim_path, mode="r+")
            d_edit = f_edit.get_data(0)
            native_sync(
                f_edit._file.create_attr(d_edit._group, "element_size", (None, 0.5, 0.4))
            )
            d_edit.create_calibration_group(
                calibration_data=[
                    {"spectra": np.ones((1, 16)), "shift": 7.0, "shift_units": "GHz"}
                ]
            )
            f_edit.close()

        url = f"{zarr_http_server}/{os.path.basename(brim_path)}"
        results = run_ops(
            url,
            [{"target": "brim_file_workflow", "coord": [0, 1, 2]}],
        )

        assert results[0]["ok"] is True, results[0]
        assert results[0]["js_leaks"] == []

        f_native = brim.File(brim_path)
        expected_groups = f_native.list_data_groups(retrieve_custom_name=True)
        d_native = f_native.get_data(0)
        ar_native = d_native.get_analysis_results(0)
        img_native, _ = ar_native.get_image(
            brim.AnalysisResults.Quantity.Shift,
            brim.AnalysisResults.PeakType.average,
        )
        all_q_native = ar_native.get_all_quantities_in_image((0, 1, 2))
        f_native.close()

        val = results[0]["value"]
        assert val["data_groups"] == expected_groups
        assert val["shift_shape"] == list(img_native.shape)
        assert val["quantities"] == sorted(all_q_native.keys())
        assert val["has_calibration"] is (not sparse)
