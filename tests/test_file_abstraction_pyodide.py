"""
Tests for running `brimfile` with Pyodide's native `zarr` package inside a real
Pyodide runtime (Node.js + JSPI via `callPromising`).

These tests drive Pyodide via a thin Node.js script (`tests/js/pyodide_driver.mjs`)
that loads Pyodide (pinned to the exact version shipped with `panel convert` -- see
`tests/js/package.json`), loads Pyodide's `numpy` and `zarr` packages, mounts the
repository's `src/` tree (and optionally a host fixture directory via `mountNodeFS`),
and executes operations against `brimfile`. All assertions happen here in Python.

Requires a one-time `npm install` under `tests/js` (see `tests/README.md`).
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
import zipfile
from pathlib import Path

import numpy as np
import pytest
import zarr

import brimfile as brim
from brimfile.file_abstraction import sync as native_sync

REPO_ROOT = Path(__file__).resolve().parents[1]
JS_DIR = REPO_ROOT / "tests" / "js"
DRIVER = JS_DIR / "pyodide_driver.mjs"
RESULT_MARKER = "<<<RESULT>>>\n"


def _node_env_available() -> bool:
    return shutil.which("node") is not None and (JS_DIR / "node_modules").exists()


pytestmark = [
    pytest.mark.pyodide,
    pytest.mark.skipif(
        not _node_env_available(),
        reason="Node.js + `npm install` under tests/js are required for pyodide "
        "tests (see tests/README.md)",
    ),
]


def run_ops(
    target_path: str | None,
    ops: list[dict],
    *,
    mount_dir: str | None = None,
    mode: str = "jspi",
    timeout: float = 180,
) -> list[dict]:
    """Run `ops` inside a real Pyodide runtime and return per-op results/errors."""
    proc = subprocess.run(
        ["node", str(DRIVER), str(REPO_ROOT / "src")],
        input=json.dumps(
            {
                "mount_dir": mount_dir,
                "target_path": target_path,
                "ops": ops,
                "mode": mode,
            }
        ),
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
    return json.loads(proc.stdout[idx + len(RESULT_MARKER) :])


def _zip_directory(src_dir: str, zip_path: str) -> str:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for dirpath, _, filenames in os.walk(src_dir):
            for fn in filenames:
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, src_dir).replace(os.sep, "/")
                zf.write(full, rel)
    return zip_path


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
        with urllib.request.urlopen(
            "https://pypi.org/pypi/panel/json", timeout=10
        ) as resp:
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
        runtime = results[0]["value"]["pyodide"]
        zarr_ver = results[0]["value"]["zarr"]
        assert zarr_ver.startswith("3.")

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
    """URL at which the `simple_brim_file` fixture is reachable over HTTP/S3."""
    return f"{zarr_http_server}/{os.path.basename(simple_brim_file)}"


class TestPyodideNativeZarrParity:
    """Cross-checks unified `brimfile` running inside Pyodide (with Pyodide's
    native `zarr` package) against CPython `brimfile` across LocalStore,
    _LazyZipStore, and AnonymousS3Store (pyfetch)."""

    @pytest.mark.parametrize("backend", ["local_zarr", "zip", "s3_http"])
    def test_store_parity_with_native(
        self, backend, simple_brim_file, tmp_path, zarr_http_server
    ):
        mount_dir = None
        if backend == "local_zarr":
            mount_dir = str(Path(simple_brim_file).parent)
            target_path = f"/data/{os.path.basename(simple_brim_file)}"
            expected_store_cls = "LocalStore"
        elif backend == "zip":
            zip_path = _zip_directory(simple_brim_file, str(tmp_path / "sample.brim.zip"))
            mount_dir = str(tmp_path)
            target_path = f"/data/{os.path.basename(zip_path)}"
            expected_store_cls = "_LazyZipStore"
        else:
            target_path = f"{zarr_http_server}/{os.path.basename(simple_brim_file)}"
            expected_store_cls = "AnonymousS3Store"

        results = run_ops(
            target_path,
            [
                {"target": "open_warnings"},
                {"target": "store_info"},
                {"method": "get_attr", "args": ["/", "brim_version"]},
                {"method": "object_exists", "args": ["Brillouin_data"]},
                {"method": "object_exists", "args": ["does_not_exist"]},
                {"method": "list_objects", "args": ["Brillouin_data"], "post": "sorted_list"},
                {"method": "list_attributes", "args": ["Brillouin_data/Data_0"], "post": "sorted_list"},
                {"method": "open_dataset", "args": ["Brillouin_data/Data_0/PSD"], "post": "shape"},
                {"method": "open_dataset", "args": ["Brillouin_data/Data_0/PSD"], "post": "to_list"},
                {"method": "get_attr", "args": ["Brillouin_data/Data_0", "nonexistent_attr_xyz"]},
                {"method": "is_read_only", "args": []},
            ],
            mount_dir=mount_dir,
        )

        # No s3fs fallback warning should be emitted in Pyodide
        assert results[0]["ok"] is True
        assert not any("s3fs" in w.lower() for w in results[0]["value"])

        f_native = brim.File(simple_brim_file, mode="r")
        expected_size = native_sync(f_native._file._store.getsize_prefix(""))
        expected_members = native_sync(f_native._file._root.info_complete())._count_members
        expected_version = native_sync(f_native._file.get_attr("/", "brim_version"))
        expected_objs = sorted(native_sync(f_native._file.list_objects("Brillouin_data")))
        expected_attrs = sorted(native_sync(f_native._file.list_attributes("Brillouin_data/Data_0")))
        ds_native = native_sync(f_native._file.open_dataset("Brillouin_data/Data_0/PSD"))
        expected_shape = list(ds_native.shape)
        expected_data = np.asarray(ds_native).tolist()
        f_native.close()

        assert results[1]["ok"] is True, results[1]
        info = results[1]["value"]
        assert info["store_type"] == expected_store_cls
        assert info["size_empty"] == expected_size
        assert info["size_slash"] == expected_size
        assert info["member_count"] == expected_members

        assert results[2]["value"] == expected_version
        assert results[3]["value"] is True
        assert results[4]["value"] is False
        assert results[5]["value"] == expected_objs
        assert results[6]["value"] == expected_attrs
        assert results[7]["value"] == expected_shape
        assert results[8]["value"] == expected_data
        assert results[9]["ok"] is False and results[9]["error"].startswith("KeyError:")
        assert results[10]["value"] is True

    def test_dtypes_null_attrs_and_advanced_slicing(self, tmp_path, zarr_http_server):
        store_path = tmp_path / "dtypes.zarr"
        root = zarr.open_group(str(store_path), mode="w")
        root.attrs["top_null"] = None
        root.attrs["element_size"] = [None, 0.5, 0.4]
        root.attrs["nested"] = {"a": None, "b": [1, {"c": None, "d": "ok"}]}
        root.create_array(
            "bool_arr", data=np.array([[True, False], [False, True]], dtype=bool)
        )
        root.create_array(
            "f16_arr", data=np.array([1.5, -2.25, 3.0], dtype=np.float16)
        )
        root.create_array("i64_arr", data=np.array([-10, 20, 30, 40, 50], dtype=np.int64))
        root.create_array("u64_arr", data=np.array([10, 20, 30], dtype=np.uint64))
        root.create_array(
            "str_arr", data=np.array(["alpha", "beta"], dtype=np.dtypes.StringDType())
        )

        url = f"{zarr_http_server}/{store_path.name}"
        results = run_ops(
            url,
            [
                {"method": "get_attr", "args": ["/", "top_null"]},
                {"method": "get_attr", "args": ["/", "element_size"]},
                {"method": "get_attr", "args": ["/", "nested"]},
                {"method": "open_dataset", "args": ["bool_arr"], "post": "dtype_and_list"},
                {"method": "open_dataset", "args": ["bool_arr"], "post": "dtype_and_list", "slice": [0, 1]},
                {"method": "open_dataset", "args": ["f16_arr"], "post": "dtype_and_list"},
                # Strided and negative-index slicing (now natively supported in Pyodide!)
                {"method": "open_dataset", "args": ["i64_arr"], "post": "dtype_and_list", "slice": [[0, 5, 2]]},
                {"method": "open_dataset", "args": ["i64_arr"], "post": "dtype_and_list", "slice": [-1]},
                {"method": "open_dataset", "args": ["u64_arr"], "post": "dtype_and_list"},
                {"method": "open_dataset", "args": ["str_arr"], "post": "dtype_and_list"},
            ],
        )

        for r in results:
            assert r["ok"] is True, r

        assert results[0]["value"] is None
        assert results[1]["value"] == [None, 0.5, 0.4]
        assert results[2]["value"] == {"a": None, "b": [1, {"c": None, "d": "ok"}]}
        assert results[3]["value"]["dtype"] == "bool"
        assert results[3]["value"]["values"] == [[True, False], [False, True]]
        assert results[4]["value"]["values"] is False
        assert results[5]["value"]["dtype"] == "float16"
        assert results[5]["value"]["values"] == [1.5, -2.25, 3.0]
        assert results[6]["value"]["dtype"] == "int64"
        assert results[6]["value"]["values"] == [-10, 30, 50]
        assert results[7]["value"]["values"] == 50
        assert results[8]["value"]["dtype"] == "uint64"
        assert results[8]["value"]["values"] == [10, 20, 30]
        assert results[9]["value"]["values"] == ["alpha", "beta"]

    @pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
    def test_high_level_file_workflow_over_s3_and_zip(
        self,
        sparse,
        simple_brim_file,
        simple_brim_file_sparse,
        tmp_path,
        zarr_http_server,
    ):
        brim_path = simple_brim_file_sparse if sparse else simple_brim_file
        if not sparse:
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

        zip_path = _zip_directory(brim_path, str(tmp_path / "workflow.brim.zip"))
        url = f"{zarr_http_server}/{os.path.basename(brim_path)}"

        results = run_ops(
            None,
            [
                {"target": "brim_file_workflow", "path": url, "coord": [0, 1, 2]},
                {"target": "brim_file_workflow", "path": f"/data/{os.path.basename(zip_path)}", "coord": [0, 1, 2]},
            ],
            mount_dir=str(tmp_path),
        )

        f_native = brim.File(brim_path)
        expected_groups = f_native.list_data_groups(retrieve_custom_name=True)
        d_native = f_native.get_data(0)
        ar_native = d_native.get_analysis_results(0)
        img_native, _ = ar_native.get_image(
            brim.AnalysisResults.Quantity.Shift,
            brim.AnalysisResults.PeakType.average,
        )
        all_q_native = ar_native.get_all_quantities_in_image((0, 1, 2))
        expected_size = native_sync(f_native._file._store.getsize_prefix(""))
        expected_members = native_sync(f_native._file._root.info_complete())._count_members
        f_native.close()

        for r in results:
            assert r["ok"] is True, r
            val = r["value"]
            assert val["s3fs_warnings"] == []
            assert val["data_groups"] == expected_groups
            assert val["shift_shape"] == list(img_native.shape)
            assert val["quantities"] == sorted(all_q_native.keys())
            assert val["has_calibration"] is (not sparse)
            assert val["size_slash"] == expected_size
            assert val["member_count"] == expected_members
            assert val["json_desc_len"] > 0

    def test_write_codecs_and_memory_store_in_pyodide(self):
        results = run_ops(
            None,
            [
                {"target": "write_and_read_codecs"},
                {"target": "memory_store_workflow"},
            ],
        )
        assert results[0]["ok"] is True, results[0]
        assert results[0]["value"] == {
            "none": True,
            "default": True,
            "zlib": True,
            "blosc": True,
            "gzip": True,
            "zstd": True,
        }
        assert results[1]["ok"] is True, results[1]
        assert results[1]["value"]["data_groups"] == [
            {"name": "Data_0", "index": 0, "custom_name": "mem_group"}
        ]
        assert results[1]["value"]["spec"] == [12.0, 13.0, 14.0, 15.0]


class TestPyodideAsyncValidationNoJSPI:
    """Runs `await validate_file_async(...)` via plain `pyodide.runPythonAsync`
    (no JSPI / `callPromising`), with `BRIMFILE_IMPORT_VALIDATION_ONLY=1` and
    `sync()` forbidden, mirroring `brim-validator`'s Web Worker contract."""

    def test_validate_file_async_zip_and_zarr_without_jspi(
        self, simple_brim_file, sample_data, tmp_path
    ):
        import asyncio
        from datetime import datetime
        from brimfile.validation import validate_file_async

        # 1. Incomplete fixture (non-empty validation errors)
        zarr_copy = tmp_path / "sample.brim.zarr"
        shutil.copytree(simple_brim_file, zarr_copy)
        zip_path = _zip_directory(simple_brim_file, str(tmp_path / "sample.brim.zip"))

        # 2. Fully valid fixture (zero validation errors)
        valid_zarr = tmp_path / "valid.brim.zarr"
        f_valid = brim.File.create(valid_zarr, store_type=brim.StoreType.AUTO)
        try:
            d = f_valid.create_data_group(
                sample_data["PSD"],
                sample_data["frequency"],
                sample_data["pixel_size"],
                name="valid_data",
            )
            item = brim.Metadata.Item
            md = d.get_metadata()
            md.add(
                brim.Metadata.Type.Experiment,
                {"Datetime": datetime.now().isoformat(), "Temperature": item(22.0, "C")},
            )
            md.add(
                brim.Metadata.Type.Optics,
                {
                    "Wavelength": item(660.0, "nm"),
                    "Power": item(10.0, "mW"),
                    "Resolution_x": item(0.5, "um"),
                    "Resolution_y": item(0.5, "um"),
                    "Resolution_z": item(1.0, "um"),
                    "Lens_NA": 1.2,
                    "Immersion_medium": brim.metadata.ImmersionMedium.water,
                },
            )
            md.add(
                brim.Metadata.Type.Brillouin,
                {
                    "Signal_type": brim.metadata.SignalType.spontaneous,
                    "Scattering_angle": item(180.0, "deg"),
                    "Phonons_measured": brim.metadata.PhononsMeasured.longitudinal,
                    "Polarization_probed_analyzed": brim.metadata.PolarizationProbedAnalyzed.VV,
                    "Shift_precision": item(10.0, "MHz"),
                    "Width_precision": item(20.0, "MHz"),
                },
            )
            md.add(
                brim.Metadata.Type.Acquisition,
                {
                    "Scanning_strategy": brim.metadata.ScanningStrategy.point_scanning,
                    "Acquisition_time": item(50.0, "ms"),
                },
            )
            md.add(
                brim.Metadata.Type.Spectrometer,
                {
                    "Type": brim.metadata.SpectrometerType.VIPA,
                    "Resolution": item(100.0, "MHz"),
                },
            )
            d.create_analysis_results_group(
                {
                    "shift": sample_data["shift"],
                    "shift_units": "GHz",
                    "width": sample_data["width"],
                    "width_units": "GHz",
                },
                {
                    "shift": sample_data["shift"],
                    "shift_units": "GHz",
                    "width": sample_data["width"],
                    "width_units": "GHz",
                },
                name="valid_analysis",
                fit_model=brim.Data.AnalysisResults.FitModel.Lorentzian,
            )
        finally:
            f_valid.close()
        valid_zip = _zip_directory(str(valid_zarr), str(tmp_path / "valid.brim.zip"))

        expected_errors = [
            {
                "level": e.level.value,
                "type": e.type.value,
                "path": e.path,
                "message": e.message,
            }
            for e in asyncio.run(validate_file_async(zarr_copy))
        ]
        assert len(expected_errors) > 0
        assert asyncio.run(validate_file_async(valid_zarr)) == []

        results = run_ops(
            None,
            [
                {"path": f"/data/{zarr_copy.name}", "store_type": "zarr"},
                {"path": f"/data/{os.path.basename(zip_path)}", "store_type": "zip"},
                {"path": f"/data/{os.path.basename(zip_path)}", "store_type": None},
                {"path": f"/data/{valid_zarr.name}", "store_type": "zarr"},
                {"path": f"/data/{os.path.basename(valid_zip)}", "store_type": "zip"},
            ],
            mount_dir=str(tmp_path),
            mode="async_no_jspi",
        )

        for r in results:
            assert r["ok"] is True, r
            val = r["value"]
            assert val["loaded_before_run"] == []
            assert val["loaded_after_run"] == []

        assert results[0]["value"]["errors"] == expected_errors
        assert results[1]["value"]["errors"] == expected_errors
        assert results[2]["value"]["errors"] == expected_errors
        assert results[3]["value"]["errors"] == []
        assert results[4]["value"]["errors"] == []

