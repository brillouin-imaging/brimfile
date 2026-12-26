"""Unit tests for async validation, JSON descriptor generation, and validation-only imports."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import warnings
import zipfile
from datetime import datetime
from pathlib import Path

import pytest
import zarr
import zarr.api.asynchronous as zarr_async
import zarr.core.sync

import brimfile as brim
import brimfile.file_abstraction as file_abstraction
import brimfile.metadata as brim_metadata
import brimfile.subtypes as brim_subtypes
import brimfile.validation as brim_validation
import brimfile.validation.json_descriptor as json_descriptor_mod
from brimfile import StoreType
from brimfile._stores import _LazyZipStore
from brimfile.validation import (
    ValidationError,
    ValidationLevel,
    ValidationType,
    generate_json_descriptor_async,
    validate_file_async,
    validate_json,
)
from brimfile.validation.json_descriptor import (
    generate_json_descriptor,
    recurse_nodes_async,
)


def _zip_directory(src_dir: str | Path, zip_path: str | Path) -> str:
    src_str = os.fspath(src_dir)
    zip_str = os.fspath(zip_path)
    with zipfile.ZipFile(zip_str, "w", compression=zipfile.ZIP_STORED) as zf:
        for dirpath, _, filenames in os.walk(src_str):
            for fn in filenames:
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, src_str).replace(os.sep, "/")
                zf.write(full, rel)
    return zip_str


def _populate_valid_brim_file(target: str | Path | zarr.abc.store.Store, sample_data: dict) -> None:
    """Create a fully spec-compliant brim file that validates with zero errors."""
    f = brim.File.create(target, store_type=StoreType.AUTO)
    try:
        d = f.create_data_group(
            sample_data["PSD"],
            sample_data["frequency"],
            sample_data["pixel_size"],
            name="valid_data",
        )
        item = brim.Metadata.Item
        md = d.get_metadata()
        md.add(
            brim.Metadata.Type.Experiment,
            {
                "Datetime": datetime.now().isoformat(),
                "Temperature": item(22.0, "C"),
            },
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
                "Immersion_medium": brim_metadata.ImmersionMedium.water,
            },
        )
        md.add(
            brim.Metadata.Type.Brillouin,
            {
                "Signal_type": brim_metadata.SignalType.spontaneous,
                "Scattering_angle": item(180.0, "deg"),
                "Phonons_measured": brim_metadata.PhononsMeasured.longitudinal,
                "Polarization_probed_analyzed": brim_metadata.PolarizationProbedAnalyzed.VV,
                "Shift_precision": item(10.0, "MHz"),
                "Width_precision": item(20.0, "MHz"),
            },
        )
        md.add(
            brim.Metadata.Type.Acquisition,
            {
                "Scanning_strategy": brim_metadata.ScanningStrategy.point_scanning,
                "Acquisition_time": item(50.0, "ms"),
            },
        )
        md.add(
            brim.Metadata.Type.Spectrometer,
            {
                "Type": brim_metadata.SpectrometerType.VIPA,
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
        f.close()


@pytest.fixture
def valid_brim_zarr(tmp_path, sample_data) -> str:
    path = tmp_path / "valid.brim.zarr"
    _populate_valid_brim_file(path, sample_data)
    return str(path)


@pytest.fixture
def valid_brim_zip(tmp_path, valid_brim_zarr) -> str:
    return _zip_directory(valid_brim_zarr, tmp_path / "valid.brim.zip")


class TestAsyncJsonDescriptorEquivalence:
    """Verify generate_json_descriptor_async matches sync generate_json_descriptor across sources."""

    def test_descriptor_equivalence_across_all_source_types(
        self, valid_brim_zarr, valid_brim_zip, sample_data
    ):
        f_zarr = brim.File(valid_brim_zarr, mode="r")
        try:
            expected_zarr_json = generate_json_descriptor(f_zarr._file)

            # _AbstractFile source (must NOT close f_zarr._file)
            desc_from_abstract = asyncio.run(generate_json_descriptor_async(f_zarr._file))
            assert desc_from_abstract == expected_zarr_json
            assert f_zarr._file._store._is_open is True

            # zarr.AsyncGroup source
            desc_from_async_group = asyncio.run(
                generate_json_descriptor_async(f_zarr._file._root)
            )
            assert desc_from_async_group == expected_zarr_json
        finally:
            f_zarr.close()

        # .brim.zarr path (str and Path)
        desc_from_zarr_str = asyncio.run(generate_json_descriptor_async(valid_brim_zarr))
        desc_from_zarr_path = asyncio.run(generate_json_descriptor_async(Path(valid_brim_zarr)))
        assert desc_from_zarr_str == expected_zarr_json
        assert desc_from_zarr_path == expected_zarr_json

        # zarr.Group source
        sync_group = zarr.open_group(valid_brim_zarr, mode="r", zarr_format=3)
        desc_from_sync_group = asyncio.run(generate_json_descriptor_async(sync_group))
        assert desc_from_sync_group == expected_zarr_json

        # .brim.zip path
        f_zip = brim.File(valid_brim_zip, mode="r")
        try:
            expected_zip_json = generate_json_descriptor(f_zip._file)
        finally:
            f_zip.close()
        desc_from_zip_path = asyncio.run(generate_json_descriptor_async(valid_brim_zip))
        assert desc_from_zip_path == expected_zip_json
        # Parsed contents should also match zarr hierarchy identically
        assert json.loads(desc_from_zip_path) == json.loads(expected_zarr_json)

        # MemoryStore source
        mem_store = zarr.storage.MemoryStore()
        _populate_valid_brim_file(mem_store, sample_data)
        f_mem = brim.File(mem_store, mode="r")
        try:
            expected_mem_json = generate_json_descriptor(f_mem._file)
        finally:
            f_mem.close()

        close_called = False
        orig_mem_close = mem_store.close

        def _spy_mem_close() -> None:
            nonlocal close_called
            close_called = True
            orig_mem_close()

        mem_store.close = _spy_mem_close  # type: ignore[method-assign]
        try:
            desc_from_mem_store = asyncio.run(generate_json_descriptor_async(mem_store))
            assert desc_from_mem_store == expected_mem_json
            assert close_called is False  # caller-owned store must not be closed

            with pytest.warns(UserWarning, match="store_type"):
                desc_warned = asyncio.run(
                    generate_json_descriptor_async(mem_store, store_type=StoreType.ZARR)
                )
            assert desc_warned == expected_mem_json
            assert close_called is False
        finally:
            mem_store.close = orig_mem_close  # type: ignore[method-assign]

    def test_recurse_nodes_async_none_returns_empty_node(self):
        assert asyncio.run(recurse_nodes_async(None)) == {}

    def test_generate_json_descriptor_async_rejects_invalid_source_type(self):
        with pytest.raises(TypeError, match="source must be"):
            asyncio.run(generate_json_descriptor_async(12345))  # type: ignore[arg-type]


class TestValidateFileAsync:
    """Tests for high-level validate_file_async entry point."""

    def test_valid_files_return_empty_error_list(self, valid_brim_zarr, valid_brim_zip, sample_data):
        assert asyncio.run(validate_file_async(valid_brim_zarr)) == []
        assert asyncio.run(validate_file_async(Path(valid_brim_zarr), store_type=StoreType.ZARR)) == []
        assert asyncio.run(validate_file_async(valid_brim_zarr, store_type="zarr")) == []
        assert asyncio.run(validate_file_async(valid_brim_zarr, store_type="auto")) == []

        assert asyncio.run(validate_file_async(valid_brim_zip)) == []
        assert asyncio.run(validate_file_async(valid_brim_zip, store_type=StoreType.ZIP)) == []
        assert asyncio.run(validate_file_async(valid_brim_zip, store_type="zip")) == []

        mem_store = zarr.storage.MemoryStore()
        _populate_valid_brim_file(mem_store, sample_data)
        close_called = False
        orig_mem_close = mem_store.close

        def _spy_mem_close() -> None:
            nonlocal close_called
            close_called = True
            orig_mem_close()

        mem_store.close = _spy_mem_close  # type: ignore[method-assign]
        try:
            assert asyncio.run(validate_file_async(mem_store)) == []
            assert close_called is False
        finally:
            mem_store.close = orig_mem_close  # type: ignore[method-assign]

    def test_explicit_store_type_on_extensionless_paths(self, tmp_path, valid_brim_zarr, valid_brim_zip):
        zarr_no_ext = tmp_path / "plain_zarr_dir"
        shutil.copytree(valid_brim_zarr, zarr_no_ext)
        assert asyncio.run(validate_file_async(zarr_no_ext, store_type="zarr")) == []

        zip_no_ext = tmp_path / "plain_zip_blob"
        shutil.copyfile(valid_brim_zip, zip_no_ext)
        assert asyncio.run(validate_file_async(zip_no_ext, store_type="zip")) == []

    def test_invalid_store_type_raises(self, valid_brim_zarr):
        with pytest.raises(ValueError, match="Unsupported store_type"):
            asyncio.run(validate_file_async(valid_brim_zarr, store_type="bogus"))

        with pytest.raises(TypeError, match="store_type must be"):
            asyncio.run(validate_file_async(valid_brim_zarr, store_type=42))  # type: ignore[arg-type]

    def test_invalid_file_missing_brim_version(self, tmp_path):
        bad_path = tmp_path / "missing_version.brim.zarr"
        root = zarr.open_group(str(bad_path), mode="w", zarr_format=3)
        root.create_group("Brillouin_data")

        errors = asyncio.run(validate_file_async(bad_path))
        assert any(
            err.type == ValidationType.MISSING_ATTRIBUTE
            and err.path is not None
            and "brim_version" in err.path
            for err in errors
        )

        # Parity with File.validate()
        f = brim.File(bad_path, mode="r")
        try:
            assert f.validate() == errors
        finally:
            f.close()

    def test_parity_with_file_validate_on_incomplete_file(self, simple_brim_file):
        f = brim.File(simple_brim_file, mode="r")
        try:
            sync_errors = f.validate()
        finally:
            f.close()

        async_errors = asyncio.run(validate_file_async(simple_brim_file))
        assert async_errors == sync_errors
        assert len(async_errors) > 0  # simple_brim_file omits Acquisition/Spectrometer metadata

    def test_closes_internal_store_when_opening_fails(self, tmp_path, monkeypatch):
        closed_stores: list[object] = []
        orig_create_store = json_descriptor_mod._create_store

        def _tracking_create_store(filename, mode, store_type):
            store, fname = orig_create_store(filename, mode, store_type)
            orig_close = store.close

            def _tracked_close():
                closed_stores.append(store)
                return orig_close()

            monkeypatch.setattr(store, "close", _tracked_close)
            return store, fname

        monkeypatch.setattr(json_descriptor_mod, "_create_store", _tracking_create_store)

        # 1. Corrupt .zip file
        corrupt_zip = tmp_path / "corrupt.brim.zip"
        corrupt_zip.write_bytes(b"not a zip archive at all")
        with pytest.raises(zipfile.BadZipFile):
            asyncio.run(validate_file_async(corrupt_zip))
        assert len(closed_stores) == 1
        assert isinstance(closed_stores[-1], _LazyZipStore)

        # 2. Missing .zip file
        missing_zip = tmp_path / "does_not_exist.brim.zip"
        with pytest.raises(FileNotFoundError):
            asyncio.run(validate_file_async(missing_zip))
        assert len(closed_stores) == 2

        # 3. Non-Zarr directory
        not_zarr_dir = tmp_path / "not_a_zarr.brim.zarr"
        not_zarr_dir.mkdir()
        (not_zarr_dir / "random.txt").write_text("hello", encoding="utf-8")
        with pytest.raises(Exception):
            asyncio.run(validate_file_async(not_zarr_dir))
        assert len(closed_stores) == 3


class TestNoSyncCalls:
    """Verify async validation never calls sync() (required for non-JSPI Pyodide / Safari)."""

    def test_no_sync_calls_on_zarr_zip_memory_store_and_groups(
        self, valid_brim_zarr, valid_brim_zip, sample_data, monkeypatch
    ):
        mem_store = zarr.storage.MemoryStore()
        _populate_valid_brim_file(mem_store, sample_data)
        sync_group = zarr.open_group(valid_brim_zarr, mode="r", zarr_format=3)

        def _forbid_sync(*args, **kwargs):
            raise AssertionError("sync() must not be called in async validation")

        monkeypatch.setattr(file_abstraction, "sync", _forbid_sync)
        monkeypatch.setattr(json_descriptor_mod, "sync", _forbid_sync)
        monkeypatch.setattr(zarr.core.sync, "sync", _forbid_sync)

        async def _run_all() -> None:
            # Paths (.brim.zarr and .brim.zip)
            assert await validate_file_async(valid_brim_zarr) == []
            assert await validate_file_async(valid_brim_zip) == []
            assert await validate_file_async(mem_store) == []

            # Direct generate_json_descriptor_async on all supported inputs
            zarr_desc = await generate_json_descriptor_async(valid_brim_zarr)
            zip_desc = await generate_json_descriptor_async(valid_brim_zip)
            mem_desc = await generate_json_descriptor_async(mem_store)
            sync_group_desc = await generate_json_descriptor_async(sync_group)

            async_group = await zarr_async.open_group(
                store=mem_store, mode="r", zarr_format=3
            )
            async_group_desc = await generate_json_descriptor_async(async_group)

            assert validate_json(zarr_desc) == []
            assert validate_json(zip_desc) == []
            assert validate_json(mem_desc) == []
            assert validate_json(sync_group_desc) == []
            assert validate_json(async_group_desc) == []

        asyncio.run(_run_all())


class TestFileInternalValidation:
    """Verify File.__init__(..., validate=True) and File.validate() stay intact."""

    def test_file_init_validate_true_on_valid_file(self, valid_brim_zarr, valid_brim_zip):
        for path in (valid_brim_zarr, valid_brim_zip):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                f = brim.File(path, mode="r", validate=True)
            try:
                assert caught == []
                assert f.validate() == []
            finally:
                f.close()

    def test_file_init_validate_true_warns_on_non_critical_errors(self, simple_brim_file):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            f = brim.File(simple_brim_file, mode="r", validate=True)
        try:
            assert any("Validation warning" in str(w.message) for w in caught)
            assert len(f.validate()) > 0
        finally:
            f.close()

    def test_file_init_validate_true_raises_on_critical_error(self, empty_brim_file):
        with pytest.raises(ValueError, match="Validation error"):
            brim.File(empty_brim_file, mode="r", validate=True)


class TestValidationOnlyImportAndBackwardsCompat:
    """Verify BRIMFILE_IMPORT_VALIDATION_ONLY=1 has zero numpy/zarr imports and preserves public API."""

    def test_validation_only_import_blocks_numpy_and_zarr(self):
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        script = """
import json
import sys

sys.modules["numpy"] = None
sys.modules["zarr"] = None

from brimfile import __version__
from brimfile.validation import (
    ValidationError,
    ValidationLevel,
    ValidationType,
    validate_file_async,
    validate_json,
)

forbidden = [
    "brimfile.file_abstraction",
    "brimfile.utils",
    "brimfile.metadata.main",
    "brimfile.subtypes.utils",
    "brimfile.file",
    "brimfile.data",
    "brimfile.analysis_results",
    "brimfile.calibration",
    "brimfile.physics",
    "brimfile.fitting_models",
]
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Unexpected modules imported: {loaded}"

errors = validate_json(json.dumps({"node_type": "group", "attributes": {}}))
assert len(errors) >= 2
assert any(e.level == ValidationLevel.CRITICAL for e in errors)
assert isinstance(errors[0], ValidationError)
assert isinstance(errors[0].type, ValidationType)
assert callable(validate_file_async)
print("OK", __version__, len(errors))
"""
        env = dict(os.environ)
        env["BRIMFILE_IMPORT_VALIDATION_ONLY"] = "1"
        env["PYTHONPATH"] = (
            f"{repo_src}{os.pathsep}{env['PYTHONPATH']}"
            if env.get("PYTHONPATH")
            else repo_src
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert proc.stdout.strip().startswith("OK ")

    def test_backwards_compatible_lazy_reexports(self):
        from brimfile.metadata import Metadata
        from brimfile.subtypes import get_subtype
        from brimfile.utils import concatenate_paths

        assert Metadata is brim.Metadata
        assert callable(get_subtype)
        assert concatenate_paths("Brillouin_data", "Data_0") == "/Brillouin_data/Data_0"
        assert "Metadata" in brim_metadata.__dict__
        assert "get_subtype" in brim_subtypes.__dict__
        assert "generate_json_descriptor_async" in brim_validation.__dict__
        assert "Metadata" in dir(brim_metadata)
        assert "get_subtype" in dir(brim_subtypes)
        assert "validate_file_async" in dir(brim_validation)
        assert "generate_json_descriptor_async" in dir(brim_validation)

        with pytest.raises(AttributeError):
            _ = getattr(brim_metadata, "nonexistent_attr_xyz")
        with pytest.raises(AttributeError):
            _ = getattr(brim_subtypes, "nonexistent_attr_xyz")
        with pytest.raises(AttributeError):
            _ = getattr(brim_validation, "nonexistent_attr_xyz")
