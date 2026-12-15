"""
Unit tests for the File class in brimfile.
"""

import os

import pytest
import zarr

import brimfile as brim
from brimfile.validation.versions import get_supported_versions

SUPPORTED_VERSIONS = get_supported_versions()
class TestFileCreation:
    """Tests for File creation and initialization."""
    
    def test_create_file_auto_store(self, tmp_path):
        """Test creating a file with AUTO store type."""
        filename = os.path.join(tmp_path, 'test_create.brim.zarr')
        f = brim.File.create(filename, store_type=brim.StoreType.AUTO)
        assert f is not None
        assert f.is_valid()
        f.close()
        assert os.path.exists(filename)
    
    def test_create_file_zarr_store(self, tmp_path):
        """Test creating a file with ZARR store type."""
        filename = os.path.join(tmp_path, 'test_zarr.brim.zarr')
        f = brim.File.create(filename, store_type=brim.StoreType.ZARR)
        assert f is not None
        f.close()
        assert os.path.exists(filename)
    
    def test_create_file_already_exists(self, empty_brim_file):
        """Test that creating a file that already exists raises an error."""
        with pytest.raises(Exception):
            brim.File.create(empty_brim_file, store_type=brim.StoreType.AUTO)
    
    def test_open_existing_file(self, simple_brim_file):
        """Test opening an existing file."""
        f = brim.File(simple_brim_file, mode='r')
        assert f is not None
        assert f.is_valid()
        f.close()
    
    def test_open_nonexistent_file(self, tmp_path):
        """Test that opening a non-existent file raises an error."""
        filename = os.path.join(tmp_path, 'nonexistent.brim.zarr')
        with pytest.raises(Exception):
            brim.File(filename, mode='r')
    
    def test_file_validation(self, simple_brim_file):
        """Test file validation."""
        f = brim.File(simple_brim_file)
        assert f.is_valid() is True
        f.close()

    @pytest.mark.parametrize('brim_version', SUPPORTED_VERSIONS)
    def test_supported_brim_versions_round_trip_on_create_and_open(self, tmp_path, brim_version):
        """Spec: root brim_version must be persisted and readable for each supported version."""
        filename = os.path.join(tmp_path, f'test_version_{brim_version}.brim.zarr')

        created = brim.File.create(
            filename,
            store_type=brim.StoreType.AUTO,
            brim_version=brim_version,
        )

        stored_version_create = brim.file_abstraction.sync(
            created._file.get_attr('/', 'brim_version')
        )
        assert stored_version_create == brim_version
        created.close()

        # Independent on-disk verification via raw zarr inspection.
        root = zarr.open(filename, mode='r')
        assert root.attrs['brim_version'] == brim_version
        assert 'Brillouin_data' in root

        opened = brim.File(filename, mode='r', store_type=brim.StoreType.AUTO)
        stored_version_open = brim.file_abstraction.sync(
            opened._file.get_attr('/', 'brim_version')
        )
        assert stored_version_open == brim_version
        assert opened._file.version == brim.File._parse_version_tuple3(brim_version)
        opened.close()


class TestFileReadOnly:
    """Tests for read-only file operations."""
    
    def test_is_read_only_mode(self, simple_brim_file):
        """Test checking if file is in read-only mode."""
        f = brim.File(simple_brim_file, mode='r')
        # is_read_only() returns whether the file can be modified
        is_ro = f.is_read_only()
        assert isinstance(is_ro, bool)
        # TODO fix the implementation of is_read_only() so that the following assertion is True
        # assert is_ro is True
        f.close()
    
    def test_is_not_read_only_mode(self, simple_brim_file):
        """Test checking if file is not in read-only mode."""
        f = brim.File(simple_brim_file, mode='r+')
        assert f.is_read_only() is False
        f.close()


class TestDataGroupOperations:
    """Tests for data group operations on File."""
    
    def test_list_data_groups(self, simple_brim_file):
        """Test listing data groups in a file."""
        f = brim.File(simple_brim_file)
        groups = f.list_data_groups()
        assert len(groups) > 0
        f.close()
    
    def test_list_data_groups_with_custom_names(self, simple_brim_file):
        """Test listing data groups with custom names."""
        f = brim.File(simple_brim_file)
        groups = f.list_data_groups(retrieve_custom_name=True)
        assert len(groups) > 0
        assert isinstance(groups, list)
        f.close()
    
    def test_get_data_group(self, simple_brim_file):
        """Test getting a data group from file."""
        f = brim.File(simple_brim_file)
        data = f.get_data()
        assert data is not None
        assert isinstance(data, brim.Data)
        f.close()
    
    def test_get_data_group_by_index(self, simple_brim_file):
        """Test getting a data group by index."""
        f = brim.File(simple_brim_file)
        data = f.get_data(0)
        assert data is not None
        f.close()
    
    def test_create_data_group(self, empty_brim_file, sample_data):
        """Test creating a new data group."""
        f = brim.File(empty_brim_file, mode='r+')
        data = f.create_data_group(
            sample_data['PSD'],
            sample_data['frequency'],
            sample_data['pixel_size'],
            name='new_data'
        )
        assert data is not None
        assert isinstance(data, brim.Data)

        d = f.get_data()
        pixel_size = brim.file_abstraction.sync(
            f._file.get_attr(d._group, 'element_size'))
        assert sample_data['pixel_size'] == tuple(pixel_size)

        f.close()
    
    def test_create_sparse_data_group(self, empty_brim_file, sample_data_sparse):
        """Test creating a new data group."""
        f = brim.File(empty_brim_file, mode='r+')
        data = f.create_data_group_sparse(
            sample_data_sparse['PSD'],
            sample_data_sparse['frequency'],
            scanning=sample_data_sparse['scanning'],
            name='new_data'
        )
        assert data is not None
        assert isinstance(data, brim.Data)

        f.close()
    
    def test_create_multiple_data_groups(self, empty_brim_file, sample_data):
        """Test creating multiple data groups."""
        f = brim.File(empty_brim_file, mode='r+')
        data1 = f.create_data_group(
            sample_data['PSD'],
            sample_data['frequency'],
            sample_data['pixel_size'],
            name='data1'
        )
        data2 = f.create_data_group(
            sample_data['PSD'],
            sample_data['frequency'],
            sample_data['pixel_size'],
            name='data2'
        )
        
        groups = f.list_data_groups()
        assert len(groups) == 2
        f.close()


class TestFileClosing:
    """Tests for file closing operations."""
    
    def test_close_file(self, simple_brim_file):
        """Test closing a file."""
        f = brim.File(simple_brim_file)
        f.close()
        # File should be closed, no exception expected
    
    def test_multiple_close_calls(self, simple_brim_file):
        """Test that multiple close calls don't cause errors."""
        f = brim.File(simple_brim_file)
        f.close()
        f.close()  # Should not raise an error


class TestStoreTypes:
    """Tests for different store types."""
    
    def test_auto_store_type(self, tmp_path):
        """Test AUTO store type detection."""
        filename = os.path.join(tmp_path, 'auto_store.brim.zarr')
        f = brim.File.create(filename, store_type=brim.StoreType.AUTO)
        assert f.is_valid()
        f.close()
    
    def test_zarr_store_type(self, tmp_path):
        """Test explicit ZARR store type."""
        filename = os.path.join(tmp_path, 'zarr_store.brim.zarr')
        f = brim.File.create(filename, store_type=brim.StoreType.ZARR)
        assert f.is_valid()
        f.close()

    def test_open_existing_zarr_dir_without_zarr_extension(self, tmp_path, simple_brim_file):
        """Opening an existing directory with StoreType.ZARR must not append '.zarr'."""
        import shutil

        renamed = tmp_path / "plain_folder_name"
        shutil.copytree(simple_brim_file, renamed)

        f = brim.File(renamed, mode="r", store_type=brim.StoreType.ZARR)
        assert f.list_data_groups()
        f.close()

    def test_open_and_create_with_zarr_store_instance(self, sample_data):
        """File.create and File.__init__ accept any zarr.abc.store.Store directly."""
        store = zarr.storage.MemoryStore()
        f = brim.File.create(store)
        f.create_data_group(
            sample_data["PSD"],
            sample_data["frequency"],
            sample_data["pixel_size"],
            name="in_memory",
        )
        f.close()

        reopened = brim.File(store, mode="r")
        assert reopened.is_read_only() is True
        assert reopened._file._store is not store
        assert store.read_only is False
        dgs = reopened.list_data_groups(retrieve_custom_name=True)
        assert dgs == [{"name": "Data_0", "index": 0, "custom_name": "in_memory"}]
        spec, *_ = reopened.get_data(0).get_spectrum_in_image((0, 0, 0))
        assert spec.shape == sample_data["frequency"].shape
        reopened.close()

        with pytest.warns(UserWarning, match="store_type"):
            warned = brim.File(store, mode="r", store_type=brim.StoreType.ZARR)
            warned.close()

    def test_s3_fallback_warns_without_s3fs_and_reads_file(
        self, simple_brim_file, zarr_http_server, monkeypatch
    ):
        """When s3fs is unavailable on CPython, File falls back to AnonymousS3Store with a warning."""
        import importlib.util

        from brimfile._stores import AnonymousS3Store

        orig_find_spec = importlib.util.find_spec

        def _hide_s3fs(name, *args, **kwargs):
            if name == "s3fs":
                return None
            return orig_find_spec(name, *args, **kwargs)

        monkeypatch.setattr(importlib.util, "find_spec", _hide_s3fs)

        url = f"{zarr_http_server}/{os.path.basename(simple_brim_file)}"
        with pytest.warns(UserWarning, match="s3fs"):
            f = brim.File(url, mode="r")
        try:
            assert isinstance(f._file._store, AnonymousS3Store)
            dgs = f.list_data_groups(retrieve_custom_name=True)
            assert len(dgs) == 1
            assert dgs[0]["custom_name"] == "test_data"
        finally:
            f.close()
