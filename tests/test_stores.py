"""Unit tests for brimfile._stores (_LazyZipStore, AnonymousS3Store, URL parsing)."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import zarr
import zarr.api.asynchronous as zarr_async
from zarr.abc.store import OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.core.buffer.core import default_buffer_prototype

from brimfile._stores import (
    AnonymousS3Store,
    _LazyZipStore,
    _parse_list_objects_v2_xml,
    _parse_storage_url,
    _resolve_s3_http_endpoints,
)
from brimfile.file_abstraction import sync


class TestStorageUrlParsing:
    def test_custom_s3_endpoint_path_style(self):
        url = "https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD3424/sample.brim.zarr"
        parsed = _parse_storage_url(url)
        assert parsed == {
            "protocol": "https",
            "bucket": "bioimaging-integrator-data",
            "endpoint": "livingobjects.ebi.ac.uk",
            "object_path": "S-BIAD3424/sample.brim.zarr",
        }
        obj_base, list_url, root_prefix = _resolve_s3_http_endpoints(url)
        assert list_url == "https://livingobjects.ebi.ac.uk/bioimaging-integrator-data"
        assert root_prefix == "S-BIAD3424/sample.brim.zarr"
        assert obj_base == url

    def test_aws_virtual_hosted_style(self):
        url = "https://my-bucket.s3.eu-central-1.amazonaws.com/dir/data.brim.zarr/"
        parsed = _parse_storage_url(url)
        assert parsed["bucket"] == "my-bucket"
        assert parsed["endpoint"] == "s3.eu-central-1.amazonaws.com"
        assert parsed["object_path"] == "dir/data.brim.zarr/"
        obj_base, list_url, root_prefix = _resolve_s3_http_endpoints(url)
        assert list_url == "https://my-bucket.s3.eu-central-1.amazonaws.com"
        assert root_prefix == "dir/data.brim.zarr"
        assert obj_base == "https://my-bucket.s3.eu-central-1.amazonaws.com/dir/data.brim.zarr"

    def test_aws_path_style(self):
        url = "https://s3.us-west-2.amazonaws.com/my-bucket/nested/file.brim.zarr"
        parsed = _parse_storage_url(url)
        assert parsed["bucket"] == "my-bucket"
        assert parsed["endpoint"] == "s3.us-west-2.amazonaws.com"
        assert parsed["object_path"] == "nested/file.brim.zarr"
        obj_base, list_url, root_prefix = _resolve_s3_http_endpoints(url)
        assert list_url == "https://s3.us-west-2.amazonaws.com/my-bucket"
        assert root_prefix == "nested/file.brim.zarr"
        assert obj_base == url

    def test_s3_scheme(self):
        url = "s3://my-bucket/path/to/file.brim.zarr"
        parsed = _parse_storage_url(url)
        assert parsed == {
            "protocol": "https",
            "bucket": "my-bucket",
            "endpoint": "s3.amazonaws.com",
            "object_path": "path/to/file.brim.zarr",
        }
        obj_base, list_url, root_prefix = _resolve_s3_http_endpoints(url)
        assert list_url == "https://my-bucket.s3.amazonaws.com"
        assert root_prefix == "path/to/file.brim.zarr"
        assert obj_base == "https://my-bucket.s3.amazonaws.com/path/to/file.brim.zarr"

    def test_gcs_virtual_hosted_and_path_style(self):
        vh = "https://gcs-bucket.storage.googleapis.com/a/b.brim.zarr"
        obj_base, list_url, root_prefix = _resolve_s3_http_endpoints(vh)
        assert list_url == "https://gcs-bucket.storage.googleapis.com"
        assert root_prefix == "a/b.brim.zarr"
        assert obj_base == vh

        ps = "https://storage.googleapis.com/gcs-bucket/a/b.brim.zarr"
        obj_base, list_url, root_prefix = _resolve_s3_http_endpoints(ps)
        assert list_url == "https://storage.googleapis.com/gcs-bucket"
        assert root_prefix == "a/b.brim.zarr"
        assert obj_base == ps

    def test_aws_bucket_starting_with_s3_dash_and_legacy_path_style(self):
        # Virtual-hosted buckets starting with 's3-'
        for url, exp_endpoint in [
            ("https://s3-data.s3.amazonaws.com/dir/data.brim.zarr", "s3.amazonaws.com"),
            (
                "https://s3-data.s3.eu-central-1.amazonaws.com/dir/data.brim.zarr",
                "s3.eu-central-1.amazonaws.com",
            ),
            (
                "https://s3-data.s3-us-west-2.amazonaws.com/dir/data.brim.zarr",
                "s3-us-west-2.amazonaws.com",
            ),
        ]:
            parsed = _parse_storage_url(url)
            assert parsed["bucket"] == "s3-data"
            assert parsed["endpoint"] == exp_endpoint
            assert parsed["object_path"] == "dir/data.brim.zarr"
            obj_base, list_url, root_prefix = _resolve_s3_http_endpoints(url)
            assert list_url == f"https://s3-data.{exp_endpoint}"
            assert root_prefix == "dir/data.brim.zarr"
            assert obj_base == url

        # Path-style AWS endpoints (current and legacy s3-<region>)
        for url, exp_endpoint in [
            ("https://s3.amazonaws.com/my-bucket/dir/data.brim.zarr", "s3.amazonaws.com"),
            (
                "https://s3-us-west-2.amazonaws.com/my-bucket/dir/data.brim.zarr",
                "s3-us-west-2.amazonaws.com",
            ),
        ]:
            parsed = _parse_storage_url(url)
            assert parsed["bucket"] == "my-bucket"
            assert parsed["endpoint"] == exp_endpoint
            assert parsed["object_path"] == "dir/data.brim.zarr"
            obj_base, list_url, root_prefix = _resolve_s3_http_endpoints(url)
            assert list_url == f"https://{exp_endpoint}/my-bucket"
            assert root_prefix == "dir/data.brim.zarr"
            assert obj_base == url

    def test_percent_encoded_url_prefix_decoding(self):
        url = "https://example.com/my-bucket/dir/my%20data.brim.zarr"
        parsed = _parse_storage_url(url)
        assert parsed["bucket"] == "my-bucket"
        assert parsed["object_path"] == "dir/my data.brim.zarr"

        obj_base, list_url, root_prefix = _resolve_s3_http_endpoints(url)
        assert obj_base == url
        assert list_url == "https://example.com/my-bucket"
        assert root_prefix == "dir/my data.brim.zarr"


class TestLazyZipStore:
    def _create_zip_from_dir(self, src_dir: str, zip_path: str) -> None:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for dirpath, _, filenames in os.walk(src_dir):
                for fn in filenames:
                    full = os.path.join(dirpath, fn)
                    rel = os.path.relpath(full, src_dir).replace(os.sep, "/")
                    zf.write(full, rel)

    def test_getsize_and_getsize_prefix_are_lazy_and_handle_leading_slash(
        self, tmp_path, simple_brim_file, monkeypatch
    ):
        zip_path = str(tmp_path / "sample.brim.zip")
        self._create_zip_from_dir(simple_brim_file, zip_path)

        local_store = zarr.storage.LocalStore(simple_brim_file, read_only=True)
        expected_total = sync(local_store.getsize_prefix(""))
        expected_zarr_json = sync(local_store.getsize("zarr.json"))
        expected_data0 = sync(local_store.getsize_prefix("Brillouin_data/Data_0"))

        store = _LazyZipStore(zip_path, mode="r")
        store._sync_open()

        # Guard ZipFile.open so any attempt to read entry payloads fails the test.
        def _forbid_open(*args, **kwargs):
            raise AssertionError("ZipFile.open should not be called by getsize/getsize_prefix")

        monkeypatch.setattr(store._zf, "open", _forbid_open)

        assert sync(store.getsize("zarr.json")) == expected_zarr_json
        assert sync(store.getsize_prefix("")) == expected_total
        assert sync(store.getsize_prefix("/")) == expected_total
        assert sync(store.getsize_prefix("Brillouin_data/Data_0")) == expected_data0
        assert sync(store.getsize_prefix("/Brillouin_data/Data_0/")) == expected_data0

        with pytest.raises(FileNotFoundError):
            sync(store.getsize("does/not/exist"))

        store.close()

    def test_getsize_prefix_respects_directory_boundary_and_deduplicates(self, tmp_path):
        zip_path = str(tmp_path / "boundary.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("grp/a", b"1234")
            zf.writestr("grp_other/b", b"1234567890")
            # Duplicate entry simulating ZipStore overwrite in append mode
            zf.writestr("grp/a", b"123456")

        store = _LazyZipStore(zip_path, mode="r")
        assert sync(store.getsize("grp/a")) == 6
        assert sync(store.getsize_prefix("grp")) == 6
        assert sync(store.getsize_prefix("grp_other")) == 10
        assert sync(store.getsize_prefix("/")) == 16
        store.close()


_AVAILABLE_HTTP_BACKENDS = ["urllib"]
if importlib.util.find_spec("aiohttp") is not None:
    _AVAILABLE_HTTP_BACKENDS.append("aiohttp")
if importlib.util.find_spec("httpx") is not None:
    _AVAILABLE_HTTP_BACKENDS.append("httpx")


class TestAnonymousS3Store:
    @pytest.mark.parametrize("backend", _AVAILABLE_HTTP_BACKENDS)
    def test_full_zarr_parity_and_sizes(self, simple_brim_file, zarr_http_server, backend):
        url = f"{zarr_http_server}/{os.path.basename(simple_brim_file)}"
        local_store = zarr.storage.LocalStore(simple_brim_file, read_only=True)
        s3_store = AnonymousS3Store(url, http_backend=backend)
        try:
            assert s3_store.http_backend == backend
            root = sync(zarr_async.open_group(store=s3_store, mode="r", zarr_format=3))
            assert root.attrs["brim_version"] == "0.2"

            # Directory listing & keys
            bd = sync(root.getitem("Brillouin_data"))
            keys = sync(zarr.core.sync._collect_aiterator(bd.keys()))
            assert keys == ("Data_0",)

            # Array slicing parity
            psd_s3 = sync(root.getitem("Brillouin_data/Data_0/PSD"))
            local_root = sync(zarr_async.open_group(store=local_store, mode="r"))
            psd_local = sync(local_root.getitem("Brillouin_data/Data_0/PSD"))
            np.testing.assert_array_equal(
                sync(psd_s3.getitem((0, slice(1, 3), slice(None), slice(None)))),
                sync(psd_local.getitem((0, slice(1, 3), slice(None), slice(None)))),
            )

            # exists / getsize / getsize_prefix parity
            assert sync(s3_store.exists("zarr.json")) is True
            assert sync(s3_store.exists("nonexistent/key")) is False
            assert sync(s3_store.getsize("zarr.json")) == sync(local_store.getsize("zarr.json"))
            with pytest.raises(FileNotFoundError):
                sync(s3_store.getsize("nonexistent/key"))

            expected_total = sync(local_store.getsize_prefix(""))
            assert sync(s3_store.getsize_prefix("")) == expected_total
            assert sync(s3_store.getsize_prefix("/")) == expected_total

            # list / list_prefix parity
            s3_keys = sorted(sync(zarr.core.sync._collect_aiterator(s3_store.list())))
            local_keys = sorted(sync(zarr.core.sync._collect_aiterator(local_store.list())))
            assert s3_keys == local_keys

            # Byte range requests
            proto = default_buffer_prototype()
            full_bytes = sync(local_store.get("zarr.json", prototype=proto)).to_bytes()
            r1 = sync(s3_store.get("zarr.json", prototype=proto, byte_range=RangeByteRequest(2, 10)))
            assert r1 is not None and r1.to_bytes() == full_bytes[2:10]
            r2 = sync(s3_store.get("zarr.json", prototype=proto, byte_range=OffsetByteRequest(10)))
            assert r2 is not None and r2.to_bytes() == full_bytes[10:]
            r3 = sync(s3_store.get("zarr.json", prototype=proto, byte_range=SuffixByteRequest(8)))
            assert r3 is not None and r3.to_bytes() == full_bytes[-8:]
            r4 = sync(
                s3_store.get("zarr.json", prototype=proto, byte_range=SuffixByteRequest(len(full_bytes) + 100))
            )
            assert r4 is not None and r4.to_bytes() == full_bytes

            # get_partial_values
            partials = sync(
                s3_store.get_partial_values(
                    proto,
                    [
                        ("zarr.json", RangeByteRequest(0, 5)),
                        ("does_not_exist", None),
                    ],
                )
            )
            assert partials[0] is not None and partials[0].to_bytes() == full_bytes[:5]
            assert partials[1] is None
        finally:
            s3_store.close()

    def test_list_dir_caches_results(self, simple_brim_file, zarr_http_server, monkeypatch):
        url = f"{zarr_http_server}/{os.path.basename(simple_brim_file)}"
        store = AnonymousS3Store(url, http_backend="urllib")
        calls = 0
        orig_raw = store._raw_request

        async def _counting_raw(method, req_url, headers=None):
            nonlocal calls
            calls += 1
            return await orig_raw(method, req_url, headers=headers)

        monkeypatch.setattr(store, "_raw_request", _counting_raw)
        first = sync(zarr.core.sync._collect_aiterator(store.list_dir("Brillouin_data")))
        assert calls == 1
        second = sync(zarr.core.sync._collect_aiterator(store.list_dir("Brillouin_data")))
        assert second == first
        assert calls == 1  # served from cache
        store.close()

    def test_pagination_xml_namespaces_retries_and_region_redirect(self):
        # Test XML parser with pagination and both namespaced / un-namespaced XML
        page1 = (
            b'<?xml version="1.0" encoding="UTF-8"?>'
            b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            b"<IsTruncated>true</IsTruncated>"
            b"<NextContinuationToken>tok-2</NextContinuationToken>"
            b"<Contents><Key>root/a</Key><Size>10</Size></Contents>"
            b"<CommonPrefixes><Prefix>root/sub1/</Prefix></CommonPrefixes>"
            b"</ListBucketResult>"
        )
        page2 = (
            b'<?xml version="1.0" encoding="UTF-8"?>'
            b"<ListBucketResult>"
            b"<IsTruncated>false</IsTruncated>"
            b"<Contents><Key>root/b</Key><Size>25</Size></Contents>"
            b"<CommonPrefixes><Prefix>root/sub2/</Prefix></CommonPrefixes>"
            b"</ListBucketResult>"
        )
        c1, p1, tok1 = _parse_list_objects_v2_xml(page1)
        assert c1 == [("root/a", 10)] and p1 == ["root/sub1/"] and tok1 == "tok-2"
        c2, p2, tok2 = _parse_list_objects_v2_xml(page2)
        assert c2 == [("root/b", 25)] and p2 == ["root/sub2/"] and tok2 is None

        # Test retries on 503, 301 region redirect, and multi-page list_dir
        store = AnonymousS3Store(
            "https://mybucket.s3.amazonaws.com/root",
            http_backend="urllib",
            max_retries=2,
            retry_backoff=0.001,
        )
        seen_urls: list[str] = []
        responses = [
            (301, {"x-amz-bucket-region": "eu-central-1"}, b""),
            (503, {}, b"SlowDown"),
            (200, {}, page1),
            (200, {}, page2),
        ]

        async def _fake_raw(method, req_url, headers=None):
            seen_urls.append(req_url)
            return responses.pop(0)

        store._raw_request = _fake_raw  # type: ignore[method-assign]
        entries = sync(zarr.core.sync._collect_aiterator(store.list_dir("")))
        assert entries == ("a", "b", "sub1", "sub2")
        assert seen_urls[0].startswith("https://mybucket.s3.amazonaws.com?")
        assert all(
            u.startswith("https://mybucket.s3.eu-central-1.amazonaws.com?")
            for u in seen_urls[1:]
        )
        assert "continuation-token=tok-2" in seen_urls[-1]
        store.close()

    def test_pyfetch_and_httpx_backend_dispatch_with_mocks(self, monkeypatch):
        # Verify pyfetch code path cleanly without requiring Pyodide
        class _FakeFetchResponse:
            status = 200
            headers = {"Content-Length": "4"}

            async def bytes(self):
                return b"test"

        async def _fake_pyfetch(url, **kwargs):
            return _FakeFetchResponse()

        import sys

        monkeypatch.setitem(
            sys.modules, "pyodide.http", SimpleNamespace(pyfetch=_fake_pyfetch)
        )
        s_py = AnonymousS3Store("https://example.com/bucket/obj", http_backend="pyfetch")
        proto = default_buffer_prototype()
        buf = sync(s_py.get("k", prototype=proto))
        assert buf is not None and buf.to_bytes() == b"test"
        s_py.close()

        # Verify httpx code path cleanly even when httpx is not installed
        closed = []

        class _FakeHttpxResp:
            status_code = 200
            headers = {"content-length": "5"}
            content = b"hello"

        class _FakeAsyncClient:
            def __init__(self, **kwargs):
                pass

            async def request(self, method, url, headers=None):
                return _FakeHttpxResp()

            async def aclose(self):
                closed.append(True)

        monkeypatch.setitem(
            sys.modules, "httpx", SimpleNamespace(AsyncClient=_FakeAsyncClient)
        )
        s_hx = AnonymousS3Store("https://example.com/bucket/obj", http_backend="httpx")
        buf2 = sync(s_hx.get("k", prototype=proto))
        assert buf2 is not None and buf2.to_bytes() == b"hello"
        s_hx.close()
        assert closed == [True]

    def test_read_only_enforcement(self):
        store = AnonymousS3Store("https://example.com/bucket/obj", http_backend="urllib")
        proto = default_buffer_prototype()
        with pytest.raises(NotImplementedError):
            sync(store.set("a", proto.buffer.from_bytes(b"1")))
        with pytest.raises(NotImplementedError):
            sync(store.delete("a"))
        with pytest.raises(ValueError):
            store.with_read_only(False)
        ro = store.with_read_only(True)
        assert ro == store
        store.close()

    def test_percent_encoded_url_lists_and_fetches_without_double_encoding(self):
        url = "https://example.com/my-bucket/dir/my%20data.brim.zarr"
        store = AnonymousS3Store(url, http_backend="urllib")
        seen_urls: list[str] = []
        listing_xml = (
            b'<?xml version="1.0" encoding="UTF-8"?>'
            b"<ListBucketResult>"
            b"<IsTruncated>false</IsTruncated>"
            b"<Contents><Key>dir/my data.brim.zarr/zarr.json</Key><Size>12</Size></Contents>"
            b"<CommonPrefixes><Prefix>dir/my data.brim.zarr/Brillouin_data/</Prefix></CommonPrefixes>"
            b"</ListBucketResult>"
        )

        async def _fake_raw(method, req_url, headers=None):
            seen_urls.append(req_url)
            if "list-type=2" in req_url:
                return 200, {}, listing_xml
            return 200, {}, b"{}"

        store._raw_request = _fake_raw  # type: ignore[method-assign]
        entries = sync(zarr.core.sync._collect_aiterator(store.list_dir("")))
        assert entries == ("zarr.json", "Brillouin_data")
        assert "%2520" not in seen_urls[0]
        assert "prefix=dir%2Fmy%20data.brim.zarr%2F" in seen_urls[0]

        proto = default_buffer_prototype()
        buf = sync(store.get("zarr.json", prototype=proto))
        assert buf is not None and buf.to_bytes() == b"{}"
        assert seen_urls[1] == f"{url}/zarr.json"
        store.close()

    def test_region_redirect_succeeds_with_zero_retries(self):
        store = AnonymousS3Store(
            "https://mybucket.s3.amazonaws.com/root",
            http_backend="urllib",
            max_retries=0,
        )
        seen_urls: list[str] = []
        responses = [
            (301, {"x-amz-bucket-region": "eu-west-1"}, b""),
            (200, {}, b"ok"),
        ]

        async def _fake_raw(method, req_url, headers=None):
            seen_urls.append(req_url)
            return responses.pop(0)

        store._raw_request = _fake_raw  # type: ignore[method-assign]
        proto = default_buffer_prototype()
        buf = sync(store.get("zarr.json", prototype=proto))
        assert buf is not None and buf.to_bytes() == b"ok"
        assert seen_urls == [
            "https://mybucket.s3.amazonaws.com/root/zarr.json",
            "https://mybucket.s3.eu-west-1.amazonaws.com/root/zarr.json",
        ]
        store.close()

    def test_pyfetch_timeout_applies_to_fetch_and_body_read(self, monkeypatch):
        import sys

        proto = default_buffer_prototype()

        # 1. Stall inside pyfetch() itself -> TimeoutError
        async def _stalled_pyfetch(url, **kwargs):
            await asyncio.sleep(10)

        monkeypatch.setitem(
            sys.modules, "pyodide.http", SimpleNamespace(pyfetch=_stalled_pyfetch)
        )
        s_fetch = AnonymousS3Store(
            "https://example.com/bucket/obj",
            http_backend="pyfetch",
            timeout=0.02,
            max_retries=0,
        )
        with pytest.raises(TimeoutError):
            sync(s_fetch.get("k", prototype=proto))
        s_fetch.close()

        # 2. Stall inside resp.bytes() -> TimeoutError
        class _StalledBodyResponse:
            status = 200
            headers = {"Content-Length": "4"}

            async def bytes(self):
                await asyncio.sleep(10)

        async def _fast_pyfetch_slow_body(url, **kwargs):
            return _StalledBodyResponse()

        monkeypatch.setitem(
            sys.modules, "pyodide.http", SimpleNamespace(pyfetch=_fast_pyfetch_slow_body)
        )
        s_body = AnonymousS3Store(
            "https://example.com/bucket/obj",
            http_backend="pyfetch",
            timeout=0.02,
            max_retries=0,
        )
        with pytest.raises(TimeoutError):
            sync(s_body.get("k", prototype=proto))
        s_body.close()

        # 3. Timeout triggers retry logic and succeeds on next attempt
        class _OkResponse:
            status = 200
            headers = {"Content-Length": "2"}

            async def bytes(self):
                return b"ok"

        attempts = 0

        async def _flaky_pyfetch(url, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                await asyncio.sleep(10)
            return _OkResponse()

        monkeypatch.setitem(
            sys.modules, "pyodide.http", SimpleNamespace(pyfetch=_flaky_pyfetch)
        )
        s_retry = AnonymousS3Store(
            "https://example.com/bucket/obj",
            http_backend="pyfetch",
            timeout=0.02,
            max_retries=1,
            retry_backoff=0.001,
        )
        buf = sync(s_retry.get("k", prototype=proto))
        assert buf is not None and buf.to_bytes() == b"ok"
        assert attempts == 2
        s_retry.close()
