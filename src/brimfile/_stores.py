from __future__ import annotations

import asyncio
import importlib.util
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote, unquote, urlencode, urlparse

import zarr.abc.store
import zarr.core.sync
import zarr.storage
from zarr.abc.store import (
    ByteRequest,
    OffsetByteRequest,
    RangeByteRequest,
    Store,
    SuffixByteRequest,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable

    from zarr.core.buffer import Buffer, BufferPrototype

HttpBackend = Literal["auto", "pyfetch", "httpx", "aiohttp", "urllib"]
_ResolvedHttpBackend = Literal["pyfetch", "httpx", "aiohttp", "urllib"]

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def _split_aws_virtual_host(netloc: str) -> tuple[str, str] | None:
    """If ``netloc`` is an AWS S3 virtual-hosted endpoint, return ``(bucket, endpoint)``.

    Returns ``None`` for path-style AWS S3 endpoints such as ``s3.amazonaws.com``,
    ``s3.<region>.amazonaws.com``, and legacy ``s3-<region>.amazonaws.com``.
    """
    host = netloc.split(":", 1)[0].lower()
    parts = host.split(".")
    if len(parts) < 3 or parts[-2:] != ["amazonaws", "com"]:
        return None
    service_labels = parts[:-2]
    for idx in range(len(service_labels) - 1, -1, -1):
        label = service_labels[idx]
        if label == "s3" or label.startswith("s3-"):
            if idx == 0:
                return None
            orig_parts = netloc.split(".")
            return ".".join(orig_parts[:idx]), ".".join(orig_parts[idx:])
    return None


def _parse_storage_url(url: str) -> dict[str, str]:
    """Parse an S3 or S3-compatible HTTP(S) URL into protocol, bucket, endpoint, and object path."""
    parsed = urlparse(url)
    scheme = parsed.scheme
    netloc = parsed.netloc
    raw_path = parsed.path.lstrip("/")

    # Case 0: Native s3://bucket/object_path URL
    if scheme == "s3":
        return {
            "protocol": "https",
            "bucket": netloc,
            "endpoint": "s3.amazonaws.com",
            "object_path": raw_path,
        }

    path = unquote(raw_path)

    # Case 1: Amazon S3 (virtual-hosted-style or path-style)
    if netloc == "amazonaws.com" or netloc.endswith(".amazonaws.com"):
        vh = _split_aws_virtual_host(netloc)
        if vh is not None:  # virtual-hosted-style
            bucket, endpoint = vh
            object_path = path
        else:  # path-style
            path_parts = path.split("/", 1)
            bucket = path_parts[0]
            endpoint = netloc
            object_path = path_parts[1] if len(path_parts) > 1 else ""
    # Case 2: Google Cloud Storage
    elif netloc == "storage.googleapis.com" or netloc.endswith(".storage.googleapis.com"):
        if netloc == "storage.googleapis.com":
            # path-style: https://storage.googleapis.com/bucket-name/object
            path_parts = path.split("/", 1)
            bucket = path_parts[0]
            endpoint = netloc
            object_path = path_parts[1] if len(path_parts) > 1 else ""
        else:
            # virtual-hosted-style: https://bucket-name.storage.googleapis.com/object
            bucket = netloc.split(".")[0]
            endpoint = ".".join(netloc.split(".")[1:])
            object_path = path
    # Case 3: Custom endpoint or S3-compatible storage (MinIO, Ceph RGW, etc.)
    else:
        path_parts = path.split("/", 1)
        bucket = path_parts[0]
        endpoint = netloc
        object_path = path_parts[1] if len(path_parts) > 1 else ""

    return {
        "protocol": scheme,
        "bucket": bucket,
        "endpoint": endpoint,
        "object_path": object_path,
    }


def _resolve_s3_http_endpoints(url: str) -> tuple[str, str, str]:
    """Resolve an S3/HTTP(S) URL into ``(object_base_url, bucket_list_url, root_prefix)``."""
    parsed = urlparse(url)
    scheme = parsed.scheme
    netloc = parsed.netloc
    path = parsed.path.lstrip("/")

    if scheme == "s3":
        bucket = netloc
        root_prefix = path.strip("/")
        bucket_list_url = f"https://{bucket}.s3.amazonaws.com"
    elif netloc == "amazonaws.com" or netloc.endswith(".amazonaws.com"):
        if _split_aws_virtual_host(netloc) is not None:
            bucket_list_url = f"{scheme}://{netloc}"
            root_prefix = unquote(path.strip("/"))
        else:
            path_parts = path.split("/", 1)
            bucket = path_parts[0]
            bucket_list_url = f"{scheme}://{netloc}/{bucket}"
            root_prefix = unquote((path_parts[1] if len(path_parts) > 1 else "").strip("/"))
    elif netloc == "storage.googleapis.com" or netloc.endswith(".storage.googleapis.com"):
        if netloc == "storage.googleapis.com":
            path_parts = path.split("/", 1)
            bucket = path_parts[0]
            bucket_list_url = f"{scheme}://{netloc}/{bucket}"
            root_prefix = unquote((path_parts[1] if len(path_parts) > 1 else "").strip("/"))
        else:
            bucket_list_url = f"{scheme}://{netloc}"
            root_prefix = unquote(path.strip("/"))
    else:
        path_parts = path.split("/", 1)
        bucket = path_parts[0]
        bucket_list_url = f"{scheme}://{netloc}/{bucket}"
        root_prefix = unquote((path_parts[1] if len(path_parts) > 1 else "").strip("/"))

    encoded_root_prefix = quote(root_prefix, safe="/-_.~")
    object_base_url = (
        f"{bucket_list_url}/{encoded_root_prefix}"
        if encoded_root_prefix
        else bucket_list_url
    )
    return object_base_url, bucket_list_url, root_prefix


class _LazyZipStore(zarr.storage.ZipStore):
    """``ZipStore`` subclass that computes entry sizes from ZIP central-directory
    metadata without reading or decompressing archive entries.

    Upstream ``zarr.storage.ZipStore`` does not override ``Store.getsize``, so
    calling ``getsize_prefix`` reads every entry in the archive into memory, and
    passing ``"/"`` returns ``0`` because ZIP entry names have no leading slash.
    """

    async def getsize(self, key: str) -> int:
        if not self._is_open:
            self._sync_open()
        with self._lock:
            try:
                return self._zf.getinfo(key).file_size
            except KeyError as exc:
                raise FileNotFoundError(key) from exc

    async def getsize_prefix(self, prefix: str) -> int:
        if not self._is_open:
            self._sync_open()
        normalized = prefix.strip("/")
        dir_prefix = f"{normalized}/" if normalized else ""
        with self._lock:
            # Keep the latest ZipInfo per entry name (matching ZipFile.getinfo
            # semantics when entries are overwritten in append mode).
            latest_sizes: dict[str, int] = {}
            for info in self._zf.infolist():
                if info.is_dir():
                    continue
                name = info.filename
                if not normalized or name == normalized or name.startswith(dir_prefix):
                    latest_sizes[name] = info.file_size
            return sum(latest_sizes.values())

    def close(self) -> None:
        if not self._is_open:
            zarr.abc.store.Store.close(self)
            return
        super().close()


def _select_http_backend(backend: HttpBackend) -> _ResolvedHttpBackend:
    if backend != "auto":
        return backend
    if sys.platform == "emscripten" or "pyodide" in sys.modules:
        return "pyfetch"
    if importlib.util.find_spec("httpx") is not None:
        return "httpx"
    if importlib.util.find_spec("aiohttp") is not None:
        return "aiohttp"
    return "urllib"


def _byte_range_to_header(byte_range: ByteRequest) -> str | None:
    """Convert a Zarr ``ByteRequest`` to an HTTP ``Range`` header value.

    Returns ``None`` when the requested range is empty (zero bytes).
    """
    if isinstance(byte_range, RangeByteRequest):
        if byte_range.end <= byte_range.start:
            return None
        return f"bytes={byte_range.start}-{byte_range.end - 1}"
    if isinstance(byte_range, OffsetByteRequest):
        return f"bytes={byte_range.offset}-"
    if isinstance(byte_range, SuffixByteRequest):
        if byte_range.suffix <= 0:
            return None
        return f"bytes=-{byte_range.suffix}"
    raise TypeError(f"Unsupported byte_range: {byte_range!r}")


def _slice_bytes(data: bytes, byte_range: ByteRequest) -> bytes:
    """Slice a full payload in memory when a server ignores HTTP Range requests."""
    if isinstance(byte_range, RangeByteRequest):
        return data[byte_range.start : byte_range.end]
    if isinstance(byte_range, OffsetByteRequest):
        return data[byte_range.offset :]
    if isinstance(byte_range, SuffixByteRequest):
        if byte_range.suffix <= 0:
            return b""
        return data[-byte_range.suffix :]
    raise TypeError(f"Unsupported byte_range: {byte_range!r}")


def _strip_xml_ns(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _parse_list_objects_v2_xml(
    xml_bytes: bytes,
) -> tuple[list[tuple[str, int]], list[str], str | None]:
    """Parse an S3 ``ListObjectsV2`` XML response.

    Returns ``(contents, common_prefixes, next_continuation_token)`` where
    ``contents`` is a list of ``(key, size)`` pairs and ``common_prefixes`` is
    a list of prefix strings. Handles both namespaced and namespace-less XML.
    """
    root = ET.fromstring(xml_bytes)
    contents: list[tuple[str, int]] = []
    common_prefixes: list[str] = []
    is_truncated = False
    next_token: str | None = None

    for child in root:
        tag = _strip_xml_ns(child.tag)
        if tag == "Contents":
            key: str | None = None
            size = 0
            for elem in child:
                etag = _strip_xml_ns(elem.tag)
                if etag == "Key" and elem.text is not None:
                    key = elem.text
                elif etag == "Size" and elem.text is not None:
                    size = int(elem.text)
            if key is not None:
                contents.append((key, size))
        elif tag == "CommonPrefixes":
            for elem in child:
                if _strip_xml_ns(elem.tag) == "Prefix" and elem.text is not None:
                    common_prefixes.append(elem.text)
        elif tag == "IsTruncated" and child.text is not None:
            is_truncated = child.text.strip().lower() == "true"
        elif tag == "NextContinuationToken" and child.text is not None:
            next_token = child.text

    return contents, common_prefixes, (next_token if is_truncated else None)


class AnonymousS3Store(Store):
    """Read-only Zarr v3 ``Store`` for public/anonymous S3-compatible HTTP(S) buckets.

    Uses ``pyodide.http.pyfetch`` on Pyodide/Emscripten and automatically selects
    ``httpx``, ``aiohttp``, or stdlib ``urllib.request`` on standard Python.
    """

    supports_writes: bool = False
    supports_deletes: bool = False
    supports_listing: bool = True

    def __init__(
        self,
        url: str,
        *,
        http_backend: HttpBackend = "auto",
        timeout: float = 30.0,
        max_retries: int = 3,
        retry_backoff: float = 0.25,
    ) -> None:
        super().__init__(read_only=True)
        self.url = url.rstrip("/")
        self._object_base_url, self._bucket_list_url, self._root_prefix = (
            _resolve_s3_http_endpoints(self.url)
        )
        self._backend: _ResolvedHttpBackend = _select_http_backend(http_backend)
        self._timeout = timeout
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff
        self._client: Any = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._list_dir_cache: dict[str, tuple[str, ...]] = {}

    @property
    def http_backend(self) -> _ResolvedHttpBackend:
        return self._backend

    def __str__(self) -> str:
        return self.url

    def __repr__(self) -> str:
        return f"AnonymousS3Store({self.url!r}, http_backend={self._backend!r})"

    def __eq__(self, value: object) -> bool:
        return isinstance(value, AnonymousS3Store) and self.url == value.url

    def with_read_only(self, read_only: bool = False) -> AnonymousS3Store:
        if not read_only:
            raise ValueError("AnonymousS3Store only supports read-only mode.")
        return AnonymousS3Store(
            self.url,
            http_backend=self._backend,
            timeout=self._timeout,
            max_retries=self._max_retries,
            retry_backoff=self._retry_backoff,
        )

    def _object_url(self, key: str) -> str:
        encoded_key = quote(key.lstrip("/"), safe="/-_.~")
        return f"{self._object_base_url}/{encoded_key}"

    def _full_s3_prefix(self, prefix: str) -> str:
        cleaned = prefix.strip("/")
        parts = [p for p in (self._root_prefix, cleaned) if p]
        return "/".join(parts) + "/" if parts else ""

    def _get_or_create_client(self) -> tuple[Any, bool]:
        """Return ``(client, is_ephemeral)`` for ``httpx`` / ``aiohttp`` backends.

        Persistent clients are bound to the event loop on which they were created.
        If invoked from a different loop, an ephemeral per-request client is returned
        so callers never hit cross-loop errors.
        """
        running_loop = asyncio.get_running_loop()
        if self._client is not None and self._client_loop is running_loop:
            return self._client, False

        client: Any
        if self._backend == "httpx":
            import httpx

            client = httpx.AsyncClient(
                follow_redirects=True,
                timeout=self._timeout,
                trust_env=True,
            )
        elif self._backend == "aiohttp":
            import aiohttp

            client = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self._timeout),
                trust_env=True,
            )
        else:
            return None, False

        if self._client is None:
            self._client = client
            self._client_loop = running_loop
            return client, False
        return client, True

    async def _raw_request(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        req_headers = headers or {}
        if self._backend == "pyfetch":
            from pyodide.http import pyfetch

            kwargs: dict[str, Any] = {"method": method}
            if req_headers:
                kwargs["headers"] = req_headers
            async with asyncio.timeout(self._timeout):
                resp = await pyfetch(url, **kwargs)
                status = int(resp.status)
                resp_headers = {str(k).lower(): str(v) for k, v in resp.headers.items()}
                body = b"" if method == "HEAD" else bytes(await resp.bytes())
            return status, resp_headers, body

        if self._backend == "httpx":
            client, ephemeral = self._get_or_create_client()
            try:
                resp = await client.request(method, url, headers=req_headers)
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                body = b"" if method == "HEAD" else bytes(resp.content)
                return int(resp.status_code), resp_headers, body
            finally:
                if ephemeral:
                    await client.aclose()

        if self._backend == "aiohttp":
            client, ephemeral = self._get_or_create_client()
            try:
                async with client.request(
                    method, url, headers=req_headers, allow_redirects=True
                ) as resp:
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                    body = b"" if method == "HEAD" else bytes(await resp.read())
                    return int(resp.status), resp_headers, body
            finally:
                if ephemeral:
                    await client.close()

        # stdlib urllib.request fallback
        def _do_urllib() -> tuple[int, dict[str, str], bytes]:
            req = urllib.request.Request(url, headers=req_headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    status_code = int(resp.status)
                    hdrs = {k.lower(): v for k, v in resp.headers.items()}
                    payload = b"" if method == "HEAD" else resp.read()
                    return status_code, hdrs, payload
            except urllib.error.HTTPError as exc:
                hdrs = (
                    {k.lower(): v for k, v in exc.headers.items()}
                    if exc.headers is not None
                    else {}
                )
                payload = b"" if method == "HEAD" else exc.read()
                return int(exc.code), hdrs, payload

        return await asyncio.to_thread(_do_urllib)

    async def _request(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        current_url = url
        region_redirected = False
        attempt = 0

        while True:
            try:
                status, resp_headers, body = await self._raw_request(
                    method, current_url, headers=headers
                )
            except Exception:
                if attempt < self._max_retries:
                    await asyncio.sleep(self._retry_backoff * (2**attempt))
                    attempt += 1
                    continue
                raise

            # Handle AWS S3 cross-region 301 XML response lacking a Location header.
            if (
                status == 301
                and not region_redirected
                and "x-amz-bucket-region" in resp_headers
                and ".s3.amazonaws.com" in current_url
            ):
                region = resp_headers["x-amz-bucket-region"].strip()
                if region:
                    replacement = f".s3.{region}.amazonaws.com"
                    current_url = current_url.replace(".s3.amazonaws.com", replacement, 1)
                    self._object_base_url = self._object_base_url.replace(
                        ".s3.amazonaws.com", replacement, 1
                    )
                    self._bucket_list_url = self._bucket_list_url.replace(
                        ".s3.amazonaws.com", replacement, 1
                    )
                    region_redirected = True
                    continue

            if status in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                await asyncio.sleep(self._retry_backoff * (2**attempt))
                attempt += 1
                continue

            return status, resp_headers, body

    async def get(
        self,
        key: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        headers: dict[str, str] | None = None
        if byte_range is not None:
            range_hdr = _byte_range_to_header(byte_range)
            if range_hdr is None:
                if await self.exists(key):
                    return prototype.buffer.from_bytes(b"")
                return None
            headers = {"Range": range_hdr}

        url = self._object_url(key)
        status, _, body = await self._request("GET", url, headers=headers)
        if status == 404:
            return None
        if status == 416 and byte_range is not None:
            if isinstance(byte_range, SuffixByteRequest):
                # Suffix larger than object: return full object per Zarr / HTTP spec.
                status2, _, full_body = await self._request("GET", url)
                if status2 == 404:
                    return None
                if 200 <= status2 < 300:
                    return prototype.buffer.from_bytes(full_body)
                raise OSError(f"HTTP {status2} fetching {url}")
            return prototype.buffer.from_bytes(b"")
        if status == 206:
            return prototype.buffer.from_bytes(body)
        if 200 <= status < 300:
            if byte_range is not None:
                body = _slice_bytes(body, byte_range)
            return prototype.buffer.from_bytes(body)
        raise OSError(f"HTTP {status} fetching {url}")

    async def get_partial_values(
        self,
        prototype: BufferPrototype,
        key_ranges: Iterable[tuple[str, ByteRequest | None]],
    ) -> list[Buffer | None]:
        items = list(key_ranges)
        if not items:
            return []
        results = await asyncio.gather(
            *(self.get(key, prototype=prototype, byte_range=br) for key, br in items)
        )
        return list(results)

    async def exists(self, key: str) -> bool:
        url = self._object_url(key)
        status, _, _ = await self._request("HEAD", url)
        if 200 <= status < 300:
            return True
        if status == 404:
            return False
        # Some HTTP servers disallow HEAD (405/403); fall back to minimal GET.
        if status in (403, 405):
            status_get, _, _ = await self._request("GET", url, headers={"Range": "bytes=0-0"})
            if status_get in (200, 206, 416):
                return True
            if status_get == 404:
                return False
        raise OSError(f"HTTP {status} checking existence of {url}")

    async def set(self, key: str, value: Buffer) -> None:
        raise NotImplementedError("AnonymousS3Store is read-only.")

    async def delete(self, key: str) -> None:
        raise NotImplementedError("AnonymousS3Store is read-only.")

    async def _list_objects_v2(
        self,
        s3_prefix: str,
        *,
        delimiter: str | None = None,
    ) -> tuple[list[tuple[str, int]], list[str]]:
        all_contents: list[tuple[str, int]] = []
        all_prefixes: list[str] = []
        continuation_token: str | None = None

        while True:
            params: dict[str, str] = {"list-type": "2"}
            if delimiter is not None:
                params["delimiter"] = delimiter
            if s3_prefix:
                params["prefix"] = s3_prefix
            if continuation_token is not None:
                params["continuation-token"] = continuation_token

            list_url = f"{self._bucket_list_url}?{urlencode(params, quote_via=quote)}"
            status, _, body = await self._request("GET", list_url)
            if status == 404:
                return [], []
            if not (200 <= status < 300):
                raise OSError(f"HTTP {status} listing S3 prefix {list_url}")

            contents, prefixes, next_token = _parse_list_objects_v2_xml(body)
            all_contents.extend(contents)
            all_prefixes.extend(prefixes)
            if not next_token:
                break
            continuation_token = next_token

        return all_contents, all_prefixes

    def _strip_root_prefix(self, s3_key: str) -> str:
        key = s3_key.lstrip("/")
        if self._root_prefix:
            root_with_slash = f"{self._root_prefix}/"
            if key.startswith(root_with_slash):
                return key[len(root_with_slash) :]
        return key

    async def list(self) -> AsyncIterator[str]:
        async for key in self.list_prefix(""):
            yield key

    async def list_prefix(self, prefix: str) -> AsyncIterator[str]:
        cleaned = prefix.lstrip("/")
        if cleaned:
            s3_prefix = (
                f"{self._root_prefix}/{cleaned}" if self._root_prefix else cleaned
            )
        else:
            s3_prefix = f"{self._root_prefix}/" if self._root_prefix else ""
        contents, _ = await self._list_objects_v2(s3_prefix, delimiter=None)
        for key, _ in contents:
            if key.endswith("/"):
                continue
            rel = self._strip_root_prefix(key)
            if rel and rel.startswith(cleaned):
                yield rel

    async def list_dir(self, prefix: str) -> AsyncIterator[str]:
        cleaned = prefix.strip("/")
        cached = self._list_dir_cache.get(cleaned)
        if cached is not None:
            for item in cached:
                yield item
            return

        s3_prefix = self._full_s3_prefix(cleaned)
        contents, common_prefixes = await self._list_objects_v2(
            s3_prefix, delimiter="/"
        )

        entries: list[str] = []
        seen: set[str] = set()

        def _extract_child(raw: str) -> str:
            rel = raw.lstrip("/")
            if s3_prefix and rel.startswith(s3_prefix):
                rel = rel[len(s3_prefix) :]
            rel = rel.strip("/")
            return rel.split("/", 1)[0] if rel else ""

        for key, _ in contents:
            child = _extract_child(key)
            if child and child not in seen:
                seen.add(child)
                entries.append(child)

        for cp in common_prefixes:
            child = _extract_child(cp)
            if child and child not in seen:
                seen.add(child)
                entries.append(child)

        self._list_dir_cache[cleaned] = tuple(entries)
        for item in entries:
            yield item

    async def getsize(self, key: str) -> int:
        url = self._object_url(key)
        status, resp_headers, _ = await self._request("HEAD", url)
        if status == 404:
            raise FileNotFoundError(key)
        if 200 <= status < 300 and "content-length" in resp_headers:
            return int(resp_headers["content-length"])
        return await super().getsize(key)

    async def getsize_prefix(self, prefix: str) -> int:
        cleaned = prefix.strip("/")
        if cleaned:
            s3_prefix = (
                f"{self._root_prefix}/{cleaned}" if self._root_prefix else cleaned
            )
        else:
            s3_prefix = f"{self._root_prefix}/" if self._root_prefix else ""
        dir_prefix = f"{cleaned}/" if cleaned else ""
        contents, _ = await self._list_objects_v2(s3_prefix, delimiter=None)
        total = 0
        for key, size in contents:
            if key.endswith("/"):
                continue
            rel = self._strip_root_prefix(key)
            if not cleaned or rel == cleaned or rel.startswith(dir_prefix):
                total += size
        return total

    def close(self) -> None:
        super().close()
        self._list_dir_cache.clear()
        client = self._client
        client_loop = self._client_loop
        self._client = None
        self._client_loop = None
        if client is None:
            return

        close_coro: Any = (
            client.aclose() if self._backend == "httpx" else client.close()
        )
        try:
            if client_loop is not None and not client_loop.is_closed():
                try:
                    running = asyncio.get_running_loop()
                except RuntimeError:
                    running = None
                if running is client_loop:
                    client_loop.create_task(close_coro)
                elif client_loop.is_running():
                    fut = asyncio.run_coroutine_threadsafe(close_coro, client_loop)
                    fut.result(timeout=5.0)
                else:
                    client_loop.run_until_complete(close_coro)
            else:
                zarr.core.sync.sync(close_coro)
        except Exception:
            close_coro.close()
