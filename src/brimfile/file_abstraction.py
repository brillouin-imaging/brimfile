from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import warnings
from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING, TypeAlias, TypeVar, cast

import numpy as np
import zarr
import zarr.abc.store
import zarr.api.asynchronous as zarr_async
import zarr.codecs

from ._stores import AnonymousS3Store, _LazyZipStore, _parse_storage_url

if TYPE_CHECKING:
    from collections.abc import Awaitable, Coroutine, Iterable, Iterator, Sequence
    from types import EllipsisType
    from typing import Any, Literal

    from numpy.typing import ArrayLike, NDArray
    from zarr.abc.codec import BytesBytesCodec
    from zarr.abc.store import Store

Version: TypeAlias = tuple[int, int, int] | None
_T = TypeVar('_T')


class FileAbstraction(ABC):
    """
    Abstract base class that represents a general interface to work with brim files.

    This class defines a common interface for file operations, such as creating attributes,
    retrieving attributes, and managing groups and datasets. It is designed to be extended
    by specific file implementations, such as HDF5 or Zarr.

    All the methods which require a path to an existing object in the file will accept
    either the object itself (as defined by the specific implementation) or its path as a string.
    """

    # -------------------- Public attributes --------------------
    version: Version = None
    # path/url of the file (set by the implementations)
    filename: str

    # -------------------- Attribute Management --------------------

    @abstractmethod
    async def create_attr(self, obj: Any, name: str, data: Any, **kwargs: Any) -> None:
        """
        Create an attribute in the file.

        Args:
            obj: object that supports the creation of an attribute (e.g. group or dataset) or its path as a string.
            name (str): Name of the attribute.
            data: Data for the attribute.
            **kwargs: Additional arguments for attribute creation.
        """

    @abstractmethod
    async def get_attr(self, obj: Any, name: str) -> Any:
        """
        Return the data of an attribute in the file.

        Args:
            obj: object that supports the creation of an attribute (e.g. group or dataset) or its path as a string.
            name (str): Name of the attribute.
        Raises:
            KeyError: If the attribute does not exist.
        """

    # -------------------- Group Management --------------------

    @abstractmethod
    async def open_group(self, full_path: str, **kwargs: Any) -> Any:
        """
        Open a group in the file.

        Args:
            full_path (str): Path to the group.
            **kwargs: Additional arguments for opening the group.
        """

    @abstractmethod
    async def create_group(self, full_path: str, **kwargs: Any) -> Any:
        """
        Create a group in the file.

        Args:
            full_path (str): Path to the group.
            **kwargs: Additional arguments for creating the group.
        """

    # -------------------- Dataset Management --------------------

    class Compression:
        """
        Compression options for datasets.

        `BLOSC`, `GZIP`, and `ZSTD` map to the bytes-to-bytes codecs natively
        bundled with zarr (see the [zarr codecs documentation](https://zarr.readthedocs.io/en/stable/api/zarr/codecs/)).
        `ZLIB` is kept for backward compatibility and is equivalent to `BLOSC`
        with `cname='zlib'`.
        """
        NONE = 0
        DEFAULT = 1
        ZLIB = 2
        BLOSC = 3
        GZIP = 4
        ZSTD = 5

        def __init__(self, type: int | None = DEFAULT, level: int | None = None, **kwargs: Any) -> None:
            if type is None:
                type = self.NONE
            self.type: int = type
            self.level = level
            # extra codec-specific keyword arguments (e.g. `cname`/`shuffle` for
            # BLOSC, `checksum` for ZSTD), forwarded as-is to the zarr codec
            self.kwargs = kwargs

        def to_zarr_compressor(self) -> str | BytesBytesCodec | None:
            """
            Convert the compression options to a zarr-compatible compression object.

            Returns:
                A zarr-compatible compression object or None if no compression is specified.
            """
            kwargs = dict(self.kwargs)
            compressor: str | BytesBytesCodec | None
            match self.type:
                case FileAbstraction.Compression.DEFAULT:
                    # see https://zarr.readthedocs.io/en/stable/api/zarr/index.html#zarr.create_array
                    compressor = 'auto'
                case FileAbstraction.Compression.ZLIB:
                    if self.level is not None:
                        kwargs.setdefault('clevel', self.level)
                    compressor = zarr.codecs.BloscCodec(
                        cname='zlib', **kwargs)
                case FileAbstraction.Compression.BLOSC:
                    if self.level is not None:
                        kwargs.setdefault('clevel', self.level)
                    compressor = zarr.codecs.BloscCodec(**kwargs)
                case FileAbstraction.Compression.GZIP:
                    if self.level is not None:
                        kwargs.setdefault('level', self.level)
                    compressor = zarr.codecs.GzipCodec(**kwargs)
                case FileAbstraction.Compression.ZSTD:
                    if self.level is not None:
                        kwargs.setdefault('level', self.level)
                    compressor = zarr.codecs.ZstdCodec(**kwargs)
                case _:
                    warnings.warn(
                        f"Compression type '{self.type}' not supported by zarr. Using no compression.")
                    compressor = None
            return compressor

    @abstractmethod
    async def open_dataset(self, full_path: str) -> Any:
        """
        Open a dataset in the file.

        Args:
            full_path (str): Path to the dataset.

        Returns:
            Dataset object which must support numpy indexing and slicing.
        """

    @abstractmethod
    async def create_dataset(self, parent_group: Any, name: str, data: ArrayLike,
                             chunk_size: tuple[int, ...] | None = None,
                             compression: FileAbstraction.Compression | None = None) -> Any:
        """
        Create a dataset in the file.

        Args:
            parent_group: Group in which to create the dataset or its path as a string.
            name (str): Name of the dataset.
            data: Data for the dataset.
            chunk_size (tuple, optional): Chunk size for the dataset. If None the automatically computed size will be used.
            compression (FileAbstraction.Compression, optional): Compression options for the dataset.
        """

    # -------------------- Listing --------------------

    @abstractmethod
    async def list_objects(self, obj: Any) -> Sequence[str]:
        """
        Lists the objects (groups or datasets) contained within one hierarchical level below the given object.

        Args:
            obj: parent object or its path as a string.

        Returns:
            list: List of strings representing the names of the objects.
        """

    @abstractmethod
    async def object_exists(self, full_path: str) -> bool:
        """
        Check if an object exists in the file.

        Args:
            full_path (str): Path to the object.

        Returns:
            bool: True if the object exists, False otherwise.
        """

    @abstractmethod
    async def list_attributes(self, obj: Any) -> Iterable[str]:
        """
        Lists the attributes attached to the specified object.

        Args:
            obj: object or its path as a string.

        Returns:
            list: List of strings representing the names of the attributes.
        """

    # -------------------- File Management --------------------

    def close(self) -> None:
        """
        Close the file.
        """

    # -------------------- Properties --------------------

    async def is_read_only(self) -> bool:
        """
        Check if the file is read-only.

        Returns:
            bool: True if the file is read-only, False otherwise.
        """
        return True


class StoreType(Enum):
    """
    Enum to represent the type of store used by the Zarr file.
    """
    ZIP = 'zip'
    """We recommend using zip only for reading files. Writing will work, but at the cost of duplicating entries
    inside the archive (see [GitHub issue](https://github.com/zarr-developers/zarr-python/issues/1695)).
    Consider using zarr store instead and zipping it at the end of writing."""
    ZARR = 'zarr'
    S3 = 'S3'
    AUTO = 'auto'
    """Automatically determine the store type based on the filename (i.e. extension or url schema)"""


def sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """
    Synchronously run an asynchronous coroutine.
    """
    res = zarr.core.sync.sync(coro)
    return res


# used by _async_getitem
_ZarrAsyncArray = zarr.AsyncArray
_ZarrArray = zarr.Array


async def _async_getitem(obj: Any, indices: tuple[Any, ...] | list[Any] | int | slice | EllipsisType) -> Any:
    """
    Asynchronously get a slice of an object that supports indexing and slicing.

    Args:
        obj: Object that supports indexing and slicing (e.g., zarr.AsyncArray).
        indices (tuple): Tuple of indices or slices to retrieve.
    Returns:
        The sliced data from the object.

    N.B. this function is a quick workaround to transition from the sync to async paradigm.
         Consider rethinking the whole structure it in the future!
    """
    if isinstance(indices, list):
        indices = tuple(indices)
    elif not isinstance(indices, tuple):
        indices = (indices,)

    if isinstance(obj, _ZarrAsyncArray):
        return await obj.getitem(indices)
    elif isinstance(obj, np.ndarray) or isinstance(obj, _ZarrArray):
        return obj[indices]
    else:
        raise ValueError(f"Object of type '{type(obj)}' does not support indexing and slicing.")


def _gather_sync(*aws: Awaitable[Any], return_exceptions: bool = False) -> list[Any]:
    """
    Sync version of asyncio.gather.
    Args: same as asyncio.gather
    """
    async def _f() -> list[Any]:
        return await asyncio.gather(*aws, return_exceptions=return_exceptions)
    return sync(_f())


def _create_store(
    filename: str,
    mode: Literal['r', 'r+', 'a', 'w', 'w-'],
    store_type: StoreType,
) -> tuple[Store, str]:
    """Resolve a path or URL and ``StoreType`` into a concrete Zarr ``Store``."""
    st = StoreType

    if store_type == st.ZIP:
        if not filename.endswith('.zip') and (
            mode in ('w', 'w-') or not os.path.isfile(filename)
        ):
            filename += '.zip'
    elif store_type == st.ZARR:
        if not filename.endswith('.zarr') and (
            mode in ('w', 'w-') or not os.path.isdir(filename)
        ):
            filename += '.zarr'
    elif store_type == st.AUTO:
        if filename.startswith('http') or filename.startswith('s3'):
            store_type = st.S3
        elif filename.endswith('.zip'):
            store_type = st.ZIP
        elif filename.endswith('.zarr'):
            store_type = st.ZARR
        else:
            raise ValueError(
                "When using 'auto' store_type, the filename must end with '.zip' or '.zarr' or start with 'http' or 's3'."
            )

    store: Store
    match store_type:
        case st.ZIP:
            mode_zip: Literal['r', 'w', 'a', 'x']
            if mode == 'w-':
                mode_zip = 'x'
            elif mode == 'r+':
                mode_zip = 'a'
            else:
                mode_zip = mode
            # the cast is needed to fix a bug in zarr (which should be solved after https://github.com/zarr-developers/zarr-python/commit/a429d16429888aa2b9f2ca3b8adfa8c4781d6036 is released)
            store = _LazyZipStore(
                filename, mode=cast("Literal['r', 'w', 'a']", mode_zip)
            )
        case st.ZARR:
            # TODO: Add support for the other modes
            store = zarr.storage.LocalStore(filename, read_only=(mode == 'r'))
        case st.S3:
            is_wasm = sys.platform == 'emscripten' or 'pyodide' in sys.modules
            has_s3fs = (
                not is_wasm
                and importlib.util.find_spec('fsspec') is not None
                and importlib.util.find_spec('s3fs') is not None
            )
            if has_s3fs:
                import fsspec

                parsed_url = _parse_storage_url(filename)
                fs = fsspec.filesystem(
                    's3',
                    anon=True,
                    asynchronous=True,
                    client_kwargs={
                        'endpoint_url': f"{parsed_url['protocol']}://{parsed_url['endpoint']}"
                    },
                )
                store = zarr.storage.FsspecStore(
                    fs,
                    path=f"{parsed_url['bucket']}/{parsed_url['object_path']}",
                    read_only=(mode == 'r'),
                )
            else:
                if not is_wasm:
                    warnings.warn(
                        "s3fs is not installed; falling back to AnonymousS3Store. "
                        "Install 'brimfile[remote-store]' (s3fs) for better performance "
                        "when working with S3 objects.",
                        UserWarning,
                        stacklevel=3,
                    )
                if mode != 'r':
                    raise ValueError(
                        "S3 storage via AnonymousS3Store only supports read-only mode ('r')."
                    )
                store = AnonymousS3Store(filename)
        case _:
            raise ValueError(
                f"Unsupported store type '{store_type}'. Supported types are 'zip', 'zarr', and 'remote'."
            )
    return store, filename


class _zarrFile(FileAbstraction):
    def __init__(self, filename: str | os.PathLike[str] | Store, mode: Literal['r', 'r+', 'a', 'w', 'w-'] = 'r',
                 store_type: StoreType = StoreType.AUTO, *, version: Version = None) -> None:
        """
        Initialize the Zarr file.

        Args:
            filename: Path/URL to the Zarr file, or an existing ``zarr.abc.store.Store`` instance.
            mode: {'r', 'r+', 'a', 'w', 'w-'} the mode for opening the file (default is 'r' for read-only).
                    'r' means read only (must exist); 'r+' means read/write (must exist);
                    'a' means read/write (create if doesn't exist); 'w' means create (overwrite if exists); 'w-' means create (fail if exists).
            store_type (StoreType): Type of the store to use (ignored when a ``Store`` instance is passed). Default is 'AUTO'.
            version (Version): Version of the file format to use. Default is None.
        """
        if mode not in ['r', 'r+', 'a', 'w', 'w-']:
            raise ValueError(
                f"Invalid mode '{mode}'. Supported modes are 'r', 'r+', 'a', 'w', and 'w-'.")

        if isinstance(filename, zarr.abc.store.Store):
            if store_type != StoreType.AUTO:
                warnings.warn(
                    "'store_type' is ignored when a zarr Store instance is provided.",
                    UserWarning,
                    stacklevel=2,
                )
            store = filename
            filename_str = str(store)
        else:
            store, filename_str = _create_store(os.fspath(filename), mode, store_type)

        # BRIM files use Zarr v3; forcing zarr_format=3 also avoids legacy v2
        # metadata probing and blocks Zarr v2 pickle codecs (GHSA-jqc8-qjfv-5m6r
        # on Pyodide's Zarr 3.2.1).
        self._root = sync(zarr_async.open_group(store=store, mode=mode, zarr_format=3))
        self._store = self._root.store
        self.filename = filename_str
        self.version = version

    # -------------------- Attribute Management --------------------

    async def create_attr(self, obj: Any, name: str, data: Any, **kwargs: Any) -> None:
        for k in kwargs:
            warnings.warn(
                f"'{k}' argument not supported by 'create_attr' in zarr")
        if isinstance(obj, str):
            obj = await self._root.getitem(obj)
        attrs = obj.attrs
        attrs[name] = data
        await obj.update_attributes(attrs)

    async def get_attr(self, obj: Any, name: str) -> Any:
        if isinstance(obj, str):
            obj = await self._root.getitem(obj)
        return obj.attrs[name]

    # -------------------- Group Management --------------------

    async def open_group(self, full_path: str, **kwargs: Any) -> Any:
        for k in kwargs:
            warnings.warn(
                f"'{k}' argument not supported by 'open_group' in zarr")
        g = await self._root.getitem(full_path)
        return g

    async def create_group(self, full_path: str) -> Any:  # type: ignore[override]
        g = await self._root.create_group(full_path)
        return g

    # -------------------- Dataset Management --------------------

    @staticmethod
    def _to_ZarrArray(obj: zarr.AsyncArray[Any]) -> zarr.AsyncArray[Any]:
        """
        Add attributes to Zarr.AsyncArray object to support numpy indexing and slicing.

        N.B. this is a temporary fix to make existing code compatible with zarr.AsyncArray
             Don't add any new functionality here and consider changing it in the future!
        """
        class _ZarrArray(zarr.AsyncArray):  # type: ignore[type-arg]
            def __array__(self, dtype: Any = None, copy: Any = None) -> NDArray[Any]:
                # N.B. this is calling `sync` internally, so it shouldn't be used in async functions!!
                return cast("NDArray[Any]", zarr.Array(self).__array__(dtype=dtype, copy=copy))

            async def to_np_array(self, dtype: Any = None, copy: Any = None) -> NDArray[Any]:
                # same as __array__ but using async code
                return np.array(await self.getitem(...))

            def __getitem__(self, index: Any) -> Any:
                # N.B. this is calling `sync` internally, so it shouldn't be used in async functions!!
                return zarr.Array(self).__getitem__(index)

        # since @dataclass(frozen=True), we need to use object.__setattr__
        object.__setattr__(obj, '__class__', _ZarrArray)
        return obj

    async def open_dataset(self, full_path: str) -> Any:
        ds = await self._root.getitem(full_path)
        # "upgrade" the object to a _ZarrArray
        ds = _zarrFile._to_ZarrArray(cast("zarr.AsyncArray[Any]", ds))
        return ds

    async def create_dataset(self, parent_group: Any, name: str, data: ArrayLike,
                             chunk_size: tuple[int, ...] | None = None,
                             compression: FileAbstraction.Compression | None = FileAbstraction.Compression()) -> Any:
        if isinstance(parent_group, str):
            parent_group = await self.open_group(parent_group)
        compressor = None
        chunks: tuple[int, ...] | str = 'auto' if chunk_size is None else chunk_size
        if compression is not None:
            compressor = compression.to_zarr_compressor()
        ds = await parent_group.create_array(
            name=name, data=data,
            chunks=chunks, compressors=compressor)
        # "upgrade" the object to a _ZarrArray
        ds = _zarrFile._to_ZarrArray(ds)
        return ds

    # -------------------- Listing --------------------

    async def list_objects(self, obj: Any) -> tuple[str, ...]:
        if isinstance(obj, str):
            obj = await self._root.getitem(obj)
        return tuple([str(el) async for el in obj.keys()])

    async def object_exists(self, full_path: str) -> bool:
        return await self._root.contains(full_path)

    async def list_attributes(self, obj: Any) -> Iterator[str]:
        if isinstance(obj, str):
            obj = await self._root.getitem(obj)
        return (str(attr) for attr in obj.attrs.keys())

    # -------------------- File Management --------------------

    def close(self) -> None:
        self._store.close()

    # -------------------- Properties --------------------

    async def is_read_only(self) -> bool:
        return self._store.read_only


_AbstractFile = _zarrFile
