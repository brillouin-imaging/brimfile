from __future__ import annotations

import asyncio
import os
import sys
import warnings
from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING, TypeAlias, TypeVar, cast

import numpy as np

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
    Abstract base class that rapresents a general interface to work with brim files.

    This class defines a common interface for file operations, such as creating attributes,
    retrieving attributes, and managing groups and datasets. It is designed to be extended
    by specific file implementations, such as HDF5 or Zarr.

    All the methods which require a path to an exixsting object in the file, will accept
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
        bundled with zarr (see https://zarr.readthedocs.io/en/stable/api/zarr/codecs/).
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
            #N.B. it is important to check first if obj is a _ZarrAsyncArray,
            # since in pyodide there might be no distinction between zarr.Array and zarr.AsyncArray
            # and the async call should have priority
            return await obj.getitem(indices)
        elif isinstance(obj, np.ndarray) or isinstance(obj,  _ZarrArray):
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

# N.B. `not TYPE_CHECKING` is always True at runtime, so the condition below is equivalent to
# `"pyodide" in sys.modules`. It only tells static type checkers (mypy) to analyze
# the zarr-based implementation (`else` branch), since both branches define the same names.
if not TYPE_CHECKING and "pyodide" in sys.modules:  # using javascript based zarr library
    import operator

    import pyodide
    import pyodide.ffi

    _JS_NULL_TYPES: tuple[type[Any], ...] = (
        (pyodide.ffi.JsNull,) if hasattr(pyodide.ffi, "JsNull") else ()
    )
    _JS_NULL: Any = getattr(pyodide.ffi, "jsnull", object())
    # Pyodide 314.0+ translates JS `bigint` values into `pyodide.ffi.JsBigInt`
    # (an `int` subclass that round-trips back to JS `bigint`). Convert it to
    # plain Python `int` so no `pyodide.ffi` subtype crosses into Python.
    _JS_BIGINT_TYPES: tuple[type[Any], ...] = (
        (pyodide.ffi.JsBigInt,) if hasattr(pyodide.ffi, "JsBigInt") else ()
    )

    def _default_js_converter(value: Any, convert: Any, cache: Any) -> Any:
        """
        Fallback converter passed as ``default_converter`` to ``JsProxy.to_py()``.

        Pyodide invokes this callback whenever it encounters a JavaScript object
        that has no built-in Python conversion (where ``to_py()`` would otherwise
        leave a ``JsProxy`` in the result). It unboxes JS wrapper primitives
        (``String``, ``Number``, ``Boolean``, ``BigInt``), converts custom JS
        iterables into Python lists, and raises ``TypeError`` for opaque JS
        objects after clearing local ``JsProxy`` references so raised tracebacks
        do not retain them.

        Args:
            value: The ``JsProxy`` currently being converted.
            convert: Recursive conversion callback provided by ``JsProxy.to_py()``.
            cache: Memoization callback provided by ``JsProxy.to_py()`` to register
                container results before recursing into self-referential structures.

        Returns:
            A native Python representation of ``value``.

        Raises:
            TypeError: If ``value`` cannot be converted without leaking a ``JsProxy``.
        """
        ctor = getattr(value, "constructor", None)
        ctor_name = getattr(ctor, "name", None) if ctor is not None else None
        if ctor_name in ("String", "Number", "Boolean", "BigInt"):
            prim = value.valueOf()
            value = None
            ctor = None
            convert = None
            cache = None
            if prim is _JS_NULL or isinstance(prim, _JS_NULL_TYPES):
                return None
            if isinstance(prim, _JS_BIGINT_TYPES):
                return int(prim)
            if isinstance(prim, pyodide.ffi.JsProxy):
                prim = None
                raise TypeError(
                    f"Cannot convert boxed JavaScript {ctor_name} to a native Python value."
                )
            return prim
        if isinstance(value, pyodide.ffi.JsIterable):
            result: list[Any] = []
            cache(value, result)
            for item in value:
                result.append(convert(item))
            return result
        typeof_str = getattr(value, "typeof", "unknown")
        value = None
        ctor = None
        convert = None
        cache = None
        raise TypeError(
            f"Cannot convert JavaScript object (typeof={typeof_str!r}, "
            f"constructor={ctor_name!r}) to Python without leaking a JsProxy."
        )

    def _sanitize_converted_value(val: Any, seen: set[int] | None = None) -> Any:
        """
        Recursively normalize Pyodide FFI singletons/subtypes in a converted Python value.

        Replaces ``pyodide.ffi.jsnull`` (``JsNull``) with ``None``, converts
        ``pyodide.ffi.JsBigInt`` instances to builtin ``int``, and verifies that
        no ``pyodide.ffi.JsProxy`` remains anywhere inside nested containers
        (``list``, ``dict``, ``tuple``, ``set``). Lists and dicts are sanitized
        in place while tracking visited container IDs to handle cycles safely.

        Args:
            val: Value returned by ``JsProxy.to_py()`` or directly by Pyodide's FFI.
            seen: Set of ``id()`` values for already-visited mutable containers.

        Returns:
            The sanitized native Python value with no ``pyodide.ffi`` types.

        Raises:
            TypeError: If a residual ``JsProxy`` is encountered.
        """
        if val is _JS_NULL or isinstance(val, _JS_NULL_TYPES):
            return None
        if isinstance(val, _JS_BIGINT_TYPES):
            return int(val)
        if isinstance(val, pyodide.ffi.JsProxy):
            type_name = type(val).__name__
            val = None
            raise TypeError(
                f"A JsProxy of type {type_name} could not be converted to a Python object."
            )
        if isinstance(val, list):
            if seen is None:
                seen = set()
            obj_id = id(val)
            if obj_id in seen:
                return val
            seen.add(obj_id)
            for idx, item in enumerate(val):
                val[idx] = _sanitize_converted_value(item, seen)
            return val
        if isinstance(val, dict):
            if seen is None:
                seen = set()
            obj_id = id(val)
            if obj_id in seen:
                return val
            seen.add(obj_id)
            bad_key_types = _JS_NULL_TYPES + _JS_BIGINT_TYPES + (pyodide.ffi.JsProxy,)
            needs_key_rebuild = any(
                k is _JS_NULL or isinstance(k, bad_key_types) for k in val
            )
            if needs_key_rebuild:
                rebuilt = {
                    _sanitize_converted_value(k, seen): _sanitize_converted_value(
                        v, seen
                    )
                    for k, v in val.items()
                }
                val.clear()
                val.update(rebuilt)
            else:
                for k, v in val.items():
                    val[k] = _sanitize_converted_value(v, seen)
            return val
        if isinstance(val, tuple):
            return tuple(_sanitize_converted_value(item, seen) for item in val)
        if isinstance(val, set):
            return {_sanitize_converted_value(item, seen) for item in val}
        return val

    def _translate_js_exception(
        exc: BaseException,
        *,
        default_exc_type: type[Exception] = RuntimeError,
    ) -> Exception:
        msg = str(exc)
        name = str(getattr(exc, "name", ""))
        lower_msg = msg.lower()
        lower_name = name.lower()
        if (
            default_exc_type is KeyError
            or "notfound" in lower_name
            or "doesn't exist" in lower_msg
            or "does not exist" in lower_msg
            or "not found" in lower_msg
        ):
            return KeyError(msg)
        if "rangeerror" in lower_name or "invalidselection" in lower_name:
            return IndexError(msg)
        return default_exc_type(msg)

    async def _call_js_async(
        zarr_js: Any,
        method_name: str,
        *args: Any,
        default_exc_type: type[Exception] = RuntimeError,
        error_message: str | None = None,
    ) -> Any:
        """
        Invoke a method on the JS ``ZarrFile`` proxy asynchronously without leaking JS proxies.

        Awaits the JS call if needed, converts the return value through
        ``_zarrFile.JsProxy_to_py``, and translates any ``pyodide.ffi.JsException``
        (which is itself a ``JsProxy`` subclass) into a pure Python exception.
        Local ``JsProxy`` references are cleared in ``finally`` and the Python
        exception is raised outside the ``except`` block so neither ``__cause__``,
        ``__context__``, nor traceback frame locals retain any ``JsProxy``.

        Args:
            zarr_js: JavaScript ``ZarrFile`` proxy instance.
            method_name: Name of the JS method to invoke on ``zarr_js``.
            *args: Positional arguments forwarded to the JS method.
            default_exc_type: Fallback Python exception class when ``JsException``
                does not match a more specific error category.
            error_message: Optional fixed message to use with ``default_exc_type``
                instead of auto-translating the ``JsException`` message.

        Returns:
            The native Python result of the JS method call.

        Raises:
            KeyError: If the JS error indicates a missing object or attribute.
            IndexError: If the JS error indicates an out-of-range/invalid selection.
            Exception: An instance of ``default_exc_type`` for other JS failures.
        """
        py_exc: Exception | None = None
        res: Any = None
        js_args = args
        args = ()
        try:
            res = getattr(zarr_js, method_name)(*js_args)
            if hasattr(res, "__await__"):
                res = await res
            return _zarrFile.JsProxy_to_py(res)
        except pyodide.ffi.JsException as exc:
            if error_message is not None:
                py_exc = default_exc_type(error_message)
            else:
                py_exc = _translate_js_exception(exc, default_exc_type=default_exc_type)
        finally:
            res = None
            zarr_js = None
            js_args = ()
        assert py_exc is not None
        raise py_exc

    def _call_js_sync(
        zarr_js: Any,
        method_name: str,
        *args: Any,
        default_exc_type: type[Exception] = RuntimeError,
        error_message: str | None = None,
    ) -> Any:
        """
        Synchronous counterpart to ``_call_js_async`` using ``pyodide.ffi.run_sync``.

        Calls ``getattr(zarr_js, method_name)(*args)``, blocks via ``run_sync`` if
        the return value is awaitable, converts the result to native Python types,
        and translates any ``pyodide.ffi.JsException`` into a pure Python exception
        without retaining ``JsProxy`` references in exception chains or frame locals.

        Args:
            zarr_js: JavaScript ``ZarrFile`` proxy instance.
            method_name: Name of the JS method to invoke on ``zarr_js``.
            *args: Positional arguments forwarded to the JS method.
            default_exc_type: Fallback Python exception class for JS failures.
            error_message: Optional fixed message to use with ``default_exc_type``.

        Returns:
            The native Python result of the JS method call.
        """
        py_exc: Exception | None = None
        res: Any = None
        js_args = args
        args = ()
        try:
            res = getattr(zarr_js, method_name)(*js_args)
            if hasattr(res, "__await__"):
                res = pyodide.ffi.run_sync(res)
            return _zarrFile.JsProxy_to_py(res)
        except pyodide.ffi.JsException as exc:
            if error_message is not None:
                py_exc = default_exc_type(error_message)
            else:
                py_exc = _translate_js_exception(exc, default_exc_type=default_exc_type)
        finally:
            res = None
            zarr_js = None
            js_args = ()
        assert py_exc is not None
        raise py_exc

    async def _awaitable_wrapper(coro: Awaitable[_T]) -> _T:
        res = await coro
        return _zarrFile.JsProxy_to_py(res)  # type: ignore[no-any-return]

    def sync(coro: Coroutine[Any, Any, _T]) -> _T:
        """
        Synchronously run an asynchronous coroutine.
        """
        py_exc: Exception | None = None
        res: Any = None
        try:
            res = pyodide.ffi.run_sync(coro)
            return _zarrFile.JsProxy_to_py(res)  # type: ignore[no-any-return]
        except pyodide.ffi.JsException as exc:
            py_exc = _translate_js_exception(exc)
        finally:
            res = None
        assert py_exc is not None
        raise py_exc

    class _zarrFile(FileAbstraction):
        class ZarrArray:
            def __init__(self, zarr_js: Any, dts: Any) -> None:
                self._zarr_js = zarr_js
                dts_py = _zarrFile.JsProxy_to_py(dts)
                self.dts = str(dts_py)

            def __str__(self) -> str:
                return str(self.dts)

            def __array__(self, dtype: Any = None, copy: Any = None) -> NDArray[Any]:
                arr = self[...]
                if dtype is not None:
                    return arr.astype(dtype, copy=bool(copy))
                if copy:
                    return arr.copy()
                return arr

            async def to_np_array(
                self, dtype: Any = None, copy: Any = None
            ) -> NDArray[Any]:
                # same as __array__ but using async code
                arr = await self.getitem(...)
                if dtype is not None:
                    return arr.astype(dtype, copy=True if copy is None else bool(copy))
                if copy is False:
                    return arr
                return np.array(arr)

            async def getitem(
                self, index: tuple[Any, ...] | int | slice | EllipsisType
            ) -> NDArray[Any]:
                index = _zarrFile.JsProxy_to_py(index)

                def index_to_js_slice(i: Any) -> list[int | None]:
                    if isinstance(i, slice):
                        if i.step not in (None, 1):
                            raise NotImplementedError(
                                "Currently only slices with step==1 is implemented"
                            )
                        start = (
                            None if i.start is None else int(operator.index(i.start))
                        )
                        stop = None if i.stop is None else int(operator.index(i.stop))
                        if (start is not None and start < 0) or (
                            stop is not None and stop < 0
                        ):
                            raise NotImplementedError(
                                "Currently only positive indices are implemented"
                            )
                        return [start, stop]
                    elif isinstance(i, type(Ellipsis)):
                        raise ValueError(
                            "INTERNAL: Ellipsis should have been already substituted"
                        )
                    else:
                        idx = int(operator.index(i))
                        if idx < 0:
                            raise NotImplementedError(
                                "Currently only positive indices are implemented"
                            )
                        return [idx, idx + 1]

                if isinstance(index, list):
                    index = tuple(index)
                elif type(index) is not tuple:
                    index = (index,)
                # check that only one Ellipsis is present
                num_ellipsis = sum(isinstance(i, type(Ellipsis)) for i in index)
                if num_ellipsis > 1:
                    raise ValueError("Only one Ellipsis is allowed!")
                if num_ellipsis == 1:
                    n_dim = len(self.shape)
                    if len(index) - 1 > n_dim:
                        raise ValueError(
                            f"Expected at most {n_dim} indices and got {len(index)} instead!"
                        )
                    n_null_indices = 1 + n_dim - len(index)
                    new_index: tuple[Any, ...] = ()
                    for i in index:
                        if isinstance(i, type(Ellipsis)):
                            new_index += (slice(None),) * n_null_indices
                        else:
                            new_index += (i,)
                    index = new_index
                js_indices: list[list[int | None]] = []
                for i in index:
                    js_indices.append(index_to_js_slice(i))

                res_dict = await _call_js_async(
                    self._zarr_js,
                    "get_array_slice",
                    str(self.dts),
                    pyodide.ffi.to_js(js_indices, create_pyproxies=False),
                )
                raw_data = res_dict["data"]
                shape = tuple(int(d) for d in res_dict["shape"])
                dtype = res_dict.get("dtype")

                # Reconstruct NumPy dtypes normalized in `ZarrFile.get_array_slice`
                # (src/js/zarr_file.js) for Pyodide FFI compatibility (tested on Pyodide 314.0.7):
                # `float16` arrives as a Uint16Array memoryview, `bool` as a Uint8Array
                # memoryview, and v2/v3 string arrays as plain Python lists of strings.
                data: NDArray[Any]
                if isinstance(raw_data, memoryview):
                    try:
                        if dtype == "float16":
                            data = np.array(raw_data, copy=True).view(np.float16)
                        elif dtype == "bool":
                            data = np.array(raw_data, copy=True).astype(bool)
                        else:
                            data = np.array(raw_data, copy=True)
                    finally:
                        raw_data.release()
                else:
                    if dtype == "bool":
                        data = np.array(raw_data, dtype=bool)
                    elif isinstance(dtype, str) and dtype == "string":
                        data = np.array(raw_data, dtype=str)
                    elif isinstance(dtype, str) and dtype.startswith("v2:U"):
                        data = np.array(raw_data, dtype=f"U{dtype[4:]}")
                    elif isinstance(dtype, str) and dtype.startswith("v2:S"):
                        data = np.array(raw_data, dtype=f"S{dtype[4:]}")
                    else:
                        data = np.array(raw_data)
                data = np.reshape(data, shape)

                # remove singleton dimensions
                singleton_dims: tuple[int, ...] = ()
                for i, ind in enumerate(index):
                    if not isinstance(ind, slice):
                        singleton_dims += (i,)
                if len(singleton_dims) > 0:
                    data = np.squeeze(data, axis=singleton_dims)
                return data  # type: ignore[no-any-return]

            def __getitem__(
                self, index: tuple[Any, ...] | int | slice | EllipsisType
            ) -> NDArray[Any]:
                return sync(self.getitem(index))

            @property
            def shape(self) -> tuple[int, ...]:
                if hasattr(self, "_shape"):
                    return self._shape
                res = _call_js_sync(
                    self._zarr_js,
                    "get_array_shape",
                    str(self.dts),
                )
                self._shape = tuple(int(d) for d in res)
                return self._shape

            @property
            def size(self) -> np.integer[Any]:
                return np.prod(self.shape)

            @property
            def ndim(self) -> int:
                return len(self.shape)

        def __init__(
            self, zarr_js: Any, filename: str, *, version: Version = None
        ) -> None:
            """
            Initialize the Zarr file.
            Args:
                zarr_js: JavaScript ZarrFile object, defined in src/js/zarr_file.js.
                    This object needs to be initialized in the js runtime because it needs to access the JS fetch and File API.
                filename (str): Path to the Zarr file.
                version (Version): Version of the file format to use. Default is None.
            """
            self._zarr_js = zarr_js
            filename_py = _zarrFile.JsProxy_to_py(filename)
            self.filename = "" if filename_py is None else str(filename_py)
            version_py = _zarrFile.JsProxy_to_py(version)
            if isinstance(version_py, (list, tuple)):
                if len(version_py) != 3:
                    raise ValueError(
                        f"version must be a 3-tuple of ints or None, got {version_py!r}"
                    )
                self.version = (
                    int(version_py[0]),
                    int(version_py[1]),
                    int(version_py[2]),
                )
            elif version_py is None:
                self.version = None
            else:
                raise TypeError(
                    f"version must be a 3-tuple of ints or None, got {type(version_py).__name__}"
                )

        @staticmethod
        def JsProxy_to_py(jsproxy: Any) -> Any:
            if jsproxy is _JS_NULL or isinstance(jsproxy, _JS_NULL_TYPES):
                return None
            conv_err: TypeError | None = None
            try:
                if isinstance(jsproxy, pyodide.ffi.JsProxy):
                    converted = jsproxy.to_py(default_converter=_default_js_converter)
                    jsproxy = None
                    return _sanitize_converted_value(converted)
                if hasattr(jsproxy, "to_py"):
                    converted = jsproxy.to_py()
                    jsproxy = None
                    return _sanitize_converted_value(converted)
                return _sanitize_converted_value(jsproxy)
            except TypeError as exc:
                conv_err = TypeError(str(exc))
            finally:
                jsproxy = None
            assert conv_err is not None
            raise conv_err

        # -------------------- Attribute Management --------------------
        async def create_attr(
            self, obj: Any, name: str, data: Any, **kwargs: Any
        ) -> None:
            raise NotImplementedError(
                "Write operations are not supported in the Pyodide backend."
            )

        async def get_attr(self, full_path: Any, attr_name: Any) -> Any:
            return await _call_js_async(
                self._zarr_js,
                "get_attribute",
                str(full_path),
                str(attr_name),
                default_exc_type=KeyError,
                error_message=(
                    f"Attribute {attr_name!r} does not exist on object {full_path!r}"
                ),
            )

        # -------------------- Group Management --------------------
        async def open_group(self, full_path: str, **kwargs: Any) -> Any:
            for k in kwargs:
                warnings.warn(f"'{k}' argument not supported by 'open_group' in zarr")
            return await _call_js_async(
                self._zarr_js,
                "open_group",
                str(full_path),
            )

        async def create_group(self, full_path: str, **kwargs: Any) -> Any:
            raise NotImplementedError(
                "Write operations are not supported in the Pyodide backend."
            )

        # -------------------- Dataset Management --------------------
        async def open_dataset(self, full_path: str) -> ZarrArray:
            dts = await _call_js_async(
                self._zarr_js,
                "open_dataset",
                str(full_path),
            )
            return _zarrFile.ZarrArray(self._zarr_js, dts)

        async def create_dataset(
            self,
            parent_group: Any,
            name: str,
            data: ArrayLike,
            chunk_size: tuple[int, ...] | None = None,
            compression: FileAbstraction.Compression | None = None,
        ) -> Any:
            raise NotImplementedError(
                "Write operations are not supported in the Pyodide backend."
            )

        # -------------------- Listing --------------------
        async def list_objects(self, full_path: Any) -> list[str]:
            return await _call_js_async(  # type: ignore[no-any-return]
                self._zarr_js,
                "list_objects",
                str(full_path),
            )

        async def object_exists(self, full_path: Any) -> bool:
            res = await _call_js_async(
                self._zarr_js,
                "object_exists",
                str(full_path),
            )
            return bool(res)

        async def list_attributes(self, full_path: Any) -> list[str]:
            return await _call_js_async(  # type: ignore[no-any-return]
                self._zarr_js,
                "list_attributes",
                str(full_path),
            )

        # -------------------- Descriptor --------------------
        async def _generate_json_descriptor(self) -> str:
            res = await _call_js_async(
                self._zarr_js,
                "generateJsonDescriptor",
            )
            return str(res)

        # -------------------- File Management --------------------

        def close(self) -> None:
            pass

        # -------------------- Properties --------------------
        async def is_read_only(self) -> bool:
            return True

    # used by _async_getitem
    _ZarrAsyncArray = _zarrFile.ZarrArray
    _ZarrArray = _zarrFile.ZarrArray
else:
    import importlib.util

    import zarr
    import zarr.abc.store
    import zarr.api.asynchronous as zarr_async
    import zarr.codecs

    from ._stores import AnonymousS3Store, _LazyZipStore, _parse_storage_url

    def sync(coro: Coroutine[Any, Any, _T]) -> _T:
        """"
        Synchronously run an asynchronous coroutine.
        """
        res =  zarr.core.sync.sync(coro)
        return res
    
    # used by _async_getitem
    _ZarrAsyncArray = zarr.AsyncArray
    _ZarrArray = zarr.Array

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

    class _zarrFile (FileAbstraction):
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

            self._root = sync(zarr_async.open_group(store=store, mode=mode, zarr_format=3))
            self._store = store
            self.filename = filename_str
            self.version = version

        # -------------------- Attribute Management --------------------

        async def create_attr(self, obj: Any, name: str, data: Any, **kwargs: Any) -> None:
            for k in kwargs:
                warnings.warn(
                    f"'{k}' argument not supported by 'create_attr' in zarr")
            if isinstance(obj, str):
                obj = await self._root.getitem(obj)
            """
            if isinstance(obj, zarr.AsyncGroup):
                obj = zarr.Group(obj)
            elif isinstance(obj, zarr.AsyncArray):
                obj = zarr.Array(obj)
            """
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
            """"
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
            ds=_zarrFile._to_ZarrArray(cast("zarr.AsyncArray[Any]", ds))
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
