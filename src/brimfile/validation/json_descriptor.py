from __future__ import annotations

import asyncio
import json
import os
import warnings
from typing import TYPE_CHECKING

import zarr
import zarr.abc.store
import zarr.api.asynchronous as zarr_async

from ..file_abstraction import StoreType, _AbstractFile, _create_store, sync
from .utils import _Node

if TYPE_CHECKING:
    from typing import Any, TypeAlias

    from zarr.abc.store import Store

    _ZarrNode: TypeAlias = (
        zarr.Array[Any] | zarr.AsyncArray[Any] | zarr.Group | zarr.AsyncGroup | None
    )


def _resolve_store_type(store_type: StoreType | str | None) -> StoreType:
    """Normalize a ``StoreType`` enum, string value/name, or ``None`` into a ``StoreType``."""
    if store_type is None:
        return StoreType.AUTO
    if isinstance(store_type, StoreType):
        return store_type
    if isinstance(store_type, str):
        try:
            return StoreType(store_type)
        except ValueError:
            lowered = store_type.lower()
            for member in StoreType:
                if member.value.lower() == lowered or member.name.lower() == lowered:
                    return member
            supported = ", ".join(repr(member.value) for member in StoreType)
            raise ValueError(
                f"Unsupported store_type {store_type!r}. Supported values are: {supported}."
            ) from None
    raise TypeError(
        f"store_type must be a StoreType, str, or None, got {type(store_type).__name__}."
    )


async def recurse_nodes_async(node: _ZarrNode) -> _Node:
    """Asynchronously build a descriptor dictionary for a Zarr node and its descendants.

    Child nodes are fetched and traversed concurrently via ``asyncio.gather`` while
    preserving deterministic key order. Never calls ``zarr.core.sync.sync()``.
    """
    node_dict: _Node = _Node({})
    if node is None:
        return node_dict

    # Unwrap synchronous zarr.Group to its underlying AsyncGroup when available
    # so traversal never invokes zarr.core.sync.sync().
    if isinstance(node, zarr.Group):
        async_group = getattr(node, '_async_group', None)
        if isinstance(async_group, zarr.AsyncGroup):
            node = async_group

    attrs: Any = node.attrs
    if hasattr(attrs, 'asdict'):
        attrs = attrs.asdict()
    elif isinstance(attrs, dict):
        attrs = dict(attrs)
    node_dict['attributes'] = attrs

    if isinstance(node, zarr.AsyncGroup):
        node_dict['node_type'] = 'group'
        keys = sorted([key async for key in node.keys()])
        if keys:
            async def _process_child(group: zarr.AsyncGroup, key: str) -> _Node:
                child = await group.get(key)
                return await recurse_nodes_async(child)

            child_nodes = await asyncio.gather(
                *(_process_child(node, key) for key in keys)
            )
            for key, child_dict in zip(keys, child_nodes):
                node_dict[key] = child_dict
    elif isinstance(node, zarr.Group):
        node_dict['node_type'] = 'group'
        keys = sorted(node.keys())
        if keys:
            child_nodes = await asyncio.gather(
                *(recurse_nodes_async(node[key]) for key in keys)
            )
            for key, child_dict in zip(keys, child_nodes):
                node_dict[key] = child_dict
    else:
        node_dict['node_type'] = 'array'
        node_dict['shape'] = node.shape
        node_dict['dtype'] = str(node.dtype)

    return node_dict


async def generate_json_descriptor_async(
    source: _AbstractFile | zarr.AsyncGroup | zarr.Group | Store | str | os.PathLike[str],
    *,
    store_type: StoreType | str = StoreType.AUTO,
) -> str:
    """Asynchronously generate a JSON descriptor for a Zarr hierarchy.

    The descriptor recursively captures each node's attributes and type.
    Group nodes include their children, while array nodes include shape and
    data type information.

    Unlike ``generate_json_descriptor``, this coroutine never calls
    ``zarr.core.sync.sync()`` and therefore works in Pyodide without
    WebAssembly JSPI.

    Args:
        source: An open ``_AbstractFile``, a Zarr ``AsyncGroup`` or ``Group``,
            a Zarr ``Store``, or a path/URL to a brim file.
        store_type: Store type to use when ``source`` is a path or URL
            (``StoreType`` enum or string such as ``'auto'``, ``'zip'``,
            ``'zarr'``, or ``'S3'``). Ignored for non-path inputs.

    Returns:
        A pretty-printed JSON string describing the full hierarchy.
    """
    resolved_store_type = _resolve_store_type(store_type)

    if isinstance(source, _AbstractFile):
        out_dict = await recurse_nodes_async(source._root)
    elif isinstance(source, (zarr.AsyncGroup, zarr.Group)):
        out_dict = await recurse_nodes_async(source)
    elif isinstance(source, zarr.abc.store.Store):
        if resolved_store_type != StoreType.AUTO:
            warnings.warn(
                "'store_type' is ignored when a zarr Store instance is provided.",
                UserWarning,
                stacklevel=2,
            )
        root = await zarr_async.open_group(store=source, mode='r', zarr_format=3)
        out_dict = await recurse_nodes_async(root)
    elif isinstance(source, (str, os.PathLike)):
        store, _ = _create_store(
            os.fspath(source), mode='r', store_type=resolved_store_type
        )
        opened_root: zarr.AsyncGroup | None = None
        try:
            opened_root = await zarr_async.open_group(
                store=store, mode='r', zarr_format=3
            )
            out_dict = await recurse_nodes_async(opened_root)
        finally:
            if opened_root is not None and opened_root.store is not store:
                opened_root.store.close()
            store.close()
    else:
        raise TypeError(
            "source must be an _AbstractFile, zarr.AsyncGroup, zarr.Group, "
            f"zarr.abc.store.Store, or path-like object, got {type(source).__name__}."
        )

    return json.dumps(out_dict, indent=4)


def generate_json_descriptor(file: _AbstractFile) -> str:
    """Generate a JSON descriptor for a Zarr hierarchy.

    The descriptor recursively captures each node's attributes and type.
    Group nodes include their children, while array nodes include shape and
    data type information.

    Args:
        file: The _AbstractFile instance containing the Zarr hierarchy.

    Returns:
        A pretty-printed JSON string describing the full hierarchy.
    """
    return sync(generate_json_descriptor_async(file))
