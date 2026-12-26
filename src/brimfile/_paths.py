from __future__ import annotations


def concatenate_paths(*paths: str) -> str:
    """
    Concatenate multiple paths into a single path.

    Args:
        *paths: Paths to concatenate.

    Returns:
        str: The concatenated path. The concatenated path will have a leading '/' but no trailing '/'.
    """
    con_path = ''
    for path in paths:
        path = path.removesuffix('/')
        path = path.removeprefix('/')
        con_path += '/' + path
    return con_path
