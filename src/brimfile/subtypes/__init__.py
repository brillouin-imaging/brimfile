"""
Utilities for working with brimfile subtypes.

This module exposes the subtype enum and helper used to inspect the subtype
declared at the root of a brim file:

- ``SubType``: enum of supported subtype identifiers.
- ``get_subtype``: read the subtype from a file abstraction.

Subtype-specific helpers are implemented in dedicated modules under
``brimfile.subtypes`` (for example ``single_point_VIPA``).

Quick usage
-----------

When a file is opened, you can inspect its subtype directly from ``File``:

```Python
	import brimfile as brim

	f = brim.File("path/to/your/file.brim.zarr")
	subtype = f.subtype
	print(subtype)
	f.close()
```

Subtype-specific APIs are available from their corresponding module. For
``SinglePoint_VIPA_v0.1``, for example:

```Python
	from brimfile.subtypes import single_point_VIPA

	single_point_VIPA.add_rawdata(data_group, raw_data)
	raw_spectrum, spectral_line, linewidth = single_point_VIPA.get_raw_spectrum_in_image(
		data_group,
		(z, y, x)
	)
```
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .constants import SubType

if TYPE_CHECKING:
    from . import single_point_VIPA as single_point_VIPA
    from .utils import get_subtype

__all__ = ["SubType", "get_subtype", "single_point_VIPA"]


def __getattr__(name: str) -> Any:
    """Lazily expose subtype helpers on first attribute access (PEP 562).

    Defers importing ``subtypes.utils`` and ``subtypes.single_point_VIPA``
    (which pull in ``file_abstraction``, ``zarr``, and ``numpy``) so importing
    pure-stdlib submodules such as ``brimfile.subtypes.constants`` does not
    trigger heavy dependencies when ``BRIMFILE_IMPORT_VALIDATION_ONLY=1`` is set.
    """
    if name == "get_subtype":
        from .utils import get_subtype

        globals()[name] = get_subtype
        return get_subtype
    if name == "single_point_VIPA":
        import importlib

        module = importlib.import_module(".single_point_VIPA", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazily loaded exports from ``__all__`` in ``dir()`` introspection."""
    return sorted(set(globals()) | set(__all__))
