from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .main import (
    ValidationError,
    ValidationLevel,
    ValidationType,
    validate_file_async,
    validate_json,
)

if TYPE_CHECKING:
    from .json_descriptor import generate_json_descriptor_async

__all__ = [
    "ValidationError",
    "ValidationLevel",
    "ValidationType",
    "generate_json_descriptor_async",
    "validate_file_async",
    "validate_json",
]


def __getattr__(name: str) -> Any:
    """Lazily expose zarr-dependent validation helpers on first attribute access (PEP 562).

    Defers importing ``json_descriptor`` (which depends on ``zarr`` and ``numpy``)
    so ``from brimfile.validation import validate_json`` stays pure stdlib,
    including when ``BRIMFILE_IMPORT_VALIDATION_ONLY=1`` is set.
    """
    if name == "generate_json_descriptor_async":
        from .json_descriptor import generate_json_descriptor_async

        globals()[name] = generate_json_descriptor_async
        return generate_json_descriptor_async
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazily loaded exports from ``__all__`` in ``dir()`` introspection."""
    return sorted(set(globals()) | set(__all__))
