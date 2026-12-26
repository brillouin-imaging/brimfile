from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .schema import (
    DetectorType,
    ImmersionMedium,
    PhononsMeasured,
    PolarizationProbedAnalyzed,
    ScanningStrategy,
    SignalType,
    SpectrometerType,
    print_schema,
)

if TYPE_CHECKING:
    from .main import Metadata

__all__ = [
    "DetectorType",
    "ImmersionMedium",
    "Metadata",
    "PhononsMeasured",
    "PolarizationProbedAnalyzed",
    "ScanningStrategy",
    "SignalType",
    "SpectrometerType",
    "print_schema",
]


def __getattr__(name: str) -> Any:
    """Lazily expose ``Metadata`` on first attribute access (PEP 562).

    Defers importing ``metadata.main`` (which pulls in ``file_abstraction``,
    ``zarr``, and ``numpy``) so importing pure-stdlib schema submodules such as
    ``brimfile.metadata.schema`` does not trigger heavy dependencies when
    ``BRIMFILE_IMPORT_VALIDATION_ONLY=1`` is set.
    """
    if name == "Metadata":
        from .main import Metadata

        globals()[name] = Metadata
        return Metadata
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazily loaded exports from ``__all__`` in ``dir()`` introspection."""
    return sorted(set(globals()) | set(__all__))
