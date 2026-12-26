"""
Validation utilities for checking brim files against the
[brim file specification](https://github.com/brillouin-imaging/Brillouin-standard-file/blob/main/docs/brim_file_specs.md).

## Overview

This package validates a brim file from a lightweight JSON descriptor of its
Zarr hierarchy (structure, attributes, array shapes, and dtypes — without loading
raw array data):

- `brimfile.validation.validate_json`: validate a JSON descriptor string
  (pure Python standard library; requires neither `zarr` nor `numpy`).
- `brimfile.validation.validate_file_async`: asynchronously open a path, URL,
  or Zarr `Store`, build its JSON descriptor without calling `sync()` / JSPI,
  and validate it.
- `brimfile.validation.generate_json_descriptor_async`: asynchronously generate
  the JSON descriptor string from a path, URL, Zarr `Store`, Zarr group, or
  `_AbstractFile` (lazily imported).
- `brimfile.validation.ValidationError`, `brimfile.validation.ValidationLevel`,
  `brimfile.validation.ValidationType`: structured validation results returned
  by the validators.

When the JSON descriptor is generated externally, set
`BRIMFILE_IMPORT_VALIDATION_ONLY=1` before importing `brimfile` so that
importing `brimfile.validation.validate_json` skips `numpy`, `zarr`, and the
rest of the package.

## Validation JSON Descriptor Format

`brimfile.validation.validate_json` expects a UTF-8 JSON string encoding a
single top-level JSON object that mirrors the Zarr hierarchy rooted at `/`.
Each Zarr group or array is represented as a JSON object ("node") with the
following keys:

| Key | Applies to | Type | Description |
| --- | --- | --- | --- |
| `node_type` | All nodes | `"group"` or `"array"` | Distinguishes Zarr groups from Zarr arrays. |
| `attributes` | All nodes | `object` (`dict`) | Zarr attributes attached to the node (use `{}` if none). |
| `<child_name>` | Group nodes | `object` (node) | Any key other than `node_type` and `attributes` represents a direct child group or array with that Zarr member name, nested recursively. |
| `shape` | Array nodes | `list[int]` | Array dimensions as non-negative integers (e.g. `[3, 5, 7, 151]`). |
| `dtype` | Array nodes | `string` | NumPy/Zarr data type string (e.g. `"float64"`, `"float32"`, `"int32"`, `"<f8"`). |

Notes on the format:

- **No array payloads**: Only structural metadata (`shape`, `dtype`, and
  `attributes`) is included, so validation never needs to read spectral or
  image chunks.
- **Reserved keys on group nodes**: `node_type` and `attributes` describe the
  group itself; all other keys on a group object are treated as child nodes
  (e.g. `"Brillouin_data"`, `"Data_0"`, `"PSD"`, `"Frequency"`, `"Analysis_0"`).
- **Root attributes**: The top-level group's `attributes` object must contain
  `"brim_version"` (e.g. `"0.2"`), which selects the specification ruleset,
  and may optionally declare `"Subtype"` and `"Subtype_features"`.
- **Error paths**: Returned `brimfile.validation.ValidationError` items report
  group/array locations as slash-separated paths (for example
  `Brillouin_data/Data_0/PSD`) and attribute locations using a colon separator
  (for example `Brillouin_data:Metadata.Optics.Wavelength`).

### Example JSON Descriptor

```json
{
    "attributes": {
        "brim_version": "0.2"
    },
    "node_type": "group",
    "Brillouin_data": {
        "attributes": {
            "Metadata": {
                "Experiment": {
                    "Datetime": "2025-01-15T10:30:00",
                    "Temperature": 22.0,
                    "Temperature_units": "C"
                },
                "Optics": {
                    "Wavelength": 660.0,
                    "Wavelength_units": "nm",
                    "Power": 10.0,
                    "Power_units": "mW",
                    "Resolution_x": 0.5,
                    "Resolution_x_units": "um",
                    "Resolution_y": 0.5,
                    "Resolution_y_units": "um",
                    "Resolution_z": 1.0,
                    "Resolution_z_units": "um",
                    "Lens_NA": 1.2,
                    "Immersion_medium": "water"
                },
                "Brillouin": {
                    "Signal_type": "spontaneous",
                    "Scattering_angle": 180.0,
                    "Scattering_angle_units": "deg",
                    "Phonons_measured": "longitudinal-like",
                    "Polarization_probed_analyzed": "VV",
                    "Shift_precision": 10.0,
                    "Shift_precision_units": "MHz",
                    "Width_precision": 20.0,
                    "Width_precision_units": "MHz"
                },
                "Acquisition": {
                    "Scanning_strategy": "point_scanning",
                    "Acquisition_time": 50.0,
                    "Acquisition_time_units": "ms"
                },
                "Spectrometer": {
                    "Type": "VIPA",
                    "Resolution": 100.0,
                    "Resolution_units": "MHz"
                }
            }
        },
        "node_type": "group",
        "Data_0": {
            "attributes": {
                "Name": "sample_data",
                "Sparse": false,
                "element_size": [2.0, 0.5, 0.4],
                "element_size_units": "um"
            },
            "node_type": "group",
            "Analysis_0": {
                "attributes": {
                    "Fit_model": "Lorentzian",
                    "Name": "analysis_0"
                },
                "node_type": "group",
                "Shift_AS_0": {
                    "attributes": {
                        "Units": "GHz"
                    },
                    "node_type": "array",
                    "shape": [3, 5, 7],
                    "dtype": "float64"
                }
            },
            "Frequency": {
                "attributes": {
                    "Units": "GHz"
                },
                "node_type": "array",
                "shape": [151],
                "dtype": "float64"
            },
            "PSD": {
                "attributes": {},
                "node_type": "array",
                "shape": [3, 5, 7, 151],
                "dtype": "float64"
            }
        }
    }
}
```
"""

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
