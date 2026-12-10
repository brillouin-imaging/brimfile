# brimfile for MATLAB

[![MATLAB](https://img.shields.io/badge/MATLAB-R2023b+-blue.svg)]()

**brimfile** is a MATLAB toolbox wrapping the full public-facing Python [`brimfile`](https://brillouin-imaging.github.io/brimfile/brimfile.html) library for reading, writing, validating, and exporting Brillouin microscopy (`.brim.zarr`, `.brim.zip`, and remote S3/HTTPS) files.

- Pure MATLAB API with native `enumeration` classes, `arguments` input validation, tab completion (`functionSignatures.json`), and automatic MATLAB ↔ NumPy/dict marshaling.
- Mirrors Python `brimfile`'s `snake_case` method names, `Name=Value` optional parameters, and **0-based indexing** for group indices, peak indices, calibration material indices, and spatial coordinates `[z, y, x]`.
- Automatically manages an isolated Python virtual environment via Astral `uv` (with local Python 3.11+ `venv`/`pip` fallback) in `OutOfProcess` mode.

## Installation

### From `.mltbx` Release
Download `brimfile.mltbx` from the GitHub Releases page and open it in MATLAB R2023b or later.

### From Source
1. Clone this repository and open `MATLAB/brimfile/brimfile.prj` in MATLAB (or add `MATLAB/brimfile/toolbox` to your MATLAB path).
2. Run `brimfile.setup()` (or call any `brimfile.*` API directly to initialize automatically).

## Getting Started

Open `toolbox/GettingStarted.m` in MATLAB, or run:

```matlab
open GettingStarted
```

## Public API Overview

| Namespace / Class | Description |
|---|---|
| `brimfile.setup`, `brimfile.init`, `brimfile.version`, `brimfile.py2mat` | Environment management, module initialization, version query, Python conversion |
| `brimfile.File` | Open, create, validate, and manage `.brim.zarr`/`.brim.zip`/remote files and data groups |
| `brimfile.Data` | Access dense/sparse spectra, interpolation, metadata, calibration, and analysis groups |
| `brimfile.AnalysisResults` | Store/read fitted Brillouin maps, pixel values, units, and export OME-TIFF |
| `brimfile.Metadata`, `brimfile.MetadataItem` | Read, validate, and write global/local metadata with units and validation status |
| `brimfile.Calibration` | Retrieve calibration spectra, reference shifts, and material lists |
| `brimfile.Compression`, `brimfile.ValidationError` | Dataset compression configuration and file validation error diagnostics |
| `brimfile.StoreType`, `Quantity`, `PeakType`, `FitModel`, `MetadataType`, `MetadataItemValidity`, `SubType`, `ValidationLevel`, `ValidationType` | Native MATLAB enumerations (auto-generated from Python) |
| `brimfile.metadata.*` | `print_schema`, `schema_as_string`, and 7 controlled-vocabulary metadata enumerations |
| `brimfile.subtypes.get_subtype`, `brimfile.subtypes.single_point_VIPA.*` | Subtype inspection and SinglePoint_VIPA raw 2-D frame & spectral-line I/O |
| `brimfile.fitting_models.*` | `lorentzian`, `dho`, `gaussian`, `voigt`, `get_fit_model` |
| `brimfile.physics.*` | `Brillouin_shift_water`, `Brillouin_width_water`, `refractive_index_water` |
| `brimfile.validation.validate_json` | Validate a Zarr hierarchy JSON descriptor string |

## Examples

See `toolbox/examples/`:
- `example_write_and_read.m` — Creating a dense `.brim.zarr` file, writing metadata and analysis results, reading maps/spectra, validating, and exporting OME-TIFF.
- `example_sparse_and_calibration.m` — Sparse data groups, calibration groups, `SinglePoint_VIPA` raw frames and spectral lines, water physics models, and spectral lineshape functions.
- `example_read_remote.m` — Streaming public sample `.brim.zarr` datasets from public S3 buckets.

## License

LGPL-3.0-or-later. See `toolbox/LICENSE.txt` and `toolbox/THIRD_PARTY_LICENSES.md`.

---

## For Contributors

See [ARCHITECTURE.md](ARCHITECTURE.md) for a detailed explanation of the hybrid wrapper architecture, design choices, MATLAB ↔ Python marshaling rules, and instructions for extending the toolbox.

### Hybrid Code Generation & API Parity
Enums, simple pass-through submodules (`+physics`, `+fitting_models`, `+metadata`, `+validation`, `+subtypes`), `toolbox/resources/functionSignatures.json`, and `buildUtilities/toolboxSpecification.m` are auto-generated from `src/brimfile`:

```bash
python scripts/generate_matlab_wrappers.py          # regenerate
python scripts/generate_matlab_wrappers.py --check  # verify freshness + full API parity
```

### Running Checks, Tests, and Packaging

From `MATLAB/brimfile`:

```matlab
buildtool check
buildtool test
buildtool package
```
