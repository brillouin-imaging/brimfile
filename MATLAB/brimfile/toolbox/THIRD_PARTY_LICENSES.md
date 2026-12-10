# Licenses and Third-Party Software Notices

## brimfile (MATLAB Toolbox & Python Package)

- **License**: GNU Lesser General Public License v3.0 or later (`LGPL-3.0-or-later`)
- **Full license text**: [LICENSE.txt](LICENSE.txt) (shipped with this toolbox)
- **Repository license**: https://github.com/brillouin-imaging/brimfile/blob/main/LICENSE.toml
- **Official GNU text**: https://www.gnu.org/licenses/lgpl-3.0.html

---

## Automatic Python Environment Setup

On first use (or when running `brimfile.setup()`), if `brimfile` is not already available in your active MATLAB Python environment, this toolbox:

1. Uses **Astral `uv`** (downloading the standalone `uv` binary into `fullfile(prefdir, "brimfile", "bin")` if `uv` is not already installed on your system `PATH`).
2. Creates a new isolated Python virtual environment under `fullfile(prefdir, "brimfile", "venv")` using a `uv`-managed standalone CPython build (Python 3.11 on MATLAB R2023b–R2024a; Python 3.12 on MATLAB R2024b and later) and installs `brimfile[remote-store,export-tiff]`.
3. If `uv` cannot be downloaded or executed (e.g., offline or restricted network), falls back to creating a virtual environment from an existing local Python 3.11+ installation using `venv` and `pip`.

You can opt out of automatic setup at any time by pointing to an existing Python environment (`brimfile.setup(PythonPath="/path/to/python")`), or remove all managed files with `brimfile.setup(Uninstall=true)`.

---

## Third-Party Software & Dependency Licenses

| Component | Purpose | License | License Link(s) |
| :--- | :--- | :--- | :--- |
| **Astral `uv`** | Python & package manager downloaded if not present on `PATH` | Dual-licensed MIT / Apache-2.0 | https://github.com/astral-sh/uv/blob/main/LICENSE-MIT <br> https://github.com/astral-sh/uv/blob/main/LICENSE-APACHE |
| **CPython / `python-build-standalone`** | Standalone Python runtime downloaded by `uv` for the isolated venv | PSF-2.0 (CPython) / MPL-2.0 (build scripts) | https://docs.python.org/3/license.html <br> https://github.com/astral-sh/python-build-standalone/blob/main/LICENSE |
| **`zarr`** | Zarr v3 storage backend for `.brim.zarr` files | MIT | https://github.com/zarr-developers/zarr-python/blob/main/LICENSE.txt |
| **`numpy`** | Numerical array backend | BSD-3-Clause | https://github.com/numpy/numpy/blob/main/LICENSE.txt |
| **`s3fs`** | Remote S3/HTTP store support (`remote-store` extra) | BSD-3-Clause | https://github.com/fsspec/s3fs/blob/main/LICENSE.txt |
| **`tifffile`** | TIFF export support (`export-tiff` extra) | BSD-3-Clause | https://github.com/cgohlke/tifffile/blob/master/LICENSE |
