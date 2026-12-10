<div align="center">
    <img src="https://raw.githubusercontent.com/brillouin-imaging/brimfile/refs/heads/main//brimfile_logo.png"/>
</div>

# brimfile package

[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://brillouin-imaging.github.io/brimfile/brimfile.html)

## What is it?

*brimfile* is a package to read and write to brim (**Br**illouin **im**aging) files, containing spectral data and metadata from Brillouin microscopy.

The detailed specs of the brim file format can be found [here](https://github.com/brillouin-imaging/Brillouin-standard-file/blob/main/docs/brim_file_specs.md).

## How to install it

We recommend installing *brimfile* in a [virtual environment](https://docs.python.org/3/library/venv.html).

After activating the environment, *brimfile* can be installed from PyPI using `pip`:
```bash
pip install brimfile
```

## How to use it

The full documentation of the package can be found [here](https://brillouin-imaging.github.io/brimfile/).

To quickly start reading an existing .brim file, the following code shows how to:
- open a .brim file 
- get an image for the Brillouin shift 
- get the spectrum at a specific pixel
- get the metadata.

```Python
from brimfile import File, Data, Metadata, AnalysisResults
Quantity = AnalysisResults.Quantity
PeakType = AnalysisResults.PeakType

filename = 'path/to/your/file.brim.zarr' 
f = File(filename)

# get the first data group in the file
d = f.get_data()

# get the first analysis results in the data group
ar = d.get_analysis_results()

# get the image for the shift
img, px_size = ar.get_image(Quantity.Shift, PeakType.average)

# get the spectrum at the pixel (pz,py,px)
(pz,py,px) = (0,0,0)
PSD, frequency, PSD_units, frequency_units = d.get_spectrum_in_image((pz,py,px))

# get the metadata 
md = d.get_metadata()
all_metadata = md.all_to_dict()

# close the file
f.close()
```
More examples could be found in the [examples folder](examples)

## Matlab support

You can download the [Matlab toolbox](https://github.com/brillouin-imaging/brimfile/releases/tag/matlab_toolbox_main) (`.mltbx`), which is a wrapper around the Python `brimfile` package, so you can refer to the [same documentation](https://brillouin-imaging.github.io/brimfile/). Installation is restricted to **MATLAB R2023b and later** (required for Python 3.11+ support) across Windows, macOS (Apple Silicon & Intel), Linux, and MATLAB Online.

On first use (or when calling `brimfile.setup()`), if `brimfile` is not already available in your active MATLAB Python environment, a confirmation dialog explains the setup steps and links all licenses before downloading or creating anything. Once confirmed, the toolbox uses [Astral `uv`](https://github.com/astral-sh/uv) (downloading `uv` into MATLAB's `prefdir` if not already on `PATH`) to create a new isolated Python virtual environment containing `brimfile` and its dependencies, and configures MATLAB's `pyenv` in `OutOfProcess` mode. If `uv` cannot be downloaded (for example behind a restricted firewall), it automatically falls back to creating a virtual environment from an existing local Python 3.11+ installation via `venv`/`pip`. You can also skip the prompt in scripts (`brimfile.setup(AutoApprove=true)`), point to an existing Python environment (`brimfile.setup(PythonPath="/path/to/python")`), or remove the managed environment (`brimfile.setup(Uninstall=true)`).

Licenses for `brimfile` (LGPL-3.0-or-later), `uv` (MIT / Apache-2.0), standalone CPython (`python-build-standalone`, PSF-2.0 / MPL-2.0), and core Python dependencies are stated in the toolbox installer description and bundled in `LICENSE.txt` and `THIRD_PARTY_LICENSES.md`.

Note that the current version of the Matlab toolbox does not wrap all functions defined in Python `brimfile` yet.