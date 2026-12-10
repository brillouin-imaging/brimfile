%[text] # Getting Started with brimfile for MATLAB
%[text] **brimfile** is a MATLAB wrapper around the Python [`brimfile`](https://pypi.org/project/brimfile/) package for reading and writing Brillouin microscopy (`.brim.zarr`) files containing spectral data, analysis results, and metadata.
%[text] Explore the [full brimfile documentation](https://brillouin-imaging.github.io/brimfile/) or the [GitHub repository](https://github.com/brillouin-imaging/brimfile) for detailed API references and file format specifications.
%[text:tableOfContents]{"heading":"Contents"}
%%
%[text] ## Requirements and Compatibility
%[text:table]
%[text] | Requirement | Supported |
%[text] | --- | --- |
%[text] | MATLAB Release | R2023b and later (required for Python 3.11+ support) |
%[text] | Platforms | Windows (64-bit), macOS (Apple Silicon and Intel), Linux (64-bit), MATLAB Online |
%[text] | Python Environment | Managed automatically via Astral `uv` (or local Python 3.11+ fallback) |
%[text:table]
%%
%[text] ## Automatic Python Environment Setup
%[text] On first use (or when calling `brimfile.setup()`), if `brimfile` is not already available in your active MATLAB Python environment, a confirmation dialog displays the planned actions and clickable license links before downloading or creating anything. Once confirmed, `brimfile` performs the following steps:
%[text] 1. Uses **Astral `uv`** (downloading the standalone `uv` binary into `fullfile(prefdir, "brimfile", "bin")` if `uv` is not already on your system `PATH`).
%[text] 2. Creates a new isolated Python virtual environment under `fullfile(prefdir, "brimfile", "venv")` (Python 3.11 on R2023b–R2024a; Python 3.12 on R2024b and later) and installs `brimfile[remote-store,export-tiff]`.
%[text] 3. Configures MATLAB's `pyenv` in `OutOfProcess` mode pointing to the new virtual environment.
%[text] 4. If `uv` cannot be downloaded (for example behind a restricted firewall), automatically falls back to creating a virtual environment from an existing local Python 3.11+ installation using `venv` and `pip`. \
%[text] Run the section below to configure the Python environment explicitly (this also runs automatically the first time you call `brimfile.File`):
envInfo = brimfile.setup();
disp(envInfo)
%%
%[text] ## Quickstart: Creating and Reading a `.brim.zarr` File
%[text] This self-contained example creates a small synthetic Brillouin dataset in a temporary folder, then opens it using the `brimfile.File` wrapper. For your own data, replace `samplePath` with the path (or remote HTTPS/S3 URL) of your `.brim.zarr` file.
sampleDir = string(tempname);
mkdir(sampleDir);
samplePath = string(fullfile(sampleDir, "demo.brim.zarr"));
% Generate a 2D synthetic Brillouin shift map and Lorentzian spectra
[nx, ny, nz] = deal(12, 10, 1);
freqAxis = linspace(6.0, 9.0, 121);
[xg, yg] = meshgrid(linspace(-1, 1, nx), linspace(-1, 1, ny));
shiftTrue = 7.5 + 0.6 * exp(-(xg.^2 + yg.^2) / 0.5);
widthTrue = 0.4 * ones(ny, nx);
psdData = zeros(nz, ny, nx, numel(freqAxis));
for iy = 1:ny
    for ix = 1:nx
        psdData(1, iy, ix, :) = 1 ./ (1 + ((freqAxis - shiftTrue(iy, ix)) ./ (widthTrue(iy, ix) / 2)).^2);
    end
end
% Save to a .brim.zarr file
brim = brimfile.init();
pyFile = brim.File.create(samplePath);
pyData = pyFile.create_data_group(py.numpy.array(psdData), py.numpy.array(freqAxis), ...
    py.tuple({1.0, 0.5, 0.5}), name="example_scan");
mdWriter = brimfile.Metadata(pyData.get_metadata());
mdWriter.add(brim.Metadata.Type.Experiment, py.dict(Temperature=brim.Metadata.Item(22.0, "C")));
resDict = py.dict( ...
    shift=py.numpy.array(reshape(shiftTrue, [nz, ny, nx])), shift_units="GHz", ...
    width=py.numpy.array(reshape(widthTrue, [nz, ny, nx])), width_units="GHz");
pyData.create_analysis_results_group(resDict, resDict, name="lorentzian_fit", ...
    fit_model=brim.Data.AnalysisResults.FitModel.Lorentzian);
pyFile.close();
%%
%[text] ## Reading Metadata, Analysis Results, and Spectra
%[text] Open the `.brim.zarr` file with `brimfile.File`, inspect its groups and metadata, and visualize the Brillouin shift map alongside a single-pixel spectrum.
f = brimfile.File(samplePath);
dataGroups = f.list_data_groups();
disp(dataGroups)
d = f.get_data();
md = d.get_metadata().all_to_dict();
disp(md.Experiment)
ar = d.get_analysis_results();
Quantity = brimfile.const().AnalysisResults.Quantity;
[shiftMap, pxSize] = ar.get_image(Quantity.Shift);
shiftUnits = ar.get_units(Quantity.Shift);
[psd, freq, ~, freqUnits] = d.get_spectrum_in_image([0, 5, 6]);
f.close();
rmdir(sampleDir, "s");
tiledlayout(1, 2)
nexttile
imagesc(squeeze(shiftMap))
axis image
colorbar
title("Brillouin Shift (" + string(shiftUnits) + ")")
xlabel("X pixel")
ylabel("Y pixel")
nexttile
plot(freq, psd, LineWidth=1.5)
grid on
xlabel("Frequency (" + string(freqUnits) + ")")
ylabel("PSD (a.u.)")
title("Spectrum at Pixel (0, 5, 6)")
disp(pxSize)
%%
%[text] ## Customizing or Removing the Python Environment
%[text] You can customize how `brimfile` manages Python using optional name-value arguments to `brimfile.setup`:
%[text] - **Use an existing Python environment**: `brimfile.setup(PythonPath="/path/to/your/venv/bin/python")`
%[text] - **Skip the confirmation dialog in scripts**: `brimfile.setup(AutoApprove=true)`
%[text] - **Use local Python `venv` and `pip` instead of `uv`**: `brimfile.setup(UseUv=false)`
%[text] - **Recreate the managed environment from scratch**: `brimfile.setup(Reinstall=true)`
%[text] - **Remove the managed environment and downloaded `uv`**: `brimfile.setup(Uninstall=true)` \
%%
%[text] ## Licenses and Third-Party Software
%[text] Full license documents are bundled with this toolbox in `LICENSE.txt` and `THIRD_PARTY_LICENSES.md`.
%[text:table]
%[text] | Component | License | License Link |
%[text] | --- | --- | --- |
%[text] | **brimfile** | LGPL-3.0-or-later | [LICENSE.toml](https://github.com/brillouin-imaging/brimfile/blob/main/LICENSE.toml) / [GNU LGPL v3.0](https://www.gnu.org/licenses/lgpl-3.0.html) |
%[text] | **Astral `uv`** | MIT / Apache-2.0 | [LICENSE-MIT](https://github.com/astral-sh/uv/blob/main/LICENSE-MIT) / [LICENSE-APACHE](https://github.com/astral-sh/uv/blob/main/LICENSE-APACHE) |
%[text] | **CPython / `python-build-standalone`** | PSF-2.0 / MPL-2.0 | [Python License](https://docs.python.org/3/license.html) / [Build Scripts License](https://github.com/astral-sh/python-build-standalone/blob/main/LICENSE) |
%[text] | **`zarr`** | MIT | [zarr LICENSE](https://github.com/zarr-developers/zarr-python/blob/main/LICENSE.txt) |
%[text] | **`numpy`** | BSD-3-Clause | [numpy LICENSE](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
%[text] | **`s3fs`** | BSD-3-Clause | [s3fs LICENSE](https://github.com/fsspec/s3fs/blob/main/LICENSE.txt) |
%[text] | **`tifffile`** | BSD-3-Clause | [tifffile LICENSE](https://github.com/cgohlke/tifffile/blob/master/LICENSE) |
%[text:table]

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"inline"}
%---
