%[text] # Getting Started with brimfile for MATLAB
%[text] **brimfile** is a MATLAB wrapper around the Python [`brimfile`](https://pypi.org/project/brimfile/) package for reading, writing, validating, and exporting Brillouin microscopy (`.brim.zarr`) files containing spectral data, calibration data, analysis results, and metadata.
%[text] All group indices, peak indices, material indices, and spatial coordinates `[z, y, x]` use **0-based indexing** to match the brim file specification and Python `brimfile`. Explore the [full brimfile documentation](https://brillouin-imaging.github.io/brimfile/) or the [GitHub repository](https://github.com/brillouin-imaging/brimfile) for detailed specifications.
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
%[text] On first use (or when calling `brimfile.setup()`), if `brimfile` is not already available in your active MATLAB Python environment, a confirmation dialog displays the planned actions and clickable license links before downloading or creating anything. Once confirmed, `brimfile` configures an isolated Python virtual environment in `OutOfProcess` mode:
envInfo = brimfile.setup();
disp(envInfo)
%%
%[text] ## Quickstart: Creating and Writing a `.brim.zarr` File
%[text] This self-contained example creates a synthetic 2-D Brillouin dataset using native MATLAB `brimfile.*` classes and enumerations (no direct `py.*` calls required), then opens and visualizes it.
sampleDir = string(tempname);
mkdir(sampleDir);
samplePath = string(fullfile(sampleDir, "demo.brim.zarr"));

% Generate a 2-D synthetic Brillouin shift map and Lorentzian spectra
[nz, ny, nx] = deal(1, 10, 12);
freqAxis = linspace(6.0, 9.0, 121);
[xg, yg] = meshgrid(linspace(-1, 1, nx), linspace(-1, 1, ny));
shiftTrue = reshape(7.5 + 0.6 * exp(-(xg.^2 + yg.^2) / 0.5), [nz, ny, nx]);
widthTrue = 0.4 * ones(nz, ny, nx);
psdData = zeros(nz, ny, nx, numel(freqAxis));
for iy = 1:ny
    for ix = 1:nx
        psdData(1, iy, ix, :) = brimfile.fitting_models.lorentzian( ...
            freqAxis, shiftTrue(1, iy, ix), widthTrue(1, iy, ix), 1.0, 0.0);
    end
end

% Create the .brim.zarr file and add data, metadata, and analysis results
fOut = brimfile.File.create(samplePath);
dOut = fOut.create_data_group(psdData, freqAxis, [1.0, 0.5, 0.5], name="example_scan");

mdOut = dOut.get_metadata();
mdOut.add(brimfile.MetadataType.Experiment, struct( ...
    Datetime=datetime("now"), ...
    Temperature=brimfile.MetadataItem(22.0, "C")));
mdOut.add(brimfile.MetadataType.Optics, struct( ...
    Wavelength=brimfile.MetadataItem(660, "nm"), ...
    Immersion_medium=brimfile.metadata.ImmersionMedium.water));

fitStruct = struct( ...
    shift=shiftTrue, shift_units="GHz", ...
    width=widthTrue, width_units="GHz");
dOut.create_analysis_results_group(fitStruct, fitStruct, ...
    name="lorentzian_fit", fit_model=brimfile.FitModel.Lorentzian);
fOut.close();
%%
%[text] ## Reading Metadata, Analysis Results, and Spectra
%[text] Open the `.brim.zarr` file with `brimfile.File`, inspect its groups and metadata, and plot the Brillouin shift map alongside a single-pixel spectrum (using 0-based coordinates `[0, 5, 6]`).
f = brimfile.File(samplePath);
dataGroups = f.list_data_groups(retrieve_custom_name=true);
disp(dataGroups)

d = f.get_data(0);
md = d.get_metadata();
tempItem = md.get("Experiment.Temperature");
fprintf("Temperature: %.1f %s\n", tempItem.value, tempItem.units);

ar = d.get_analysis_results(0);
[shiftMap, pxSize] = ar.get_image(brimfile.Quantity.Shift, brimfile.PeakType.average);
shiftUnits = ar.get_units(brimfile.Quantity.Shift, brimfile.PeakType.AntiStokes);
[psd, freq, ~, freqUnits] = d.get_spectrum_in_image([0, 5, 6]);
f.close();
rmdir(sampleDir, "s");

tiledlayout(1, 2)
nexttile
imagesc(squeeze(shiftMap))
axis image
colorbar
title("Brillouin Shift (" + shiftUnits + ")")
xlabel("X pixel")
ylabel("Y pixel")

nexttile
plot(freq, psd, LineWidth=1.5)
grid on
xlabel("Frequency (" + freqUnits + ")")
ylabel("PSD (a.u.)")
title("Spectrum at 0-based Pixel (0, 5, 6)")
disp(pxSize)
%%
%[text] ## Reading Remote Sample Datasets from S3
%[text] You can open public `.brim.zarr` files directly over HTTPS without downloading the entire archive first — only the requested Zarr chunks are streamed. Four sample Brillouin microscopy datasets are available in the EBI BioImage Archive S3 bucket (`S-BIAD3424`):
%[text:table]
%[text] | Dataset | S3 URL |
%[text] | --- | --- |
%[text] | Drosophila - LSBM | `https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD3424/drosophila_LSBM.brim.zarr` |
%[text] | Zebrafish eye - confocal | `https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD3424/zebrafish_eye_confocal.brim.zarr` |
%[text] | Zebrafish ECM - SBS | `https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD3424/zebrafish_ECM_SBS.brim.zarr` |
%[text] | Oil beads - FTBM | `https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD3424/oil_beads_FTBM.brim.zarr` |
%[text:table]
%[text] Remote files open in read-only mode (`fRemote.is_read_only()` returns `true`) using `s3fs`, which `brimfile.setup()` installs automatically. Change `selectedSample` below to any of the four dataset names in `sampleUrls` to inspect its data groups, metadata, central Z-slice Brillouin shift map, and a single-pixel spectrum (passing 0-based `[z, y, x]` coordinates to `get_spectrum_in_image`).
sampleUrls = dictionary( ...
    ["Drosophila - LSBM", "Zebrafish eye - confocal", "Zebrafish ECM - SBS", "Oil beads - FTBM"], ...
    [ ...
        "https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD3424/drosophila_LSBM.brim.zarr", ...
        "https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD3424/zebrafish_eye_confocal.brim.zarr", ...
        "https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD3424/zebrafish_ECM_SBS.brim.zarr", ...
        "https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD3424/oil_beads_FTBM.brim.zarr" ...
    ]);
% Select any of the four datasets above to open directly over HTTPS
selectedSample = "Drosophila - LSBM";
fRemote = brimfile.File(sampleUrls(selectedSample));
remoteGroups = fRemote.list_data_groups(retrieve_custom_name=true);
disp(remoteGroups)
dRemote = fRemote.get_data(0);
mdRemote = dRemote.get_metadata();
wavelength = mdRemote.get("Optics.Wavelength");
disp(wavelength)
arRemote = dRemote.get_analysis_results(0);
[remoteShift, remotePxSize] = arRemote.get_image( ...
    brimfile.Quantity.Shift, brimfile.PeakType.average);
remoteShiftUnits = arRemote.get_units(brimfile.Quantity.Shift);
% Select the central 0-based voxel [z, y, x] (works for both 2-D and 3-D datasets)
volSize = size(remoteShift, 1:3);
midCoord = floor(volSize / 2);
shiftSlice = squeeze(remoteShift(midCoord(1) + 1, :, :));
[remotePsd, remoteFreq, ~, remoteFreqUnits] = dRemote.get_spectrum_in_image(midCoord);
fRemote.close();
disp(remotePxSize)
tiledlayout(1, 2)
nexttile
imagesc(shiftSlice, AlphaData=~isnan(shiftSlice))
axis image
colorbar
title(selectedSample + " — Shift (" + remoteShiftUnits + "), z = " + midCoord(1))
xlabel("X pixel")
ylabel("Y pixel")
nexttile
plot(remoteFreq, remotePsd, LineWidth=1.5)
grid on
xlabel("Frequency (" + remoteFreqUnits + ")")
ylabel("PSD (a.u.)")
title("Spectrum at 0-based Pixel [" + join(string(midCoord), ", ") + "]")
%%
%[text] ## Exploring the Metadata Schema and Physics Helpers
%[text] Inspect the brim metadata schema directly in MATLAB or compute reference water Brillouin shifts:
brimfile.metadata.print_schema(false);
waterShiftGHz = brimfile.physics.Brillouin_shift_water(660, 22.0, 180.0);
fprintf("Water Brillouin shift (660 nm, 22 C, 180 deg): %.3f GHz\n", waterShiftGHz);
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
