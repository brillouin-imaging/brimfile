%% Write, Read, Validate, and Export a Dense .brim.zarr File
% This example demonstrates creating a dense 4-D Brillouin dataset, adding
% metadata and analysis results, reading back maps and pixel spectra using
% 0-based coordinates, validating the file, and exporting an OME-TIFF image.

tmpDir = string(tempname);
mkdir(tmpDir);
cleanupDir = onCleanup(@() rmdir(tmpDir, "s"));
filePath = string(fullfile(tmpDir, "dense_example.brim.zarr"));

%% Create Synthetic 4-D Spectral Data (z, y, x, frequency)
[nz, ny, nx] = deal(2, 4, 5);
freqGHz = linspace(6.0, 9.0, 61);
shiftMap = 7.4 + 0.2 * rand(nz, ny, nx);
widthMap = 0.4 * ones(nz, ny, nx);

psd = zeros(nz, ny, nx, numel(freqGHz));
for iz = 1:nz
    for iy = 1:ny
        for ix = 1:nx
            psd(iz, iy, ix, :) = brimfile.fitting_models.lorentzian( ...
                freqGHz, shiftMap(iz, iy, ix), widthMap(iz, iy, ix), 1.0, 0.0);
        end
    end
end

%% Write the .brim.zarr File
f = brimfile.File.create(filePath, brimfile.StoreType.ZARR);
d = f.create_data_group(psd, freqGHz, [2.0, 0.5, 0.5], ...
    name="cell_scan", compression=brimfile.Compression(brimfile.Compression.ZSTD, 3));

md = d.get_metadata();
md.add(brimfile.MetadataType.Experiment, struct( ...
    Temperature=brimfile.MetadataItem(22.0, "C"), ...
    Sample="Synthetic cell"));
md.add(brimfile.MetadataType.Optics, struct( ...
    Wavelength=brimfile.MetadataItem(660, "nm"), ...
    Immersion_medium=brimfile.metadata.ImmersionMedium.water));

fitData = struct( ...
    shift=shiftMap, shift_units="GHz", ...
    width=widthMap, width_units="GHz");
d.create_analysis_results_group(fitData, fitData, ...
    name="lorentzian_fit", fit_model=brimfile.FitModel.Lorentzian);
f.close();

%% Read Back, Validate, and Export OME-TIFF
fRead = brimfile.File(filePath);
cleanupFile = onCleanup(@() fRead.close());

errs = fRead.validate();
fprintf("Validation issues found: %d\n", numel(errs));

dRead = fRead.get_data(0);
ar = dRead.get_analysis_results(0);

[img, pxSize] = ar.get_image(brimfile.Quantity.Shift, brimfile.PeakType.average);
fprintf("Shift map size: %s, dx = %.2f %s\n", ...
    mat2str(size(img)), pxSize(3).value, pxSize(3).units);

% 0-based coordinate [z=0, y=1, x=2] matches MATLAB img(1, 2, 3)
pxVal = ar.get_quantity_at_pixel([0, 1, 2], brimfile.Quantity.Shift, brimfile.PeakType.average);
fprintf("Shift at 0-based [0, 1, 2]: %.4f GHz\n", pxVal);

tifPath = ar.save_image_to_OMETiff( ...
    brimfile.Quantity.Shift, brimfile.PeakType.average, ...
    filename=fullfile(tmpDir, "shift_map"));
fprintf("Exported OME-TIFF: %s\n", tifPath);
