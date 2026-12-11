%% Sparse Data, Calibration Groups, and SinglePoint_VIPA Subtypes
% This example demonstrates creating a sparse data group with a
% Cartesian_visualisation map, attaching a Calibration group, and storing
% SinglePoint_VIPA raw 2-D detector frames and spectral lines.

tmpDir = string(tempname);
mkdir(tmpDir);
cleanupDir = onCleanup(@() rmdir(tmpDir, "s"));
filePath = string(fullfile(tmpDir, "vipa_sparse_example.brim.zarr"));

%% Create Sparse Data Group (0-based spectrum indices; -1 = empty pixel)
nSpectra = 4;
nFreq = 32;
psd = rand(nSpectra, nFreq);
freq = linspace(6.0, 9.0, nFreq);

cv = int32(-ones(1, 2, 3));
cv(1, 1, 1) = 0;
cv(1, 1, 2) = 1;
cv(1, 2, 1) = 2;
cv(1, 2, 3) = 3;

scanning = struct( ...
    Cartesian_visualisation=cv, ...
    Cartesian_visualisation_pixel=[NaN, 0.5, 0.5], ...
    Cartesian_visualisation_pixel_unit="um");

f = brimfile.File.create(filePath);
d = f.create_data_group_sparse(psd, freq, scanning, name="sparse_vipa");

%% Add Calibration Group (Two Materials: 0 = Water, 1 = Methanol)
calWater = struct(spectra=rand(2, nFreq), shift=7.5, shift_units="GHz");
calMeth = struct(spectra=rand(2, nFreq), shift=5.6, shift_units="GHz");
calIdx = int32([0, 0, 1, 1]);

cal = d.create_calibration_group( ...
    index=calIdx, ...
    calibration_data=[calWater, calMeth], ...
    attributes=struct(Temperature=brimfile.MetadataItem(22.0, "C")));

%% Add SinglePoint_VIPA Raw Frames and Calibration Spectral Lines
rawFrames = rand(nSpectra, 16, 16);
brimfile.subtypes.single_point_VIPA.add_rawdata(d, rawFrames);

rawCalMap = dictionary(0, {rand(2, 16, 16)}, 1, {rand(2, 16, 16)});
brimfile.subtypes.single_point_VIPA.add_rawdata_calibration(cal, rawCalMap);

slMap = dictionary(0, {[1, 2, 14, 15]}, 1, {[2, 1, 15, 14]});
brimfile.subtypes.single_point_VIPA.add_calibration_spectral_line( ...
    cal, slMap, linewidth=2.5);

f.close();

%% Read Back Subtype, Calibration, and Raw Frames
fRead = brimfile.File(filePath);
cleanupFile = onCleanup(@() fRead.close());

fprintf("Detected subtype: %s\n", string(fRead.subtype));
dRead = fRead.get_data(0);
calRead = dRead.get_calibration();
fprintf("Calibration materials (0-based): %s\n", mat2str(calRead.list_calibration_materials()));

[calSpec, calShift] = calRead.get_spectrum_at_coor([0, 0, 0], 0);
fprintf("Calibration spectrum length: %d, shift = %.2f %s\n", ...
    numel(calSpec), calShift.value, calShift.units);

[rawFrame, specLine, lw] = brimfile.subtypes.single_point_VIPA.get_raw_spectrum_in_image( ...
    dRead, [0, 0, 0]);
fprintf("Raw frame size: %s, spectral line: %s, linewidth: %.1f\n", ...
    mat2str(size(rawFrame)), mat2str(specLine), lw);
