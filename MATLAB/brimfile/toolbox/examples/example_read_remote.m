%% Reading Remote .brim.zarr Sample Datasets Over HTTPS (EBI S3 Bucket)
% Make sure the brimfile toolbox is installed (or MATLAB/brimfile/toolbox
% is on the path). On first run, brimfile automatically configures an
% isolated Python virtual environment including s3fs for remote HTTPS/S3
% access.

sampleUrls = dictionary( ...
    ["Drosophila - LSBM", "Zebrafish eye - confocal", "Zebrafish ECM - SBS", "Oil beads - FTBM"], ...
    [ ...
        "https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD3424/drosophila_LSBM.brim.zarr", ...
        "https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD3424/zebrafish_eye_confocal.brim.zarr", ...
        "https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD3424/zebrafish_ECM_SBS.brim.zarr", ...
        "https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD3424/oil_beads_FTBM.brim.zarr" ...
    ]);

% Change selectedSample to any key in sampleUrls above
selectedSample = "Drosophila - LSBM";
f = brimfile.File(sampleUrls(selectedSample));
cleanupFile = onCleanup(@() f.close());

groups = f.list_data_groups(retrieve_custom_name=true);
disp(groups)
fprintf("Dataset: %s | Read-only: %d | Subtype: %s\n", ...
    selectedSample, f.is_read_only(), string(f.subtype));

d = f.get_data(0);
md = d.get_metadata();
allMd = md.all_to_dict();
disp(allMd.Optics)

arList = d.list_AnalysisResults(retrieve_custom_name=true);
disp(arList)
ar = d.get_analysis_results(0);

[img, pxSize] = ar.get_image(brimfile.Quantity.Shift, brimfile.PeakType.average);
shiftUnits = ar.get_units(brimfile.Quantity.Shift);
volSize = size(img, 1:3);
midCoord = floor(volSize / 2);
fprintf("Analysis '%s' (%s): shift image size %s (%s)\n", ...
    ar.get_name(), string(ar.fit_model), mat2str(volSize), shiftUnits);
disp(pxSize)

% Retrieve the spectrum at the central 0-based voxel [z, y, x]
[psd, freq, ~, freqUnits] = d.get_spectrum_in_image(midCoord);
fprintf("Pixel %s spectrum length: %d (%s)\n", ...
    mat2str(midCoord), numel(psd), freqUnits);
