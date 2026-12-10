%% Example: Reading a remote .brim.zarr file with the brimfile MATLAB toolbox
% Make sure the toolbox is installed (or MATLAB/brimfile/toolbox is on the path).
% On first run, brimfile automatically configures an isolated Python virtual
% environment using uv (or falls back to a local Python 3.11+ venv).

filename = "https://s3.embl.de/brim-example-files/drosophila_LSBM.brim.zarr";
f = brimfile.File(filename);
cleanupFile = onCleanup(@() f.close());

f.list_data_groups();
f.is_read_only();

d = f.get_data();
spectrum = d.get_spectrum_in_image([0, 0, 0]);
spectra = d.get_PSD_as_spatial_map();

md = d.get_metadata();
md_list = md.all_to_dict();

ar_list = d.list_AnalysisResults();
ar = d.get_analysis_results();

Quantity = brimfile.const().AnalysisResults.Quantity;
img = ar.get_image(Quantity.Shift);
ar.get_quantity_at_pixel([0, 0, 0], Quantity.Shift);

ar.get_name();
ar.get_units(Quantity.Shift);

ar.list_existing_peak_types();
ar.fit_model();
