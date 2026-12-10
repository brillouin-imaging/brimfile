function [raw_spectrum, spectral_line, linewidth] = get_raw_spectrum_in_image(data_group, coor, options)
%get_raw_spectrum_in_image - Retrieve raw VIPA frame at 0-based [z, y, x]
%   raw_spectrum = get_raw_spectrum_in_image(data_group,COOR) retrieves the
%   raw 2-D (or replicate-stacked) spectrum frame from data_group (a
%   brimfile.Data) at 0-based spatial coordinates COOR = [z, y, x].
%
%   [raw_spectrum,spectral_line] = get_raw_spectrum_in_image(data_group,COOR)
%   also returns spectral_line as a 4-element vector [y0, x0, y1, x1] (or
%   [] if unavailable).
%
%   [raw_spectrum,spectral_line,LINEWIDTH] = get_raw_spectrum_in_image(data_group,COOR)
%   also returns the numeric LINEWIDTH attribute (or [] if unavailable).
%
%   [...] = get_raw_spectrum_in_image(...,analysis_results=AR) resolves the
%   spectral line from AR (a brimfile.AnalysisResults) instead of falling
%   back to the Calibration group.
%
%   See also add_rawdata, add_analysis_results_spectral_line,
%   get_raw_calibration_spectrum_at_coor, brimfile.Data

arguments
    data_group (1,1) brimfile.Data
    coor
    options.analysis_results = []
end

pyMod = brimfile.internal.py_module_attr("brimfile.subtypes.single_point_VIPA");
pyCoor = brimfile.internal.to_int_tuple(coor, 3);

if isempty(options.analysis_results) || isa(options.analysis_results, "py.NoneType")
    pyAr = py.None;
elseif isa(options.analysis_results, "brimfile.AnalysisResults")
    pyAr = options.analysis_results.PyObject;
else
    error("brimfile:InvalidAnalysisResults", ...
        "analysis_results must be a brimfile.AnalysisResults object or [].");
end

res = pyMod.get_raw_spectrum_in_image( ...
    data_group.PyObject, pyCoor, analysis_results=pyAr);
raw_spectrum = brimfile.internal.py2mat_value(py.numpy.asarray(res{1}));
spectral_line = brimfile.internal.py2mat_value(res{2});
linewidth = brimfile.internal.py2mat_value(res{3});
end
