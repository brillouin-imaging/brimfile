function add_analysis_results_spectral_line(analysis_results, spectral_line, options)
%add_analysis_results_spectral_line - Store VIPA spectral line on AnalysisResults
%   add_analysis_results_spectral_line(analysis_results,spectral_line)
%   writes Spectral_line coordinates (last axis of length 4:
%   [y_start, x_start, y_end, x_end]) to analysis_results (a
%   brimfile.AnalysisResults) and registers the Spectral_line subtype
%   feature.
%
%   add_analysis_results_spectral_line(...,Name=VALUE) specifies:
%       linewidth   - Optional numeric linewidth attribute (default: []).
%       compression - brimfile.Compression options (default:
%                     brimfile.Compression()).
%
%   See also add_calibration_spectral_line, get_raw_spectrum_in_image,
%   add_rawdata, brimfile.AnalysisResults

arguments
    analysis_results (1,1) brimfile.AnalysisResults
    spectral_line {mustBeNumeric, mustBeReal}
    options.linewidth = []
    options.compression (1,1) brimfile.Compression = brimfile.Compression()
end

pyMod = brimfile.internal.py_module_attr("brimfile.subtypes.single_point_VIPA");
pySL = brimfile.internal.mat2py_array(spectral_line, Squeeze1D=true);

if isempty(options.linewidth) || isa(options.linewidth, "py.NoneType")
    pyLW = py.None;
else
    mustBeNumeric(options.linewidth);
    mustBeScalarOrEmpty(options.linewidth);
    mustBeReal(options.linewidth);
    mustBeFinite(options.linewidth);
    pyLW = py.float(double(options.linewidth));
end

pyMod.add_analysis_results_spectral_line(analysis_results.PyObject, pySL, ...
    linewidth=pyLW, compression=options.compression.to_python());
end
