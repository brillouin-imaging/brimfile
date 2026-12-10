function add_calibration_spectral_line(calibration_group, spectral_line, options)
%add_calibration_spectral_line - Store VIPA spectral line on Calibration
%   add_calibration_spectral_line(calibration_group,spectral_line) writes
%   Spectral_line coordinates (last axis length 4:
%   [y_start, x_start, y_end, x_end]) for calibration spectra in
%   calibration_group (a brimfile.Calibration). Pass a numeric array for a
%   single material, or a MATLAB dictionary mapping 0-based integer
%   material indices to arrays (or a py.dict) for multiple materials.
%
%   add_calibration_spectral_line(...,Name=VALUE) specifies:
%       linewidth   - Optional numeric linewidth attribute (default: []).
%       compression - brimfile.Compression options (default:
%                     brimfile.Compression()).
%
%   See also add_rawdata_calibration, get_raw_calibration_spectrum_at_coor,
%   add_analysis_results_spectral_line, brimfile.Calibration

arguments
    calibration_group (1,1) brimfile.Calibration
    spectral_line
    options.linewidth = []
    options.compression (1,1) brimfile.Compression = brimfile.Compression()
end

pyMod = brimfile.internal.py_module_attr("brimfile.subtypes.single_point_VIPA");
pySL = brimfile.internal.convert_int_array_map(spectral_line, Squeeze1D=true);

if isempty(options.linewidth) || isa(options.linewidth, "py.NoneType")
    pyLW = py.None;
else
    mustBeNumeric(options.linewidth);
    mustBeScalarOrEmpty(options.linewidth);
    mustBeReal(options.linewidth);
    mustBeFinite(options.linewidth);
    pyLW = py.float(double(options.linewidth));
end

pyMod.add_calibration_spectral_line(calibration_group.PyObject, pySL, ...
    linewidth=pyLW, compression=options.compression.to_python());
end
