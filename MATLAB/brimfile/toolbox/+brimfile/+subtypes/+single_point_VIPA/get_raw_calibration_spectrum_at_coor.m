function [raw_spectrum, spectral_line, linewidth] = get_raw_calibration_spectrum_at_coor(calibration_group, coor, m)
%get_raw_calibration_spectrum_at_coor - Retrieve raw VIPA calibration frame
%   raw_spectrum = get_raw_calibration_spectrum_at_coor(calibration_group,COOR)
%   retrieves the raw calibration frame for material 0 from
%   calibration_group (a brimfile.Calibration) at 0-based spatial
%   coordinates COOR = [z, y, x].
%
%   raw_spectrum = get_raw_calibration_spectrum_at_coor(calibration_group,COOR,M)
%   selects 0-based calibration material index M (default: 0).
%
%   [raw_spectrum,spectral_line] = get_raw_calibration_spectrum_at_coor(...)
%   also returns spectral_line as a 4-element vector (or [] if unavailable).
%
%   [raw_spectrum,spectral_line,LINEWIDTH] = get_raw_calibration_spectrum_at_coor(...)
%   also returns the numeric LINEWIDTH attribute (or [] if unavailable).
%
%   See also add_rawdata_calibration, add_calibration_spectral_line,
%   get_raw_spectrum_in_image, brimfile.Calibration

arguments
    calibration_group (1,1) brimfile.Calibration
    coor
    m (1,1) {mustBeNumeric, mustBeInteger, mustBeNonnegative, mustBeReal} = 0
end

pyMod = brimfile.internal.py_module_attr("brimfile.subtypes.single_point_VIPA");
pyCoor = brimfile.internal.to_int_tuple(coor, 3);
res = pyMod.get_raw_calibration_spectrum_at_coor( ...
    calibration_group.PyObject, pyCoor, py.int(int64(m)));
raw_spectrum = brimfile.internal.py2mat_value(py.numpy.asarray(res{1}));
spectral_line = brimfile.internal.py2mat_value(res{2});
linewidth = brimfile.internal.py2mat_value(res{3});
end
