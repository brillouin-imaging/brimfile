function add_rawdata_calibration(calibration_group, rawdata, options)
%add_rawdata_calibration - Add raw SinglePoint_VIPA calibration frames
%   add_rawdata_calibration(calibration_group,RAWDATA) stores raw 2-D
%   calibration frames in calibration_group (a brimfile.Calibration). Pass
%   a numeric array when one calibration material is present, or a MATLAB
%   dictionary mapping 0-based integer material indices to arrays (or a
%   py.dict) when multiple materials are present.
%
%   add_rawdata_calibration(...,compression=COMP) specifies dataset
%   compression using a brimfile.Compression object (default:
%   brimfile.Compression()).
%
%   See also get_raw_calibration_spectrum_at_coor,
%   add_calibration_spectral_line, add_rawdata, brimfile.Calibration

arguments
    calibration_group (1,1) brimfile.Calibration
    rawdata
    options.compression (1,1) brimfile.Compression = brimfile.Compression()
end

pyMod = brimfile.internal.py_module_attr("brimfile.subtypes.single_point_VIPA");
pyRaw = brimfile.internal.convert_int_array_map(rawdata, TargetNdims=3);
pyMod.add_rawdata_calibration(calibration_group.PyObject, pyRaw, ...
    compression=options.compression.to_python());
end
