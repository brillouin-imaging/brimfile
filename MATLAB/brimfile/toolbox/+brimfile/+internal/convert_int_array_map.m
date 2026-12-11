function pyVal = convert_int_array_map(data, options)
%convert_int_array_map - Convert array or int-keyed map for calibration APIs
%   pyVal = convert_int_array_map(DATA) converts a single MATLAB numeric
%   array to a numpy.ndarray, or converts a MATLAB dictionary or cell array
%   mapping 0-based material indices to numeric arrays into a Python
%   dict[int, numpy.ndarray].
%
%   pyVal = convert_int_array_map(DATA,Name=VALUE) forwards array options:
%       TargetNdims - Target NumPy dimensionality (default: NaN).
%       Squeeze1D   - Squeeze 1-D vectors to 1-D NumPy arrays (default: false).
%
%   See also brimfile.subtypes.single_point_VIPA.add_rawdata_calibration

arguments
    data
    options.TargetNdims (1,1) double = NaN
    options.Squeeze1D (1,1) logical = false
end

brimfile.init();

if isa(data, "py.dict") || isa(data, "py.numpy.ndarray")
    pyVal = data;
    return
end

if isnumeric(data) || islogical(data)
    pyVal = brimfile.internal.mat2py_array(data, ...
        TargetNdims=options.TargetNdims, Squeeze1D=options.Squeeze1D);
    return
end

if isa(data, "dictionary")
    pyVal = py.dict();
    kList = keys(data);
    for k = 1:numel(kList)
        key = kList(k);
        if ~(isnumeric(key) && isreal(key) && isfinite(key) && floor(key) == key)
            error("brimfile:InvalidMaterialKey", ...
                "Dictionary keys must be 0-based integer material indices.");
        end
        entry = data(key);
        if iscell(entry) && isscalar(entry)
            entry = entry{1};
        end
        pyArr = brimfile.internal.mat2py_array(entry, ...
            TargetNdims=options.TargetNdims, Squeeze1D=options.Squeeze1D);
        py.operator.setitem(pyVal, py.int(int64(key)), pyArr);
    end
    return
end

error("brimfile:InvalidRawCalibrationInput", ...
    "Expected a numeric array, dictionary(int, cell/array), or py.dict.");
end
