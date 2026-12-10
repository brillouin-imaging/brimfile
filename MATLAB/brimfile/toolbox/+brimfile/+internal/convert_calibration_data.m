function pyCal = convert_calibration_data(calData)
%convert_calibration_data - Convert calibration entry structs to Python
%   pyCal = convert_calibration_data(calData) converts a MATLAB struct,
%   struct array, or cell array of calibration material structs into the
%   Python dict or list of dicts expected by Data.create_calibration_group.
%
%   See also brimfile.Data, brimfile.Calibration

arguments
    calData
end

brimfile.init();

if isempty(calData) || isa(calData, "py.NoneType")
    pyCal = py.None;
    return
end

if isa(calData, "py.dict") || isa(calData, "py.list") || isa(calData, "py.tuple")
    pyCal = calData;
    return
end

if isstruct(calData)
    if isscalar(calData)
        pyCal = convertSingleCal(calData);
    else
        items = cell(1, numel(calData));
        for k = 1:numel(calData)
            items{k} = convertSingleCal(calData(k));
        end
        pyCal = py.list(items);
    end
    return
end

if iscell(calData)
    items = cell(1, numel(calData));
    for k = 1:numel(calData)
        el = calData{k};
        if isa(el, "py.dict")
            items{k} = el;
        elseif isstruct(el) && isscalar(el)
            items{k} = convertSingleCal(el);
        else
            error("brimfile:InvalidCalibrationData", ...
                "Cell element %d must be a scalar struct or py.dict.", k);
        end
    end
    pyCal = py.list(items);
    return
end

error("brimfile:InvalidCalibrationData", ...
    "calibration_data must be a struct, struct array, cell array, or Python dict/list.");
end

function pyDict = convertSingleCal(s)
%convertSingleCal - Convert one calibration material struct to py.dict
pyDict = py.dict();
fnames = fieldnames(s);
for k = 1:numel(fnames)
    key = string(fnames{k});
    val = s.(fnames{k});
    switch key
        case "spectra"
            if isnumeric(val) && iscolumn(val)
                val = val.';
            end
            pyVal = brimfile.internal.mat2py_array(val, TargetNdims=2);
        case "shift"
            pyVal = brimfile.internal.mat2py_value(val);
        case "shift_units"
            if isempty(val) || (isstring(val) && isscalar(val) && ismissing(val))
                pyVal = py.None;
            else
                pyVal = py.str(string(val));
            end
        otherwise
            pyVal = brimfile.internal.mat2py_value(val);
    end
    py.operator.setitem(pyDict, py.str(key), pyVal);
end
end
