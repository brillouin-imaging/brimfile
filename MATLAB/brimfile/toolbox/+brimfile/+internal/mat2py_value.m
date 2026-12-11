function pyVal = mat2py_value(val, options)
%mat2py_value - Recursively convert native MATLAB values to Python objects
%   pyVal = mat2py_value(VAL) converts MATLAB scalars, text, arrays,
%   structs, dictionaries, cell arrays, datetimes, and brimfile objects or
%   enumerations into Python equivalents.
%
%   pyVal = mat2py_value(VAL,Name=VALUE) specifies conversion options:
%       NumericVectorsAsList - Convert numeric vectors to Python list
%                              instead of numpy.ndarray (default: false).
%
%   See also brimfile.internal.py2mat_value, brimfile.internal.mat2py_array

arguments
    val
    options.NumericVectorsAsList (1,1) logical = false
end

brimfile.init();

if isa(val, "py.object")
    pyVal = val;
    return
end

if isa(val, "brimfile.internal.PyWrapper")
    pyVal = val.PyObject;
    return
end

if isobject(val) && ismethod(val, "to_python")
    if isscalar(val)
        pyVal = val.to_python();
    else
        items = cell(1, numel(val));
        for k = 1:numel(val)
            items{k} = val(k).to_python();
        end
        pyVal = py.list(items);
    end
    return
end

if ismissing_scalar(val) || (isnumeric(val) && isempty(val))
    pyVal = py.None;
    return
end

if isdatetime(val)
    if isscalar(val)
        val.Format = "yyyy-MM-dd'T'HH:mm:ss.SSS";
        pyVal = py.str(string(val));
    else
        val.Format = "yyyy-MM-dd'T'HH:mm:ss.SSS";
        pyVal = py.list(cellstr(string(val)));
    end
    return
end

if ischar(val)
    pyVal = py.str(string(val));
    return
end

if isstring(val)
    if isscalar(val)
        if ismissing(val)
            pyVal = py.None;
        else
            pyVal = py.str(val);
        end
    else
        pyVal = convertStringArray(val);
    end
    return
end

if islogical(val)
    if isscalar(val)
        pyVal = py.bool(val);
    else
        pyVal = brimfile.internal.mat2py_array(val);
    end
    return
end

if isnumeric(val)
    if isscalar(val)
        if isinteger(val)
            pyVal = py.int(int64(val));
        else
            pyVal = py.float(double(val));
        end
    elseif options.NumericVectorsAsList && isvector(val)
        items = cell(1, numel(val));
        for k = 1:numel(val)
            if isinteger(val)
                items{k} = py.int(int64(val(k)));
            else
                items{k} = py.float(double(val(k)));
            end
        end
        pyVal = py.list(items);
    else
        pyVal = brimfile.internal.mat2py_array(val);
    end
    return
end

if iscell(val)
    items = cell(1, numel(val));
    for k = 1:numel(val)
        items{k} = brimfile.internal.mat2py_value(val{k}, ...
            NumericVectorsAsList=options.NumericVectorsAsList);
    end
    pyVal = py.list(items);
    return
end

if isa(val, "dictionary")
    pyVal = py.dict();
    dictKeys = keys(val);
    for k = 1:numel(dictKeys)
        key = dictKeys(k);
        entry = val(key);
        if iscell(entry) && isscalar(entry)
            entry = entry{1};
        end
        if isnumeric(key)
            pyKey = py.int(int64(key));
        else
            pyKey = brimfile.internal.mat2py_value(key);
        end
        pyEntry = brimfile.internal.mat2py_value(entry, ...
            NumericVectorsAsList=options.NumericVectorsAsList);
        py.operator.setitem(pyVal, pyKey, pyEntry);
    end
    return
end

if isstruct(val)
    if isscalar(val)
        pyVal = py.dict();
        fnames = fieldnames(val);
        for k = 1:numel(fnames)
            fname = fnames{k};
            pyEntry = brimfile.internal.mat2py_value(val.(fname), ...
                NumericVectorsAsList=options.NumericVectorsAsList);
            py.operator.setitem(pyVal, py.str(fname), pyEntry);
        end
    else
        items = cell(1, numel(val));
        for k = 1:numel(val)
            items{k} = brimfile.internal.mat2py_value(val(k), ...
                NumericVectorsAsList=options.NumericVectorsAsList);
        end
        pyVal = py.list(items);
    end
    return
end

pyVal = val;
end

function tf = ismissing_scalar(val)
%ismissing_scalar - Return true if val is a scalar missing value
tf = isa(val, "missing") && isscalar(val);
end

function pyList = convertStringArray(strArr)
%convertStringArray - Convert a MATLAB string array to a Python list of str
items = cell(1, numel(strArr));
for k = 1:numel(strArr)
    if ismissing(strArr(k))
        items{k} = py.None;
    else
        items{k} = py.str(strArr(k));
    end
end
pyList = py.list(items);
end
