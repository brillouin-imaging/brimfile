function pyPayload = convert_analysis_payload(payload, expectedNonSpectralNdims)
%convert_analysis_payload - Convert MATLAB analysis dicts to Python format
%   pyPayload = convert_analysis_payload(PAYLOAD) converts a MATLAB struct,
%   struct array, or cell array of structs containing analysis quantities
%   and units into a Python dict or list of dicts with NumPy arrays.
%
%   pyPayload = convert_analysis_payload(PAYLOAD,expectedNonSpectralNdims)
%   preserves trailing singleton dimensions on quantity arrays when MATLAB
%   drops them (for example, 3-D dense maps where Nx = 1).
%
%   See also brimfile.AnalysisResults, brimfile.Data

arguments
    payload
    expectedNonSpectralNdims (1,1) double = NaN
end

brimfile.init();

if isempty(payload) || isa(payload, "py.NoneType")
    pyPayload = py.None;
    return
end

if isa(payload, "py.dict") || isa(payload, "py.list") || isa(payload, "py.tuple")
    pyPayload = payload;
    return
end

if isstruct(payload)
    if isscalar(payload)
        pyPayload = convertSingleStruct(payload, expectedNonSpectralNdims);
    else
        items = cell(1, numel(payload));
        for k = 1:numel(payload)
            items{k} = convertSingleStruct(payload(k), expectedNonSpectralNdims);
        end
        pyPayload = py.list(items);
    end
    return
end

if iscell(payload)
    items = cell(1, numel(payload));
    for k = 1:numel(payload)
        el = payload{k};
        if isa(el, "py.dict")
            items{k} = el;
        elseif isstruct(el) && isscalar(el)
            items{k} = convertSingleStruct(el, expectedNonSpectralNdims);
        else
            error("brimfile:InvalidAnalysisPayload", ...
                "Cell element %d must be a scalar struct or py.dict.", k);
        end
    end
    pyPayload = py.list(items);
    return
end

error("brimfile:InvalidAnalysisPayload", ...
    "Expected a struct, struct array, cell array of structs, or Python dict/list.");
end

function pyDict = convertSingleStruct(s, expectedNdims)
%convertSingleStruct - Convert one peak analysis struct into a py.dict
arrayKeys = ["shift", "width", "amplitude", "offset", "R2", "RMSE"];
pyDict = py.dict();
fnames = fieldnames(s);
for k = 1:numel(fnames)
    key = string(fnames{k});
    val = s.(fnames{k});
    if endsWith(key, "_units")
        if ischar(val) || (isstring(val) && isscalar(val) && ~ismissing(val))
            pyVal = py.str(string(val));
        else
            pyVal = brimfile.internal.mat2py_value(val);
        end
    elseif key == "Cov_matrix"
        targetN = NaN;
        if ~isnan(expectedNdims)
            targetN = expectedNdims + 2;
        end
        pyVal = brimfile.internal.mat2py_array(val, TargetNdims=targetN);
    elseif any(key == arrayKeys)
        pyVal = brimfile.internal.mat2py_array(val, ...
            TargetNdims=expectedNdims, Squeeze1D=(expectedNdims == 1));
    else
        pyVal = brimfile.internal.mat2py_value(val);
    end
    py.operator.setitem(pyDict, py.str(key), pyVal);
end
end
