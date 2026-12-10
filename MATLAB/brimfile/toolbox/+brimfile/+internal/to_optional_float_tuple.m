function pyTup = to_optional_float_tuple(val, expectedLen)
%to_optional_float_tuple - Convert numeric or cell sequence to float|None tuple
%   pyTup = to_optional_float_tuple(VAL) converts a numeric vector (where
%   NaN maps to Python None) or cell array (where [], NaN, or missing map
%   to Python None) into a py.tuple of py.float and py.None elements.
%
%   pyTup = to_optional_float_tuple(VAL,expectedLen) also validates that
%   VAL contains exactly expectedLen elements.
%
%   See also brimfile.internal.to_int_tuple

arguments
    val
    expectedLen (1,1) double = NaN
end

brimfile.init();

if isa(val, "py.tuple")
    if ~isnan(expectedLen) && double(py.len(val)) ~= expectedLen
        error("brimfile:InvalidTupleLength", ...
            "Expected a tuple of length %d, got length %d.", ...
            expectedLen, double(py.len(val)));
    end
    pyTup = val;
    return
end

if isnumeric(val)
    if ~(isvector(val) && isreal(val))
        error("brimfile:InvalidFloatVector", ...
            "Expected a real numeric vector or cell array.");
    end
    if ~isnan(expectedLen) && numel(val) ~= expectedLen
        error("brimfile:InvalidTupleLength", ...
            "Expected %d elements, got %d.", expectedLen, numel(val));
    end
    items = cell(1, numel(val));
    for k = 1:numel(val)
        if isnan(val(k))
            items{k} = py.None;
        else
            items{k} = py.float(double(val(k)));
        end
    end
    pyTup = py.tuple(items);
    return
end

if iscell(val)
    if ~isnan(expectedLen) && numel(val) ~= expectedLen
        error("brimfile:InvalidTupleLength", ...
            "Expected %d elements, got %d.", expectedLen, numel(val));
    end
    items = cell(1, numel(val));
    for k = 1:numel(val)
        el = val{k};
        if isempty(el) || (isa(el, "missing") && isscalar(el)) || ...
                isa(el, "py.NoneType") || ...
                (isnumeric(el) && isscalar(el) && isnan(el))
            items{k} = py.None;
        elseif isnumeric(el) && isscalar(el) && isreal(el)
            items{k} = py.float(double(el));
        else
            error("brimfile:InvalidFloatElement", ...
                "Element %d must be a real scalar, NaN, or empty [].", k);
        end
    end
    pyTup = py.tuple(items);
    return
end

error("brimfile:InvalidFloatSequence", ...
    "Expected a numeric vector, cell array, or py.tuple, got %s.", ...
    class(val));
end
