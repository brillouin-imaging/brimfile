function pyTup = to_int_tuple(vec, expectedLen)
%to_int_tuple - Convert a MATLAB integer vector to a Python tuple of ints
%   pyTup = to_int_tuple(VEC) validates that VEC is a real finite integer
%   vector and returns a py.tuple of py.int elements. Pass a py.tuple
%   directly to forward it unchanged.
%
%   pyTup = to_int_tuple(VEC,expectedLen) also requires VEC to have
%   expectedLen elements (for example, 3 for 0-based [z, y, x] coordinates).
%
%   See also brimfile.internal.to_optional_float_tuple

arguments
    vec
    expectedLen (1,1) double = NaN
end

brimfile.init();

if isa(vec, "py.tuple")
    if ~isnan(expectedLen) && double(py.len(vec)) ~= expectedLen
        error("brimfile:InvalidCoordinateLength", ...
            "Expected a tuple of length %d, got length %d.", ...
            expectedLen, double(py.len(vec)));
    end
    pyTup = vec;
    return
end

if ~(isnumeric(vec) && isvector(vec) && isreal(vec) && ...
        all(isfinite(vec)) && all(floor(vec) == vec))
    error("brimfile:InvalidIntegerVector", ...
        "Expected a real finite integer vector.");
end

if ~isnan(expectedLen) && numel(vec) ~= expectedLen
    error("brimfile:InvalidCoordinateLength", ...
        "Expected %d elements, got %d.", expectedLen, numel(vec));
end

items = cell(1, numel(vec));
for k = 1:numel(vec)
    items{k} = py.int(int64(vec(k)));
end
pyTup = py.tuple(items);
end
