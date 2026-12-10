function pyArr = mat2py_array(arr, options)
%mat2py_array - Convert a MATLAB numeric or logical array to numpy.ndarray
%   pyArr = mat2py_array(ARR) converts ARR into a Python numpy.ndarray,
%   passing existing py.numpy.ndarray inputs through unchanged.
%
%   pyArr = mat2py_array(ARR,Name=VALUE) specifies conversion options:
%       TargetNdims - Expected number of NumPy dimensions; trailing
%                     singleton dimensions dropped by MATLAB are restored
%                     (default: NaN, preserve MATLAB dimensions).
%       Integer     - Convert integer-valued inputs to an integer NumPy
%                     dtype (default: false).
%       Squeeze1D   - Convert row or column vectors to a 1-D NumPy array
%                     (default: false).
%
%   See also brimfile.py2mat, brimfile.internal.py2mat_value

arguments
    arr
    options.TargetNdims (1,1) double = NaN
    options.Integer (1,1) logical = false
    options.Squeeze1D (1,1) logical = false
end

brimfile.init();

if isa(arr, "py.numpy.ndarray")
    pyArr = arr;
    return
end

if ~(isnumeric(arr) || islogical(arr))
    error("brimfile:InvalidArrayType", ...
        "Expected a numeric, logical, or py.numpy.ndarray input, got %s.", ...
        class(arr));
end

if isnumeric(arr) && ~isreal(arr)
    error("brimfile:ComplexArrayUnsupported", ...
        "Complex arrays are not supported for brimfile datasets.");
end

if options.Integer
    if isfloat(arr)
        if any(~isfinite(arr) | floor(arr) ~= arr, "all")
            error("brimfile:NonIntegerArray", ...
                "Expected an integer-valued array.");
        end
        arr = int64(arr);
    elseif islogical(arr)
        arr = int64(arr);
    end
end

if options.Squeeze1D && isvector(arr)
    % Ensure both row (1xN) and column (Nx1) vectors become 1-D (N,) in NumPy.
    rowVec = reshape(arr, 1, []);
    pyArr = py.numpy.array(rowVec);
    pyShape = py.tuple({py.int(int64(numel(arr)))});
    pyArr = pyArr.reshape(pyShape);
    return
end

pyArr = py.numpy.array(arr);

if ~isnan(options.TargetNdims)
    targetN = round(options.TargetNdims);
    if targetN < 1
        error("brimfile:InvalidTargetNdims", ...
            "TargetNdims must be a positive integer.");
    end

    if targetN == 1 && isvector(arr)
        pyShape = py.tuple({py.int(int64(numel(arr)))});
        pyArr = pyArr.reshape(pyShape);
        return
    end

    matSize = size(arr);
    if isscalar(arr)
        dims = ones(1, targetN);
    elseif numel(matSize) < targetN
        dims = [matSize, ones(1, targetN - numel(matSize))];
    elseif numel(matSize) == 2 && targetN == 2
        dims = matSize;
    else
        dims = matSize;
    end

    curNdim = double(pyArr.ndim);
    if curNdim ~= numel(dims)
        shapeCell = cell(1, numel(dims));
        for k = 1:numel(dims)
            shapeCell{k} = py.int(int64(dims(k)));
        end
        pyArr = pyArr.reshape(py.tuple(shapeCell));
    end
end
end
