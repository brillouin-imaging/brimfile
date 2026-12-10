function out = py2mat_value(pyObj)
%py2mat_value - Recursively convert Python values to native MATLAB types
%   OUT = py2mat_value(pyObj) converts Python None, scalars, strings, bytes,
%   NumPy arrays, enums, brimfile MetadataItem and ValidationError objects,
%   lists, tuples, and dictionaries to native MATLAB types.
%
%   See also brimfile.py2mat, brimfile.internal.mat2py_value

if nargin == 0 || isempty(pyObj)
    out = [];
    return
end

if isa(pyObj, "py.NoneType")
    out = [];
    return
end

% Python Enum instances (check before py.str because MetadataEnum subclasses str)
if isa(pyObj, "py.enum.Enum")
    out = convertPythonEnum(pyObj);
    return
end

% Strings and bytes
if isa(pyObj, "py.str")
    out = string(pyObj);
    return
end
if isa(pyObj, "py.bytes")
    out = string(pyObj.decode("utf-8", errors="replace"));
    return
end

% Primitive Python scalars
if isa(pyObj, "py.bool")
    out = logical(pyObj);
    return
end
if isa(pyObj, "py.int") || isa(pyObj, "py.float")
    out = double(pyObj);
    return
end

% NumPy scalars (e.g. numpy.float64, numpy.int64, numpy.bool_)
if isa(pyObj, "py.numpy.generic")
    if isa(pyObj, "py.numpy.bool_")
        out = logical(pyObj);
    else
        out = double(pyObj);
    end
    return
end

% NumPy arrays
if isa(pyObj, "py.numpy.ndarray")
    out = convertNumpyArray(pyObj);
    return
end

% brimfile value objects
if isa(pyObj, "py.brimfile.metadata.types.MetadataItem")
    out = brimfile.MetadataItem.from_python(pyObj);
    return
end
if isa(pyObj, "py.brimfile.validation.main.ValidationError")
    out = brimfile.ValidationError.from_python(pyObj);
    return
end

% Lists and tuples
if isa(pyObj, "py.list") || isa(pyObj, "py.tuple")
    n = double(py.len(pyObj));
    out = cell(1, n);
    for k = 1:n
        out{k} = brimfile.internal.py2mat_value(pyObj{k});
    end
    return
end

% Dictionaries
if isa(pyObj, "py.dict")
    pyKeys = py.list(pyObj.keys());
    n = double(py.len(pyKeys));
    out = struct();
    for k = 1:n
        pyKey = pyKeys{k};
        pyVal = py.operator.getitem(pyObj, pyKey);
        fieldName = matlab.lang.makeValidName(char(string(py.str(pyKey))));
        out.(fieldName) = brimfile.internal.py2mat_value(pyVal);
    end
    return
end

% Fallback: return Python object unchanged
out = pyObj;
end

function out = convertNumpyArray(pyArr)
%convertNumpyArray - Convert a py.numpy.ndarray to a native MATLAB array
if double(pyArr.ndim) == 0
    out = brimfile.internal.py2mat_value(pyArr.item());
    return
end

% Zarr v3 often returns arrays with explicit endianness (e.g. '<f8'),
% which MATLAB's typed ndarray converters reject unless cast via
% astype(py.numpy.<native_type>). Materialize non-contiguous/read-only views.
dtypeName = string(py.str(pyArr.dtype));
byteOrder = string(py.getattr(pyArr.dtype, "byteorder"));
flags = pyArr.flags;
needsNormalize = (byteOrder ~= "=" && byteOrder ~= "|") || ...
    ~logical(py.getattr(flags, "c_contiguous")) || ...
    ~logical(py.getattr(flags, "writeable"));

switch dtypeName
    case "float64"
        if needsNormalize
            pyArr = pyArr.astype(py.numpy.float64, order="C", copy=true);
        end
        out = double(pyArr);
    case "float32"
        if needsNormalize
            pyArr = pyArr.astype(py.numpy.float32, order="C", copy=true);
        end
        out = single(pyArr);
    case "bool"
        if needsNormalize
            pyArr = pyArr.astype(py.numpy.bool_, order="C", copy=true);
        end
        out = logical(pyArr);
    case "int8"
        if needsNormalize
            pyArr = pyArr.astype(py.numpy.int8, order="C", copy=true);
        end
        out = int8(pyArr);
    case "int16"
        if needsNormalize
            pyArr = pyArr.astype(py.numpy.int16, order="C", copy=true);
        end
        out = int16(pyArr);
    case "int32"
        if needsNormalize
            pyArr = pyArr.astype(py.numpy.int32, order="C", copy=true);
        end
        out = int32(pyArr);
    case "int64"
        if needsNormalize
            pyArr = pyArr.astype(py.numpy.int64, order="C", copy=true);
        end
        out = int64(pyArr);
    case "uint8"
        if needsNormalize
            pyArr = pyArr.astype(py.numpy.uint8, order="C", copy=true);
        end
        out = uint8(pyArr);
    case "uint16"
        if needsNormalize
            pyArr = pyArr.astype(py.numpy.uint16, order="C", copy=true);
        end
        out = uint16(pyArr);
    case "uint32"
        if needsNormalize
            pyArr = pyArr.astype(py.numpy.uint32, order="C", copy=true);
        end
        out = uint32(pyArr);
    case "uint64"
        if needsNormalize
            pyArr = pyArr.astype(py.numpy.uint64, order="C", copy=true);
        end
        out = uint64(pyArr);
    otherwise
        kind = string(pyArr.dtype.kind);
        if kind == "U" || kind == "S" || kind == "T"
            out = string(cell(pyArr.tolist()));
        elseif kind == "f" || kind == "i" || kind == "u"
            out = double(pyArr.astype(py.numpy.float64, order="C", copy=true));
        else
            out = pyArr;
        end
end
end

function out = convertPythonEnum(pyEnum)
%convertPythonEnum - Convert known brimfile Python enums to MATLAB enums
pyCls = py.type(pyEnum);
modName = string(py.getattr(pyCls, "__module__"));
qualName = string(py.getattr(pyCls, "__qualname__"));
fullKey = modName + "." + qualName;

switch fullKey
    case "brimfile.file_abstraction.StoreType"
        out = brimfile.StoreType.from_python(pyEnum);
    case "brimfile.analysis_results.AnalysisResults.Quantity"
        out = brimfile.Quantity.from_python(pyEnum);
    case "brimfile.analysis_results.AnalysisResults.PeakType"
        out = brimfile.PeakType.from_python(pyEnum);
    case "brimfile.fitting_models.FitModel"
        out = brimfile.FitModel.from_python(pyEnum);
    case "brimfile.metadata.schema.Type"
        out = brimfile.MetadataType.from_python(pyEnum);
    case "brimfile.metadata.types.MetadataItemValidity"
        out = brimfile.MetadataItemValidity.from_python(pyEnum);
    case "brimfile.subtypes.constants.SubType"
        out = brimfile.SubType.from_python(pyEnum);
    case "brimfile.validation.main.ValidationLevel"
        out = brimfile.ValidationLevel.from_python(pyEnum);
    case "brimfile.validation.main.ValidationType"
        out = brimfile.ValidationType.from_python(pyEnum);
    case "brimfile.metadata.schema.ImmersionMedium"
        out = brimfile.metadata.ImmersionMedium.from_python(pyEnum);
    case "brimfile.metadata.schema.SignalType"
        out = brimfile.metadata.SignalType.from_python(pyEnum);
    case "brimfile.metadata.schema.PhononsMeasured"
        out = brimfile.metadata.PhononsMeasured.from_python(pyEnum);
    case "brimfile.metadata.schema.PolarizationProbedAnalyzed"
        out = brimfile.metadata.PolarizationProbedAnalyzed.from_python(pyEnum);
    case "brimfile.metadata.schema.ScanningStrategy"
        out = brimfile.metadata.ScanningStrategy.from_python(pyEnum);
    case "brimfile.metadata.schema.SpectrometerType"
        out = brimfile.metadata.SpectrometerType.from_python(pyEnum);
    case "brimfile.metadata.schema.DetectorType"
        out = brimfile.metadata.DetectorType.from_python(pyEnum);
    otherwise
        out = brimfile.internal.py2mat_value(py.getattr(pyEnum, "value"));
end
end
