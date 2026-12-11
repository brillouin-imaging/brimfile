function pyEnum = to_python_enum(val, matlabEnumClass)
%to_python_enum - Coerce a MATLAB enum, string, or Python enum to Python
%   pyEnum = to_python_enum(VAL,matlabEnumClass) converts VAL to the Python
%   enum member corresponding to matlabEnumClass. VAL may be an instance of
%   matlabEnumClass, a string or char matching a member name or value, or
%   an existing Python Enum instance.
%
%   See also brimfile.Quantity, brimfile.PeakType, brimfile.StoreType

arguments
    val
    matlabEnumClass (1,1) string
end

brimfile.init();

if isa(val, "py.enum.Enum")
    pyEnum = val;
    return
end

if isa(val, matlabEnumClass)
    if ~isscalar(val)
        error("brimfile:NonScalarEnum", ...
            "Expected a scalar %s enumeration value.", matlabEnumClass);
    end
    pyEnum = val.to_python();
    return
end

if ischar(val) || (isstring(val) && isscalar(val))
    enumVal = feval(matlabEnumClass + ".from_python", string(val));
    pyEnum = enumVal.to_python();
    return
end

error("brimfile:InvalidEnumInput", ...
    "Expected %s, text scalar, or Python Enum, got %s.", ...
    matlabEnumClass, class(val));
end
