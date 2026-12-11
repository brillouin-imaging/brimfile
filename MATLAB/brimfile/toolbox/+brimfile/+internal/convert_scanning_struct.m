function pyScanning = convert_scanning_struct(scanning)
%convert_scanning_struct - Convert a sparse scanning struct to py.dict
%   pyScanning = convert_scanning_struct(SCANNING) converts a MATLAB struct
%   defining sparse spatial mapping (Spatial_map and/or
%   Cartesian_visualisation) into the Python dictionary expected by
%   brimfile.File.create_data_group_sparse.
%
%   See also brimfile.File

arguments
    scanning
end

brimfile.init();

if isa(scanning, "py.dict")
    pyScanning = scanning;
    return
end

if ~(isstruct(scanning) && isscalar(scanning))
    error("brimfile:InvalidScanningStruct", ...
        "scanning must be a scalar struct or py.dict.");
end

pyScanning = py.dict();
fnames = fieldnames(scanning);
for k = 1:numel(fnames)
    key = string(fnames{k});
    val = scanning.(fnames{k});
    switch key
        case "Spatial_map"
            pyVal = convertSpatialMap(val);
        case "Cartesian_visualisation"
            pyVal = brimfile.internal.mat2py_array(val, ...
                TargetNdims=3, Integer=true);
        case "Cartesian_visualisation_pixel"
            pyVal = brimfile.internal.to_optional_float_tuple(val, 3);
        case "Cartesian_visualisation_pixel_unit"
            pyVal = py.str(string(val));
        otherwise
            pyVal = brimfile.internal.mat2py_value(val);
    end
    py.operator.setitem(pyScanning, py.str(key), pyVal);
end
end

function pySm = convertSpatialMap(sm)
%convertSpatialMap - Convert a Spatial_map struct into a py.dict
if isa(sm, "py.dict")
    pySm = sm;
    return
end
if ~(isstruct(sm) && isscalar(sm))
    error("brimfile:InvalidSpatialMap", ...
        "Spatial_map must be a scalar struct or py.dict.");
end
pySm = py.dict();
fnames = fieldnames(sm);
for k = 1:numel(fnames)
    key = string(fnames{k});
    val = sm.(fnames{k});
    if any(key == ["x", "y", "z"])
        pyVal = brimfile.internal.mat2py_array(val, Squeeze1D=true);
    elseif key == "units"
        pyVal = py.str(string(val));
    else
        pyVal = brimfile.internal.mat2py_value(val);
    end
    py.operator.setitem(pySm, py.str(key), pyVal);
end
end
