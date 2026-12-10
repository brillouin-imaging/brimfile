function out = py2mat(pyObj)
%py2mat - Convert Python brimfile values and containers to MATLAB types
%   OUT = py2mat(pyObj) recursively converts Python None, strings, bytes,
%   scalars, NumPy arrays, enums, MetadataItem and ValidationError objects,
%   lists, tuples, and dictionaries into native MATLAB types.
%
%   See also brimfile.init, brimfile.File

arguments
    pyObj = []
end

out = brimfile.internal.py2mat_value(pyObj);
end
