function pyObj = py_module_attr(moduleName, attrPath)
%py_module_attr - Import a Python module and resolve an attribute path
%   pyObj = py_module_attr(moduleName) ensures brimfile is initialized and
%   imports the specified Python module.
%
%   pyObj = py_module_attr(moduleName,attrPath) also traverses a string
%   array of nested attribute names on the imported module.
%
%   See also brimfile.init

arguments
    moduleName {mustBeTextScalar}
    attrPath (1,:) string = string.empty(1, 0)
end

brimfile.init();
pyObj = py.importlib.import_module(string(moduleName));
for k = 1:numel(attrPath)
    pyObj = py.getattr(pyObj, attrPath(k));
end
end
