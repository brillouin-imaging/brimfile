function ver = version()
%VERSION - Return the version of the underlying Python brimfile package
%   VER = VERSION() initializes the Python environment if needed and
%   returns brimfile.__version__ as a string scalar.
%
%   See also init, setup

brim = brimfile.init();
ver = string(py.getattr(brim, "__version__"));
end
