function brimfile_module = init(pythonPath)
%INIT Initialize the Python environment and load the brimfile package.
%   mod = brimfile.init() ensures the brimfile Python environment is
%   configured (via brimfile.setup) and returns the imported Python
%   `brimfile` module.
%
%   mod = brimfile.init(pythonPath) initializes brimfile using the
%   specified Python executable path (or virtual environment folder).
%
%   See also brimfile.setup, brimfile.File.

arguments
    pythonPath (1,1) string = ""
end

persistent bf_module

if isMATLABReleaseOlderThan("R2023b")
    error("brimfile:UnsupportedMatlabRelease", ...
        "brimfile requires MATLAB R2023b or later (Python 3.11+ support).");
end

% Invalidate cached Python module handle if pyenv was terminated or if a
% different PythonPath was explicitly requested.
pe = pyenv;
if ~isempty(bf_module) && (pe.Status ~= "Loaded" || strlength(strtrim(pythonPath)) > 0)
    bf_module = [];
end

if isempty(bf_module)
    if strlength(strtrim(pythonPath)) > 0
        brimfile.setup(PythonPath=pythonPath);
    else
        brimfile.setup();
    end

    try
        bf_module = py.importlib.import_module("brimfile");
    catch ME
        error("brimfile:ImportFailed", ...
            "Could not load the brimfile Python module: %s\n" + ...
            "Try running brimfile.setup(Reinstall=true).", ME.message);
    end

    % Initialize/refresh Python enum constants
    brimfile.const(bf_module);
end

brimfile_module = bf_module;
end
