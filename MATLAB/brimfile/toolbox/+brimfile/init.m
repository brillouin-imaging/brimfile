function brimfile_module = init(pythonPath)
%INIT - Initialize the Python environment and import the brimfile module
%   MOD = INIT() ensures the brimfile Python environment is configured via
%   setup and returns the imported Python brimfile module handle.
%
%   MOD = INIT(pythonPath) initializes brimfile using the specified Python
%   executable path or virtual environment folder.
%
%   See also setup, version, File

arguments
    pythonPath (1,1) string = ""
end

persistent bf_module cachedExe cachedPid cachedGen

if isMATLABReleaseOlderThan("R2023b")
    error("brimfile:UnsupportedMatlabRelease", ...
        "brimfile requires MATLAB R2023b or later (Python 3.11+ support).");
end

% Invalidate cached Python module handle if pyenv was terminated, replaced
% by brimfile.setup (or manually), switched to another executable/PID, or if
% a different PythonPath was explicitly requested.
pe = pyenv;
curExe = string(pe.Executable);
curPid = "";
if isprop(pe, "ProcessID")
    curPid = string(pe.ProcessID);
end
curGen = brimfile.internal.py_host_generation();

if ~isempty(bf_module) && ( ...
        pe.Status ~= "Loaded" || ...
        strlength(strtrim(pythonPath)) > 0 || ...
        ~isequal(cachedExe, curExe) || ...
        ~isequal(cachedPid, curPid) || ...
        ~isequal(cachedGen, curGen))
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

    peAfter = pyenv;
    cachedExe = string(peAfter.Executable);
    if isprop(peAfter, "ProcessID")
        cachedPid = string(peAfter.ProcessID);
    else
        cachedPid = "";
    end
    cachedGen = brimfile.internal.py_host_generation();
end

brimfile_module = bf_module;
end
