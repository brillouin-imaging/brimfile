function envInfo = setup(options)
%SETUP Configure the Python virtual environment required by brimfile.
%   envInfo = brimfile.setup() ensures that a MATLAB-compatible Python
%   environment containing the Python `brimfile` package is available and
%   configures MATLAB's pyenv in OutOfProcess mode.
%
%   By default, if `brimfile` is not already available in the active Python
%   environment, this function:
%     1. Uses Astral `uv` (downloading a standalone `uv` binary into
%        fullfile(prefdir, "brimfile", "bin") if `uv` is not already on the
%        system PATH) to create a new isolated Python virtual environment
%        and install `brimfile` and its dependencies.
%     2. If `uv` is disabled or cannot be downloaded/run (for example on an
%        offline or firewalled machine), automatically falls back to
%        creating a virtual environment with an existing local Python 3.11+
%        installation using `venv` and `pip`.
%
%   Name-Value Arguments:
%     PythonPath    - Path to an existing Python executable to use instead
%                     of creating a managed virtual environment (default: "").
%     PackageSpec   - Python package specifier to install (default:
%                     "brimfile[remote-store,export-tiff]").
%     PythonVersion - Python minor version for the managed venv (default:
%                     auto-selected for the current MATLAB release: "3.11"
%                     on R2023b-R2024a, "3.12" on R2024b and later).
%     InstallDir    - Root folder for the managed venv and downloaded `uv`
%                     binary (default: fullfile(prefdir, "brimfile")).
%     UseUv         - Logical flag; true to prefer `uv` with automatic
%                     local Python fallback, false to use local Python
%                     `venv`/`pip` directly (default: true).
%     Reinstall     - Logical flag; true to recreate the managed virtual
%                     environment from scratch (default: false).
%     Uninstall     - Logical flag; true to remove the managed virtual
%                     environment and downloaded `uv` files (default: false).
%     ForceSwitch   - Logical flag; true to allow terminating an already
%                     loaded OutOfProcess Python session without prompting
%                     (default: false).
%     AutoApprove   - Logical flag; true to skip the interactive confirmation
%                     dialog before installing `uv` or creating a new virtual
%                     environment (default: false; automatically skipped in
%                     non-interactive `-batch` sessions).
%     Quiet         - Logical flag; true to suppress informational output
%                     (default: false).
%
%   Licenses:
%     - brimfile: LGPL-3.0-or-later
%       https://github.com/brillouin-imaging/brimfile/blob/main/LICENSE.toml
%       https://www.gnu.org/licenses/lgpl-3.0.html
%     - uv: MIT / Apache-2.0
%       https://github.com/astral-sh/uv/blob/main/LICENSE-MIT
%       https://github.com/astral-sh/uv/blob/main/LICENSE-APACHE
%     - Standalone CPython (python-build-standalone): PSF-2.0 / MPL-2.0
%       https://docs.python.org/3/license.html
%       https://github.com/astral-sh/python-build-standalone/blob/main/LICENSE
%     - Core Python dependencies:
%       zarr (MIT): https://github.com/zarr-developers/zarr-python/blob/main/LICENSE.txt
%       numpy (BSD-3-Clause): https://github.com/numpy/numpy/blob/main/LICENSE.txt
%       s3fs (BSD-3-Clause): https://github.com/fsspec/s3fs/blob/main/LICENSE.txt
%       tifffile (BSD-3-Clause): https://github.com/cgohlke/tifffile/blob/master/LICENSE
%
%   See also brimfile.init, pyenv.

arguments
    options.PythonPath (1,1) string = ""
    options.PackageSpec (1,1) string = ""
    options.PythonVersion (1,1) string = ""
    options.InstallDir (1,1) string = ""
    options.UseUv (1,1) logical = true
    options.Reinstall (1,1) logical = false
    options.Uninstall (1,1) logical = false
    options.ForceSwitch (1,1) logical = false
    options.AutoApprove (1,1) logical = false
    options.Quiet (1,1) logical = false
end

assertSupportedMatlabRelease();

defaultPackageSpec = "brimfile[remote-store,export-tiff]";
hasCustomPackageSpec = strlength(strtrim(options.PackageSpec)) > 0;
hasCustomPythonVersion = strlength(strtrim(options.PythonVersion)) > 0;

if hasCustomPackageSpec
    packageSpec = strtrim(options.PackageSpec);
else
    packageSpec = defaultPackageSpec;
end

if hasCustomPythonVersion
    pyVer = strtrim(options.PythonVersion);
else
    pyVer = getDefaultPythonVersion();
end

if strlength(strtrim(options.InstallDir)) > 0
    installDir = strtrim(options.InstallDir);
else
    installDir = string(fullfile(prefdir, "brimfile"));
end

envDir = string(fullfile(installDir, "venv"));
venvPython = getVenvPythonPath(envDir);
markerFile = string(fullfile(envDir, ".brimfile_env.json"));

% Handle uninstall request
if options.Uninstall
    uninstallManagedEnv(installDir, envDir, options.ForceSwitch, options.Quiet);
    envInfo = struct( ...
        "Executable", "", ...
        "EnvironmentDir", envDir, ...
        "Method", "uninstalled", ...
        "PythonVersion", "", ...
        "PackageSpec", "", ...
        "PyEnv", pyenv);
    return
end

% Handle explicit user-supplied Python executable
if strlength(strtrim(options.PythonPath)) > 0
    userPy = resolvePythonExecutable(strtrim(options.PythonPath));
    rejectWindowsStorePython(userPy);
    if ~isfile(userPy)
        error("brimfile:PythonNotFound", ...
            "Specified Python executable does not exist: %s", userPy);
    end
    pe = configurePyEnv(userPy, options.ForceSwitch, options.Quiet);
    verifyBrimfileImport(userPy);
    envInfo = struct( ...
        "Executable", string(pe.Executable), ...
        "EnvironmentDir", string(fileparts(fileparts(userPy))), ...
        "Method", "user", ...
        "PythonVersion", string(pe.Version), ...
        "PackageSpec", packageSpec, ...
        "PyEnv", pe);
    return
end

% Reuse already-loaded Python session if brimfile is importable (unless reinstalling
% or explicitly requesting a custom package spec / Python version / install dir)
useDefaultLocation = strlength(strtrim(options.InstallDir)) == 0;
if ~options.Reinstall && ~hasCustomPackageSpec && ~hasCustomPythonVersion && useDefaultLocation
    peCurrent = pyenv;
    if peCurrent.Status == "Loaded"
        if canImportBrimfileInSession()
            envInfo = struct( ...
                "Executable", string(peCurrent.Executable), ...
                "EnvironmentDir", string(peCurrent.Home), ...
                "Method", "existing", ...
                "PythonVersion", string(peCurrent.Version), ...
                "PackageSpec", packageSpec, ...
                "PyEnv", peCurrent);
            return
        end
    end
end

% Fast path: reuse existing managed venv if present and matching spec
if ~options.Reinstall && isfile(venvPython) && isManagedEnvUpToDate(markerFile, packageSpec, pyVer)
    pe = configurePyEnv(venvPython, options.ForceSwitch, options.Quiet);
    if canImportBrimfileInSession()
        marker = readMarker(markerFile);
        methodName = "uv";
        if isfield(marker, "method")
            methodName = string(marker.method);
        end
        envInfo = struct( ...
            "Executable", string(pe.Executable), ...
            "EnvironmentDir", envDir, ...
            "Method", methodName, ...
            "PythonVersion", string(pe.Version), ...
            "PackageSpec", packageSpec, ...
            "PyEnv", pe);
        return
    end
end

% If not reinstalling and using default settings, check whether an already
% configured (NotLoaded) user pyenv is a supported Python version and has
% brimfile installed so we don't create a redundant environment on
% HPC/conda/custom setups.
if ~options.Reinstall && ~hasCustomPackageSpec && ~hasCustomPythonVersion && useDefaultLocation
    peCurrent = pyenv;
    if peCurrent.Status == "NotLoaded" && strlength(peCurrent.Executable) > 0 ...
            && isSupportedPythonVersion(peCurrent.Version) ...
            && ~isWindowsStorePython(peCurrent.Executable) ...
            && ~startsWithPath(peCurrent.Executable, installDir) ...
            && canImportBrimfileCLI(peCurrent.Executable)
        pe = configurePyEnv(string(peCurrent.Executable), options.ForceSwitch, options.Quiet);
        envInfo = struct( ...
            "Executable", string(pe.Executable), ...
            "EnvironmentDir", string(pe.Home), ...
            "Method", "existing", ...
            "PythonVersion", string(pe.Version), ...
            "PackageSpec", packageSpec, ...
            "PyEnv", pe);
        return
    end
end

% Ask for explicit confirmation in interactive sessions before creating
% folders, downloading uv, or creating a new virtual environment.
confirmSetupIfInteractive(installDir, envDir, pyVer, packageSpec, options.UseUv, options.AutoApprove);

% Ensure the target install folder exists
if ~isfolder(installDir)
    mkdir(installDir);
end

% If Python is currently loaded inside envDir, release it before recreating
if options.Reinstall && isfolder(envDir)
    peCurrent = pyenv;
    if peCurrent.Status == "Loaded" && startsWithPath(peCurrent.Executable, envDir)
        releaseLoadedPyEnv(peCurrent, options.ForceSwitch, ...
            "recreate the brimfile virtual environment");
    end
end

% Print explicit notice about uv installation, venv creation, and licenses
if ~options.Quiet
    printSetupNotice(installDir, envDir, pyVer, packageSpec, options.UseUv);
end

setupMethod = "";
uvFailureReason = "";

% Strategy A: Bootstrap with uv (reusing system uv or downloading standalone uv)
if options.UseUv
    try
        setupWithUv(installDir, envDir, venvPython, pyVer, packageSpec, options.Quiet);
        setupMethod = "uv";
    catch ME
        uvFailureReason = string(ME.message);
        if ~options.Quiet
            warning("brimfile:UvSetupFailed", ...
                "Automatic uv setup failed (%s). Falling back to a local Python venv installation.", ...
                uvFailureReason);
        end
    end
end

% Strategy C: Fallback to local Python 3.11+ venv + pip
if strlength(setupMethod) == 0
    try
        setupWithSystemPython(envDir, venvPython, packageSpec, options.Quiet);
        setupMethod = "venv";
    catch ME
        msg = "Failed to set up a Python virtual environment for brimfile." + newline;
        if strlength(uvFailureReason) > 0
            msg = msg + "  - uv error: " + uvFailureReason + newline;
        end
        msg = msg + "  - local venv/pip error: " + string(ME.message) + newline + newline + ...
            "Manual recovery options:" + newline + ...
            "  1. Install Python " + pyVer + " from https://www.python.org/downloads/ " + ...
            "(do NOT use the Microsoft Store Python on Windows), then re-run brimfile.setup()." + newline + ...
            "  2. Or install brimfile in your own Python environment (`pip install " + packageSpec + ...
            "`) and run: brimfile.setup(PythonPath=""/path/to/python"").";
        error("brimfile:SetupFailed", "%s", msg);
    end
end

writeMarker(markerFile, packageSpec, pyVer, setupMethod);

pe = configurePyEnv(venvPython, options.ForceSwitch, options.Quiet);
verifyBrimfileImport(venvPython);

if ~options.Quiet
    fprintf("brimfile Python environment is ready (%s, Python %s, %s).\n", ...
        setupMethod, pe.Version, pe.ExecutionMode);
end

envInfo = struct( ...
    "Executable", string(pe.Executable), ...
    "EnvironmentDir", envDir, ...
    "Method", setupMethod, ...
    "PythonVersion", string(pe.Version), ...
    "PackageSpec", packageSpec, ...
    "PyEnv", pe);
end

%% Release & platform helpers

function assertSupportedMatlabRelease()
hasReleaseCheck = (exist("isMATLABReleaseOlderThan", "builtin") ~= 0) || ...
    (exist("isMATLABReleaseOlderThan", "file") ~= 0);
if ~hasReleaseCheck || isMATLABReleaseOlderThan("R2023b")
    error("brimfile:UnsupportedMatlabRelease", ...
        "brimfile requires MATLAB R2023b or later (Python 3.11+ support). Current release: R%s.", ...
        version("-release"));
end
end

function pyVer = getDefaultPythonVersion()
% Python 3.11 is the highest qualified version in R2023b-R2024a.
% Python 3.12 is officially qualified in R2024b, R2025a, R2025b, R2026a+.
if isMATLABReleaseOlderThan("R2024b")
    pyVer = "3.11";
else
    pyVer = "3.12";
end
end

function maxMinor = getMaxSupportedPythonMinor()
if isMATLABReleaseOlderThan("R2024b")
    maxMinor = 11;
elseif isMATLABReleaseOlderThan("R2026a")
    maxMinor = 12;
else
    maxMinor = 13;
end
end

function tf = isSupportedPythonVersion(verStr)
tf = false;
parts = split(strtrim(string(verStr)), ".");
if numel(parts) < 2
    return
end
major = str2double(parts(1));
minor = str2double(parts(2));
tf = (major == 3) && (minor >= 11) && (minor <= getMaxSupportedPythonMinor());
end

function pyPath = getVenvPythonPath(envDir)
if ispc
    pyPath = string(fullfile(envDir, "Scripts", "python.exe"));
else
    pyPath = string(fullfile(envDir, "bin", "python"));
end
end

function pyExe = resolvePythonExecutable(inputPath)
if isfolder(inputPath)
    candidate = getVenvPythonPath(inputPath);
    if isfile(candidate)
        pyExe = candidate;
        return
    end
end
pyExe = inputPath;
end

%% Strategy A: uv bootstrap

function setupWithUv(installDir, envDir, venvPython, pyVer, packageSpec, quiet)
uvExe = ensureUvBinary(installDir, quiet);

pyInstallDir = string(fullfile(installDir, "python"));
if ~isfolder(pyInstallDir)
    mkdir(pyInstallDir);
end

envVars = struct( ...
    "UV_PYTHON_INSTALL_DIR", pyInstallDir, ...
    "UV_NO_PROGRESS", "1");

if ~quiet
    fprintf("Creating Python %s virtual environment at:\n  %s\n", pyVer, envDir);
end

[status, out] = runCommand( ...
    [uvExe, "venv", "--no-project", "--no-config", "--python", pyVer, "--managed-python", "--clear", envDir], ...
    envVars);
if status ~= 0
    error("brimfile:UvVenvFailed", "uv venv failed (exit %d):\n%s", status, strtrim(out));
end

if ~isfile(venvPython)
    error("brimfile:VenvPythonMissing", ...
        "uv venv completed but Python executable was not found at %s.", venvPython);
end

if ~quiet
    fprintf("Installing %s into the virtual environment using uv...\n", packageSpec);
end

[status, out] = runCommand( ...
    [uvExe, "pip", "install", "--no-config", "--python", venvPython, packageSpec], ...
    envVars);
if status ~= 0
    error("brimfile:UvInstallFailed", "uv pip install failed (exit %d):\n%s", status, strtrim(out));
end
end

function uvExe = ensureUvBinary(installDir, quiet)
% 1. Reuse already-downloaded managed uv binary
binDir = string(fullfile(installDir, "bin"));
if ispc
    managedUv = string(fullfile(binDir, "uv.exe"));
else
    managedUv = string(fullfile(binDir, "uv"));
end

if isfile(managedUv)
    uvExe = managedUv;
    return
end

% 2. Reuse system uv if available on PATH or standard install locations
sysUv = findSystemUv();
if strlength(sysUv) > 0
    if ~quiet
        fprintf("Using existing uv executable: %s\n", sysUv);
    end
    uvExe = sysUv;
    return
end

% 3. Download standalone uv binary for this platform/architecture
[url, archiveType, binaryName] = getUvDownloadInfo();
if ~quiet
    fprintf("uv was not found on PATH. Downloading Astral uv from:\n  %s\n", url);
    fprintf("uv license: MIT (https://github.com/astral-sh/uv/blob/main/LICENSE-MIT) / " + ...
        "Apache-2.0 (https://github.com/astral-sh/uv/blob/main/LICENSE-APACHE)\n");
end

tmpDir = string(tempname);
mkdir(tmpDir);
cleanupTmp = onCleanup(@() safeRmdir(tmpDir));

archivePath = fullfile(tmpDir, "uv_archive." + archiveType);
webOpts = weboptions("Timeout", 120);
websave(archivePath, url, webOpts);

extractDir = fullfile(tmpDir, "extracted");
mkdir(extractDir);
if archiveType == "zip"
    unzip(archivePath, extractDir);
else
    untar(archivePath, extractDir);
end

found = dir(fullfile(extractDir, "**", binaryName));
found = found(~[found.isdir]);
if isempty(found)
    error("brimfile:UvExtractFailed", ...
        "Downloaded uv archive did not contain %s.", binaryName);
end
extractedBin = string(fullfile(found(1).folder, found(1).name));

if ~isfolder(binDir)
    mkdir(binDir);
end
copyfile(extractedBin, managedUv, "f");

if ~ispc
    [status, out] = runCommand(["chmod", "+x", managedUv], struct());
    if status ~= 0
        error("brimfile:ChmodFailed", "Failed to set execute permission on %s: %s", managedUv, out);
    end
end

uvExe = managedUv;
end

function sysUv = findSystemUv()
sysUv = "";

% Probe PATH
if ispc
    [status, out] = system("where uv 2>NUL");
else
    [status, out] = system("command -v uv 2>/dev/null");
end

if status == 0
    lines = splitlines(strtrim(string(out)));
    for k = 1:numel(lines)
        cand = strtrim(lines(k));
        if strlength(cand) > 0 && isfile(cand)
            sysUv = cand;
            return
        end
    end
end

% Probe common user/Homebrew install locations (often omitted when MATLAB is
% launched from a GUI on macOS/Linux)
if ispc
    homeDir = string(getenv("USERPROFILE"));
    localApp = string(getenv("LOCALAPPDATA"));
    candidates = [ ...
        string(fullfile(homeDir, ".local", "bin", "uv.exe")), ...
        string(fullfile(homeDir, ".cargo", "bin", "uv.exe")), ...
        string(fullfile(localApp, "uv", "uv.exe"))];
else
    homeDir = string(getenv("HOME"));
    candidates = [ ...
        "/opt/homebrew/bin/uv", ...
        "/usr/local/bin/uv", ...
        string(fullfile(homeDir, ".local", "bin", "uv")), ...
        string(fullfile(homeDir, ".cargo", "bin", "uv"))];
end

for k = 1:numel(candidates)
    if strlength(candidates(k)) > 0 && isfile(candidates(k))
        sysUv = candidates(k);
        return
    end
end
end

function [url, archiveType, binaryName] = getUvDownloadInfo()
arch = string(computer("arch"));
baseUrl = "https://github.com/astral-sh/uv/releases/latest/download/";
switch arch
    case "win64"
        url = baseUrl + "uv-x86_64-pc-windows-msvc.zip";
        archiveType = "zip";
        binaryName = "uv.exe";
    case "maca64"
        url = baseUrl + "uv-aarch64-apple-darwin.tar.gz";
        archiveType = "tar.gz";
        binaryName = "uv";
    case "maci64"
        url = baseUrl + "uv-x86_64-apple-darwin.tar.gz";
        archiveType = "tar.gz";
        binaryName = "uv";
    case "glnxa64"
        url = baseUrl + "uv-x86_64-unknown-linux-gnu.tar.gz";
        archiveType = "tar.gz";
        binaryName = "uv";
    otherwise
        error("brimfile:UnsupportedPlatform", ...
            "Unsupported MATLAB platform architecture for uv download: %s", arch);
end
end

%% Strategy C: Local Python venv + pip fallback

function setupWithSystemPython(envDir, venvPython, packageSpec, quiet)
[sysPy, detectedVer] = findCompatibleSystemPython();
if strlength(sysPy) == 0
    error("brimfile:NoCompatiblePython", ...
        "No compatible local Python (3.11-%d with venv support, non-Microsoft-Store) was found.", ...
        getMaxSupportedPythonMinor());
end

if ~quiet
    fprintf("Creating virtual environment using local Python %s (%s) at:\n  %s\n", ...
        detectedVer, sysPy, envDir);
end

[status, out] = runCommand([sysPy, "-m", "venv", "--clear", envDir], struct());
if status ~= 0
    error("brimfile:SystemVenvFailed", "python -m venv failed (exit %d):\n%s", status, strtrim(out));
end

if ~isfile(venvPython)
    error("brimfile:VenvPythonMissing", ...
        "venv creation completed but Python executable was not found at %s.", venvPython);
end

if ~quiet
    fprintf("Installing %s using pip...\n", packageSpec);
end

[status, out] = runCommand([venvPython, "-m", "pip", "install", "--upgrade", "pip"], struct());
if status ~= 0 && ~quiet
    warning("brimfile:PipUpgradeWarning", "Could not upgrade pip (continuing): %s", strtrim(out));
end

[status, out] = runCommand([venvPython, "-m", "pip", "install", packageSpec], struct());
if status ~= 0
    error("brimfile:PipInstallFailed", "pip install failed (exit %d):\n%s", status, strtrim(out));
end
end

function [pythonExe, versionStr] = findCompatibleSystemPython()
pythonExe = "";
versionStr = "";
maxMinor = getMaxSupportedPythonMinor();

candidates = strings(0, 1);

% Check currently configured pyenv executable first
pe = pyenv;
if strlength(pe.Executable) > 0 && ~isWindowsStorePython(pe.Executable)
    candidates(end+1, 1) = string(pe.Executable);
end

if ispc
    localApp = string(getenv("LOCALAPPDATA"));
    progFiles = string(getenv("ProgramFiles"));
    minors = min(maxMinor, 13):-1:11;
    for m = minors
        tag = "Python3" + string(m);
        candidates(end+1, 1) = string(fullfile(localApp, "Programs", "Python", tag, "python.exe")); %#ok<AGROW>
        candidates(end+1, 1) = string(fullfile(progFiles, tag, "python.exe")); %#ok<AGROW>
    end
    candidates = [candidates; "python3.12"; "python3.11"; "python3"; "python"];
else
    minors = min(maxMinor, 13):-1:11;
    for m = minors
        verTag = "3." + string(m);
        if ismac
            candidates(end+1, 1) = "/Library/Frameworks/Python.framework/Versions/" + verTag + "/bin/python3"; %#ok<AGROW>
            candidates(end+1, 1) = "/opt/homebrew/bin/python" + verTag; %#ok<AGROW>
            candidates(end+1, 1) = "/usr/local/bin/python" + verTag; %#ok<AGROW>
        end
        candidates(end+1, 1) = "python" + verTag; %#ok<AGROW>
    end
    candidates = [candidates; "/usr/bin/python3"; "python3"; "python"];
end

probeCode = "import sys, venv, ensurepip; print(sys.executable); print(f'{sys.version_info.major}.{sys.version_info.minor}')";

% Also try Windows py launcher (`py -3.12`, `py -3.11`) if available
if ispc
    for m = min(maxMinor, 13):-1:11
        [st, out] = runCommand(["py", "-3." + string(m), "-c", probeCode], struct());
        if st == 0
            [ok, resolvedExe, verStr] = parsePythonProbe(out, maxMinor);
            if ok
                pythonExe = resolvedExe;
                versionStr = verStr;
                return
            end
        end
    end
end

for k = 1:numel(candidates)
    cand = candidates(k);
    if strlength(cand) == 0 || isWindowsStorePython(cand)
        continue
    end
    % Skip explicit absolute paths that don't exist
    if (contains(cand, filesep) || contains(cand, "/")) && ~isfile(cand)
        continue
    end
    [st, out] = runCommand([cand, "-c", probeCode], struct());
    if st == 0
        [ok, resolvedExe, verStr] = parsePythonProbe(out, maxMinor);
        if ok
            pythonExe = resolvedExe;
            versionStr = verStr;
            return
        end
    end
end
end

function [ok, resolvedExe, verStr] = parsePythonProbe(out, maxMinor)
ok = false;
resolvedExe = "";
verStr = "";

lines = splitlines(strtrim(string(out)));
lines = lines(strlength(strtrim(lines)) > 0);
if numel(lines) < 2
    return
end

resolvedExe = strtrim(lines(end-1));
verStr = strtrim(lines(end));

if isWindowsStorePython(resolvedExe) || ~isfile(resolvedExe)
    return
end

parts = split(verStr, ".");
if numel(parts) < 2
    return
end
major = str2double(parts(1));
minor = str2double(parts(2));
if major == 3 && minor >= 11 && minor <= maxMinor
    ok = true;
end
end

%% pyenv management & verification

function pe = configurePyEnv(pythonExe, forceSwitch, quiet)
rejectWindowsStorePython(pythonExe);

pe = pyenv;
if pe.Status == "Loaded"
    if isSamePath(pe.Executable, pythonExe)
        return
    end
    releaseLoadedPyEnv(pe, forceSwitch, "switch MATLAB to the brimfile Python environment");
end

if ~quiet && pe.ExecutionMode ~= "OutOfProcess"
    fprintf("Configuring MATLAB pyenv in OutOfProcess mode:\n  %s\n", pythonExe);
end

pe = pyenv(Version=pythonExe, ExecutionMode="OutOfProcess");
brimfile.internal.py_host_generation(true);
end

function releaseLoadedPyEnv(pe, forceSwitch, actionDesc)
if pe.ExecutionMode == "OutOfProcess"
    if forceSwitch
        terminate(pyenv);
        brimfile.internal.py_host_generation(true);
        return
    end
    isInteractive = ~batchStartupOptionUsed && usejava("desktop");
    if isInteractive
        fprintf("MATLAB already has an OutOfProcess Python session loaded (%s).\n", pe.Executable);
        fprintf("Terminating it to %s will clear all loaded Python modules and variables.\n", actionDesc);
        reply = strtrim(string(input("Terminate the current Python session and continue? [y/N]: ", "s")));
        if strcmpi(reply, "y") || strcmpi(reply, "yes")
            terminate(pyenv);
            brimfile.internal.py_host_generation(true);
            return
        end
        error("brimfile:SwitchCancelled", ...
            "Cancelled by user. Call terminate(pyenv) or brimfile.setup(ForceSwitch=true) when ready.");
    else
        error("brimfile:PythonAlreadyLoaded", ...
            "MATLAB already has a different OutOfProcess Python session loaded (%s). " + ...
            "Run terminate(pyenv) first or call brimfile.setup(ForceSwitch=true).", ...
            pe.Executable);
    end
else
    error("brimfile:PythonLoadedInProcess", ...
        "MATLAB already loaded a different Python interpreter in InProcess mode (%s). " + ...
        "MATLAB cannot change an InProcess Python environment mid-session. " + ...
        "Please restart MATLAB and call brimfile.setup() before invoking other Python code.", ...
        pe.Executable);
end
end

function tf = canImportBrimfileInSession()
try
    py.importlib.import_module("brimfile");
    tf = true;
catch
    tf = false;
end
end

function tf = canImportBrimfileCLI(pythonExe)
tf = false;
if ~isfile(pythonExe)
    return
end
[status, ~] = runCommand([pythonExe, "-c", "import brimfile"], struct());
tf = (status == 0);
end

function verifyBrimfileImport(pythonExe)
try
    py.importlib.import_module("brimfile");
catch ME
    error("brimfile:ImportFailed", ...
        "Configured Python (%s) could not import `brimfile`: %s\n" + ...
        "Install it with: ""%s"" -m pip install ""brimfile[remote-store,export-tiff]"" " + ...
        "or run brimfile.setup(Reinstall=true).", ...
        pythonExe, ME.message, pythonExe);
end
end

function tf = isWindowsStorePython(exePath)
lowerPath = lower(string(exePath));
tf = contains(lowerPath, "windowsapps");
end

function rejectWindowsStorePython(exePath)
if isWindowsStorePython(exePath)
    error("brimfile:WindowsStorePythonUnsupported", ...
        "Microsoft Store Python (%s) is not supported by MATLAB pyenv. " + ...
        "Install standard Python from https://www.python.org/downloads/ or run brimfile.setup() to let uv manage Python automatically.", ...
        exePath);
end
end

%% Uninstall & marker helpers

function uninstallManagedEnv(installDir, envDir, forceSwitch, quiet)
pe = pyenv;
if pe.Status == "Loaded" && startsWithPath(pe.Executable, installDir)
    releaseLoadedPyEnv(pe, forceSwitch, "remove the managed brimfile Python environment");
end

if isfolder(installDir)
    safeRmdir(installDir);
    if ~quiet
        fprintf("Removed managed brimfile Python environment and tools at:\n  %s\n", installDir);
    end
elseif ~quiet
    fprintf("No managed brimfile Python environment found at %s.\n", envDir);
end
end

function tf = isManagedEnvUpToDate(markerFile, packageSpec, pyVer)
tf = false;
if ~isfile(markerFile)
    return
end
try
    data = readMarker(markerFile);
    tf = isfield(data, "packageSpec") && string(data.packageSpec) == packageSpec ...
        && isfield(data, "pythonVersion") && string(data.pythonVersion) == pyVer ...
        && isfield(data, "matlabRelease") && string(data.matlabRelease) == string(version("-release"));
catch
    tf = false;
end
end

function data = readMarker(markerFile)
txt = fileread(markerFile);
data = jsondecode(txt);
end

function writeMarker(markerFile, packageSpec, pyVer, setupMethod)
data = struct( ...
    "packageSpec", char(packageSpec), ...
    "pythonVersion", char(pyVer), ...
    "matlabRelease", version("-release"), ...
    "method", char(setupMethod), ...
    "createdAt", char(datetime("now", "TimeZone", "UTC", "Format", "yyyy-MM-dd'T'HH:mm:ss'Z'")));
fid = fopen(markerFile, "w");
if fid == -1
    return
end
cleanupFid = onCleanup(@() fclose(fid));
fwrite(fid, jsonencode(data, "PrettyPrint", true), "char");
end

%% Interactive confirmation dialog & notices

function confirmSetupIfInteractive(installDir, envDir, pyVer, packageSpec, useUv, autoApprove)
if autoApprove || batchStartupOptionUsed
    return
end

existingUv = "";
if useUv
    existingUv = detectExistingUv(installDir);
end

if usejava("desktop")
    try
        approved = showSetupConfirmationDialog(installDir, envDir, pyVer, packageSpec, useUv, existingUv);
    catch
        approved = showSetupQuestDlgFallback(installDir, envDir, pyVer, packageSpec, useUv, existingUv);
    end
else
    printSetupNotice(installDir, envDir, pyVer, packageSpec, useUv);
    reply = strtrim(string(input("Proceed with setting up the brimfile Python environment? [Y/n]: ", "s")));
    approved = (strlength(reply) == 0) || strcmpi(reply, "y") || strcmpi(reply, "yes");
end

if ~approved
    error("brimfile:SetupCancelled", ...
        "brimfile Python environment setup was cancelled. Nothing was downloaded or installed.\n" + ...
        "To run setup later, call brimfile.setup().\n" + ...
        "To use an existing Python environment instead, call brimfile.setup(PythonPath=""/path/to/python"").");
end
end

function existingUv = detectExistingUv(installDir)
binDir = string(fullfile(installDir, "bin"));
if ispc
    managedUv = string(fullfile(binDir, "uv.exe"));
else
    managedUv = string(fullfile(binDir, "uv"));
end
if isfile(managedUv)
    existingUv = managedUv;
    return
end
existingUv = findSystemUv();
end

function approved = showSetupConfirmationDialog(installDir, envDir, pyVer, packageSpec, useUv, existingUv)
approved = false;

dlgWidth = 640;
dlgHeight = 520;
screenSize = get(0, "ScreenSize");
left = max(40, round((screenSize(3) - dlgWidth) / 2));
bottom = max(40, round((screenSize(4) - dlgHeight) / 2));

fig = uifigure( ...
    "Name", "brimfile — Python Environment Setup", ...
    "Position", [left, bottom, dlgWidth, dlgHeight], ...
    "WindowStyle", "modal", ...
    "Resize", "on", ...
    "UserData", false);
cleanupFig = onCleanup(@() deleteIfValid(fig));
fig.CloseRequestFcn = @(~, ~) closeConfirmationDialog(fig, false);
fig.WindowKeyPressFcn = @(~, evt) onDialogKeyPress(fig, evt);

rootGrid = uigridlayout(fig, [6, 1]);
rootGrid.RowHeight = {"fit", "fit", "fit", "1x", "fit", "fit"};
rootGrid.Padding = [18, 16, 18, 16];
rootGrid.RowSpacing = 10;

% Row 1: Title
titleLbl = uilabel(rootGrid);
titleLbl.Text = "Set up the brimfile Python environment?";
titleLbl.FontSize = 16;
titleLbl.FontWeight = "bold";

% Row 2: Explicit action summary
actionLines = strings(0, 1);
actionLines(end+1, 1) = "brimfile was not found in your active MATLAB Python environment. To continue, brimfile will:";
if useUv
    if strlength(existingUv) > 0
        actionLines(end+1, 1) = "• Use your existing Astral uv executable: " + existingUv;
    else
        actionLines(end+1, 1) = "• Download and install Astral uv into: " + string(fullfile(installDir, "bin"));
    end
    actionLines(end+1, 1) = "• Create a new isolated Python " + pyVer + " virtual environment at: " + envDir;
    actionLines(end+1, 1) = "• Install Python package: " + packageSpec;
    actionLines(end+1, 1) = "• If uv cannot be used (e.g. restricted network), fall back to a local Python 3.11+ venv/pip setup.";
else
    actionLines(end+1, 1) = "• Create a new isolated Python virtual environment (local Python 3.11+) at: " + envDir;
    actionLines(end+1, 1) = "• Install Python package: " + packageSpec;
end
actionLines(end+1, 1) = "• Configure MATLAB pyenv in OutOfProcess mode for this virtual environment.";

summaryLbl = uilabel(rootGrid);
summaryLbl.Text = strjoin(actionLines, newline);
summaryLbl.WordWrap = "on";

% Row 3: Licenses section heading
licTitle = uilabel(rootGrid);
licTitle.Text = "Licenses (click to open in browser):";
licTitle.FontWeight = "bold";

% Row 4: Clickable license links grid
licenseEntries = { ...
    "brimfile — LGPL-3.0-or-later (LICENSE.toml)", "https://github.com/brillouin-imaging/brimfile/blob/main/LICENSE.toml"; ...
    "GNU LGPL v3.0 — Full License Text", "https://www.gnu.org/licenses/lgpl-3.0.html"; ...
    "Astral uv — MIT License", "https://github.com/astral-sh/uv/blob/main/LICENSE-MIT"; ...
    "Astral uv — Apache-2.0 License", "https://github.com/astral-sh/uv/blob/main/LICENSE-APACHE"; ...
    "CPython — PSF-2.0 License", "https://docs.python.org/3/license.html"; ...
    "python-build-standalone — MPL-2.0 License", "https://github.com/astral-sh/python-build-standalone/blob/main/LICENSE"; ...
    "zarr — MIT License", "https://github.com/zarr-developers/zarr-python/blob/main/LICENSE.txt"; ...
    "numpy — BSD-3-Clause License", "https://github.com/numpy/numpy/blob/main/LICENSE.txt"; ...
    "s3fs — BSD-3-Clause License", "https://github.com/fsspec/s3fs/blob/main/LICENSE.txt"; ...
    "tifffile — BSD-3-Clause License", "https://github.com/cgohlke/tifffile/blob/master/LICENSE"};

nEntries = size(licenseEntries, 1);
nRows = ceil(nEntries / 2);
licGrid = uigridlayout(rootGrid, [nRows, 2]);
licGrid.Padding = [4, 2, 4, 2];
licGrid.RowSpacing = 4;
licGrid.ColumnSpacing = 12;
licGrid.RowHeight = repmat({"fit"}, 1, nRows);
licGrid.ColumnWidth = {"1x", "1x"};
licGrid.Scrollable = "on";

for k = 1:nEntries
    hl = uihyperlink(licGrid);
    hl.Text = licenseEntries{k, 1};
    hl.URL = licenseEntries{k, 2};
end

% Row 5: Tip / opt-out note
tipLbl = uilabel(rootGrid);
tipLbl.Text = "To use an existing Python environment instead, click Cancel and run: brimfile.setup(PythonPath=""/path/to/python""). " + ...
    "To remove the managed environment later, run: brimfile.setup(Uninstall=true).";
tipLbl.WordWrap = "on";
tipLbl.FontSize = 11;

% Row 6: Action buttons
btnGrid = uigridlayout(rootGrid, [1, 3]);
btnGrid.ColumnWidth = {"1x", 110, 120};
btnGrid.RowHeight = {"fit"};
btnGrid.Padding = [0, 4, 0, 0];
btnGrid.ColumnSpacing = 10;

spacer = uilabel(btnGrid);
spacer.Text = "";

cancelBtn = uibutton(btnGrid, "push", ...
    "Text", "Cancel", ...
    "ButtonPushedFcn", @(~, ~) closeConfirmationDialog(fig, false));
cancelBtn.Layout.Column = 2;

continueBtn = uibutton(btnGrid, "push", ...
    "Text", "Continue", ...
    "FontWeight", "bold", ...
    "ButtonPushedFcn", @(~, ~) closeConfirmationDialog(fig, true));
continueBtn.Layout.Column = 3;

uiwait(fig);

if isvalid(fig)
    approved = isequal(fig.UserData, true);
end
end

function approved = showSetupQuestDlgFallback(installDir, envDir, pyVer, packageSpec, useUv, existingUv)
if useUv
    if strlength(existingUv) > 0
        uvLine = "Use existing Astral uv at: " + existingUv;
    else
        uvLine = "Download and install Astral uv into: " + string(fullfile(installDir, "bin"));
    end
    msg = sprintf( ...
        "brimfile needs a Python environment to run.\n\n" + ...
        "Actions:\n" + ...
        "- %s\n" + ...
        "- Create a new isolated Python %s virtual environment at:\n  %s\n" + ...
        "- Install %s\n\n" + ...
        "Licenses:\n" + ...
        "- brimfile: LGPL-3.0-or-later (github.com/brillouin-imaging/brimfile/blob/main/LICENSE.toml)\n" + ...
        "- uv: MIT / Apache-2.0 (github.com/astral-sh/uv)\n" + ...
        "- CPython / python-build-standalone: PSF-2.0 / MPL-2.0\n" + ...
        "- Core deps: zarr (MIT), numpy/s3fs/tifffile (BSD-3-Clause)\n\n" + ...
        "Full license links are in THIRD_PARTY_LICENSES.md. Continue?", ...
        uvLine, pyVer, envDir, packageSpec);
else
    msg = sprintf( ...
        "Create a new isolated Python virtual environment at:\n  %s\nand install %s?", ...
        envDir, packageSpec);
end
choice = questdlg(char(msg), "brimfile — Python Environment Setup", "Continue", "Cancel", "Continue");
approved = strcmp(choice, "Continue");
end

function closeConfirmationDialog(fig, accepted)
if isvalid(fig)
    fig.UserData = accepted;
    uiresume(fig);
end
end

function onDialogKeyPress(fig, evt)
if isfield(evt, "Key") || isprop(evt, "Key")
    if strcmp(evt.Key, "escape")
        closeConfirmationDialog(fig, false);
    end
end
end

function deleteIfValid(fig)
if isvalid(fig)
    delete(fig);
end
end

function printSetupNotice(installDir, envDir, pyVer, packageSpec, useUv)
fprintf("\n=== brimfile Python Environment Setup ===\n");
if useUv
    fprintf("This toolbox will use Astral uv (installing uv into %s if not already present on PATH)\n", ...
        fullfile(installDir, "bin"));
    fprintf("and create a new isolated Python %s virtual environment at:\n  %s\n", pyVer, envDir);
else
    fprintf("Creating a new isolated Python virtual environment using local Python at:\n  %s\n", envDir);
end
fprintf("Package specification: %s\n", packageSpec);
fprintf("\nLicenses:\n");
fprintf("  - brimfile (LGPL-3.0-or-later): https://github.com/brillouin-imaging/brimfile/blob/main/LICENSE.toml\n");
fprintf("    (full text: https://www.gnu.org/licenses/lgpl-3.0.html)\n");
if useUv
    fprintf("  - uv (MIT / Apache-2.0): https://github.com/astral-sh/uv/blob/main/LICENSE-MIT | https://github.com/astral-sh/uv/blob/main/LICENSE-APACHE\n");
    fprintf("  - Standalone CPython (PSF-2.0 / MPL-2.0): https://docs.python.org/3/license.html | https://github.com/astral-sh/python-build-standalone/blob/main/LICENSE\n");
end
fprintf("  - Core dependencies: zarr (MIT: https://github.com/zarr-developers/zarr-python/blob/main/LICENSE.txt),\n");
fprintf("    numpy (BSD-3-Clause: https://github.com/numpy/numpy/blob/main/LICENSE.txt),\n");
fprintf("    s3fs (BSD-3-Clause: https://github.com/fsspec/s3fs/blob/main/LICENSE.txt),\n");
fprintf("    tifffile (BSD-3-Clause: https://github.com/cgohlke/tifffile/blob/master/LICENSE)\n");
fprintf("Tip: To use an existing Python environment instead, call brimfile.setup(PythonPath=""/path/to/python"").\n");
fprintf("     To remove the managed environment later, call brimfile.setup(Uninstall=true).\n\n");
end

function [status, out] = runCommand(args, envVars)
% Temporarily apply environment variables and restore on exit
fields = fieldnames(envVars);
prevVals = cell(size(fields));
for k = 1:numel(fields)
    name = fields{k};
    prevVals{k} = getenv(name);
    setenv(name, char(envVars.(name)));
end
cleanupEnv = onCleanup(@() restoreEnvVars(fields, prevVals));

quoted = strings(size(args));
for k = 1:numel(args)
    arg = string(args(k));
    if ispc
        % Escape backslashes before quotes and trailing backslashes per
        % Windows CommandLineToArgvW rules. Do NOT wrap the full command in
        % an extra pair of outer quotes: MATLAB's system() already passes
        % the command through cmd.exe /c with its own outer quoting, so an
        % extra pair produces ""exe"..." and triggers Win32 error 123.
        arg = regexprep(arg, '(\\*)"', '$1$1\\"');
        arg = regexprep(arg, '(\\+)$', '$1$1');
        quoted(k) = """" + arg + """";
    else
        arg = replace(arg, "'", "'""'""'");
        quoted(k) = "'" + arg + "'";
    end
end
cmd = strjoin(quoted, " ");

[status, out] = system(char(cmd));
end

function restoreEnvVars(fields, prevVals)
for k = 1:numel(fields)
    setenv(fields{k}, prevVals{k});
end
end

function tf = isSamePath(p1, p2)
n1 = normalizePath(p1);
n2 = normalizePath(p2);
if ispc
    tf = strcmpi(n1, n2);
else
    tf = strcmp(n1, n2);
end
end

function tf = startsWithPath(childPath, parentDir)
c = normalizePath(childPath);
p = normalizePath(parentDir);
if ~endsWith(p, filesep)
    p = p + filesep;
end
if ispc
    tf = startsWith(c, p, "IgnoreCase", true) || strcmpi(c, normalizePath(parentDir));
else
    tf = startsWith(c, p) || strcmp(c, normalizePath(parentDir));
end
end

function p = normalizePath(rawPath)
% Normalize path separators and trailing slashes WITHOUT dereferencing
% symlinks (so venv/bin/python stays distinct from its base interpreter).
p = strtrim(string(rawPath));
if strlength(p) == 0
    return
end
sep = string(filesep);
doubleSep = sep + sep;
p = replace(p, ["/", "\"], sep);
% Collapse duplicate separators (preserving UNC \\ prefix on Windows)
isUnc = ispc && startsWith(p, "\\");
while contains(p, doubleSep)
    p = replace(p, doubleSep, sep);
end
if isUnc
    p = "\" + p;
end
if strlength(p) > 1 && endsWith(p, sep)
    if ~(ispc && strlength(p) == 3 && endsWith(p, ":\"))
        p = strip(p, "right", sep);
    end
end
end

function safeRmdir(folderPath)
if isfolder(folderPath)
    try
        rmdir(folderPath, "s");
    catch
    end
end
end
