function plan = buildfile
%BUILDFILE Build plan for checking, testing, and packaging the brimfile MATLAB toolbox.
%   Run from MATLAB/brimfile:
%     buildtool check
%     buildtool test
%     buildtool package
%     buildtool package(ToolboxVersion="1.8.0")

import matlab.buildtool.tasks.CodeIssuesTask
import matlab.buildtool.tasks.TestTask

plan = buildplan(localfunctions);

plan("check") = CodeIssuesTask("toolbox", ...
    WarningThreshold=0);

plan("test") = TestTask("../tests/BrimfileToolboxTest.m", ...
    SourceFiles="toolbox");

plan("package").Dependencies = "check";
plan.DefaultTasks = ["check", "test"];
end

function packageTask(context, options)
% Package the brimfile toolbox into an installable .mltbx file.
arguments
    context
    options.ToolboxVersion (1,1) string = ""
    options.OutputFile (1,1) string = ""
end

projectRoot = context.Plan.RootFolder;
projectFile = fullfile(projectRoot, "brimfile.prj");
toolboxFolder = fullfile(projectRoot, "toolbox");

opts = matlab.addons.toolbox.ToolboxOptions(projectFile);

% Ensure release compatibility restricts installation to MATLAB R2023b+
opts.MinimumMatlabRelease = "R2023b";
opts.MaximumMatlabRelease = "";

% No pre-bundled conda venvs or RequiredAdditionalSoftware
opts.RequiredAdditionalSoftware = struct( ...
    "Name", {}, "Platform", {}, "DownloadURL", {}, "LicenseURL", {});

% Enable all supported platforms (handling R2025b Maci64 vs R2026a+ Mac)
opts.SupportedPlatforms.Win64 = true;
opts.SupportedPlatforms.Glnxa64 = true;
if isfield(opts.SupportedPlatforms, "Mac")
    opts.SupportedPlatforms.Mac = true;
elseif isfield(opts.SupportedPlatforms, "Maci64")
    opts.SupportedPlatforms.Maci64 = true;
end
if isfield(opts.SupportedPlatforms, "MatlabOnline")
    opts.SupportedPlatforms.MatlabOnline = true;
end

% Set Getting Started Guide
gettingStarted = fullfile(toolboxFolder, "GettingStarted.m");
if isfile(gettingStarted)
    opts.ToolboxGettingStartedGuide = gettingStarted;
end

% Override version if requested (e.g., from a CI release tag)
if strlength(strtrim(options.ToolboxVersion)) > 0
    opts.ToolboxVersion = strtrim(options.ToolboxVersion);
end

% Output file path
if strlength(strtrim(options.OutputFile)) > 0
    opts.OutputFile = strtrim(options.OutputFile);
else
    opts.OutputFile = fullfile(projectRoot, "brimfile.mltbx");
end

matlab.addons.toolbox.packageToolbox(opts);
fprintf("Packaged toolbox: %s (v%s, MATLAB >= %s)\n", ...
    opts.OutputFile, opts.ToolboxVersion, opts.MinimumMatlabRelease);
end
