function plan = buildfile
%BUILDFILE - Build plan for checking, testing, and packaging brimfile
%   Run from MATLAB/brimfile:
%     buildtool clean
%     buildtool check
%     buildtool test
%     buildtool coverage
%     buildtool package
%     buildtool package(ToolboxVersion="1.8.0")

import matlab.buildtool.tasks.CleanTask
import matlab.buildtool.tasks.CodeIssuesTask
import matlab.buildtool.tasks.TestTask

plan = buildplan(localfunctions);

plan("clean") = CleanTask;

plan("check") = CodeIssuesTask("toolbox", ...
    WarningThreshold=0);

plan("test") = TestTask("../tests", ...
    SourceFiles="toolbox") ...
    .addCodeCoverage(fullfile("results", "coverage.mat"));

plan("coverage").Dependencies = "test";
plan("package").Dependencies = "check";
plan.DefaultTasks = ["check", "test"];
end

function coverageTask(context)
% Report statement code coverage from TestTask results (advisory).
coverageFile = fullfile(context.Plan.RootFolder, "results", "coverage.mat");
if ~isfile(coverageFile)
    context.log("Coverage data not found -- skipping. Run `buildtool test` first.");
    return
end

data = load(coverageFile);
varNames = fieldnames(data);
if isempty(varNames)
    context.log("Coverage MAT-file is empty -- skipping.");
    return
end
covResult = data.(varNames{1});
summary = coverageSummary(covResult, "statement");
totalStatements = sum(summary(:, 2));
if totalStatements == 0
    context.log("No executable statements recorded in coverage report.");
    return
end

lineRate = sum(summary(:, 1)) / totalStatements;
context.log(sprintf("Overall statement coverage: %.1f%% (%d/%d)", ...
    lineRate * 100, sum(summary(:, 1)), totalStatements));
for i = 1:size(summary, 1)
    if summary(i, 2) > 0
        [~, name, ext] = fileparts(covResult(i).Filename);
        context.log(sprintf("  %s%s: %d/%d statements", ...
            name, ext, summary(i, 1), summary(i, 2)));
    end
end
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
context.assertTrue(isfile(opts.OutputFile), "Toolbox .mltbx package was not created.");
info = dir(opts.OutputFile);
context.log(sprintf("Packaged toolbox: %s (v%s, MATLAB >= %s, %.1f KB)", ...
    opts.OutputFile, opts.ToolboxVersion, opts.MinimumMatlabRelease, info.bytes / 1024));
end
