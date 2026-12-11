classdef BrimfilePythonFixture < matlab.unittest.fixtures.Fixture
    %BrimfilePythonFixture - Shared test fixture configuring brimfile Python
    %   Adds MATLAB/brimfile/toolbox to the path and configures an isolated
    %   Python virtual environment once across all test classes.

    properties (SetAccess = private)
        RepoRoot (1,1) string = "" % Repository root folder
        ToolboxFolder (1,1) string = "" % Path to MATLAB/brimfile/toolbox
        ProjectFile (1,1) string = "" % Path to MATLAB/brimfile/brimfile.prj
        TempInstallDir (1,1) string = "" % Managed Python install root
        PackageSpec (1,1) string = "" % Local editable/path package spec
        EnvInfo struct = struct() % Struct returned by brimfile.setup
        OwnsInstallDir (1,1) logical = true % True when fixture created TempInstallDir
    end

    properties (Access = private)
        AddedPath (1,1) logical = false
    end

    methods
        function setup(fixture)
            %setup - Configure toolbox path and isolated Python environment
            testsDir = string(fileparts(mfilename("fullpath")));
            fixture.RepoRoot = string(fileparts(fileparts(testsDir)));
            fixture.ToolboxFolder = string(fullfile( ...
                fixture.RepoRoot, "MATLAB", "brimfile", "toolbox"));
            fixture.ProjectFile = string(fullfile( ...
                fixture.RepoRoot, "MATLAB", "brimfile", "brimfile.prj"));

            if ~contains(string(path), fixture.ToolboxFolder)
                addpath(fixture.ToolboxFolder);
                fixture.AddedPath = true;
            end

            overrideDir = strtrim(string(getenv("BRIMFILE_TEST_ENV_DIR")));
            if strlength(overrideDir) > 0
                fixture.TempInstallDir = overrideDir;
                fixture.OwnsInstallDir = false;
            else
                fixture.TempInstallDir = string(tempname);
                fixture.OwnsInstallDir = true;
            end

            fixture.PackageSpec = fixture.RepoRoot + "[remote-store,export-tiff]";
            fixture.EnvInfo = brimfile.setup( ...
                InstallDir=fixture.TempInstallDir, ...
                PackageSpec=fixture.PackageSpec, ...
                AutoApprove=true, ...
                ForceSwitch=true);
        end

        function teardown(fixture)
            %teardown - Remove temporary Python environment and path entry
            if fixture.OwnsInstallDir
                try
                    brimfile.setup( ...
                        InstallDir=fixture.TempInstallDir, ...
                        Uninstall=true, ...
                        ForceSwitch=true, ...
                        Quiet=true);
                catch
                end
            end

            if fixture.AddedPath && contains(string(path), fixture.ToolboxFolder)
                rmpath(fixture.ToolboxFolder);
            end
        end
    end
end
