classdef BrimfileToolboxTest < matlab.unittest.TestCase
    %BRIMFILETOOLBOXTEST End-to-end tests for the brimfile MATLAB toolbox.

    properties (Access = private)
        RepoRoot (1,1) string
        ToolboxFolder (1,1) string
        ProjectFile (1,1) string
        TempInstallDir (1,1) string
        PackageSpec (1,1) string
        AddedPath (1,1) logical = false
    end

    methods (TestClassSetup)
        function setupEnvironment(testCase)
            testsDir = string(fileparts(mfilename("fullpath")));
            testCase.RepoRoot = string(fileparts(fileparts(testsDir)));
            testCase.ToolboxFolder = string(fullfile(testCase.RepoRoot, "MATLAB", "brimfile", "toolbox"));
            testCase.ProjectFile = string(fullfile(testCase.RepoRoot, "MATLAB", "brimfile", "brimfile.prj"));

            if ~contains(string(path), testCase.ToolboxFolder)
                addpath(testCase.ToolboxFolder);
                testCase.AddedPath = true;
            end

            testCase.TempInstallDir = string(tempname);
            testCase.PackageSpec = testCase.RepoRoot + "[remote-store,export-tiff]";

            envInfo = brimfile.setup( ...
                InstallDir=testCase.TempInstallDir, ...
                PackageSpec=testCase.PackageSpec, ...
                AutoApprove=true, ...
                ForceSwitch=true);

            testCase.verifyEqual(envInfo.Method, "uv");
            testCase.verifyTrue(isfile(envInfo.Executable));
        end
    end

    methods (TestClassTeardown)
        function teardownEnvironment(testCase)
            try
                brimfile.setup( ...
                    InstallDir=testCase.TempInstallDir, ...
                    Uninstall=true, ...
                    ForceSwitch=true, ...
                    Quiet=true);
            catch
            end

            if testCase.AddedPath && contains(string(path), testCase.ToolboxFolder)
                rmpath(testCase.ToolboxFolder);
            end
        end
    end

    methods (Test)
        function testInitAndOutOfProcessMode(testCase)
            pe = pyenv;
            testCase.verifyEqual(string(pe.ExecutionMode), "OutOfProcess");
            testCase.verifyEqual(string(pe.Status), "Loaded");

            brim = brimfile.init();
            testCase.verifyTrue(~isempty(brim));

            c = brimfile.const();
            testCase.verifyTrue(isfield(c, "StoreType"));
            testCase.verifyTrue(isfield(c, "AnalysisResults"));
        end

        function testSetupFastPathReuse(testCase)
            envInfo = brimfile.setup( ...
                InstallDir=testCase.TempInstallDir, ...
                PackageSpec=testCase.PackageSpec, ...
                Quiet=true);

            testCase.verifyEqual(envInfo.Method, "uv");
            testCase.verifyTrue(isfile(envInfo.Executable));
        end

        function testWriteAndReadRoundTrip(testCase)
            tmpRoot = string(tempname);
            mkdir(tmpRoot);
            cleanupTmp = onCleanup(@() rmdir(tmpRoot, "s")); %#ok<NASGU>

            brimPath = string(fullfile(tmpRoot, "sample.brim.zarr"));

            % Populate a valid brim file via Python API using modern name=value syntax
            brim = brimfile.init();
            pyFile = brim.File.create(brimPath);

            psd = ones(2, 3, 4, 8);
            freq = linspace(6, 9, 8);
            pyPsd = py.numpy.array(psd);
            pyFreq = py.numpy.array(freq);
            pyPx = py.tuple({1.0, 0.5, 0.5});

            pyData = pyFile.create_data_group(pyPsd, pyFreq, pyPx, name="test_group");
            mdWriter = brimfile.Metadata(pyData.get_metadata());
            mdWriter.add(brim.Metadata.Type.Experiment, ...
                py.dict(Temperature=brim.Metadata.Item(22.5, "C")));

            shiftArr = py.numpy.full(py.tuple({int32(2), int32(3), int32(4)}), 7.5);
            widthArr = py.numpy.full(py.tuple({int32(2), int32(3), int32(4)}), 0.4);
            resDict = py.dict( ...
                shift=shiftArr, shift_units="GHz", ...
                width=widthArr, width_units="GHz");
            pyData.create_analysis_results_group(resDict, resDict, ...
                name="test_fit", ...
                fit_model=brim.Data.AnalysisResults.FitModel.Lorentzian);
            pyFile.close();

            % Read back through MATLAB wrapper classes
            f = brimfile.File(brimPath);
            cleanupFile = onCleanup(@() f.close()); %#ok<NASGU>

            testCase.verifyTrue(f.is_read_only());

            groups = f.list_data_groups();
            testCase.verifyNotEmpty(groups);

            d = f.get_data();
            testCase.verifyEqual(string(d.get_name()), "test_group");

            [specPsd, specFreq, ~, ~] = d.get_spectrum_in_image([0, 0, 0]);
            testCase.verifyEqual(numel(specPsd), 8);
            testCase.verifyEqual(numel(specFreq), 8);

            md = d.get_metadata();
            mdStruct = md.all_to_dict();
            testCase.verifyTrue(isstruct(mdStruct));

            ar = d.get_analysis_results();
            testCase.verifyEqual(string(ar.get_name()), "test_fit");

            Quantity = brimfile.const().AnalysisResults.Quantity;
            [img, ~] = ar.get_image(Quantity.Shift);
            testCase.verifyEqual(size(img), [2, 3, 4]);
            testCase.verifyEqual(double(img(1, 1, 1)), 7.5, AbsTol=1e-6);
            testCase.verifyEqual(string(ar.get_units(Quantity.Shift)), "GHz");
        end

        function testRejectWindowsStorePython(testCase)
            fakeStorePy = "C:\Users\tester\AppData\Local\Microsoft\WindowsApps\python3.11.exe";
            testCase.verifyError( ...
                @() brimfile.setup(PythonPath=fakeStorePy, Quiet=true), ...
                "brimfile:WindowsStorePythonUnsupported");
        end

        function testToolboxPackagingMetadataAndReleaseLimits(testCase)
            opts = matlab.addons.toolbox.ToolboxOptions(testCase.ProjectFile);

            % Restricts installation to MATLAB R2023b and later
            testCase.verifyEqual(string(opts.MinimumMatlabRelease), "R2023b");
            testCase.verifyEqual(string(opts.MaximumMatlabRelease), "");

            % No stale conda-pack RequiredAdditionalSoftware
            testCase.verifyEmpty(opts.RequiredAdditionalSoftware);
            testCase.verifyEmpty(opts.RequiredAddons);

            % Explicitly states uv + venv installation and links licenses
            desc = string(opts.Description);
            testCase.verifyTrue(contains(desc, "uv"));
            testCase.verifyTrue(contains(desc, "virtual environment"));
            testCase.verifyTrue(contains(desc, "LGPL-3.0"));
            testCase.verifyTrue(contains(desc, "https://github.com/astral-sh/uv/blob/main/LICENSE-MIT"));
            testCase.verifyTrue(contains(desc, "https://github.com/astral-sh/uv/blob/main/LICENSE-APACHE"));
            testCase.verifyTrue(contains(desc, "https://docs.python.org/3/license.html"));
            testCase.verifyTrue(contains(desc, "https://github.com/brillouin-imaging/brimfile/blob/main/LICENSE.toml"));
            testCase.verifyFalse(contains(desc, "prevedel-lab"));

            % Supported platforms include Windows, Linux, macOS, and MATLAB Online
            testCase.verifyTrue(logical(opts.SupportedPlatforms.Win64));
            testCase.verifyTrue(logical(opts.SupportedPlatforms.Glnxa64));
            if isfield(opts.SupportedPlatforms, "Mac")
                testCase.verifyTrue(logical(opts.SupportedPlatforms.Mac));
            else
                testCase.verifyTrue(logical(opts.SupportedPlatforms.Maci64));
            end
            testCase.verifyTrue(logical(opts.SupportedPlatforms.MatlabOnline));

            % Getting Started guide and license files are packaged
            testCase.verifyTrue(endsWith(string(opts.ToolboxGettingStartedGuide), "GettingStarted.m"));
            files = string(opts.ToolboxFiles);
            testCase.verifyTrue(any(endsWith(files, "LICENSE.txt")));
            testCase.verifyTrue(any(endsWith(files, "THIRD_PARTY_LICENSES.md")));
            testCase.verifyFalse(any(endsWith(files, ".DS_Store")));
        end

        function testUninstallRemovesManagedFolder(testCase)
            dummyDir = string(tempname);
            mkdir(fullfile(dummyDir, "venv"));
            testCase.verifyTrue(isfolder(dummyDir));

            info = brimfile.setup(InstallDir=dummyDir, Uninstall=true, Quiet=true);
            testCase.verifyEqual(info.Method, "uninstalled");
            testCase.verifyFalse(isfolder(dummyDir));
        end
    end
end
