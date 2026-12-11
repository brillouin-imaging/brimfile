classdef (SharedTestFixtures = {BrimfilePythonFixture}) BrimfileToolboxTest < matlab.unittest.TestCase
    %BrimfileToolboxTest - Environment, enums, signatures, and packaging tests

    properties (TestParameter)
        EnumClass = struct( ...
            "StoreType", "brimfile.StoreType", ...
            "Quantity", "brimfile.Quantity", ...
            "PeakType", "brimfile.PeakType", ...
            "FitModel", "brimfile.FitModel", ...
            "MetadataType", "brimfile.MetadataType", ...
            "MetadataItemValidity", "brimfile.MetadataItemValidity", ...
            "SubType", "brimfile.SubType", ...
            "ValidationLevel", "brimfile.ValidationLevel", ...
            "ValidationType", "brimfile.ValidationType", ...
            "ImmersionMedium", "brimfile.metadata.ImmersionMedium", ...
            "SignalType", "brimfile.metadata.SignalType", ...
            "PhononsMeasured", "brimfile.metadata.PhononsMeasured", ...
            "PolarizationProbedAnalyzed", "brimfile.metadata.PolarizationProbedAnalyzed", ...
            "ScanningStrategy", "brimfile.metadata.ScanningStrategy", ...
            "SpectrometerType", "brimfile.metadata.SpectrometerType", ...
            "DetectorType", "brimfile.metadata.DetectorType")
    end

    methods (Access = private)
        function fx = getEnvFixture(testCase)
            %getEnvFixture - Retrieve the shared BrimfilePythonFixture instance
            fx = testCase.getSharedTestFixtures("BrimfilePythonFixture");
        end
    end

    methods (Test)
        function testInitVersionAndOutOfProcessMode(testCase)
            pe = pyenv;
            testCase.verifyEqual(string(pe.ExecutionMode), "OutOfProcess");
            testCase.verifyEqual(string(pe.Status), "Loaded");

            brim = brimfile.init();
            testCase.verifyNotEmpty(brim);

            ver = brimfile.version();
            testCase.verifyClass(ver, "string");
            testCase.verifyGreaterThan(strlength(ver), 0);
        end

        function testInitInvalidatesCacheAfterHostReplacement(testCase)
            mod1 = brimfile.init();
            ver1 = string(py.getattr(mod1, "__version__"));
            testCase.verifyGreaterThan(strlength(ver1), 0);

            % Simulate setup terminating the worker and importing brimfile
            % in a fresh host (leaving pyenv.Status == "Loaded")
            terminate(pyenv);
            brimfile.internal.py_host_generation(true);
            py.importlib.import_module("brimfile");

            mod2 = brimfile.init();
            testCase.verifyEqual(string(py.getattr(mod2, "__version__")), ver1);

            % Also verify PID change alone invalidates the cache even when
            % the host was replaced outside brimfile.setup
            terminate(pyenv);
            py.importlib.import_module("brimfile");

            mod3 = brimfile.init();
            testCase.verifyEqual(string(py.getattr(mod3, "__version__")), ver1);
        end

        function testSetupFastPathReuse(testCase)
            fx = testCase.getEnvFixture();
            envInfo = brimfile.setup( ...
                InstallDir=fx.TempInstallDir, ...
                PackageSpec=fx.PackageSpec, ...
                Quiet=true);

            testCase.verifyEqual(envInfo.Method, fx.EnvInfo.Method);
            testCase.verifyTrue(isfile(envInfo.Executable));
        end

        function testEnumRoundTrip(testCase, EnumClass)
            members = enumeration(EnumClass);
            testCase.verifyNotEmpty(members);

            firstMember = members(1);
            pyEnum = firstMember.to_python();
            roundTripped = feval(EnumClass + ".from_python", pyEnum);
            testCase.verifyEqual(roundTripped, firstMember);

            fromName = feval(EnumClass + ".from_python", string(firstMember));
            testCase.verifyEqual(fromName, firstMember);

            fromValue = feval(EnumClass + ".from_python", firstMember.Value);
            testCase.verifyEqual(fromValue, firstMember);
        end

        function testPy2MatConversions(testCase)
            brimfile.init();

            testCase.verifyEmpty(brimfile.py2mat(py.None));
            testCase.verifyEqual(brimfile.py2mat(py.str("hello")), "hello");
            testCase.verifyEqual(brimfile.py2mat(py.int(int32(7))), 7);
            testCase.verifyEqual(brimfile.py2mat(py.bool(true)), true);

            pyArr = py.numpy.array(single([1.5, 2.5]));
            matArr = brimfile.py2mat(pyArr);
            testCase.verifyClass(matArr, "single");
            testCase.verifyEqual(matArr, single([1.5, 2.5]), AbsTol=single(1e-6));

            % Non-native-endian integer and float arrays preserve exact dtype & precision
            bigInt = int64(9007199254740993);
            pyBeI64 = py.numpy.array(py.list({py.int(bigInt)}), dtype=">i8");
            matBeI64 = brimfile.py2mat(pyBeI64);
            testCase.verifyClass(matBeI64, "int64");
            testCase.verifyEqual(matBeI64, bigInt);

            pyBeU64 = py.numpy.array(py.list({py.int(uint64(9007199254740995))}), dtype=">u8");
            matBeU64 = brimfile.py2mat(pyBeU64);
            testCase.verifyClass(matBeU64, "uint64");
            testCase.verifyEqual(matBeU64, uint64(9007199254740995));

            pyBeF32 = py.numpy.array(py.list({1.25, 2.5}), dtype=">f4");
            matBeF32 = brimfile.py2mat(pyBeF32);
            testCase.verifyClass(matBeF32, "single");
            testCase.verifyEqual(matBeF32, single([1.25, 2.5]), AbsTol=single(1e-6));

            pyDict = py.dict(a=int32(1), b="text");
            s = brimfile.py2mat(pyDict);
            testCase.verifyEqual(s.a, 1);
            testCase.verifyEqual(s.b, "text");
        end

        function testRejectWindowsStorePython(testCase)
            fakeStorePy = "C:\Users\tester\AppData\Local\Microsoft\WindowsApps\python3.11.exe";
            testCase.verifyError( ...
                @() brimfile.setup(PythonPath=fakeStorePy, Quiet=true), ...
                "brimfile:WindowsStorePythonUnsupported");
        end

        function testUninstallRemovesManagedFolder(testCase)
            dummyDir = string(tempname);
            mkdir(fullfile(dummyDir, "venv"));
            testCase.verifyTrue(isfolder(dummyDir));

            info = brimfile.setup(InstallDir=dummyDir, Uninstall=true, Quiet=true);
            testCase.verifyEqual(info.Method, "uninstalled");
            testCase.verifyFalse(isfolder(dummyDir));
        end

        function testFunctionSignaturesJsonValid(testCase)
            fx = testCase.getEnvFixture();
            sigFile = fullfile(fx.ToolboxFolder, "resources", "functionSignatures.json");
            testCase.verifyTrue(isfile(sigFile));

            report = validateFunctionSignaturesJSON(sigFile);
            testCase.verifyEmpty(report);
        end

        function testToolboxPackagingMetadataAndReleaseLimits(testCase)
            fx = testCase.getEnvFixture();
            opts = matlab.addons.toolbox.ToolboxOptions(fx.ProjectFile);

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
            hasMac = (isfield(opts.SupportedPlatforms, "Mac") && logical(opts.SupportedPlatforms.Mac)) || ...
                (isfield(opts.SupportedPlatforms, "Maci64") && logical(opts.SupportedPlatforms.Maci64));
            testCase.verifyTrue(hasMac);
            testCase.verifyTrue(logical(opts.SupportedPlatforms.MatlabOnline));

            % Getting Started guide, signatures, examples, and licenses are packaged
            testCase.verifyTrue(endsWith(string(opts.ToolboxGettingStartedGuide), "GettingStarted.m"));
            files = string(opts.ToolboxFiles);
            testCase.verifyTrue(any(endsWith(files, "LICENSE.txt")));
            testCase.verifyTrue(any(endsWith(files, "THIRD_PARTY_LICENSES.md")));
            testCase.verifyTrue(any(endsWith(files, "functionSignatures.json")));
            testCase.verifyTrue(any(endsWith(files, "demos.xml")));
            testCase.verifyFalse(any(endsWith(files, ".DS_Store")));
        end
    end
end
