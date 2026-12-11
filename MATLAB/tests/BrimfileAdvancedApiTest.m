classdef (SharedTestFixtures = {BrimfilePythonFixture}) BrimfileAdvancedApiTest < matlab.unittest.TestCase
    %BrimfileAdvancedApiTest - Sparse, Calibration, VIPA, physics, fitting, validation

    methods (Test)
        function testSparseDataCalibrationAndSinglePointVIPA(testCase)
            tmpRoot = string(tempname);
            mkdir(tmpRoot);
            testCase.addTeardown(@() rmdir(tmpRoot, "s"));
            brimPath = string(fullfile(tmpRoot, "sparse_vipa.brim.zarr"));

            nSpectra = 4;
            nFreq = 16;
            psd = reshape(1:(nSpectra * nFreq), [nSpectra, nFreq]);
            freq = linspace(6.0, 9.0, nFreq);

            % 1x2x3 Cartesian visualisation with empty (-1) pixels
            cv = int32(-ones(1, 2, 3));
            cv(1, 1, 1) = 0;
            cv(1, 1, 2) = 1;
            cv(1, 2, 1) = 2;
            cv(1, 2, 3) = 3;

            scanning = struct( ...
                Cartesian_visualisation=cv, ...
                Cartesian_visualisation_pixel=[NaN, 0.5, 0.5], ...
                Cartesian_visualisation_pixel_unit="um");

            f = brimfile.File.create(brimPath);
            testCase.addTeardown(@() f.close());

            d0 = f.create_data_group_sparse(psd, freq, scanning, name="sparse_0");
            d1 = f.create_data_group_sparse(psd, freq, scanning, name="sparse_1");

            % Empty sparse pixel [0, 0, 2] (-1 in cv) returns [] / missing cleanly
            [emptyPsd, emptyFreq, emptyPsdU, emptyFreqU] = d0.get_spectrum_in_image([0, 0, 2]);
            testCase.verifyEmpty(emptyPsd);
            testCase.verifyEmpty(emptyFreq);
            testCase.verifyTrue(ismissing(emptyPsdU));
            testCase.verifyTrue(ismissing(emptyFreqU));

            % Valid sparse pixel [0, 1, 2] maps to spectrum index 3
            [validPsd, ~] = d0.get_spectrum_in_image([0, 1, 2]);
            testCase.verifyEqual(double(validPsd(:).'), double(psd(4, :)), AbsTol=1e-9);

            % Calibration with 2 materials + same_as link on d1
            calMat0 = struct(spectra=ones(2, nFreq) * 10, shift=7.5, shift_units="GHz");
            calMat1 = struct(spectra=ones(2, nFreq) * 20, shift=5.6, shift_units="GHz");
            calIdx = int32([0, 0, 1, 1]);

            cal0 = d0.create_calibration_group( ...
                index=calIdx, ...
                calibration_data=[calMat0, calMat1], ...
                attributes=struct(Temperature=brimfile.MetadataItem(22.5, "C")));
            d1.create_calibration_group(same_as=0);

            testCase.verifyEqual(cal0.list_calibration_materials(), [0, 1]);
            [cSpec, cShift] = cal0.get_spectrum_at_coor([0, 1, 2], 1);
            testCase.verifyEqual(cSpec(1), 20, AbsTol=1e-9);
            testCase.verifyEqual(cShift.value, 5.6, AbsTol=1e-9);
            testCase.verifyEqual(cShift.units, "GHz");

            % Verify same_as link resolves calibration from d0
            cal1 = d1.get_calibration();
            testCase.verifyEqual(cal1.list_calibration_materials(), [0, 1]);

            % AnalysisResults on sparse data
            ar = d0.create_analysis_results_group( ...
                struct(shift=[7.1, 7.2, 7.3, 7.4], shift_units="GHz"));
            [sparseImg, ~] = ar.get_image(brimfile.Quantity.Shift);
            testCase.verifyTrue(isnan(sparseImg(1, 1, 3)));
            testCase.verifyEqual(sparseImg(1, 2, 3), 7.4, AbsTol=1e-6);

            % SinglePoint_VIPA subtype helpers
            rawFrames = reshape(1:(nSpectra * 8 * 8), [nSpectra, 8, 8]);
            brimfile.subtypes.single_point_VIPA.add_rawdata(d0, rawFrames);

            testCase.verifyEqual(f.subtype, brimfile.SubType.SinglePoint_VIPA_v0_1);
            testCase.verifyEqual(brimfile.subtypes.get_subtype(f), brimfile.SubType.SinglePoint_VIPA_v0_1);

            rawCalDict = dictionary(0, {ones(2, 8, 8) * 3}, 1, {ones(2, 8, 8) * 4});
            brimfile.subtypes.single_point_VIPA.add_rawdata_calibration(cal0, rawCalDict);

            slCalDict = dictionary(0, {[1, 2, 6, 7]}, 1, {[0, 1, 5, 6]});
            brimfile.subtypes.single_point_VIPA.add_calibration_spectral_line( ...
                cal0, slCalDict, linewidth=2.5);

            brimfile.subtypes.single_point_VIPA.add_analysis_results_spectral_line( ...
                ar, [2, 3, 6, 7], linewidth=1.75);

            % Retrieve raw spectrum using AnalysisResults spectral line
            [rawFrame, slAr, lwAr] = brimfile.subtypes.single_point_VIPA.get_raw_spectrum_in_image( ...
                d0, [0, 1, 2], analysis_results=ar);
            testCase.verifyEqual(size(rawFrame), [8, 8]);
            testCase.verifyEqual(double(slAr(:).'), [2, 3, 6, 7], AbsTol=1e-9);
            testCase.verifyEqual(lwAr, 1.75, AbsTol=1e-9);

            % Retrieve raw spectrum falling back to Calibration spectral line
            [~, slCalFallback, lwCalFallback] = ...
                brimfile.subtypes.single_point_VIPA.get_raw_spectrum_in_image(d0, [0, 0, 0]);
            testCase.verifyEqual(double(slCalFallback(:).'), [1, 2, 6, 7], AbsTol=1e-9);
            testCase.verifyEqual(lwCalFallback, 2.5, AbsTol=1e-9);

            % Retrieve raw calibration spectrum for material 1
            [rawCalFrame, slCal1, lwCal1] = ...
                brimfile.subtypes.single_point_VIPA.get_raw_calibration_spectrum_at_coor( ...
                cal0, [0, 0, 0], 1);
            testCase.verifyEqual(size(rawCalFrame), [8, 8]);
            testCase.verifyEqual(rawCalFrame(1, 1), 4, AbsTol=1e-9);
            testCase.verifyEqual(double(slCal1(:).'), [0, 1, 5, 6], AbsTol=1e-9);
            testCase.verifyEqual(lwCal1, 2.5, AbsTol=1e-9);
        end

        function testSingletonAxesAcrossAnalysisCalibrationAndVIPA(testCase)
            tmpRoot = string(tempname);
            mkdir(tmpRoot);
            testCase.addTeardown(@() rmdir(tmpRoot, "s"));
            brimPath = string(fullfile(tmpRoot, "singleton_axes.brim.zarr"));

            nSpectra = 4;
            nFreq = 16;
            freq = linspace(6.0, 9.0, nFreq);
            cv = int32(reshape(0:3, [1, 2, 2]));
            scanning = struct( ...
                Cartesian_visualisation=cv, ...
                Cartesian_visualisation_pixel=[NaN, 0.5, 0.5], ...
                Cartesian_visualisation_pixel_unit="um");

            f = brimfile.File.create(brimPath);
            testCase.addTeardown(@() f.close());

            % 1. Sparse PSD with a singleton parameter axis: shape (4, 1, 16)
            psdParam = ones(nSpectra, 1, nFreq);
            dPar = f.create_data_group_sparse(psdParam, freq, scanning, name="sparse_param");
            shiftCol = [7.1; 7.2; 7.3; 7.4];
            arPar = dPar.create_analysis_results_group( ...
                struct(shift=shiftCol, shift_units="GHz"));
            arPar.add_data([], struct(shift=-shiftCol, shift_units="GHz"));
            [imgAS, ~] = arPar.get_image(brimfile.Quantity.Shift, brimfile.PeakType.AntiStokes);
            [imgS, ~] = arPar.get_image(brimfile.Quantity.Shift, brimfile.PeakType.Stokes);
            testCase.verifyEqual(imgAS(1, 2, 2), 7.4, AbsTol=1e-6);
            testCase.verifyEqual(imgS(1, 2, 2), -7.4, AbsTol=1e-6);

            % 2. Column-vector calibration spectra (2, 1) must not be transposed
            psdBase = ones(nSpectra, nFreq);
            dCal = f.create_data_group_sparse(psdBase, freq, scanning, name="sparse_cal");
            calCol = dCal.create_calibration_group( ...
                index=int32([0, 1, 0, 1]), ...
                calibration_data=struct(spectra=[10; 20], shift=7.5, shift_units="GHz"));
            [spec0, ~] = calCol.get_spectrum_at_coor([0, 0, 0], 0);
            [spec1, ~] = calCol.get_spectrum_at_coor([0, 1, 0], 0);
            testCase.verifyEqual(double(spec0), 10, AbsTol=1e-9);
            testCase.verifyEqual(double(spec1), 20, AbsTol=1e-9);

            % 3. Raw calibration frames with trailing singleton width (2, 8, 1)
            brimfile.subtypes.single_point_VIPA.add_rawdata_calibration( ...
                calCol, ones(2, 8) * 9);
            [rawCalFrame, ~, ~] = ...
                brimfile.subtypes.single_point_VIPA.get_raw_calibration_spectrum_at_coor( ...
                calCol, [0, 0, 0], 0);
            testCase.verifyEqual(size(rawCalFrame), [8, 1]);
            testCase.verifyEqual(rawCalFrame(1, 1), 9, AbsTol=1e-9);

            % Also verify dictionary input for trailing singleton calibration frames
            dCalDict = f.create_data_group_sparse(psdBase, freq, scanning, name="sparse_cal_dict");
            calDict = dCalDict.create_calibration_group( ...
                index=int32([0, 1, 0, 1]), ...
                calibration_data=[ ...
                    struct(spectra=ones(2, nFreq) * 10, shift=7.5, shift_units="GHz"), ...
                    struct(spectra=ones(2, nFreq) * 20, shift=5.6, shift_units="GHz")]);
            brimfile.subtypes.single_point_VIPA.add_rawdata_calibration( ...
                calDict, dictionary(0, {ones(2, 8) * 3}, 1, {ones(2, 8) * 4}));
            [rawCalDictFrame, ~, ~] = ...
                brimfile.subtypes.single_point_VIPA.get_raw_calibration_spectrum_at_coor( ...
                calDict, [0, 0, 0], 1);
            testCase.verifyEqual(size(rawCalDictFrame), [8, 1]);
            testCase.verifyEqual(rawCalDictFrame(1, 1), 4, AbsTol=1e-9);

            % 4. Sparse raw detector frames with trailing singleton width (4, 8, 1)
            brimfile.subtypes.single_point_VIPA.add_rawdata(dCal, ones(nSpectra, 8) * 5);
            [rawSingle, ~, ~] = ...
                brimfile.subtypes.single_point_VIPA.get_raw_spectrum_in_image(dCal, [0, 0, 0]);
            testCase.verifyEqual(size(rawSingle), [8, 1]);
            testCase.verifyEqual(rawSingle(1, 1), 5, AbsTol=1e-9);

            % 5. Sparse raw frames with replicate axis + trailing singleton (4, 2, 8, 1)
            brimfile.subtypes.single_point_VIPA.add_rawdata( ...
                dCalDict, ones(nSpectra, 2, 8) * 6, shape=[nSpectra, 2, 8, 1]);
            [rawRep, ~, ~] = ...
                brimfile.subtypes.single_point_VIPA.get_raw_spectrum_in_image(dCalDict, [0, 0, 0]);
            testCase.verifyEqual(size(rawRep), [2, 8]);
            testCase.verifyEqual(rawRep(1, 1), 6, AbsTol=1e-9);
        end

        function testPhysicsAndFittingModels(testCase)
            testCase.verifyEqual(brimfile.physics.refractive_index_water(), 1.333, AbsTol=1e-12);

            shiftW = brimfile.physics.Brillouin_shift_water(660, 22.0, 180.0);
            widthW = brimfile.physics.Brillouin_width_water(660, 22.0, 180.0);
            testCase.verifyGreaterThan(shiftW, 5.0);
            testCase.verifyLessThan(shiftW, 7.0);
            testCase.verifyGreaterThan(widthW, 0.1);
            testCase.verifyLessThan(widthW, 1.5);

            x = linspace(5.0, 10.0, 51);
            yLor = brimfile.fitting_models.lorentzian(x, 7.5, 0.5, 2.0, 0.1);
            yDho = brimfile.fitting_models.dho(x, 7.5, 0.5, 2.0, 0.1);
            yGau = brimfile.fitting_models.gaussian(x, 7.5, 0.5, 2.0, 0.1);
            yVgt = brimfile.fitting_models.voigt(x, 7.5, 0.3, 0.3, 2.0, 0.1);

            testCase.verifyEqual(yLor(26), 2.1, AbsTol=1e-9);
            expectedDhoAtNu0 = 0.1 + 2.0 * (7.5^2 - 0.5^2 / 4) / 7.5^2;
            testCase.verifyEqual(yDho(26), expectedDhoAtNu0, AbsTol=1e-12);
            testCase.verifyEqual(yGau(26), 2.1, AbsTol=1e-9);
            testCase.verifyEqual(yVgt(26), 2.1, AbsTol=1e-9);

            fnLor = brimfile.fitting_models.get_fit_model(brimfile.FitModel.Lorentzian);
            testCase.verifyEqual(fnLor(x, 7.5, 0.5, 2.0, 0.1), yLor, AbsTol=1e-12);

            testCase.verifyError( ...
                @() brimfile.fitting_models.get_fit_model(brimfile.FitModel.Undefined), ...
                "brimfile:NotImplementedFitModel");
        end

        function testValidateJsonDescriptor(testCase)
            errs = brimfile.validation.validate_json('{"node_type":"group","attributes":{}}');
            testCase.verifyClass(errs, "brimfile.ValidationError");
            testCase.verifyNotEmpty(errs);
            testCase.verifyTrue(any([errs.level] == brimfile.ValidationLevel.CRITICAL));
        end

        function testPackagedExamplesRunCleanly(testCase)
            fx = testCase.getSharedTestFixtures("BrimfilePythonFixture");
            ex1 = fullfile(fx.ToolboxFolder, "examples", "example_write_and_read.m");
            ex2 = fullfile(fx.ToolboxFolder, "examples", "example_sparse_and_calibration.m");
            run(ex1);
            run(ex2);
            testCase.verifyTrue(isfile(ex1));
            testCase.verifyTrue(isfile(ex2));
        end
    end
end
