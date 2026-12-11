classdef (SharedTestFixtures = {BrimfilePythonFixture}) BrimfileCoreApiTest < matlab.unittest.TestCase
    %BrimfileCoreApiTest - Unit tests for File, Data, AnalysisResults, Metadata

    methods (Test)
        function testDenseWriteReadValidateAndExportOMETiff(testCase)
            tmpRoot = string(tempname);
            mkdir(tmpRoot);
            testCase.addTeardown(@() rmdir(tmpRoot, "s"));
            brimPath = string(fullfile(tmpRoot, "dense.brim.zarr"));

            % Column-vector frequency verifies automatic 1-D squeezing
            [nz, ny, nx] = deal(2, 3, 5);
            freq = linspace(6.0, 9.0, 21).';
            psd = ones(nz, ny, nx, numel(freq));
            shiftAS = 7.5 * ones(nz, ny, nx);
            shiftS = -7.3 * ones(nz, ny, nx);
            widthAS = 0.4 * ones(nz, ny, nx);
            widthS = 0.42 * ones(nz, ny, nx);

            comp = brimfile.Compression(brimfile.Compression.ZSTD, 3, ...
                kwargs=struct(checksum=true));
            fOut = brimfile.File.create(brimPath, brimfile.StoreType.ZARR, brim_version="0.2");
            testCase.addTeardown(@() fOut.close());
            testCase.verifyFalse(fOut.is_read_only());
            testCase.verifyTrue(fOut.is_valid());
            testCase.verifyEqual(fOut.subtype, brimfile.SubType.none);
            testCase.verifyTrue(endsWith(fOut.filename, "dense.brim.zarr"));

            dOut = fOut.create_data_group(psd, freq, [1.5, 0.5, 0.25], ...
                index=0, name="scan_a", compression=comp);
            testCase.verifyEqual(dOut.get_name(), "scan_a");
            testCase.verifyEqual(dOut.get_index(), 0);
            testCase.verifyEmpty(dOut.get_num_parameters());
            [pars, parNames] = dOut.get_parameters();
            testCase.verifyEmpty(pars);
            testCase.verifyEmpty(parNames);

            % Populate full required metadata so File.validate() passes cleanly
            mdOut = dOut.get_metadata();
            mdOut.add(brimfile.MetadataType.Experiment, struct( ...
                Datetime=datetime(2026, 12, 10, 12, 0, 0), ...
                Temperature=brimfile.MetadataItem(22.0, "C")));
            mdOut.add(brimfile.MetadataType.Optics, struct( ...
                Wavelength=brimfile.MetadataItem(660, "nm"), ...
                Power=brimfile.MetadataItem(10, "mW"), ...
                Resolution_x=brimfile.MetadataItem(0.5, "um"), ...
                Resolution_y=brimfile.MetadataItem(0.5, "um"), ...
                Resolution_z=brimfile.MetadataItem(1.5, "um"), ...
                Lens_NA=1.2, ...
                Immersion_medium=brimfile.metadata.ImmersionMedium.water));
            mdOut.add(brimfile.MetadataType.Brillouin, struct( ...
                Signal_type=brimfile.metadata.SignalType.spontaneous, ...
                Scattering_angle=brimfile.MetadataItem(180, "deg"), ...
                Phonons_measured=brimfile.metadata.PhononsMeasured.longitudinal, ...
                Polarization_probed_analyzed=brimfile.metadata.PolarizationProbedAnalyzed.VH, ...
                Shift_precision=brimfile.MetadataItem(0.01, "GHz"), ...
                Width_precision=brimfile.MetadataItem(0.02, "GHz")));
            mdOut.add(brimfile.MetadataType.Acquisition, struct( ...
                Scanning_strategy=brimfile.metadata.ScanningStrategy.point_scanning, ...
                Acquisition_time=brimfile.MetadataItem(10, "ms"), ...
                Origin=[0.0, 1.5, 2.5]));
            mdOut.add(brimfile.MetadataType.Spectrometer, struct( ...
                Type=brimfile.metadata.SpectrometerType.VIPA, ...
                Resolution=brimfile.MetadataItem(0.1, "GHz"), ...
                Detector_type=brimfile.metadata.DetectorType.sCMOS, ...
                IRF=[0.1, 1.0, 0.1], ...
                IRF_frequency=brimfile.MetadataItem([6.0, 7.5, 9.0], "GHz")));
            % Local metadata override
            mdOut.add(brimfile.MetadataType.Experiment, ...
                struct(Temperature=brimfile.MetadataItem(37.0, "C")), local=true);

            asDict = struct( ...
                shift=shiftAS, shift_units="GHz", ...
                width=widthAS, width_units="GHz", ...
                amplitude=ones(nz, ny, nx), amplitude_units="a.u.", ...
                offset=zeros(nz, ny, nx), offset_units="a.u.");
            sDict = struct( ...
                shift=shiftS, shift_units="GHz", ...
                width=widthS, width_units="GHz");
            arOut = dOut.create_analysis_results_group(asDict, sDict, ...
                index=0, name="lor_fit", fit_model=brimfile.FitModel.Lorentzian);
            testCase.verifyEqual(arOut.get_name(), "lor_fit");
            testCase.verifyEqual(arOut.fit_model, brimfile.FitModel.Lorentzian);
            fOut.close();

            % Re-open read-only with validate=true
            fIn = brimfile.File(brimPath, "r", brimfile.StoreType.AUTO, validate=true);
            testCase.addTeardown(@() fIn.close());
            testCase.verifyTrue(fIn.is_read_only());
            testCase.verifyEmpty(fIn.validate());

            groups = fIn.list_data_groups(retrieve_custom_name=true);
            testCase.verifyNumElements(groups, 1);
            testCase.verifyEqual(groups(1).index, 0);
            testCase.verifyEqual(groups(1).custom_name, "scan_a");

            dIn = fIn.get_data(0);
            [psdMap, freqMap, ~, freqUnits] = dIn.get_PSD_as_spatial_map(broadcast_frequency=false);
            testCase.verifyEqual(size(psdMap), [nz, ny, nx, numel(freq)]);
            testCase.verifyEqual(numel(freqMap), numel(freq));
            testCase.verifyEqual(freqUnits, "GHz");

            [psdMapB, freqMapB] = dIn.get_PSD_as_spatial_map(broadcast_frequency=true);
            testCase.verifyEqual(size(freqMapB), size(psdMapB));

            [specPsd, specFreq, ~, specFreqU] = dIn.get_spectrum_in_image([1, 2, 3]);
            testCase.verifyEqual(numel(specPsd), numel(freq));
            testCase.verifyEqual(numel(specFreq), numel(freq));
            testCase.verifyEqual(specFreqU, "GHz");

            % Metadata retrieval, local precedence, validation
            mdIn = dIn.get_metadata();
            tempItem = mdIn.get("Experiment.Temperature");
            testCase.verifyEqual(tempItem.value, 37.0, AbsTol=1e-9);
            testCase.verifyEqual(tempItem.units, "C");
            testCase.verifyEqual(tempItem.get_validity(), brimfile.MetadataItemValidity.NOT_CHECKED);

            opticsDict = mdIn.to_dict(brimfile.MetadataType.Optics, validate=true);
            testCase.verifyEqual(opticsDict.Wavelength.value, 660, AbsTol=1e-9);
            testCase.verifyEqual(opticsDict.Wavelength.get_validity(), brimfile.MetadataItemValidity.VALID);

            allMd = mdIn.all_to_dict(validate=true, include_missing=true);
            testCase.verifyEqual(allMd.Acquisition.Acquisition_time.value, 10, AbsTol=1e-9);
            testCase.verifyEqual(allMd.Acquisition.Acquisition_time.units, "ms");
            testCase.verifyEqual(allMd.Acquisition.Origin.value, {0, 1.5, 2.5});
            testCase.verifyEqual(allMd.Acquisition.Origin.get_validity(), brimfile.MetadataItemValidity.VALID);
            testCase.verifyEqual(allMd.Spectrometer.IRF.value, {0.1, 1.0, 0.1});
            testCase.verifyEqual(allMd.Spectrometer.IRF.get_validity(), brimfile.MetadataItemValidity.VALID);
            testCase.verifyEqual(allMd.Spectrometer.IRF_frequency.value, {6.0, 7.5, 9.0});
            testCase.verifyEqual(allMd.Spectrometer.IRF_frequency.units, "GHz");
            testCase.verifyEqual(allMd.Spectrometer.IRF_frequency.get_validity(), brimfile.MetadataItemValidity.VALID);

            % AnalysisResults queries (default PeakType is AntiStokes, aligned to Python)
            arGroups = dIn.list_AnalysisResults(retrieve_custom_name=true);
            testCase.verifyNumElements(arGroups, 1);
            testCase.verifyEqual(arGroups(1).custom_name, "lor_fit");

            arIn = dIn.get_analysis_results(0);
            testCase.verifyEqual(arIn.fit_model, brimfile.FitModel.Lorentzian);

            pts = arIn.list_existing_peak_types(0);
            testCase.verifyTrue(ismember(brimfile.PeakType.AntiStokes, pts));
            testCase.verifyTrue(ismember(brimfile.PeakType.Stokes, pts));

            qts = arIn.list_existing_quantities(brimfile.PeakType.AntiStokes, 0);
            testCase.verifyTrue(ismember(brimfile.Quantity.Shift, qts));
            testCase.verifyTrue(ismember(brimfile.Quantity.Elastic_contrast, qts));
            testCase.verifyTrue(ismember(brimfile.Quantity.Viscous_contrast, qts));

            % Default PeakType is AntiStokes (7.5), average is (7.5+7.3)/2 = 7.4
            [imgAS, pxSize] = arIn.get_image(brimfile.Quantity.Shift);
            testCase.verifyEqual(size(imgAS), [nz, ny, nx]);
            testCase.verifyEqual(imgAS(2, 3, 5), 7.5, AbsTol=1e-6);
            testCase.verifyClass(pxSize, "brimfile.MetadataItem");
            testCase.verifyEqual([pxSize.value], [1.5, 0.5, 0.25], AbsTol=1e-9);

            [imgAvg, ~] = arIn.get_image(brimfile.Quantity.Shift, brimfile.PeakType.average);
            testCase.verifyEqual(imgAvg(1, 1, 1), 7.4, AbsTol=1e-6);

            pxVal = arIn.get_quantity_at_pixel([1, 2, 3], brimfile.Quantity.Shift, brimfile.PeakType.average);
            testCase.verifyEqual(pxVal, imgAvg(2, 3, 4), AbsTol=1e-9);

            % Units: stored quantity returns "GHz", computed contrast returns missing
            testCase.verifyEqual(arIn.get_units(brimfile.Quantity.Shift), "GHz");
            testCase.verifyTrue(ismissing(arIn.get_units(brimfile.Quantity.Elastic_contrast)));
            testCase.verifyTrue(ismissing(arIn.get_units(brimfile.Quantity.Viscous_contrast)));

            % Computed Elastic_contrast and Viscous_contrast images
            [ecImg, ~] = arIn.get_image(brimfile.Quantity.Elastic_contrast);
            testCase.verifyEqual(size(ecImg), [nz, ny, nx]);
            [vcImg, ~] = arIn.get_image(brimfile.Quantity.Viscous_contrast);
            testCase.verifyEqual(size(vcImg), [nz, ny, nx]);

            % Combined all quantities & spectrum+quantities
            allQt = arIn.get_all_quantities_in_image([0, 1, 2], 0);
            testCase.verifyEqual(allQt.Shift.AntiStokes.value, 7.5, AbsTol=1e-6);
            testCase.verifyEqual(allQt.Shift.average.value, 7.4, AbsTol=1e-6);
            testCase.verifyEqual(allQt.Shift.average.units, "GHz");

            [specStruct, qtStruct] = dIn.get_spectrum_and_all_quantities_in_image(arIn, [0, 1, 2], 0);
            testCase.verifyEqual(numel(specStruct.PSD), numel(freq));
            testCase.verifyEqual(qtStruct.Width.AntiStokes.value, 0.4, AbsTol=1e-6);

            % OME-TIFF export
            tifPath = arIn.save_image_to_OMETiff( ...
                brimfile.Quantity.Shift, brimfile.PeakType.average, ...
                filename=fullfile(tmpRoot, "shift_export"));
            testCase.verifyTrue(endsWith(tifPath, ".ome.tif"));
            testCase.verifyTrue(isfile(tifPath));
        end

        function testTrailingSingletonDimsAndMultiPeakAnalysis(testCase)
            tmpRoot = string(tempname);
            mkdir(tmpRoot);
            testCase.addTeardown(@() rmdir(tmpRoot, "s"));
            brimPath = string(fullfile(tmpRoot, "singleton.brim.zarr"));

            % Trailing spatial dim nx=1 tests MATLAB singleton preservation
            psd = ones(2, 3, 1, 10);
            freq = linspace(6, 9, 10);
            shift0 = 7.0 * ones(2, 3, 1);
            shift1 = 8.0 * ones(2, 3, 1);

            f = brimfile.File.create(brimPath);
            testCase.addTeardown(@() f.close());
            d = f.create_data_group(psd, freq, [1.0, 0.5, NaN]);

            % Two peaks passed as struct array
            peaks = [ ...
                struct(shift=shift0, shift_units="GHz"), ...
                struct(shift=shift1, shift_units="GHz")];
            ar = d.create_analysis_results_group(peaks);
            ar.add_data([], struct(shift=-shift0, shift_units="GHz"), ...
                fit_model=brimfile.FitModel.DHO);

            testCase.verifyEqual(ar.fit_model, brimfile.FitModel.DHO);
            testCase.verifyEqual(ar.get_quantity_at_pixel([1, 2, 0], brimfile.Quantity.Shift, ...
                brimfile.PeakType.AntiStokes, 0), 7.0, AbsTol=1e-6);
            testCase.verifyEqual(ar.get_quantity_at_pixel([1, 2, 0], brimfile.Quantity.Shift, ...
                brimfile.PeakType.AntiStokes, 1), 8.0, AbsTol=1e-6);
            testCase.verifyEqual(ar.get_quantity_at_pixel([0, 0, 0], brimfile.Quantity.Shift, ...
                brimfile.PeakType.Stokes, 0), -7.0, AbsTol=1e-6);
        end

        function testInterpolateSpectra(testCase)
            f1 = linspace(6.0, 9.0, 11);
            f2 = linspace(6.1, 9.1, 11);
            freq2D = [f1; f2];
            psd2D = [ ...
                brimfile.fitting_models.lorentzian(f1, 7.5, 0.4, 1.0, 0.0); ...
                brimfile.fitting_models.lorentzian(f2, 7.5, 0.4, 1.0, 0.0)];

            [interpAuto, targetAuto] = brimfile.Data.interpolate_spectra(psd2D, freq2D);
            testCase.verifyEqual(size(interpAuto), size(psd2D));
            testCase.verifyEqual(numel(targetAuto), 11);

            newFreq = linspace(6.5, 8.5, 11);
            [interpCustom, targetCustom] = brimfile.Data.interpolate_spectra( ...
                psd2D, freq2D, new_frequency=newFreq);
            testCase.verifyEqual(numel(targetCustom), 11);
            testCase.verifyEqual(size(interpCustom), [2, 11]);
        end

        function testMetadataSchemaHelpers(testCase)
            txt = brimfile.metadata.schema_as_string(false, attr_width=25, mandatory_width=10);
            testCase.verifyClass(txt, "string");
            testCase.verifyTrue(contains(txt, "Experiment"));
            testCase.verifyTrue(contains(txt, "Wavelength"));

            printed = evalc("brimfile.metadata.print_schema(false);");
            testCase.verifyTrue(contains(string(printed), "Spectrometer"));
        end
    end
end
