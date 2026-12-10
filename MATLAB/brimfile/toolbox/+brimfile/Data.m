classdef Data < brimfile.internal.PyWrapper
    %DATA - Access spectra, metadata, calibration, and analysis in a data group
    %   OBJ = DATA(pyData) wraps an existing Python brimfile.Data object.
    %   Obtain instances via File.get_data, File.create_data_group, or
    %   File.create_data_group_sparse.
    %
    %   All group indices, peak indices, and spatial coordinates [z, y, x]
    %   use 0-based indexing to match the brim specification and Python API.
    %
    %   DATA properties:
    %       PyObject - Underlying Python brimfile.Data object
    %
    %   DATA functions:
    %       get_name                                 - Return data group name
    %       get_index                                - Return 0-based group index
    %       get_PSD_as_spatial_map                   - Retrieve PSD and frequency maps
    %       get_spectrum_in_image                    - Retrieve spectrum at 0-based [z,y,x]
    %       get_spectrum_and_all_quantities_in_image - Retrieve spectrum and fit values
    %       get_metadata                             - Return Metadata wrapper
    %       get_num_parameters                       - Return parameter shape vector
    %       get_parameters                           - Retrieve extra parameter arrays
    %       create_calibration_group                 - Create a Calibration group
    %       get_calibration                          - Retrieve Calibration group
    %       create_analysis_results_group            - Create an AnalysisResults group
    %       list_AnalysisResults                     - List AnalysisResults groups
    %       get_analysis_results                     - Retrieve AnalysisResults by 0-based index
    %       interpolate_spectra                      - Interpolate spectra onto a frequency axis
    %
    %   See also File, Metadata, AnalysisResults, Calibration

    methods
        function obj = Data(pyObj)
            %Data - Construct a Data wrapper
            arguments
                pyObj
            end
            obj@brimfile.internal.PyWrapper(pyObj);
        end

        function name = get_name(obj)
            %get_name - Return the name of the data group
            %   NAME = get_name(OBJ) returns the custom or default data group
            %   name as a string scalar.
            arguments
                obj (1,1) brimfile.Data
            end
            name = string(obj.PyObject.get_name());
        end

        function idx = get_index(obj)
            %get_index - Return the 0-based integer index of the data group
            %   IDX = get_index(OBJ) returns the 0-based group index extracted
            %   from the data group path (for example, 0 for Data_0).
            arguments
                obj (1,1) brimfile.Data
            end
            idx = double(obj.PyObject.get_index());
        end

        function [PSD, frequency, PSD_units, frequency_units] = get_PSD_as_spatial_map(obj, options)
            %get_PSD_as_spatial_map - Retrieve PSD and frequency as spatial maps
            %   PSD = get_PSD_as_spatial_map(OBJ) returns the 4-D (or higher)
            %   spectral map with dimensions (z, y, x[, parameters], spectrum).
            %
            %   [PSD,FREQUENCY] = get_PSD_as_spatial_map(OBJ) also returns the
            %   frequency array broadcast to match PSD.
            %
            %   [PSD,FREQUENCY,PSD_units] = get_PSD_as_spatial_map(OBJ) also
            %   returns the PSD units string.
            %
            %   [PSD,FREQUENCY,PSD_units,frequency_units] = get_PSD_as_spatial_map(OBJ)
            %   also returns the frequency units string.
            %
            %   [...] = get_PSD_as_spatial_map(OBJ,broadcast_frequency=TF)
            %   controls whether a shared 1-D frequency axis is broadcast to
            %   the shape of PSD (default: true).
            arguments
                obj (1,1) brimfile.Data
                options.broadcast_frequency (1,1) logical = true
            end

            res = obj.PyObject.get_PSD_as_spatial_map( ...
                broadcast_frequency=options.broadcast_frequency);
            PSD = brimfile.internal.py2mat_value(res{1});
            frequency = brimfile.internal.py2mat_value(res{2});
            PSD_units = pyOptString(res{3});
            frequency_units = pyOptString(res{4});
        end

        function [PSD, frequency, PSD_units, frequency_units] = get_spectrum_in_image(obj, coor)
            %get_spectrum_in_image - Retrieve spectrum at 0-based [z, y, x]
            %   PSD = get_spectrum_in_image(OBJ,COOR) retrieves the spectrum at
            %   0-based spatial coordinates COOR = [z, y, x]. Returns [] when
            %   COOR points to an empty pixel in a sparse dataset.
            %
            %   [PSD,FREQUENCY] = get_spectrum_in_image(OBJ,COOR) also returns
            %   the corresponding frequency array.
            %
            %   [PSD,FREQUENCY,PSD_units] = get_spectrum_in_image(OBJ,COOR)
            %   also returns the PSD units string (or missing if empty pixel).
            %
            %   [PSD,FREQUENCY,PSD_units,frequency_units] = get_spectrum_in_image(OBJ,COOR)
            %   also returns the frequency units string.
            arguments
                obj (1,1) brimfile.Data
                coor
            end

            pyCoor = brimfile.internal.to_int_tuple(coor, 3);
            res = obj.PyObject.get_spectrum_in_image(pyCoor);
            PSD = brimfile.internal.py2mat_value(res{1});
            frequency = brimfile.internal.py2mat_value(res{2});
            PSD_units = pyOptString(res{3});
            frequency_units = pyOptString(res{4});
        end

        function [spectrum, quantities] = get_spectrum_and_all_quantities_in_image(obj, ar, coor, index_peak)
            %get_spectrum_and_all_quantities_in_image - Retrieve spectrum and fits
            %   SPECTRUM = get_spectrum_and_all_quantities_in_image(OBJ,AR,COOR)
            %   retrieves the spectrum struct (fields PSD, frequency,
            %   PSD_units, frequency_units) at 0-based spatial coordinates
            %   COOR = [z, y, x] together with analysis quantities from AR for
            %   0-based peak index 0.
            %
            %   SPECTRUM = get_spectrum_and_all_quantities_in_image(OBJ,AR,COOR,index_peak)
            %   selects 0-based peak index index_peak (default: 0).
            %
            %   [SPECTRUM,QUANTITIES] = get_spectrum_and_all_quantities_in_image(...)
            %   also returns QUANTITIES as a nested struct where
            %   QUANTITIES.(quantity).(peakType) is a brimfile.MetadataItem.
            arguments
                obj (1,1) brimfile.Data
                ar (1,1) brimfile.AnalysisResults
                coor
                index_peak (1,1) {mustBeNumeric, mustBeInteger, mustBeNonnegative, mustBeReal} = 0
            end

            pyCoor = brimfile.internal.to_int_tuple(coor, 3);
            res = obj.PyObject.get_spectrum_and_all_quantities_in_image( ...
                ar.PyObject, pyCoor, py.int(int64(index_peak)));
            pySpec = res{1};
            spectrum = struct( ...
                "PSD", brimfile.internal.py2mat_value(pySpec{1}), ...
                "frequency", brimfile.internal.py2mat_value(pySpec{2}), ...
                "PSD_units", pyOptString(pySpec{3}), ...
                "frequency_units", pyOptString(pySpec{4}));
            quantities = brimfile.internal.py2mat_value(res{2});
        end

        function md = get_metadata(obj)
            %get_metadata - Return Metadata wrapper bound to this data group
            %   MD = get_metadata(OBJ) returns a brimfile.Metadata object
            %   exposing merged file-level and local data-group metadata.
            arguments
                obj (1,1) brimfile.Data
            end
            md = brimfile.Metadata(obj.PyObject.get_metadata());
        end

        function dims = get_num_parameters(obj)
            %get_num_parameters - Return shape of additional spectral parameters
            %   DIMS = get_num_parameters(OBJ) returns a 1-by-N double vector
            %   giving the parameter array shape, or an empty 1-by-0 double
            %   vector when no additional parameters are stored.
            arguments
                obj (1,1) brimfile.Data
            end

            pyTup = obj.PyObject.get_num_parameters();
            n = double(py.len(pyTup));
            if n == 0
                dims = double.empty(1, 0);
                return
            end
            dims = zeros(1, n);
            for k = 1:n
                dims(k) = double(pyTup{k});
            end
        end

        function [pars, pars_names] = get_parameters(obj)
            %get_parameters - Retrieve additional parameter values and names
            %   PARS = get_parameters(OBJ) returns the parameter array when a
            %   Parameters dataset exists, or [] otherwise.
            %
            %   [PARS,pars_names] = get_parameters(OBJ) also returns the
            %   corresponding parameter names as a string array (empty when no
            %   parameters exist).
            arguments
                obj (1,1) brimfile.Data
            end

            res = obj.PyObject.get_parameters();
            pyPars = res{1};
            pyNames = res{2};
            if isa(pyPars, "py.NoneType") || isempty(pyPars)
                pars = [];
                pars_names = string.empty(1, 0);
                return
            end
            pars = brimfile.internal.py2mat_value(py.numpy.array(pyPars));
            if isa(pyNames, "py.NoneType") || isempty(pyNames)
                pars_names = string.empty(1, 0);
            elseif isa(pyNames, "py.str")
                pars_names = string(pyNames);
            else
                nameCells = brimfile.internal.py2mat_value(pyNames);
                pars_names = string(nameCells);
            end
        end

        function cal = create_calibration_group(obj, options)
            %create_calibration_group - Create a Calibration group in this Data group
            %   CAL = create_calibration_group(OBJ,Name=VALUE) creates and
            %   returns a brimfile.Calibration group using name-value options:
            %       index            - 0-based integer index array (1-D for
            %                          sparse data, 3-D for dense data; omit
            %                          when each material has 1 spectrum).
            %       calibration_data - Struct, struct array, or cell array of
            %                          structs with fields spectra (2-D),
            %                          shift, and optional shift_units.
            %       same_as          - 0-based index of an existing Data group
            %                          whose calibration should be reused.
            %       attributes       - Struct of optional calibration group
            %                          attributes (Datetime, Description,
            %                          Temperature, FSR) as scalars or
            %                          brimfile.MetadataItem objects.
            %       compression      - brimfile.Compression options (default:
            %                          brimfile.Compression()).
            arguments
                obj (1,1) brimfile.Data
                options.index = []
                options.calibration_data = []
                options.same_as = []
                options.attributes = []
                options.compression (1,1) brimfile.Compression = brimfile.Compression()
            end

            isSparse = logical(py.getattr(obj.PyObject, "_sparse"));

            if isempty(options.index) || isa(options.index, "py.NoneType")
                pyIndex = py.None;
            else
                if isSparse
                    pyIndex = brimfile.internal.mat2py_array( ...
                        options.index, TargetNdims=1, Integer=true, Squeeze1D=true);
                else
                    pyIndex = brimfile.internal.mat2py_array( ...
                        options.index, TargetNdims=3, Integer=true);
                end
            end

            pyCalData = brimfile.internal.convert_calibration_data( ...
                options.calibration_data);

            if isempty(options.same_as) || isa(options.same_as, "py.NoneType")
                pySameAs = py.None;
            else
                mustBeNumeric(options.same_as);
                mustBeScalarOrEmpty(options.same_as);
                mustBeReal(options.same_as);
                mustBeInteger(options.same_as);
                mustBeNonnegative(options.same_as);
                pySameAs = py.int(int64(options.same_as));
            end

            if isempty(options.attributes) || isa(options.attributes, "py.NoneType")
                pyAttrs = py.None;
            else
                pyAttrs = brimfile.internal.mat2py_value( ...
                    options.attributes, NumericVectorsAsList=true);
            end

            pyComp = options.compression.to_python();
            pyCal = obj.PyObject.create_calibration_group( ...
                index=pyIndex, ...
                calibration_data=pyCalData, ...
                same_as=pySameAs, ...
                attributes=pyAttrs, ...
                compression=pyComp);
            cal = brimfile.Calibration(pyCal);
        end

        function cal = get_calibration(obj)
            %get_calibration - Retrieve the Calibration group for this Data group
            %   CAL = get_calibration(OBJ) returns the brimfile.Calibration
            %   object associated with OBJ (following Same_as links if set).
            arguments
                obj (1,1) brimfile.Data
            end
            cal = brimfile.Calibration(obj.PyObject.get_calibration());
        end

        function ar = create_analysis_results_group(obj, data_AntiStokes, data_Stokes, options)
            %create_analysis_results_group - Create an AnalysisResults group
            %   AR = create_analysis_results_group(OBJ,data_AntiStokes) creates
            %   a new brimfile.AnalysisResults group containing AntiStokes fit
            %   quantities (struct, struct array, cell of structs, or py.dict).
            %
            %   AR = create_analysis_results_group(OBJ,data_AntiStokes,data_Stokes)
            %   also stores Stokes peak analysis results.
            %
            %   AR = create_analysis_results_group(...,Name=VALUE) specifies:
            %       index     - 0-based analysis group index (default: next
            %                   available index).
            %       name      - Custom group name string (default: missing).
            %       fit_model - brimfile.FitModel enum or string (default: []).
            arguments
                obj (1,1) brimfile.Data
                data_AntiStokes
                data_Stokes = []
                options.index = []
                options.name = string(missing)
                options.fit_model = []
            end

            isSparse = logical(py.getattr(obj.PyObject, "_sparse"));
            if isSparse
                expectedNdims = 1;
            else
                expectedNdims = 3;
            end

            pyAS = brimfile.internal.convert_analysis_payload( ...
                data_AntiStokes, expectedNdims);
            pyS = brimfile.internal.convert_analysis_payload( ...
                data_Stokes, expectedNdims);

            if isempty(options.index) || isa(options.index, "py.NoneType")
                pyIndex = py.None;
            else
                mustBeNumeric(options.index);
                mustBeScalarOrEmpty(options.index);
                mustBeReal(options.index);
                mustBeInteger(options.index);
                mustBeNonnegative(options.index);
                pyIndex = py.int(int64(options.index));
            end

            if isempty(options.name) || ...
                    (isa(options.name, "missing") && isscalar(options.name)) || ...
                    (isstring(options.name) && isscalar(options.name) && ismissing(options.name)) || ...
                    isa(options.name, "py.NoneType")
                pyName = py.None;
            else
                mustBeTextScalar(options.name);
                pyName = py.str(string(options.name));
            end

            if isempty(options.fit_model) || isa(options.fit_model, "py.NoneType")
                pyFitModel = py.None;
            else
                pyFitModel = brimfile.internal.to_python_enum( ...
                    options.fit_model, "brimfile.FitModel");
            end

            pyAr = obj.PyObject.create_analysis_results_group( ...
                pyAS, pyS, ...
                index=pyIndex, ...
                name=pyName, ...
                fit_model=pyFitModel);
            ar = brimfile.AnalysisResults(pyAr);
        end

        function groups = list_AnalysisResults(obj, options)
            %list_AnalysisResults - List AnalysisResults groups ordered by index
            %   GROUPS = list_AnalysisResults(OBJ) returns a 1-by-N struct array
            %   with fields name (string) and index (0-based double).
            %
            %   GROUPS = list_AnalysisResults(OBJ,retrieve_custom_name=TF) also
            %   includes a custom_name field when TF is true (default: false).
            arguments
                obj (1,1) brimfile.Data
                options.retrieve_custom_name (1,1) logical = false
            end

            pyList = obj.PyObject.list_AnalysisResults( ...
                retrieve_custom_name=options.retrieve_custom_name);
            cells = brimfile.internal.py2mat_value(pyList);
            if isempty(cells)
                if options.retrieve_custom_name
                    groups = struct("name", {}, "index", {}, "custom_name", {});
                else
                    groups = struct("name", {}, "index", {});
                end
            else
                groups = [cells{:}];
            end
        end

        function ar = get_analysis_results(obj, index)
            %get_analysis_results - Retrieve AnalysisResults by 0-based index
            %   AR = get_analysis_results(OBJ) retrieves AnalysisResults group 0.
            %
            %   AR = get_analysis_results(OBJ,INDEX) retrieves the
            %   brimfile.AnalysisResults group at 0-based INDEX (default: 0).
            arguments
                obj (1,1) brimfile.Data
                index (1,1) {mustBeNumeric, mustBeInteger, mustBeNonnegative, mustBeReal} = 0
            end

            pyAr = obj.PyObject.get_analysis_results(py.int(int64(index)));
            ar = brimfile.AnalysisResults(pyAr);
        end
    end

    methods (Static)
        function [interp_PSD, target_frequency] = interpolate_spectra(PSD, frequency, options)
            %interpolate_spectra - Interpolate spectra onto a target frequency axis
            %   interp_PSD = interpolate_spectra(PSD,FREQUENCY) interpolates
            %   each spectrum along the final axis of PSD onto an averaged 1-D
            %   frequency grid (or returns PSD unchanged if FREQUENCY is 1-D).
            %
            %   [interp_PSD,target_frequency] = interpolate_spectra(PSD,FREQUENCY)
            %   also returns the resulting target frequency array.
            %
            %   [...] = interpolate_spectra(...,new_frequency=FREQ) interpolates
            %   onto the caller-specified broadcastable frequency array FREQ.
            arguments
                PSD {mustBeNumeric, mustBeReal}
                frequency {mustBeNumeric, mustBeReal}
                options.new_frequency = []
            end

            brim = brimfile.init();
            pyPSD = brimfile.internal.mat2py_array(PSD);
            pyFreq = brimfile.internal.mat2py_array(frequency, Squeeze1D=true);

            if isempty(options.new_frequency) || isa(options.new_frequency, "py.NoneType")
                pyNewFreq = py.None;
            else
                pyNewFreq = brimfile.internal.mat2py_array( ...
                    options.new_frequency, Squeeze1D=true);
            end

            res = brim.Data.interpolate_spectra( ...
                pyPSD, pyFreq, new_frequency=pyNewFreq);
            interp_PSD = brimfile.internal.py2mat_value(res{1});
            target_frequency = brimfile.internal.py2mat_value(res{2});
        end
    end
end

function s = pyOptString(pyVal)
%pyOptString - Convert a Python str or None to a MATLAB string scalar
if isa(pyVal, "py.NoneType")
    s = string(missing);
else
    s = string(pyVal);
end
end
