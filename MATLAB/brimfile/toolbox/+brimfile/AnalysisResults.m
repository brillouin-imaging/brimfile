classdef AnalysisResults < brimfile.internal.PyWrapper
    %AnalysisResults - Access and store spectral analysis results in a brim file
    %   OBJ = AnalysisResults(pyAnalysisResults) wraps an existing Python
    %   brimfile.AnalysisResults object. Obtain instances via
    %   Data.get_analysis_results or Data.create_analysis_results_group.
    %
    %   All peak indices and spatial coordinates [z, y, x] use 0-based
    %   indexing to match the brim file specification and Python brimfile.
    %
    %   AnalysisResults properties:
    %       PyObject  - Underlying Python brimfile.AnalysisResults object
    %       fit_model - Spectral fit model as brimfile.FitModel (read-only)
    %
    %   AnalysisResults functions:
    %       get_name                    - Return the analysis group name
    %       add_data                    - Add AntiStokes and/or Stokes fit results
    %       get_units                   - Retrieve units of a stored quantity
    %       get_image                   - Retrieve spatial map and pixel sizes
    %       get_quantity_at_pixel       - Retrieve quantity at 0-based [z,y,x]
    %       get_all_quantities_in_image - Retrieve all quantities at 0-based [z,y,x]
    %       save_image_to_OMETiff       - Export a quantity image to OME-TIFF
    %       list_existing_peak_types    - List PeakTypes present for a peak index
    %       list_existing_quantities    - List Quantities present for a peak
    %
    %   See also Data, Quantity, PeakType, FitModel, MetadataItem

    properties (Dependent, SetAccess = private)
        fit_model % Spectral fit model as brimfile.FitModel
    end

    methods
        function obj = AnalysisResults(pyObj)
            %AnalysisResults - Construct an AnalysisResults wrapper
            arguments
                pyObj
            end
            obj@brimfile.internal.PyWrapper(pyObj);
        end

        function fm = get.fit_model(obj)
            %get.fit_model - Return the FitModel enum stored on this group
            fm = brimfile.FitModel.from_python(obj.PyObject.fit_model);
        end

        function name = get_name(obj)
            %get_name - Return the name of the analysis results group
            %   NAME = get_name(OBJ) returns the custom or default group name
            %   as a string scalar.
            arguments
                obj (1,1) brimfile.AnalysisResults
            end
            name = string(obj.PyObject.get_name());
        end

        function add_data(obj, data_AntiStokes, data_Stokes, options)
            %add_data - Add fitted analysis quantities for AntiStokes/Stokes peaks
            %   add_data(OBJ,data_AntiStokes) writes AntiStokes analysis data
            %   from a MATLAB struct (single peak), struct array or cell array
            %   of structs (multi-peak, 0-based peak indices), or Python dict.
            %
            %   add_data(OBJ,data_AntiStokes,data_Stokes) also writes Stokes
            %   peak analysis data. Either argument may be [] when unused.
            %
            %   add_data(...,fit_model=MODEL) records the fitting model using a
            %   brimfile.FitModel enum or string (default: unset).
            arguments
                obj (1,1) brimfile.AnalysisResults
                data_AntiStokes = []
                data_Stokes = []
                options.fit_model = []
            end

            expectedNdims = inferNonSpectralNdims(obj.PyObject);
            pyAS = brimfile.internal.convert_analysis_payload( ...
                data_AntiStokes, expectedNdims);
            pyS = brimfile.internal.convert_analysis_payload( ...
                data_Stokes, expectedNdims);

            if isempty(options.fit_model) || isa(options.fit_model, "py.NoneType")
                pyFitModel = py.None;
            else
                pyFitModel = brimfile.internal.to_python_enum( ...
                    options.fit_model, "brimfile.FitModel");
            end

            obj.PyObject.add_data(pyAS, pyS, fit_model=pyFitModel);
        end

        function u = get_units(obj, qt, pt, index)
            %get_units - Retrieve the units string for a quantity
            %   U = get_units(OBJ,QT) returns the units of quantity QT (a
            %   brimfile.Quantity enum or string) for AntiStokes peak 0 as a
            %   string scalar, or missing if no units are defined (for example,
            %   Elastic_contrast or Viscous_contrast).
            %
            %   U = get_units(OBJ,QT,PT) selects peak type PT (default:
            %   brimfile.PeakType.AntiStokes).
            %
            %   U = get_units(OBJ,QT,PT,INDEX) selects 0-based peak INDEX
            %   (default: 0).
            arguments
                obj (1,1) brimfile.AnalysisResults
                qt
                pt = brimfile.PeakType.AntiStokes
                index (1,1) {mustBeNumeric, mustBeInteger, mustBeNonnegative, mustBeReal} = 0
            end

            pyQt = brimfile.internal.to_python_enum(qt, "brimfile.Quantity");
            pyPt = brimfile.internal.to_python_enum(pt, "brimfile.PeakType");
            pyUnits = obj.PyObject.get_units(pyQt, pyPt, py.int(int64(index)));
            if isa(pyUnits, "py.NoneType") || isempty(pyUnits)
                u = string(missing);
            else
                u = string(pyUnits);
            end
        end

        function [img, px_size] = get_image(obj, qt, pt, index)
            %get_image - Retrieve a 3-D spatial map and pixel sizes for a quantity
            %   IMG = get_image(OBJ,QT) retrieves the spatial map (z, y, x[,
            %   parameters...]) of quantity QT for AntiStokes peak 0.
            %
            %   IMG = get_image(OBJ,QT,PT) selects peak type PT (default:
            %   brimfile.PeakType.AntiStokes).
            %
            %   IMG = get_image(OBJ,QT,PT,INDEX) selects 0-based peak INDEX
            %   (default: 0).
            %
            %   [IMG,px_size] = get_image(...) also returns px_size as a 1-by-3
            %   brimfile.MetadataItem array in (z, y, x) order.
            arguments
                obj (1,1) brimfile.AnalysisResults
                qt
                pt = brimfile.PeakType.AntiStokes
                index (1,1) {mustBeNumeric, mustBeInteger, mustBeNonnegative, mustBeReal} = 0
            end

            pyQt = brimfile.internal.to_python_enum(qt, "brimfile.Quantity");
            pyPt = brimfile.internal.to_python_enum(pt, "brimfile.PeakType");
            res = obj.PyObject.get_image(pyQt, pyPt, py.int(int64(index)));
            img = brimfile.internal.py2mat_value(res{1});
            px_size = brimfile.MetadataItem.from_python_tuple(res{2});
        end

        function val = get_quantity_at_pixel(obj, coord, qt, pt, index)
            %get_quantity_at_pixel - Retrieve a quantity at 0-based [z, y, x]
            %   VAL = get_quantity_at_pixel(OBJ,COORD,QT) retrieves quantity QT
            %   at 0-based spatial pixel coordinates COORD = [z, y, x] for
            %   AntiStokes peak 0.
            %
            %   VAL = get_quantity_at_pixel(OBJ,COORD,QT,PT) selects peak type
            %   PT (default: brimfile.PeakType.AntiStokes).
            %
            %   VAL = get_quantity_at_pixel(OBJ,COORD,QT,PT,INDEX) selects
            %   0-based peak INDEX (default: 0).
            arguments
                obj (1,1) brimfile.AnalysisResults
                coord
                qt
                pt = brimfile.PeakType.AntiStokes
                index (1,1) {mustBeNumeric, mustBeInteger, mustBeNonnegative, mustBeReal} = 0
            end

            pyCoord = brimfile.internal.to_int_tuple(coord, 3);
            pyQt = brimfile.internal.to_python_enum(qt, "brimfile.Quantity");
            pyPt = brimfile.internal.to_python_enum(pt, "brimfile.PeakType");
            pyRes = obj.PyObject.get_quantity_at_pixel( ...
                pyCoord, pyQt, pyPt, py.int(int64(index)));
            val = brimfile.internal.py2mat_value(pyRes);
        end

        function quantities = get_all_quantities_in_image(obj, coor, index_peak)
            %get_all_quantities_in_image - Retrieve all quantities at 0-based [z,y,x]
            %   QUANTITIES = get_all_quantities_in_image(OBJ,COOR) retrieves
            %   all available quantities at 0-based spatial coordinates
            %   COOR = [z, y, x] for peak 0, returning a nested struct where
            %   QUANTITIES.(quantity).(peakType) is a brimfile.MetadataItem.
            %
            %   QUANTITIES = get_all_quantities_in_image(OBJ,COOR,index_peak)
            %   selects 0-based peak index index_peak (default: 0).
            arguments
                obj (1,1) brimfile.AnalysisResults
                coor
                index_peak (1,1) {mustBeNumeric, mustBeInteger, mustBeNonnegative, mustBeReal} = 0
            end

            pyCoor = brimfile.internal.to_int_tuple(coor, 3);
            pyRes = obj.PyObject.get_all_quantities_in_image( ...
                pyCoor, py.int(int64(index_peak)));
            quantities = brimfile.internal.py2mat_value(pyRes);
        end

        function outPath = save_image_to_OMETiff(obj, qt, pt, index, options)
            %save_image_to_OMETiff - Export a quantity spatial map to OME-TIFF
            %   outPath = save_image_to_OMETiff(OBJ,QT) saves quantity QT for
            %   AntiStokes peak 0 to an OME-TIFF file using a default filename
            %   and returns the saved path as a string scalar.
            %
            %   outPath = save_image_to_OMETiff(OBJ,QT,PT) selects peak type PT
            %   (default: brimfile.PeakType.AntiStokes).
            %
            %   outPath = save_image_to_OMETiff(OBJ,QT,PT,INDEX) selects
            %   0-based peak INDEX (default: 0).
            %
            %   outPath = save_image_to_OMETiff(...,filename=PATH) specifies
            %   the output OME-TIFF filename (the .ome.tif suffix is appended
            %   automatically if omitted).
            arguments
                obj (1,1) brimfile.AnalysisResults
                qt
                pt = brimfile.PeakType.AntiStokes
                index (1,1) {mustBeNumeric, mustBeInteger, mustBeNonnegative, mustBeReal} = 0
                options.filename = string(missing)
            end

            pyQt = brimfile.internal.to_python_enum(qt, "brimfile.Quantity");
            pyPt = brimfile.internal.to_python_enum(pt, "brimfile.PeakType");

            if isempty(options.filename) || ...
                    (isa(options.filename, "missing") && isscalar(options.filename)) || ...
                    (isstring(options.filename) && isscalar(options.filename) && ismissing(options.filename)) || ...
                    isa(options.filename, "py.NoneType")
                pyFilename = py.None;
            else
                mustBeTextScalar(options.filename);
                pyFilename = py.str(string(options.filename));
            end

            outPath = string(obj.PyObject.save_image_to_OMETiff( ...
                pyQt, pyPt, py.int(int64(index)), filename=pyFilename));
        end

        function pts = list_existing_peak_types(obj, index)
            %list_existing_peak_types - List PeakTypes stored for a peak index
            %   PTS = list_existing_peak_types(OBJ) returns a 1-by-N array of
            %   brimfile.PeakType members present for 0-based peak index 0.
            %
            %   PTS = list_existing_peak_types(OBJ,INDEX) checks 0-based peak
            %   INDEX (default: 0).
            arguments
                obj (1,1) brimfile.AnalysisResults
                index (1,1) {mustBeNumeric, mustBeInteger, mustBeNonnegative, mustBeReal} = 0
            end

            pyTup = obj.PyObject.list_existing_peak_types(py.int(int64(index)));
            n = double(py.len(pyTup));
            if n == 0
                pts = brimfile.PeakType.empty(1, 0);
                return
            end
            pts(1, n) = brimfile.PeakType.AntiStokes;
            for k = 1:n
                pts(1, k) = brimfile.PeakType.from_python(pyTup{k});
            end
        end

        function qts = list_existing_quantities(obj, pt, index)
            %list_existing_quantities - List Quantities stored for a peak
            %   QTS = list_existing_quantities(OBJ) returns a 1-by-N array of
            %   brimfile.Quantity members available for AntiStokes peak 0.
            %
            %   QTS = list_existing_quantities(OBJ,PT) selects peak type PT
            %   (default: brimfile.PeakType.AntiStokes).
            %
            %   QTS = list_existing_quantities(OBJ,PT,INDEX) checks 0-based
            %   peak INDEX (default: 0).
            arguments
                obj (1,1) brimfile.AnalysisResults
                pt = brimfile.PeakType.AntiStokes
                index (1,1) {mustBeNumeric, mustBeInteger, mustBeNonnegative, mustBeReal} = 0
            end

            pyPt = brimfile.internal.to_python_enum(pt, "brimfile.PeakType");
            pyTup = obj.PyObject.list_existing_quantities(pyPt, py.int(int64(index)));
            n = double(py.len(pyTup));
            if n == 0
                qts = brimfile.Quantity.empty(1, 0);
                return
            end
            qts(1, n) = brimfile.Quantity.Shift;
            for k = 1:n
                qts(1, k) = brimfile.Quantity.from_python(pyTup{k});
            end
        end
    end
end

function nd = inferNonSpectralNdims(pyAr)
%inferNonSpectralNdims - Determine expected array rank for analysis datasets
nd = NaN;
try
    isSparse = logical(py.getattr(pyAr, "_sparse"));
    if isSparse
        nd = 1;
    else
        nd = 3;
    end
catch
end
end