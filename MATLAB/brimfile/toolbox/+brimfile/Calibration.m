classdef Calibration < brimfile.internal.PyWrapper
    %Calibration - Access calibration spectra and shift metadata for a Data group
    %   OBJ = Calibration(pyCalibration) wraps an existing Python
    %   brimfile.Calibration object. Obtain instances via Data.get_calibration
    %   or Data.create_calibration_group.
    %
    %   Calibration properties:
    %       PyObject - Underlying Python brimfile.Calibration object
    %
    %   Calibration functions:
    %       get_spectrum_at_coor       - Retrieve calibration spectrum and shift
    %       list_calibration_materials - List 0-based calibration material indices
    %
    %   See also Data, MetadataItem, File

    methods
        function obj = Calibration(pyObj)
            %Calibration - Construct a Calibration wrapper
            arguments
                pyObj
            end
            obj@brimfile.internal.PyWrapper(pyObj);
        end

        function [spectrum, shift] = get_spectrum_at_coor(obj, coor, m)
            %get_spectrum_at_coor - Retrieve calibration spectrum at 0-based [z,y,x]
            %   SPECTRUM = get_spectrum_at_coor(OBJ,COOR) retrieves the 1-D
            %   calibration spectrum for material 0 at 0-based spatial
            %   coordinates COOR = [z, y, x].
            %
            %   SPECTRUM = get_spectrum_at_coor(OBJ,COOR,M) selects the
            %   0-based calibration material index M (default: 0).
            %
            %   [SPECTRUM,SHIFT] = get_spectrum_at_coor(...) also returns SHIFT
            %   as a brimfile.MetadataItem containing the reference shift value
            %   and units.
            arguments
                obj (1,1) brimfile.Calibration
                coor
                m (1,1) {mustBeNumeric, mustBeInteger, mustBeNonnegative, mustBeReal} = 0
            end

            pyCoor = brimfile.internal.to_int_tuple(coor, 3);
            res = obj.PyObject.get_spectrum_at_coor(pyCoor, py.int(int64(m)));
            spectrum = brimfile.internal.py2mat_value(res{1});
            shift = brimfile.MetadataItem.from_python(res{2});
        end

        function materials = list_calibration_materials(obj)
            %list_calibration_materials - List available 0-based material indices
            %   MATERIALS = list_calibration_materials(OBJ) returns a row vector
            %   of 0-based integer calibration material indices present in OBJ.
            arguments
                obj (1,1) brimfile.Calibration
            end

            pyList = obj.PyObject.list_calibration_materials();
            n = double(py.len(pyList));
            if n == 0
                materials = double.empty(1, 0);
                return
            end
            materials = zeros(1, n);
            for k = 1:n
                materials(k) = double(pyList{k});
            end
        end
    end
end
