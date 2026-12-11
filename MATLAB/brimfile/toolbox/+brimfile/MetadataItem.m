classdef MetadataItem
    %MetadataItem - Container for a metadata value, units, and validity
    %   OBJ = MetadataItem(VALUE) creates a MetadataItem with the specified
    %   value and no units (units = missing).
    %
    %   OBJ = MetadataItem(VALUE,UNITS) also specifies the units string
    %   (for example, "GHz", "nm", or "C").
    %
    %   OBJ = MetadataItem(...,validity=VAL) sets the validation status as
    %   a brimfile.MetadataItemValidity member or text scalar.
    %
    %   MetadataItem properties:
    %       value    - Metadata value payload
    %       units    - Units string, or missing when undefined
    %       validity - Validation status as MetadataItemValidity
    %
    %   MetadataItem functions:
    %       get_validity      - Return the current MetadataItemValidity
    %       to_python         - Convert to Python brimfile.Metadata.Item
    %       from_python       - Construct from a Python MetadataItem
    %       from_python_tuple - Convert a Python sequence of MetadataItems
    %
    %   See also Metadata, MetadataType, MetadataItemValidity

    properties
        value = [] % Metadata value payload
        units (1,1) string = string(missing) % Units string, or missing when undefined
        validity (1,1) brimfile.MetadataItemValidity = brimfile.MetadataItemValidity.NOT_CHECKED % Validation status
    end

    methods
        function obj = MetadataItem(val, unitStr, options)
            %MetadataItem - Construct a MetadataItem object
            arguments
                val = []
                unitStr = string(missing)
                options.validity = []
            end

            obj.value = val;

            if isempty(unitStr) || (isa(unitStr, "missing") && isscalar(unitStr)) || ...
                    isa(unitStr, "py.NoneType")
                obj.units = string(missing);
            else
                mustBeTextScalar(unitStr);
                obj.units = string(unitStr);
            end

            if ~isempty(options.validity) && ~isa(options.validity, "py.NoneType")
                obj.validity = brimfile.MetadataItemValidity.from_python(options.validity);
            end
        end

        function v = get_validity(obj)
            %get_validity - Return the validation status of the item
            %   V = get_validity(OBJ) returns the brimfile.MetadataItemValidity
            %   flag assigned to OBJ.
            arguments
                obj (1,1) brimfile.MetadataItem
            end
            v = obj.validity;
        end

        function pyItem = to_python(obj)
            %to_python - Convert to a Python brimfile.Metadata.Item object
            %   pyItem = to_python(OBJ) returns a Python MetadataItem instance
            %   containing OBJ.value, OBJ.units, and OBJ.validity.
            arguments
                obj (1,1) brimfile.MetadataItem
            end

            brim = brimfile.init();
            pyVal = brimfile.internal.mat2py_value(obj.value, ...
                NumericVectorsAsList=true);
            if ismissing(obj.units)
                pyUnits = py.None;
            else
                pyUnits = py.str(obj.units);
            end
            if obj.validity == brimfile.MetadataItemValidity.NOT_CHECKED
                pyItem = brim.Metadata.Item(pyVal, pyUnits);
            else
                pyItem = brim.Metadata.Item(pyVal, pyUnits, ...
                    validity=obj.validity.to_python());
            end
        end
    end

    methods (Static)
        function obj = from_python(pyObj)
            %from_python - Construct a MetadataItem from a Python MetadataItem
            %   OBJ = from_python(pyObj) converts a Python
            %   brimfile.metadata.types.MetadataItem into a brimfile.MetadataItem.
            arguments
                pyObj
            end

            if isa(pyObj, "brimfile.MetadataItem")
                obj = pyObj;
                return
            end

            val = brimfile.internal.py2mat_value(pyObj.value);
            pyUnits = pyObj.units;
            if isa(pyUnits, "py.NoneType") || isempty(pyUnits)
                unitStr = string(missing);
            else
                unitStr = string(pyUnits);
            end
            validity = brimfile.MetadataItemValidity.from_python(pyObj.get_validity());
            obj = brimfile.MetadataItem(val, unitStr, validity=validity);
        end

        function arr = from_python_tuple(pySeq)
            %from_python_tuple - Convert a Python sequence of MetadataItems
            %   ARR = from_python_tuple(pySeq) converts a Python tuple or list
            %   of MetadataItem objects into a 1-by-N brimfile.MetadataItem array.
            arguments
                pySeq
            end

            n = double(py.len(pySeq));
            if n == 0
                arr = brimfile.MetadataItem.empty(1, 0);
                return
            end
            arr(1, n) = brimfile.MetadataItem();
            for k = 1:n
                arr(1, k) = brimfile.MetadataItem.from_python(pySeq{k});
            end
        end
    end
end
