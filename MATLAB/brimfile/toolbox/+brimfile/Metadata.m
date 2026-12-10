classdef Metadata < brimfile.internal.PyWrapper
    %Metadata - Read, validate, and write brim file and data-group metadata
    %   OBJ = Metadata(pyMetadata) wraps an existing Python brimfile.Metadata
    %   object. Obtain instances via Data.get_metadata.
    %
    %   Metadata properties:
    %       PyObject - Underlying Python brimfile.Metadata object
    %
    %   Metadata functions:
    %       get         - Retrieve one MetadataItem by "Group.Field" key
    %       to_dict     - Return metadata for one MetadataType as a struct
    %       all_to_dict - Return all metadata groups as a nested struct
    %       add         - Write validated metadata fields to the file or group
    %
    %   See also MetadataItem, MetadataType, Data,
    %   brimfile.metadata.print_schema

    methods
        function obj = Metadata(pyObj)
            %Metadata - Construct a Metadata wrapper
            arguments
                pyObj
            end
            obj@brimfile.internal.PyWrapper(pyObj);
        end

        function item = get(obj, key)
            %GET - Retrieve a single metadata item by "Group.Field" key
            %   ITEM = GET(OBJ,KEY) retrieves the metadata field identified by
            %   KEY in "Group.Field" format (for example, "Experiment.Datetime")
            %   and returns a brimfile.MetadataItem. Local data-group metadata
            %   takes precedence over general file-level metadata.
            arguments
                obj (1,1) brimfile.Metadata
                key {mustBeTextScalar}
            end

            pyItem = py.operator.getitem(obj.PyObject, py.str(string(key)));
            item = brimfile.MetadataItem.from_python(pyItem);
        end

        function s = to_dict(obj, metadata_type, options)
            %to_dict - Return metadata for one MetadataType section as a struct
            %   S = to_dict(OBJ,metadata_type) returns a scalar struct whose
            %   fields are brimfile.MetadataItem objects for metadata_type (a
            %   brimfile.MetadataType enum, section name string, or Python enum).
            %
            %   S = to_dict(OBJ,metadata_type,Name=VALUE) specifies validation
            %   options:
            %       validate        - Validate fields against the brim schema
            %                         (default: false).
            %       include_missing - When validate is true, include missing
            %                         required fields with MISSING_FIELD status
            %                         (default: false).
            arguments
                obj (1,1) brimfile.Metadata
                metadata_type
                options.validate (1,1) logical = false
                options.include_missing (1,1) logical = false
            end

            pyType = brimfile.internal.to_python_enum( ...
                metadata_type, "brimfile.MetadataType");
            pyDict = obj.PyObject.to_dict(pyType, ...
                validate=options.validate, ...
                include_missing=options.include_missing);
            s = brimfile.internal.py2mat_value(pyDict);
        end

        function s = all_to_dict(obj, options)
            %all_to_dict - Return all metadata sections as a nested struct
            %   S = all_to_dict(OBJ) returns a scalar struct with one field per
            %   brimfile.MetadataType section (Experiment, Optics, Brillouin,
            %   Acquisition, Spectrometer), each containing brimfile.MetadataItem
            %   values.
            %
            %   S = all_to_dict(OBJ,Name=VALUE) specifies validation options:
            %       validate        - Validate fields against the brim schema
            %                         (default: false).
            %       include_missing - When validate is true, include missing
            %                         required fields (default: false).
            arguments
                obj (1,1) brimfile.Metadata
                options.validate (1,1) logical = false
                options.include_missing (1,1) logical = false
            end

            pyDict = obj.PyObject.all_to_dict( ...
                validate=options.validate, ...
                include_missing=options.include_missing);
            s = brimfile.internal.py2mat_value(pyDict);
        end

        function add(obj, metadata_type, metadata, options)
            %ADD - Add metadata attributes to the file or current data group
            %   ADD(OBJ,metadata_type,METADATA) validates and writes attributes
            %   in METADATA (a MATLAB struct, dictionary, or py.dict) under
            %   metadata_type (a brimfile.MetadataType enum or section string)
            %   to the general file-level metadata. Values may be scalars,
            %   strings, datetimes, numeric vectors, metadata enums, or
            %   brimfile.MetadataItem objects.
            %
            %   ADD(...,local=TF) writes attributes locally to the current data
            %   group when TF is true, or to the general file metadata when
            %   false (default: false).
            arguments
                obj (1,1) brimfile.Metadata
                metadata_type
                metadata
                options.local (1,1) logical = false
            end

            pyType = brimfile.internal.to_python_enum( ...
                metadata_type, "brimfile.MetadataType");
            pyMetadata = brimfile.internal.mat2py_value(metadata, ...
                NumericVectorsAsList=true);

            % Resolve via py.getattr so MATLAB invokes the version-dispatched
            % instance attribute (add_v0_1 / add_v0_2) rather than the class
            % placeholder method.
            addFn = py.getattr(obj.PyObject, "add");
            addFn(pyType, pyMetadata, local=options.local);
        end
    end
end
