classdef File < brimfile.internal.PyWrapper
    %FILE - Open, create, validate, and manage brim (Brillouin imaging) files
    %   F = FILE(FILENAME) opens an existing brim file (local .brim.zarr,
    %   .brim.zip, or remote HTTPS/S3 URL) in read-only mode.
    %
    %   F = FILE(FILENAME,MODE) opens FILENAME with the specified mode:
    %       "r"  - (default) Read-only (file must exist).
    %       "r+" - Read/write (file must exist).
    %       "a"  - Read/write (create if it does not exist).
    %       "w"  - Create and overwrite if it exists.
    %       "w-" - Create and fail if it already exists.
    %
    %   F = FILE(FILENAME,MODE,store_type) selects the storage backend using
    %   a brimfile.StoreType enum or string (default: StoreType.AUTO).
    %
    %   F = FILE(...,validate=TF) validates the file upon opening when TF is
    %   true (default: false).
    %
    %   All data group indices use 0-based indexing to match the brim file
    %   specification and Python brimfile.
    %
    %   FILE properties:
    %       PyObject - Underlying Python brimfile.File object
    %       filename - Path or URL of the opened brim file (read-only)
    %       subtype  - Declared brimfile.SubType of the file (read-only)
    %
    %   FILE functions:
    %       create                   - Create a new brim file (static)
    %       create_data_group        - Add a dense 4-D spectral Data group
    %       create_data_group_sparse - Add a sparse spectral Data group
    %       list_data_groups         - List Data groups ordered by 0-based index
    %       get_data                 - Retrieve a Data group by 0-based index
    %       validate                 - Validate the file against the brim spec
    %       is_valid                 - Check basic file validity
    %       is_read_only             - Return true if opened read-only
    %       close                    - Close the underlying file store
    %
    %   See also Data, StoreType, SubType, Compression, ValidationError

    properties (Dependent, SetAccess = private)
        filename % Path or URL of the opened brim file
        subtype % Declared brimfile.SubType of the file
    end

    methods (Static)
        function obj = create(filename, store_type, options)
            %CREATE - Create a new brim file at the specified path
            %   F = CREATE(FILENAME) creates a new brim file using StoreType.AUTO
            %   and brim_version "0.2". Errors if FILENAME already exists.
            %
            %   F = CREATE(FILENAME,store_type) selects the storage backend
            %   (default: brimfile.StoreType.AUTO).
            %
            %   F = CREATE(...,brim_version=VER) sets the brim format version
            %   string (default: "0.2").
            arguments
                filename {mustBeTextScalar}
                store_type = brimfile.StoreType.AUTO
                options.brim_version {mustBeTextScalar} = "0.2"
            end

            brim = brimfile.init();
            pyStore = brimfile.internal.to_python_enum( ...
                store_type, "brimfile.StoreType");
            pyFile = brim.File.create(string(filename), pyStore, ...
                brim_version=string(options.brim_version));
            obj = brimfile.File(pyFile);
        end
    end

    methods
        function obj = File(filename, mode, store_type, options)
            %File - Open an existing brim file or wrap a Python brimfile.File
            arguments
                filename
                mode {mustBeTextScalar, mustBeMember(mode, ["r", "r+", "a", "w", "w-"])} = "r"
                store_type = brimfile.StoreType.AUTO
                options.validate (1,1) logical = false
            end

            if isa(filename, "py.brimfile.file.File")
                pyFile = filename;
            else
                mustBeTextScalar(filename);
                brim = brimfile.init();
                pyStore = brimfile.internal.to_python_enum( ...
                    store_type, "brimfile.StoreType");
                pyFile = brim.File(string(filename), string(mode), pyStore, ...
                    validate=options.validate);
            end

            obj@brimfile.internal.PyWrapper(pyFile);
        end

        function fn = get.filename(obj)
            %get.filename - Return the filename string of the brim file
            fn = string(obj.PyObject.filename);
        end

        function st = get.subtype(obj)
            %get.subtype - Return the brimfile.SubType of the brim file
            st = brimfile.SubType.from_python(obj.PyObject.subtype);
        end

        function d = create_data_group(obj, PSD, frequency, px_size_um, options)
            %create_data_group - Add a dense 4-D spectral Data group to the file
            %   D = create_data_group(OBJ,PSD,FREQUENCY,px_size_um) adds a
            %   non-sparse data group where PSD is 4-D (z, y, x, spectrum),
            %   FREQUENCY is 1-D or broadcastable to PSD, and px_size_um is a
            %   3-element numeric vector or cell array in (z, y, x) order (use
            %   NaN or [] for unused dimensions).
            %
            %   D = create_data_group(...,Name=VALUE) specifies optional args:
            %       index       - 0-based data group index (default: next free).
            %       name        - Custom group name string (default: missing).
            %       compression - brimfile.Compression options (default:
            %                     brimfile.Compression()).
            arguments
                obj (1,1) brimfile.File
                PSD {mustBeNumeric, mustBeReal}
                frequency {mustBeNumeric, mustBeReal}
                px_size_um
                options.index = []
                options.name = string(missing)
                options.compression (1,1) brimfile.Compression = brimfile.Compression()
            end

            pyPSD = brimfile.internal.mat2py_array(PSD, TargetNdims=4);
            pyFreq = brimfile.internal.mat2py_array(frequency, Squeeze1D=true);
            pyPx = brimfile.internal.to_optional_float_tuple(px_size_um, 3);
            pyIdx = optionalNonnegInt(options.index);
            pyName = optionalPyStr(options.name);
            pyComp = options.compression.to_python();

            pyData = obj.PyObject.create_data_group( ...
                pyPSD, pyFreq, pyPx, ...
                index=pyIdx, name=pyName, compression=pyComp);
            d = brimfile.Data(pyData);
        end

        function d = create_data_group_sparse(obj, PSD, frequency, scanning, options)
            %create_data_group_sparse - Add a sparse spectral Data group
            %   D = create_data_group_sparse(OBJ,PSD,FREQUENCY,SCANNING) adds a
            %   sparse data group where PSD has shape (n_spectra, ..., n_freq),
            %   FREQUENCY is broadcastable to PSD, and SCANNING is a struct
            %   defining Spatial_map and/or Cartesian_visualisation.
            %
            %   D = create_data_group_sparse(...,Name=VALUE) specifies:
            %       index       - 0-based data group index (default: next free).
            %       name        - Custom group name string (default: missing).
            %       compression - brimfile.Compression options (default:
            %                     brimfile.Compression()).
            arguments
                obj (1,1) brimfile.File
                PSD {mustBeNumeric, mustBeReal}
                frequency {mustBeNumeric, mustBeReal}
                scanning
                options.index = []
                options.name = string(missing)
                options.compression (1,1) brimfile.Compression = brimfile.Compression()
            end

            pyPSD = brimfile.internal.mat2py_array(PSD, TargetNdims=2);
            pyFreq = brimfile.internal.mat2py_array(frequency, Squeeze1D=true);
            pyScanning = brimfile.internal.convert_scanning_struct(scanning);
            pyIdx = optionalNonnegInt(options.index);
            pyName = optionalPyStr(options.name);
            pyComp = options.compression.to_python();

            pyData = obj.PyObject.create_data_group_sparse( ...
                pyPSD, pyFreq, pyScanning, ...
                index=pyIdx, name=pyName, compression=pyComp);
            d = brimfile.Data(pyData);
        end

        function groups = list_data_groups(obj, options)
            %list_data_groups - List all Data groups ordered by 0-based index
            %   GROUPS = list_data_groups(OBJ) returns a 1-by-N struct array
            %   with fields name (string) and index (0-based double).
            %
            %   GROUPS = list_data_groups(OBJ,retrieve_custom_name=TF) also
            %   includes a custom_name field when TF is true (default: false).
            arguments
                obj (1,1) brimfile.File
                options.retrieve_custom_name (1,1) logical = false
            end

            pyList = obj.PyObject.list_data_groups( ...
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

        function d = get_data(obj, index)
            %get_data - Retrieve a Data group by 0-based index
            %   D = get_data(OBJ) retrieves data group 0 as a brimfile.Data.
            %
            %   D = get_data(OBJ,INDEX) retrieves the brimfile.Data group at
            %   0-based INDEX (default: 0).
            arguments
                obj (1,1) brimfile.File
                index (1,1) {mustBeNumeric, mustBeInteger, mustBeNonnegative, mustBeReal} = 0
            end

            pyData = obj.PyObject.get_data(py.int(int64(index)));
            d = brimfile.Data(pyData);
        end

        function errs = validate(obj)
            %VALIDATE - Validate the brim file against the brim specification
            %   ERRS = VALIDATE(OBJ) returns a 1-by-N array of
            %   brimfile.ValidationError objects (empty when the file is valid).
            arguments
                obj (1,1) brimfile.File
            end

            pyErrs = obj.PyObject.validate();
            errs = brimfile.ValidationError.from_python_list(pyErrs);
        end

        function tf = is_valid(obj)
            %is_valid - Check whether the file is a valid brim file
            %   TF = is_valid(OBJ) returns logical true if the file is valid.
            arguments
                obj (1,1) brimfile.File
            end
            tf = logical(obj.PyObject.is_valid());
        end

        function tf = is_read_only(obj)
            %is_read_only - Return whether the file was opened read-only
            %   TF = is_read_only(OBJ) returns logical true when write
            %   operations are not permitted.
            arguments
                obj (1,1) brimfile.File
            end
            tf = logical(obj.PyObject.is_read_only());
        end

        function close(obj)
            %CLOSE - Close the underlying store and release file resources
            %   CLOSE(OBJ) closes the underlying Python brimfile store.
            arguments
                obj (1,1) brimfile.File
            end
            if ~isempty(obj.PyObject)
                obj.PyObject.close();
            end
        end

        function delete(obj)
            %DELETE - Close the underlying file when the handle is destroyed
            try
                if ~isempty(obj.PyObject)
                    obj.PyObject.close();
                end
            catch
            end
        end
    end
end

function pyIdx = optionalNonnegInt(val)
%optionalNonnegInt - Convert optional 0-based integer or [] to py.int/py.None
if isempty(val) || isa(val, "py.NoneType")
    pyIdx = py.None;
else
    mustBeNumeric(val);
    mustBeScalarOrEmpty(val);
    mustBeReal(val);
    mustBeInteger(val);
    mustBeNonnegative(val);
    pyIdx = py.int(int64(val));
end
end

function pyVal = optionalPyStr(val)
%optionalPyStr - Convert optional text scalar or missing/[] to py.str/py.None
if isempty(val) || (isa(val, "missing") && isscalar(val)) || ...
        (isstring(val) && isscalar(val) && ismissing(val)) || ...
        isa(val, "py.NoneType")
    pyVal = py.None;
else
    mustBeTextScalar(val);
    pyVal = py.str(string(val));
end
end
