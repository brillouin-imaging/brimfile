classdef Compression
    %Compression - Dataset compression options for brimfile write operations
    %   OBJ = Compression() creates a Compression configuration using the
    %   default Zarr codec (Compression.DEFAULT).
    %
    %   OBJ = Compression(compression_type) selects the codec using one of
    %   the Compression constants (NONE, DEFAULT, ZLIB, BLOSC, GZIP, ZSTD)
    %   or a case-insensitive codec name string.
    %
    %   OBJ = Compression(compression_type,LEVEL) also specifies an integer
    %   compression level.
    %
    %   OBJ = Compression(...,kwargs=STRUCT) forwards extra codec-specific
    %   keyword arguments (for example, struct(cname="lz4") for BLOSC or
    %   struct(checksum=true) for ZSTD).
    %
    %   Compression properties:
    %       NONE    - Constant (0) for uncompressed storage
    %       DEFAULT - Constant (1) for Zarr automatic default compression
    %       ZLIB    - Constant (2) for Blosc with zlib compressor
    %       BLOSC   - Constant (3) for Blosc codec
    %       GZIP    - Constant (4) for Gzip codec
    %       ZSTD    - Constant (5) for Zstd codec
    %       type    - Integer codec identifier
    %       level   - Optional integer compression level (empty for default)
    %       kwargs  - Struct of extra codec keyword arguments
    %
    %   Compression functions:
    %       to_python - Convert to Python FileAbstraction.Compression
    %
    %   See also File, Data, StoreType

    properties (Constant)
        NONE (1,1) int32 = int32(0) % Uncompressed storage
        DEFAULT (1,1) int32 = int32(1) % Default Zarr compression
        ZLIB (1,1) int32 = int32(2) % Blosc with zlib compressor
        BLOSC (1,1) int32 = int32(3) % Blosc codec
        GZIP (1,1) int32 = int32(4) % Gzip codec
        ZSTD (1,1) int32 = int32(5) % Zstd codec
    end

    properties
        type (1,1) int32 = int32(1) % Integer codec identifier
        level = [] % Optional integer compression level
        kwargs (1,1) struct = struct() % Extra codec keyword arguments
    end

    methods
        function obj = Compression(compressionType, level, options)
            %Compression - Construct a Compression options object
            arguments
                compressionType = brimfile.Compression.DEFAULT
                level = []
                options.kwargs (1,1) struct = struct()
            end

            if isempty(compressionType) || isa(compressionType, "py.NoneType")
                obj.type = brimfile.Compression.NONE;
            elseif ischar(compressionType) || (isstring(compressionType) && isscalar(compressionType))
                obj.type = resolveTypeName(string(compressionType));
            elseif isnumeric(compressionType) && isscalar(compressionType) && ...
                    isreal(compressionType) && isfinite(compressionType) && ...
                    floor(compressionType) == compressionType
                obj.type = int32(compressionType);
            else
                error("brimfile:InvalidCompressionType", ...
                    "compression_type must be an integer constant, codec name string, or [].");
            end

            if isempty(level) || isa(level, "py.NoneType")
                obj.level = [];
            elseif isnumeric(level) && isscalar(level) && isreal(level) && ...
                    isfinite(level) && floor(level) == level
                obj.level = double(level);
            else
                error("brimfile:InvalidCompressionLevel", ...
                    "level must be a real finite integer scalar or [].");
            end

            obj.kwargs = options.kwargs;
        end

        function pyComp = to_python(obj)
            %to_python - Convert to Python FileAbstraction.Compression
            %   pyComp = to_python(OBJ) returns the corresponding Python
            %   brimfile.file_abstraction.FileAbstraction.Compression object.
            arguments
                obj (1,1) brimfile.Compression
            end

            pyCompCls = brimfile.internal.py_module_attr( ...
                "brimfile.file_abstraction", ["FileAbstraction", "Compression"]);

            if isempty(obj.level)
                pyLevel = py.None;
            else
                pyLevel = py.int(int64(obj.level));
            end

            pyComp = pyCompCls(py.int(int64(obj.type)), pyLevel);
            if ~isempty(fieldnames(obj.kwargs))
                pyExtra = brimfile.internal.mat2py_value(obj.kwargs);
                pyComp.kwargs.update(pyExtra);
            end
        end
    end
end

function code = resolveTypeName(name)
%resolveTypeName - Map a case-insensitive codec name string to its int32 code
switch upper(strtrim(name))
    case "NONE"
        code = brimfile.Compression.NONE;
    case "DEFAULT"
        code = brimfile.Compression.DEFAULT;
    case "ZLIB"
        code = brimfile.Compression.ZLIB;
    case "BLOSC"
        code = brimfile.Compression.BLOSC;
    case "GZIP"
        code = brimfile.Compression.GZIP;
    case "ZSTD"
        code = brimfile.Compression.ZSTD;
    otherwise
        error("brimfile:UnknownCompressionType", ...
            "Unknown compression type '%s'. Expected NONE, DEFAULT, ZLIB, BLOSC, GZIP, or ZSTD.", ...
            name);
end
end
