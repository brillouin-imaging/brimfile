classdef ValidationError
    %ValidationError - Issue reported during brim file validation
    %   OBJ = ValidationError(LEVEL,errType) creates a ValidationError with
    %   the specified ValidationLevel and ValidationType.
    %
    %   OBJ = ValidationError(LEVEL,errType,PATH,MESSAGE) also specifies the
    %   hierarchical file path and human-readable diagnostic message.
    %
    %   ValidationError properties:
    %       level   - Severity as brimfile.ValidationLevel
    %       type    - Error category as brimfile.ValidationType
    %       path    - Path inside the brim file, or missing when root-agnostic
    %       message - Diagnostic description of the validation issue
    %
    %   ValidationError functions:
    %       from_python      - Convert one Python ValidationError
    %       from_python_list - Convert a Python sequence of ValidationErrors
    %
    %   See also ValidationLevel, ValidationType, File

    properties
        level (1,1) brimfile.ValidationLevel = brimfile.ValidationLevel.ERROR % Severity level
        type (1,1) brimfile.ValidationType = brimfile.ValidationType.UNKNOWN_ERROR % Validation error category
        path (1,1) string = string(missing) % Path inside the brim file, or missing
        message (1,1) string = "" % Diagnostic message
    end

    methods
        function obj = ValidationError(level, errType, pathStr, msgStr)
            %ValidationError - Construct a ValidationError object
            arguments
                level = brimfile.ValidationLevel.ERROR
                errType = brimfile.ValidationType.UNKNOWN_ERROR
                pathStr = string(missing)
                msgStr {mustBeTextScalar} = ""
            end

            obj.level = brimfile.ValidationLevel.from_python(level);
            obj.type = brimfile.ValidationType.from_python(errType);

            if isempty(pathStr) || (isa(pathStr, "missing") && isscalar(pathStr)) || ...
                    isa(pathStr, "py.NoneType")
                obj.path = string(missing);
            else
                mustBeTextScalar(pathStr);
                obj.path = string(pathStr);
            end

            obj.message = string(msgStr);
        end
    end

    methods (Static)
        function obj = from_python(pyErr)
            %from_python - Convert a Python ValidationError to MATLAB
            %   OBJ = from_python(pyErr) converts a Python
            %   brimfile.validation.main.ValidationError to a
            %   brimfile.ValidationError object.
            arguments
                pyErr
            end

            if isa(pyErr, "brimfile.ValidationError")
                obj = pyErr;
                return
            end

            lvl = brimfile.ValidationLevel.from_python(pyErr.level);
            typ = brimfile.ValidationType.from_python(pyErr.type);
            if isa(pyErr.path, "py.NoneType") || isempty(pyErr.path)
                p = string(missing);
            else
                p = string(pyErr.path);
            end
            msg = string(pyErr.message);
            obj = brimfile.ValidationError(lvl, typ, p, msg);
        end

        function arr = from_python_list(pyList)
            %from_python_list - Convert a Python list of ValidationErrors
            %   ARR = from_python_list(pyList) converts a Python sequence of
            %   ValidationError instances into a 1-by-N brimfile.ValidationError
            %   array (empty when no errors were reported).
            arguments
                pyList
            end

            n = double(py.len(pyList));
            if n == 0
                arr = brimfile.ValidationError.empty(1, 0);
                return
            end
            arr(1, n) = brimfile.ValidationError();
            for k = 1:n
                arr(1, k) = brimfile.ValidationError.from_python(pyList{k});
            end
        end
    end
end
