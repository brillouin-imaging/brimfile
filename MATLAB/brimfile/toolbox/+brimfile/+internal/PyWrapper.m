classdef (Abstract) PyWrapper < handle & matlab.mixin.CustomDisplay
    %PyWrapper - Base class for wrappers around Python brimfile objects
    %   PyWrapper provides shared handle semantics and read-only access to
    %   the underlying Python object via the PyObject property.
    %
    %   PyWrapper properties:
    %       PyObject - Underlying Python brimfile object
    %
    %   See also brimfile.File, brimfile.Data, brimfile.AnalysisResults,
    %   brimfile.Metadata, brimfile.Calibration

    properties (SetAccess = protected)
        PyObject % Underlying Python brimfile object
    end

    methods (Access = protected)
        function obj = PyWrapper(pyObj)
            %PyWrapper - Construct a PyWrapper around a Python object
            if nargin >= 1 && ~isempty(pyObj)
                obj.PyObject = pyObj;
            end
        end
    end
end
