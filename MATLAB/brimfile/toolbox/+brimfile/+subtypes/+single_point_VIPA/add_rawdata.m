function add_rawdata(data_group, rawdata, options)
%add_rawdata - Add raw SinglePoint_VIPA 2-D detector frames to a Data group
%   add_rawdata(data_group,RAWDATA) stores RAWDATA in the
%   Raw_data/2DArray_per_spectrum dataset of data_group (a brimfile.Data)
%   and declares the SinglePoint_VIPA_v0.1 subtype and 2DArray_per_spectrum
%   feature at the file root. Trailing singleton dimensions dropped by
%   MATLAB are restored automatically up to the base detector-frame rank
%   (3-D for sparse data, 5-D for dense data).
%
%   add_rawdata(data_group,RAWDATA,Name=VALUE) specifies optional arguments:
%       compression - brimfile.Compression object (default:
%                     brimfile.Compression()).
%       shape       - Optional positive integer vector specifying the exact
%                     NumPy array shape when a trailing singleton dimension
%                     and an optional replicate axis make reconstruction
%                     ambiguous (for example, [n_spectra, n_rep, height, 1]
%                     for sparse data or [nz, ny, nx, n_rep, height, 1] for
%                     dense data).
%
%   See also get_raw_spectrum_in_image, add_rawdata_calibration,
%   add_analysis_results_spectral_line, brimfile.Data

arguments
    data_group (1,1) brimfile.Data
    rawdata
    options.compression (1,1) brimfile.Compression = brimfile.Compression()
    options.shape = []
end

pyMod = brimfile.internal.py_module_attr("brimfile.subtypes.single_point_VIPA");
isSparse = logical(py.getattr(data_group.PyObject, "_sparse"));
if isSparse
    minNdims = 3;
else
    minNdims = 5;
end

if ~isempty(options.shape)
    if ~(isnumeric(options.shape) && isvector(options.shape) && isreal(options.shape) ...
            && all(isfinite(options.shape) & floor(options.shape) == options.shape & options.shape >= 1))
        error("brimfile:InvalidRawdataShape", ...
            "shape must be a vector of positive integers.");
    end
    pyRaw = brimfile.internal.mat2py_array(rawdata);
    if prod(double(options.shape)) ~= double(pyRaw.size)
        error("brimfile:InvalidRawdataShape", ...
            "shape %s (%d elements) does not match rawdata size (%d elements).", ...
            mat2str(options.shape), prod(double(options.shape)), double(pyRaw.size));
    end
    pyShape = brimfile.internal.to_int_tuple(options.shape);
    pyRaw = pyRaw.reshape(pyShape);
else
    pyRaw = brimfile.internal.mat2py_array(rawdata, TargetNdims=minNdims);
end

pyMod.add_rawdata(data_group.PyObject, pyRaw, ...
    compression=options.compression.to_python());
end
