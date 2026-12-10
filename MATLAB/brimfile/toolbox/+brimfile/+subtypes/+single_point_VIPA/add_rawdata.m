function add_rawdata(data_group, rawdata, options)
%add_rawdata - Add raw SinglePoint_VIPA 2-D detector frames to a Data group
%   add_rawdata(data_group,RAWDATA) stores RAWDATA in the
%   Raw_data/2DArray_per_spectrum dataset of data_group (a brimfile.Data)
%   and declares the SinglePoint_VIPA_v0.1 subtype and 2DArray_per_spectrum
%   feature at the file root.
%
%   add_rawdata(data_group,RAWDATA,compression=COMP) specifies dataset
%   compression using a brimfile.Compression object (default:
%   brimfile.Compression()).
%
%   See also get_raw_spectrum_in_image, add_rawdata_calibration,
%   add_analysis_results_spectral_line, brimfile.Data

arguments
    data_group (1,1) brimfile.Data
    rawdata {mustBeNumeric, mustBeReal}
    options.compression (1,1) brimfile.Compression = brimfile.Compression()
end

pyMod = brimfile.internal.py_module_attr("brimfile.subtypes.single_point_VIPA");
pyRaw = brimfile.internal.mat2py_array(rawdata);
pyMod.add_rawdata(data_group.PyObject, pyRaw, ...
    compression=options.compression.to_python());
end
