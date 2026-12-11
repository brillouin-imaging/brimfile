function nd = infer_psd_nonspectral_ndims(pyOwner)
%infer_psd_nonspectral_ndims - Infer non-spectral PSD rank for Data or AnalysisResults
%   ND = infer_psd_nonspectral_ndims(pyOwner) inspects the underlying PSD
%   dataset shape of a Python brimfile.Data or brimfile.AnalysisResults
%   object and returns len(PSD.shape) - 1 so analysis arrays preserve any
%   trailing singleton spatial or parameter axes. If the PSD dataset is not
%   present, falls back to 1 (sparse) or 3 (dense).
%
%   See also brimfile.Data, brimfile.AnalysisResults

nd = NaN;
try
    pyFile = py.getattr(pyOwner, "_file");
    if logical(py.hasattr(pyOwner, "_data_group_path"))
        dataPath = py.getattr(pyOwner, "_data_group_path");
    else
        dataPath = py.getattr(pyOwner, "_path");
    end
    pyConsts = brimfile.internal.py_module_attr("brimfile.constants", "brim_obj_names");
    pyUtils = brimfile.internal.py_module_attr("brimfile.utils");
    pyFA = brimfile.internal.py_module_attr("brimfile.file_abstraction");
    psdPath = pyUtils.concatenate_paths(dataPath, pyConsts.data.PSD);
    pyPsd = pyFA.sync(pyFile.open_dataset(psdPath));
    nd = double(py.len(pyPsd.shape)) - 1;
    if nd >= 1
        return
    end
catch
end

try
    isSparse = logical(py.getattr(pyOwner, "_sparse"));
    if isSparse
        nd = 1;
    else
        nd = 3;
    end
catch
end
end
