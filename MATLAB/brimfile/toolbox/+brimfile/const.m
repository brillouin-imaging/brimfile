function c = const(brimfile_module)
%CONST Return cached Python enum constants from the brimfile module.
%   c = brimfile.const() initializes brimfile if needed and returns a
%   struct containing StoreType and AnalysisResults enum namespaces.

persistent consts

pe = pyenv;
if nargin >= 1 && ~isempty(brimfile_module)
    consts = buildConsts(brimfile_module);
elseif isempty(consts) || pe.Status ~= "Loaded"
    brim = brimfile.init();
    consts = buildConsts(brim);
end

c = consts;
end

function s = buildConsts(brimfile_module)
s = struct();
s.StoreType = brimfile_module.StoreType;
s.AnalysisResults = brimfile_module.Data.AnalysisResults;
end
