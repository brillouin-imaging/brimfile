function gen = py_host_generation(bump)
%py_host_generation - Track Python host replacements triggered by setup
%   GEN = py_host_generation() returns the current monotonic host
%   generation counter.
%
%   GEN = py_host_generation(true) increments and returns the generation
%   counter so brimfile.init invalidates any cached module handle from a
%   terminated or switched Python worker.
%
%   See also brimfile.init, brimfile.setup

arguments
    bump (1,1) logical = false
end

persistent counter
if isempty(counter)
    counter = 0;
end
if bump
    counter = counter + 1;
end
gen = counter;
end
