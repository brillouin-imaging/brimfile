%% Initialize the brimfile module
% It is highly reccomanded to set up a virtual environment
% To know how to do, see https://github.com/prevedel-lab/brimfile?tab=readme-ov-file#how-to-install-it

% specify the path of the python executable in the virtual environment
% see documentation at https://www.mathworks.com/help/matlab/matlab_external/install-supported-python-implementation.html#buialof-39
venv_path = '../../.venv/bin/python';

% add the path containing the brimfile module
addpath('../')

% if you want to use the default environment (no venv) you can just call
% brimfile.init()
brim = brimfile.init(venv_path);

%% open the .brim file
% Set up file path
filename = fullfile(fileparts(mfilename('fullpath')), 'file.brim.zarr');

%% Function to generate test data
    function [PSD, freq_GHz, pixel_sizes, shift_GHz, width_GHz] = generate_data()
        % Lorentzian function
        lorentzian = @(x, x0, w) 1./(1 + ((x - x0)./(w/2)).^2);
        
        % Number of points in x, y, z
        Nx = 7;
        Ny = 5;
        Nz = 3;
        n_points = Nx * Ny * Nz;
        
        % Stepsizes (in um)
        dx = 0.4;
        dy = 0.5;
        dz = 2;
        
        % Generate frequency array
        freq_GHz = linspace(6, 9, 151)';
        
        % Initialize arrays
        width_GHz = 0.4;
        PSD = zeros(Nz, Ny, Nx, length(freq_GHz));
        shift_GHz = zeros(Nz, Ny, Nx);
        width_GHz = ones(Nz, Ny, Nx) * width_GHz;
        
        % Generate data
        for i = 1:Nz
            for j = 1:Ny
                for k = 1:Nx
                    index = k + Nx*(j-1) + Ny*Nx*(i-1);
                    % Linearly increase the shift
                    shift = freq_GHz(1) + (freq_GHz(end) - freq_GHz(1)) * (index - 1) / (n_points - 1);
                    spectrum = lorentzian(freq_GHz, shift, width_GHz(i,j,k));
                    shift_GHz(i,j,k) = shift;
                    PSD(i, j, k, :) = spectrum;
                end
            end
        end
        
        pixel_sizes = {dz, dy, dx};
    end

%% Writing the test file
disp('Creating BRIM file...');

% Create BRIM file via Python and wrap with the MATLAB class
pyF = brimfile.File.create(filename);

% Generate data
[PSD, freq_GHz, pixel_sizes, shift_GHz, width_GHz] = generate_data();

% Convert MATLAB arrays to Python numpy arrays
PSD_py = py.numpy.array(PSD);
freq_GHz_py = py.numpy.array(freq_GHz);
pixel_sizes_py = py.tuple(cellfun(@(x) py.numpy.double(x), pixel_sizes, 'UniformOutput', false));

% Create data group via the underlying Python object then wrap as MATLAB Data
d0_py = pyF.create_data_group(PSD_py, freq_GHz_py, pixel_sizes_py, pyargs('name', 'test1'));
d0 = brimfile.Data(d0_py);

% Create metadata
Attr = pybrim.Metadata.Item;
datetime_now = string(datetime('now', 'Format', 'yyyy-MM-dd''T''HH:mm:ss.SSS'));
temp = Attr(py.float(22.0), 'C');

md = d0.get_metadata();
md.add(pybrim.Metadata.Type.Experiment, py.dict(pyargs('Datetime', datetime_now, 'Temperature', temp)));
md.add(pybrim.Metadata.Type.Optics, py.dict(pyargs('Wavelength', Attr(py.int(660), 'nm'))));

% Add local metadata
temp_local = Attr(py.float(37.0), 'C');
md.add(pybrim.Metadata.Type.Experiment, py.dict(pyargs('Temperature', temp_local)), pyargs('local', true));

% Create analysis results
shift_GHz_py = py.numpy.array(shift_GHz);
width_GHz_py = py.numpy.array(width_GHz);

results_dict = py.dict(pyargs(...
    'shift', shift_GHz_py, 'shift_units', 'GHz', ...
    'width', width_GHz_py, 'width_units', 'Hz'));

% Create analysis results via Data wrapper
ar = d0.create_analysis_results_group(results_dict, results_dict, 'name', 'test1_analysis', 'fit_model', pybrim.Data.AnalysisResults.FitModel.Lorentzian);

f.close();

disp('File created successfully!');

%% Reading the test file
disp('Reading BRIM file...');

f = brimfile.File(filename);

% Check if file is read only
is_readonly = f.is_read_only();
disp(['File is read only: ', mat2str(is_readonly)]);

% List all data groups
data_groups = f.list_data_groups('retrieve_custom_name', true);
disp('Data groups found:');
disp(data_groups);

d = f.get_data();
d_name = d.get_name();
disp(['Data group name: ', char(d_name)]);

% Get number of parameters
n_pars = d.get_num_parameters();
disp(['Number of parameters: ', num2str(n_pars)]);

% Get metadata
md = d.get_metadata();
all_metadata = md.all_to_dict();

% Access specific metadata
time_item = md.get('Experiment.Datetime');
if ~isempty(time_item)
    time_value = time_item.value;
    time_units = time_item.units;
    disp(['Datetime: ', char(time_value)]);
end

temp_item = md.get('Experiment.Temperature');
if ~isempty(temp_item)
    disp(['Temperature: ', num2str(temp_item.value), ' ', char(temp_item.units)]);
end

% Get metadata as dictionary
md_dict = md.to_dict(pybrim.Metadata.Type.Experiment);

% Get list of analysis results
ar_list = d.list_AnalysisResults('retrieve_custom_name', true);
disp('Analysis results:');
disp(ar_list);

% Get first analysis result
ar = d.get_analysis_results();
ar_name = ar.get_name();
disp(['Analysis results name: ', char(ar_name)]);

% Get fit model
fit_model = ar.fit_model;
disp(['Fit model: ', char(fit_model)]);

% List peak types and quantities
peak_types = ar.list_existing_peak_types();
quantities = ar.list_existing_quantities();
disp('Existing peak types: ');
disp(peak_types);
disp('Existing quantities: ');
disp(quantities);

% Get image of shift quantity
[img, px_size] = ar.get_image(...
    pybrim.Data.AnalysisResults.Quantity.Shift, ...
    pybrim.Data.AnalysisResults.PeakType.average);

% Get units of shift quantity
shift_units = ar.get_units(pybrim.Data.AnalysisResults.Quantity.Shift);
disp(['Shift units: ', char(shift_units)]);

% Get quantity at specific pixel
coord_py = py.tuple({py.int(0), py.int(2), py.int(3)});
qt_at_px = ar.get_quantity_at_pixel(...
    coord_py, ...
    pybrim.Data.AnalysisResults.Quantity.Shift, ...
    pybrim.Data.AnalysisResults.PeakType.average);
disp(['Quantity at pixel: ', num2str(double(qt_at_px))]);

% Get spectrum at specific pixel
coord_py = py.tuple({py.int(0), py.int(2), py.int(3)});
spectrum_data = d.get_spectrum_in_image(coord_py);
PSD_spec = py.numpy.asarray(spectrum_data{1});
frequency = py.numpy.asarray(spectrum_data{2});
PSD_units = spectrum_data{3};
frequency_units = spectrum_data{4};

disp(['Spectrum retrieved at pixel - PSD shape: ', char(py.str(py.numpy.shape(PSD_spec)))]);
disp(['Frequency shape: ', char(py.str(py.numpy.shape(frequency)))]);

f.close();

disp('File read successfully!');

%% Clean up test file
disp('Cleaning up test file...');
if isfolder(filename)
    rmdir(filename, 's');
elseif isfile(filename)
    delete(filename);
end

disp('Test complete!');
