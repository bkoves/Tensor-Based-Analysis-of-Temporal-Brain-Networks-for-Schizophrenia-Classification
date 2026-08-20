% This code was created to preprocess data downloaded from the https://www.kaggle.com/datasets/broach/button-tone-sz website. 
% Place the files downloaded from the website in a folder named "rawData". (Or change the folder name in line 22.) 

%% Initialisation
clear all; close all; clc;

addpath('./Functions');

%% Settings

% Save flags (true = yes, false = no)
save_individual_patients = true; % We won't be using these later on, but if you ever need them, they're right here.
save_tensor_outputs      = true;

% List of all patient numbers
patient_numbers = [1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81];

% Columns to select: subject, trial, condition, sample, and 21 EEG channels
select_ch = [1 2 3 4 5 9 11 17 19 25 27 31 33 35 37 38 42 44 46 52 54 56 62 64 68];

% Input folder for raw data
input_folder = './rawData';  % Change this if you extracted the downloaded data to a different location. 

% Output folder for processed data
output_folder = './PreProcData';
if ~exist(output_folder, 'dir')
    mkdir(output_folder);
end

% Create subfolder for individual patient data if required
if save_individual_patients
    individual_output_folder = fullfile(output_folder, 'IndividualERPs');
    if ~exist(individual_output_folder, 'dir')
        mkdir(individual_output_folder);
    end
end



%% Preallocate tensors using sample dimensions

total_patients = length(patient_numbers);

% Load the first patient as a reference to determine dimensions
first_p = patient_numbers(1);
first_filepath = fullfile(input_folder,[num2str(first_p), '.csv'], [num2str(first_p), '.csv']);
sample_data = readmatrix(first_filepath);
sample_data_red = sample_data(:, select_ch);
sample_cond1 = sample_data_red(sample_data_red(:,3) == 1, :);
sample_avg = average_eeg_per_sample(sample_cond1);

[samples, channels] = size(sample_avg);

% Preallocate 3D tensors for each condition
tensorCondition1 = zeros(total_patients, channels, samples);
tensorCondition2 = zeros(total_patients, channels, samples);
tensorCondition3 = zeros(total_patients, channels, samples);

%% Process patient data

for idx = 1:total_patients
    p = patient_numbers(idx);
    patient_str = num2str(p);
    
    % Load raw matrix
    filepath = fullfile(input_folder, [patient_str, '.csv'], [patient_str, '.csv']);
    data = readmatrix(filepath);

    data_red1 = data(:, select_ch);

    % Separate by condition
    data_red_c1 = data_red1(data_red1(:,3) == 1, :);
    data_red_c2 = data_red1(data_red1(:,3) == 2, :);
    data_red_c3 = data_red1(data_red1(:,3) == 3, :);

    % Average EEG data per sample
    avg_cond1 = average_eeg_per_sample(data_red_c1);
    avg_cond2 = average_eeg_per_sample(data_red_c2);
    avg_cond3 = average_eeg_per_sample(data_red_c3);

    % Store results immediately into preallocated tensors
    tensorCondition1(idx, :, :) = avg_cond1';
    tensorCondition2(idx, :, :) = avg_cond2';
    tensorCondition3(idx, :, :) = avg_cond3';

    % Save individual patient struct if requested
    if save_individual_patients
        struct_name = ['patient_', patient_str];
        patient_struct = struct();
        patient_struct.condition1 = avg_cond1;
        patient_struct.condition2 = avg_cond2;
        patient_struct.condition3 = avg_cond3;

        % Assign and save dynamically named variable
        eval([struct_name ' = patient_struct;']);
        save(fullfile(individual_output_folder, [patient_str, '_pre_proc.mat']), struct_name);
    end

    % Print progress to command window
    fprintf('Patient %d processed (%d/%d)\n', p, idx, total_patients);
end

%% Save constructed tensors

if save_tensor_outputs
    save(fullfile(output_folder, 'tensorCondition1_21.mat'), 'tensorCondition1');
    save(fullfile(output_folder, 'tensorCondition2_21.mat'), 'tensorCondition2');
    save(fullfile(output_folder, 'tensorCondition3_21.mat'), 'tensorCondition3');
    fprintf('All tensors constructed and saved.\n');
else
    fprintf('Processing finished. Tensors were not saved per settings.\n');
end


%% 9 ch ERP tensor creation

% Load the ERP data table from raw data folder
erp_filepath = fullfile(input_folder, 'ERPdata.csv');
T = readtable(erp_filepath);

% Create 3D data tensors per condition using the custom function
tensorCondition1 = create_tensor(T, 1);
tensorCondition2 = create_tensor(T, 2);
tensorCondition3 = create_tensor(T, 3);

% Save the constructed ERP tensors to the output folder
save(fullfile(output_folder, 'tensorCondition1_9.mat'), 'tensorCondition1');
save(fullfile(output_folder, 'tensorCondition2_9.mat'), 'tensorCondition2');
save(fullfile(output_folder, 'tensorCondition3_9.mat'), 'tensorCondition3');

%% Demographic data processing

% Load the demographic data table from raw data folder
demographic_filepath = fullfile(input_folder, 'demographic.csv');
D = readtable(demographic_filepath);

% Extract demographic features for all 81 patients
S_mask = table2array(D(:, 2));

% Save the full 81-patient mask
save(fullfile(output_folder, 'S_mask_9.mat'), 'S_mask');

% Filter S_mask to keep only the selected 40 patients defined in patient_numbers
S_mask = S_mask(patient_numbers);

% Save the filtered 40-patient mask
save(fullfile(output_folder, 'S_mask_21.mat'), 'S_mask');

%% Create electrode position files

% 9 channel electrodeInfo file
elec9 = {
    'Fz'     38   90
    'FCz'    19   90
    'Cz'      0    0
    'FC3'   -43  -28
    'FC4'    43   28
    'C3'    -40    0
    'C4'     40    0
    'CP3'   -43   28
    'CP4'    43  -28
};

fid = fopen(fullfile(output_folder, 'electrodeInfo_9.elp'), 'w');
for i = 1:size(elec9,1)
    fprintf(fid, '%-6s %4d %4d\n', elec9{i,1}, elec9{i,2}, elec9{i,3});
end
fclose(fid);

% 21 channel electrodeInfo file
elec21 = {
    'Fp1'    80   108
    'F3'    -56   -45
    'F7'    -80   -37
    'C3'    -40     0
    'T7'    -80     0
    'P3'    -56    45
    'P7'    -80    37
    'O1'     80  -108
    'Oz'    -80    90
    'Pz'     38   -90
    'Fpz'    80    90
    'Fp2'    80    72
    'Fz'     38    90
    'F4'     56    45
    'F8'     80    37
    'Cz'      0     0
    'C4'     40     0
    'T8'     80     0
    'P4'     56   -45
    'P8'     80   -37
    'O2'     80   -72
};

fid = fopen(fullfile(output_folder, 'electrodeInfo_21.elp'), 'w');
for i = 1:size(elec21,1)
    fprintf(fid, '%-6s %4d %4d\n', elec21{i,1}, elec21{i,2}, elec21{i,3});
end
fclose(fid);

fprintf('ERP tensors, demographic masks, and electrode info processed.\n');