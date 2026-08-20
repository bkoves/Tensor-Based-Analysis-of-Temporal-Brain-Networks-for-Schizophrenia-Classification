function avg_data = average_eeg_per_sample(data_cond)
% AVERAGE_EEG_PER_SAMPLE Averages EEG channel values for each unique sample index.
%
% Input:
%   data_cond - Matrix containing reduced patient data, where column 4 
%               represents the sample indices and columns 5 onwards 
%               contain the EEG channel values.
%
% Output:
%   avg_data  - Matrix of size [unique_samples x channels] containing the
%               mean EEG values calculated per unique sample index.

    sample_idx = data_cond(:, 4);
    eeg_data = data_cond(:, 5:end);

    unique_samples = unique(sample_idx);
    num_samples = length(unique_samples);
    num_channels = size(eeg_data, 2);

    avg_data = zeros(num_samples, num_channels);

    for i = 1:num_samples
        sample_val = unique_samples(i);
        rows = sample_idx == sample_val;
        eeg_subset = eeg_data(rows, :);
        avg_eeg = mean(eeg_subset, 1);
        avg_data(i, :) = avg_eeg;
    end
end
