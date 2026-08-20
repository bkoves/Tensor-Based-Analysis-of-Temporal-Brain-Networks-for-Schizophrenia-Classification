function corrTensor = computeCorrelationMatrices(data, windowSize, overlap)
% COMPUTECORRELATIONMATRICES Computes sliding-window channel correlation matrices.
%
% Inputs:
%   data       - EEG data of size [subjects x channels x samples].
%   windowSize - Window length in samples.
%   overlap    - Number of overlapping samples between consecutive windows.
%
% Output:
%   corrTensor - Correlation matrices of size
%                [subjects x windows x channels x channels].

    [numSubjects, numChannels, numSamples] = size(data);
    step = windowSize - overlap;
    numWindows = floor((numSamples - windowSize)/step) + 1;

    corrTensor = zeros(numSubjects, numWindows, numChannels, numChannels);

    for subj = 1:numSubjects
        for win = 1:numWindows
            startIdx = (win-1)*step + 1;
            endIdx = startIdx + windowSize - 1;

            segment = squeeze(data(subj, :, startIdx:endIdx));  % [channels x windowSize]
            segment = segment.'; 

            corrMatrix = corrcoef(segment);  % [channels x channels]
            % corrMatrix = abs(corrcoef(segment));  % [channels x channels]

            corrTensor(subj, win, :, :) = corrMatrix;
        end
    end
end
