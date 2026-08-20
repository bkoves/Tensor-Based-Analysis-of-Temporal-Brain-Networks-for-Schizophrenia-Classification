function allClass = visualize_classification_matrix(labels, varargin)
% VISUALIZE_CLASSIFICATION_MATRIX Displays classification results and applies majority voting.
%
% Inputs:
%   labels   - Cell array containing the displayed method names.
%   varargin - Classification vectors; the first vector is the ground truth.
%
% Output:
%   allClass - Final binary classification obtained from the row-wise majority result.

numMethods = length(varargin);
assert(length(labels) == numMethods, 'Number of labels must match number of vectors.');

% Check consistency
numSubjects = length(varargin{1});
for i = 2:numMethods
    assert(length(varargin{i}) == numSubjects, 'All vectors must have the same length.');
end

% Ground truth
groundTruth = varargin{1};

% Initialize result matrix
resultMatrix = zeros(numSubjects, numMethods);
accuracies = zeros(1, numMethods - 1);

% Fill in classification results and compute accuracies
resultMatrix(:, 1) = groundTruth;
for i = 2:numMethods
    pred = varargin{i};
    acc = mean(pred == groundTruth);
    flippedAcc = mean((1 - pred) == groundTruth);
    if flippedAcc > acc
        pred = 1 - pred;
        acc = flippedAcc;
    end
    resultMatrix(:, i) = pred;
    accuracies(i - 1) = acc;
    labels{i} = sprintf('%s [%d%%]', labels{i}, round(acc * 100));
end

% Transform 0->10 and 1->20 in classification part
resultMatrix(:, 1:numMethods) = resultMatrix(:, 1:numMethods) * 10 + 10;

% Compute row-wise correctness and add final column
correctCount = sum(resultMatrix(:, 2:end) == resultMatrix(:, 1), 2);
finalCol = zeros(numSubjects, 1);
for i = 1:numSubjects
    if correctCount(i) == numMethods - 1
        finalCol(i) = 70;
    elseif correctCount(i) > (numMethods - 1) / 2
        finalCol(i) = 60;
    elseif correctCount(i) == (numMethods - 1) / 2
        finalCol(i) = 50;
    elseif correctCount(i) > 0
        finalCol(i) = 40;
    else
        finalCol(i) = 30;
    end
end

allClass = zeros(numSubjects, 1);
for i=1:numSubjects
    if finalCol(i)>50
        allClass(i)=groundTruth(i);
    else
        allClass(i)=1-groundTruth(i);
    end
end
resultMatrix = [resultMatrix, finalCol];
labels{end + 1} = 'Final prediction (accuracy %)';

% Compute accuracy for final column (Avg Accuracy)
finalAccuracy1 = mean(finalCol >= 60); % only 60 and 70 are correct
finalAccuracy2 = mean(finalCol >= 50); % only 50, 60 and 70 are correct
labels{end} = sprintf('%s [%d / %d%%]', labels{end}, round(finalAccuracy1 * 100), round(finalAccuracy2 * 100));

% Build updated colormap and bins for transformed values
% 10: light blue, 20: dark blue
% 30: red, 40: orange, 50: yellow, 60: light green, 70: dark green
colormapVals = [0.53 0.81 0.94;  % 10 - light blue
                0    0.59 1;     % 20 - dark blue
                1 0 0;           % 30 - red
                1 0.5 0;         % 40 - orange
                1 1 0;           % 50 - yellow
                0.6 1 0.6;       % 60 - light green
                0 0.5 0];        % 70 - dark green

% Display
figure;
imagesc(resultMatrix, [10, 70]); 
colormap(colormapVals);
colorbar('Ticks', [10 20 30 40 50 60 70], 'TickLabels', {'Healthy', 'Schizophrenic', 'All Wrong', 'Mostly Wrong', 'Half', 'Mostly Correct', 'All Correct'});
title('Classification Results Across Methods');
xlabel('Method');
ylabel('Subject');
grid on;

xticks(1:(numMethods + 1));
xticklabels(labels);
xtickangle(45);
yticks(1:numSubjects);

% Overlay text
for i = 1:numSubjects
    for j = 1:(numMethods + 1)
        val = resultMatrix(i, j);
        txt = num2str(val);
        text(j, i, txt, 'HorizontalAlignment', 'center', 'Color', 'w', 'FontWeight', 'bold');
    end
end
end
