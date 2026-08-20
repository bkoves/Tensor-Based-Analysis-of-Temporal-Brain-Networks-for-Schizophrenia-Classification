function [best_labels, best_distances, best_centroids, best_feature_mask, combination_results] = ...
    K_means_d_centroids_acc(patient_weights, num_clusters, max_comb_size, S_mask, flag)
% K_MEANS_D_CENTROIDS_ACC Performs parallel exhaustive K-means feature selection.
%
% Inputs:
%   patient_weights - Subject-by-feature data matrix used for clustering.
%   num_clusters    - Number of K-means clusters.
%   max_comb_size   - Maximum number of features included in a tested subset.
%   S_mask          - Ground-truth binary group labels.
%   flag            - Visualization flag; set to 1 to plot the best solution.
%
% Outputs:
%   best_labels        - Cluster labels from the highest-accuracy solution.
%   best_distances     - Distances from each subject to the final centroids.
%   best_centroids     - Centroids of the highest-accuracy solution.
%   best_feature_mask  - Binary mask identifying the selected features.
%   combination_results - Tested feature subsets and their classification accuracies.

opts = statset('Display','off');

[num_patients, num_features] = size(patient_weights);

best_accuracy = -inf;
best_labels = [];
best_distances = [];
best_centroids = [];
best_feature_mask = [];

% Preallocate storage for the maximum possible number of combinations
max_results = sum(arrayfun(@(k) nchoosek(num_features,k), 1:max_comb_size));
combination_results(max_results) = struct('features', [], 'accuracy', []);
result_idx = 0;

for i = 1:max_comb_size
    combs = nchoosek(1:num_features, i);
    nComb = size(combs,1);

    % Parfor safe temp storage
    acc_local   = zeros(nComb,1);
    labels_cell = cell(nComb,1);
    cent_cell   = cell(nComb,1);
    dist_cell   = cell(nComb,1);

    parfor j = 1:nComb
        feats = combs(j,:);
        data = patient_weights(:, feats);

        [labels, C, ~, D] = kmeans( ...
            data, num_clusters, ...
            'Options', opts, ...
            'Distance', 'cityblock', ...
            'Replicates', 10);

        labels(labels == 2) = 0;

        acc1 = mean(labels == S_mask) * 100;
        acc2 = mean(~labels == S_mask) * 100;
        acc_local(j) = max(acc1, acc2);

        labels_cell{j} = labels;
        cent_cell{j}   = C;
        dist_cell{j}   = D;
    end

    for j = 1:nComb
        result_idx = result_idx + 1;
        combination_results(result_idx).features = combs(j,:);
        combination_results(result_idx).accuracy = acc_local(j);

        if acc_local(j) > best_accuracy
            best_accuracy = acc_local(j);
            best_feature_mask = zeros(1,num_features);
            best_feature_mask(combs(j,:)) = 1;

            best_labels    = labels_cell{j};
            best_centroids = cent_cell{j};
            best_distances = dist_cell{j};
        end
    end

    fprintf('Iterations using %d components 100%%\n', i);
end

accuracy = round(best_accuracy);
fprintf('Best Accuracy (<= %d comps): %d%%\n', max_comb_size, accuracy);
fprintf('Best Component Indices Used: [%s]\n', num2str(find(best_feature_mask)));

% Visualization 
if flag == 1
    best_data = patient_weights(:, logical(best_feature_mask));

    if size(best_data, 2) >= 2
        [~, score] = pca(best_data);
        figure;
        gscatter(score(:,1), score(:,2), S_mask, 'rb', 'ox');
        title(sprintf('Best K-means Subset (Accuracy = %d%%)', accuracy));
    else
        figure;
        scatter(1:length(S_mask), best_data, 40, S_mask, 'filled');
        title(sprintf('1D Component Scatter (Accuracy = %d%%)', accuracy));
    end
end

end
