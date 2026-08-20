function [best_labels, best_distances, best_centroids, best_feature_mask, combination_results] = ...
    K_means_d_centroids_fix(patient_weights, num_clusters, max_comb_size, S_mask, flag, fixed_features)
% K_MEANS_D_CENTROIDS_FIX Runs K-means using fixed features or an exhaustive subset search.
%
% Inputs:
%   patient_weights - Subject-by-feature data matrix used for clustering.
%   num_clusters    - Number of K-means clusters.
%   max_comb_size   - Maximum subset size used in search mode.
%   S_mask          - Ground-truth binary group labels.
%   flag            - Visualization flag; set to 1 to plot the selected solution.
%   fixed_features  - Feature indices used directly. An empty value enables search mode.
%
% Outputs:
%   best_labels        - Cluster labels from the selected solution.
%   best_distances     - Distances from each subject to the final centroids.
%   best_centroids     - Centroids of the selected solution.
%   best_feature_mask  - Binary mask identifying the selected features.
%   combination_results - Evaluated feature subsets and their classification accuracies.

opts = statset('Display','off');

percentage = [];
best_comb = [];
best_labels = [];
best_data = [];
best_distances = [];
best_centroids = [];
best_feature_mask = [];

combination_results = struct('features', {}, 'accuracy', {});
result_idx = 0;

num_features = size(patient_weights,2);


% Decide mode: SEARCH or FIXED


if nargin < 6 || isempty(fixed_features)
    %  SEARCH MODE (original behavior)
    search_mode = true;
else
    % FIXED FEATURE MODE
    search_mode = false;
    fixed_features = fixed_features(:)';  % ensure row vector
end


if search_mode

    % SEARCH MODE
    for i = 1:max_comb_size
        combinations = nchoosek(1:num_features, i);
        max_iterations = size(combinations,1);

        for j = 1:max_iterations
            current_comb = combinations(j,:);
            data = patient_weights(:, current_comb);

            [cluster_labels, C, ~, D] = ...
                kmeans(data, num_clusters, ...
                       'Options', opts, ...
                       'Distance', 'cityblock', ...
                       'Replicates', 10);

            % normalize labels to {0,1}
            cluster_labels(cluster_labels == 2) = 0;

            acc_normal   = mean(cluster_labels == S_mask) * 100;
            acc_inverted = mean(~cluster_labels == S_mask) * 100;

            if acc_inverted > acc_normal
                cluster_labels = 1 - cluster_labels;
            end

            current_accuracy = max(acc_normal, acc_inverted);

            % Stor result
            result_idx = result_idx + 1;
            combination_results(result_idx).features = current_comb;
            combination_results(result_idx).accuracy = current_accuracy;

            % Best result tracking
            if isempty(percentage) || current_accuracy > max(percentage)
                best_comb = current_comb;
                best_feature_mask = zeros(1, num_features);
                best_feature_mask(best_comb) = 1;

                best_labels = cluster_labels;
                best_data = data;
                best_distances = D;
                best_centroids = C;
            end

            percentage(end+1) = current_accuracy;

            % Progress
            progress_fraction = j / max_iterations;
            if mod(j, ceil(max_iterations / 10)) == 0 && progress_fraction < 1
                fprintf('Iterations using %d components %d%%\n', ...
                        i, floor(progress_fraction * 100));
            end
        end

        fprintf('Iterations using %d components 100%%\n', i);
    end

else

    % FIXED FEATURE MODE
    current_comb = fixed_features;
    data = patient_weights(:, current_comb);

    [cluster_labels, C, ~, D] = ...
        kmeans(data, num_clusters, ...
               'Options', opts, ...
               'Distance', 'cityblock', ...
               'Replicates', 10);

    % normalize labels to {0,1}
    cluster_labels(cluster_labels == 2) = 0;

    acc_normal   = mean(cluster_labels == S_mask) * 100;
    acc_inverted = mean(~cluster_labels == S_mask) * 100;

    if acc_inverted > acc_normal
        cluster_labels = 1 - cluster_labels;
    end

    current_accuracy = max(acc_normal, acc_inverted);

    % Store result (as if it were searched)
    result_idx = 1;
    combination_results(result_idx).features = current_comb;
    combination_results(result_idx).accuracy = current_accuracy;

    % Outputs
    best_comb = current_comb;
    best_feature_mask = zeros(1, num_features);
    best_feature_mask(best_comb) = 1;

    best_labels = cluster_labels;
    best_data = data;
    best_distances = D;
    best_centroids = C;

    percentage = current_accuracy;

end

% Reporting

accuracy = round(max(percentage));

fprintf('Best Accuracy (<= %d comps): %d%%\n', max_comb_size, accuracy);
fprintf('Best Component Indices Used: [%s]\n', num2str(best_comb));

% Visualization

if flag == 1
    if size(best_data, 2) >= 2
        [~, score] = pca(best_data);
        pca_2d = score(:, 1:2);

        figure;
        gscatter(pca_2d(:,1), pca_2d(:,2), S_mask, 'rb', 'ox');
        xlabel('PCA Component 1');
        ylabel('PCA Component 2');
        title(sprintf('Best K-means Subset (Accuracy = %d%%)', accuracy));
        legend('Class 0', 'Class 1');
    else
        figure;
        scatter(1:length(S_mask), best_data, 40, S_mask, 'filled');
        xlabel('Subject Index');
        ylabel('Selected Component');
        title(sprintf('1D Component Scatter (Accuracy = %d%%)', accuracy));
        colormap([1 0 0; 0 0 1]);
        colorbar('Ticks',[0.25,0.75], ...
                 'TickLabels',{'Class 0','Class 1'});
    end
end

end
