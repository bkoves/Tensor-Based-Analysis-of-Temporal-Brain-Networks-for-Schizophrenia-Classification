function [best_labels, best_distances, best_centroids, best_feature_mask] = K_means_d_centroids(patient_weights,num_clusters, max_comb_size, S_mask, flag)
% K_MEANS_D_CENTROIDS Searches feature subsets for the best K-means classification.
%
% Inputs:
%   patient_weights - Subject-by-feature data matrix used for clustering.
%   num_clusters    - Number of K-means clusters.
%   max_comb_size   - Maximum number of features included in a tested subset.
%   S_mask          - Ground-truth binary group labels.
%   flag            - Visualization flag; set to 1 to plot the best solution.
%
% Outputs:
%   best_labels       - Cluster labels from the highest-accuracy solution.
%   best_distances    - Distances from each subject to the final centroids.
%   best_centroids    - Centroids of the highest-accuracy solution.
%   best_feature_mask - Binary mask identifying the selected features.

opts = statset('Display','off'); 

percentage_index = 0;
percentage = [];
best_comb = [];
best_labels = [];
best_data = [];
best_distances = [];
best_centroids=[];
best_feature_mask = [];


for i = 1:max_comb_size
    combinations = nchoosek(1:size(patient_weights,2), i);
    max_iterations=size(combinations,1);
    for j = 1:max_iterations
        data = patient_weights(:, combinations(j,:));
        [cluster_labels, C, sumd, D] = kmeans(data, num_clusters, 'Options', opts, 'Distance', 'cityblock', 'Replicates', 10);
        cluster_labels(cluster_labels == 2) = 0;

        acc_normal = mean((cluster_labels == S_mask)) * 100;
        acc_inverted = mean((~cluster_labels == S_mask)) * 100;
        current_accuracy = max(acc_normal, acc_inverted);

        if isempty(percentage) || current_accuracy > max(percentage)
            best_comb = combinations(j,:);
            best_feature_mask = zeros(1, size(patient_weights,2));
            best_feature_mask(best_comb) = 1;
            best_labels = cluster_labels;
            best_data = data;
            best_distances = D;
            best_centroids=C;
        end

        percentage_index = percentage_index + 1;
        percentage(percentage_index) = current_accuracy;

        progress_fraction = j / max_iterations;
        if mod(j, ceil(max_iterations / 10)) == 0 && progress_fraction < 1
            fprintf('Iterations using %d components %d%%\n', i, floor(progress_fraction * 100));
        end
    end
    fprintf('Iterations using %d components %d%%\n', i, floor(progress_fraction * 100));
end

accuracy = round(max(percentage));

fprintf('Best Accuracy (%d comps): %d%%\n', max_comb_size, accuracy);
fprintf('Best Component Indices Used: [%s]\n', num2str(best_comb));

% Visualize if best_data has more than 1 dimension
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
    colorbar('Ticks',[0.25,0.75],'TickLabels',{'Class 0','Class 1'});
end
end

end
