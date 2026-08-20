% This code performs the classification itself. 
% The features can be determined from the previously run 'feature_selection_main.m' code. 
% The features to be used need to be manually copied from the previous code so that any of them can be selected from among those with the same frequency. 
% A set of selected features is predefined in the code. 

%% Initialisation
clear all; close all; clc;

tic;

addpath('./Functions');

%% Data set selection

% 9 channels (40 subjects)
load('PreProcData/tensorCondition1_9.mat');
load('PreProcData/tensorCondition2_9.mat');
load('PreProcData/tensorCondition3_9.mat');
load('PreProcData/S_mask_21.mat');
scalpMapCoordinates = 'PreProcData/electrodeInfo_9.elp';

% Subject indices used from the 9-channel dataset
patient_select=[1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81];
tensorCondition1 = tensorCondition1(patient_select,:,:);
tensorCondition2 = tensorCondition2(patient_select,:,:);
tensorCondition3 = tensorCondition3(patient_select,:,:);

% Alternative: 21 channels 
% load('PreProcData/tensorCondition1_21.mat');
% load('PreProcData/tensorCondition2_21.mat');
% load('PreProcData/tensorCondition3_21.mat');
% load('PreProcData/S_mask_21.mat');
% scalpMapCoordinates = 'PreProcData/electrodeInfo_21.elp';

% Reorder subjects so that healthy (S_mask==0) come before schizophrenic (S_mask==1)
% idx0 = find(S_mask == 0);
% idx1 = find(S_mask == 1);
% new_order = [idx0; idx1];
% tensorCondition1 = tensorCondition1(new_order, :, :);
% tensorCondition2 = tensorCondition2(new_order, :, :);
% tensorCondition3 = tensorCondition3(new_order, :, :);
% S_mask=S_mask(new_order);

% Normalization
tensorCondition1=normalise_tensor(tensorCondition1);
tensorCondition2=normalise_tensor(tensorCondition2);
tensorCondition3=normalise_tensor(tensorCondition3);

% Correlation / Imaginary Coherence parameters
windowSize=200;
overlap=100;
band=[4 40];

% Fixed feature (window) combinations used for classification, taken from
% the output of the feature_selection_main script.

% kmeans, correlation, windowSize/overlap = 200/100
C1_K1_comb=[11 19 21];
C1_K2_comb=[8 10 19];

C2_K1_comb=[5 10 27];
C2_K2_comb=[5 21 27];

C3_K1_comb=[13 16 19];
C3_K2_comb=[4 16 23];

% Alternative: ImCoh, windowSize/overlap = 256/128
% C1_K1_comb=[2 7 10];
% C1_K2_comb=[2 8 12];
% 
% C2_K1_comb=[7 18 22];
% C2_K2_comb=[7 19 22];
% 
% C3_K1_comb=[7 15 19];
% C3_K2_comb=[7 15 18];

% Sliding-window correlation matrices per condition
C1=computeCorrelationMatrices(tensorCondition1, windowSize, overlap);
C2=computeCorrelationMatrices(tensorCondition2, windowSize, overlap);
C3=computeCorrelationMatrices(tensorCondition3, windowSize, overlap);

% Alternative: Imaginary Coherence instead of correlation
% C1=computeImaginaryCoherenceMatrices(tensorCondition1, windowSize, overlap, band);
% C2=computeImaginaryCoherenceMatrices(tensorCondition2, windowSize, overlap, band);
% C3=computeImaginaryCoherenceMatrices(tensorCondition3, windowSize, overlap, band);

% Stack per-window matrices of all subjects into one tensor per condition
C1_con=concatenate_subject_windows(C1);
C2_con=concatenate_subject_windows(C2);
C3_con=concatenate_subject_windows(C3);

% Start a parallel pool for the decomposition runs below, restart it if
% the number of workers doesn't match what we need
p = gcp('nocreate');
if isempty(p)
    parpool('local', 8);
elseif p.NumWorkers ~= 8
    delete(p);
    parpool('local', 8);
end

num_iter=5;

% Preallocate classification result matrices (subjects x iterations)
Classification_matrix_orig=zeros(length(S_mask), num_iter);
Classification_matrix_distance_based=zeros(length(S_mask), num_iter);

%% Classification loop
% Repeat decomposition + classification 'num_iter' times to assess stability
for it=1:num_iter

%% Decomposition
% LL1 (single run)

% [Uhat_1, output_1]=LL1_cor(C1_con, 2, 2, 'Uniform');
% [Uhat_2, output_2]=LL1_cor(C2_con, 2, 2, 'Uniform');
% [Uhat_3, output_3]=LL1_cor(C3_con, 2, 2, 'Uniform');
% 
% LL1_plot(Uhat_1, 2, scalpMapCoordinates, length(S_mask), size(C1_con,1)/length(S_mask), S_mask, 0.5);
% LL1_plot(Uhat_2, 2, scalpMapCoordinates, length(S_mask), size(C2_con,1)/length(S_mask), S_mask, 0.5);
% LL1_plot(Uhat_3, 2, scalpMapCoordinates, length(S_mask), size(C3_con,1)/length(S_mask), S_mask, 0.5);

% LL1 (multiple runs)
iterations=10;
method='LL1';
threshold = 0.5;

% Run the decomposition 'iterations' times per condition and cluster the results
[all_decomps1, coords2D1, distMat1, recErrors1, coordsND1, distMatND1] = compare_decompositions_acc(C1_con, method, 2, 2, 'Uniform', iterations);
[cluster_labels1, cluster_representatives1, decomp_big1, decomp_best1] = analyze_clusters(coordsND1, distMatND1, all_decomps1, recErrors1, method, false);

[all_decomps2, coords2D2, distMat2, recErrors2, coordsND2, distMatND2] = compare_decompositions_acc(C2_con, method, 2, 2, 'Uniform', iterations);
[cluster_labels2, cluster_representatives2, decomp_big2, decomp_best2] = analyze_clusters(coordsND2, distMatND2, all_decomps2, recErrors2, method, false);

[all_decomps3, coords2D3, distMat3, recErrors3, coordsND3, distMatND3] = compare_decompositions_acc(C3_con, method, 2, 2, 'Uniform', iterations);
[cluster_labels3, cluster_representatives3, decomp_big3, decomp_best3] = analyze_clusters(coordsND3, distMatND3, all_decomps3, recErrors3, method, false);

% Selecting the highest-accuracy element of the largest cluster
Uhat_1=all_decomps1{decomp_big1};
Uhat_2=all_decomps2{decomp_big2};
Uhat_3=all_decomps3{decomp_big3};

% Alternative: selecting the highest-accuracy element of the highest-accuracy cluster
% Uhat_1=all_decomps1{decomp_best1};
% Uhat_2=all_decomps2{decomp_best2};
% Uhat_3=all_decomps3{decomp_best3};

%% Classification weights
% BTD and LL1: reshape the subject-mode factors into per-subject feature vectors (subjects x features)
patient_C1_weights_1 = reshape(Uhat_1{1}{3}, size(C1_con,1)/length(S_mask), length(S_mask))';
patient_C1_weights_2 = reshape(Uhat_1{2}{3}, size(C1_con,1)/length(S_mask), length(S_mask))';

patient_C2_weights_1 = reshape(Uhat_2{1}{3}, size(C2_con,1)/length(S_mask), length(S_mask))';
patient_C2_weights_2 = reshape(Uhat_2{2}{3}, size(C2_con,1)/length(S_mask), length(S_mask))';

patient_C3_weights_1 = reshape(Uhat_3{1}{3}, size(C2_con,1)/length(S_mask), length(S_mask))';
patient_C3_weights_2 = reshape(Uhat_3{2}{3}, size(C2_con,1)/length(S_mask), length(S_mask))';

%% Classification
% K-means using the fixed feature combinations selected earlier (feature_selection_main output)
Kmeans_max_iter=3; % maximum combination depth
[best_labels_C1_Kmeans1, best_distances_C1_Kmeans1, ~, ~, ~] = K_means_d_centroids_fix(patient_C1_weights_1,2,Kmeans_max_iter, S_mask, 0, C1_K1_comb);
[best_labels_C1_Kmeans2, best_distances_C1_Kmeans2, ~, ~, ~] = K_means_d_centroids_fix(patient_C1_weights_2,2,Kmeans_max_iter, S_mask, 0, C1_K2_comb);

[best_labels_C2_Kmeans1, best_distances_C2_Kmeans1, ~, ~, ~] = K_means_d_centroids_fix(patient_C2_weights_1,2,Kmeans_max_iter, S_mask, 0, C2_K1_comb);
[best_labels_C2_Kmeans2, best_distances_C2_Kmeans2, ~, ~, ~] = K_means_d_centroids_fix(patient_C2_weights_2,2,Kmeans_max_iter, S_mask, 0, C2_K2_comb);

[best_labels_C3_Kmeans1, best_distances_C3_Kmeans1, ~, ~, ~] = K_means_d_centroids_fix(patient_C3_weights_1,2,Kmeans_max_iter, S_mask, 0, C3_K1_comb);
[best_labels_C3_Kmeans2, best_distances_C3_Kmeans2, ~, ~, ~] = K_means_d_centroids_fix(patient_C3_weights_2,2,Kmeans_max_iter, S_mask, 0, C3_K2_comb);

% Display the results of the classifications in tabular form + save the majority-vote result
iter_labels = {
    'Ground truth', ...
    sprintf('Prediction based on Condition1 component 1 in iteration %d', it), ...
    sprintf('Prediction based on Condition1 component 2 in iteration %d', it), ...
    sprintf('Prediction based on Condition2 component 1 in iteration %d', it), ...
    sprintf('Prediction based on Condition2 component 2 in iteration %d', it), ...
    sprintf('Prediction based on Condition3 component 1 in iteration %d', it), ...
    sprintf('Prediction based on Condition3 component 2 in iteration %d', it)
    };
final_Kmeans=visualize_classification_matrix(iter_labels, S_mask, best_labels_C1_Kmeans1, best_labels_C1_Kmeans2, best_labels_C2_Kmeans1, best_labels_C2_Kmeans2, best_labels_C3_Kmeans1, best_labels_C3_Kmeans2);

% Creating new features from distances measured from centroids + 2nd round classification
dist_m=[best_distances_C1_Kmeans1, best_distances_C1_Kmeans2, best_distances_C2_Kmeans1, best_distances_C2_Kmeans2, best_distances_C3_Kmeans1, best_distances_C3_Kmeans2];
dist_m_max_iter=size(dist_m,2);
[best_labels_Kmeans_distance, best_distances_Kmeans_distance, ~, ~]=K_means_d_centroids(dist_m, 2, dist_m_max_iter, S_mask, 0);

% Visualization of distance-based k-means results
final_Kmeans_d=visualize_classification_matrix({'Ground truth', sprintf('Distance based prediction in iteration %d', it)}, S_mask, best_labels_Kmeans_distance);

% Save classification results for this iteration
Classification_matrix_orig(:,it)=final_Kmeans;
Classification_matrix_distance_based(:,it)=final_Kmeans_d;

% Report elapsed time after this iteration
elapsed = toc; 
hours   = floor(elapsed / 3600);
minutes = floor(mod(elapsed, 3600) / 60);
seconds = floor(mod(elapsed, 60));

fprintf('=======================================================\n');
fprintf('Iterations %d/%d done. Run time from start: %02d:%02d:%02d (h:m:s)\n', it, num_iter, hours, minutes, seconds);
end
delete(gcp('nocreate'));   % shut down the parallel pool, no longer needed

%% Visualization of final classification

% ---- labels
labels_orig = cell(1, num_iter + 1);
labels_distance_based = cell(1, num_iter + 1);
labels_orig{1} = 'Ground truth';
labels_distance_based{1} = 'Ground truth';
for i = 1:num_iter
    labels_orig{i+1} = sprintf('Prediction based on iteration %d', i);
    labels_distance_based{i+1} = sprintf('Distance based prediction in iteration %d', i);
end

% ---- convert columns to cell array
Classification_matrix_orig_cells = num2cell(Classification_matrix_orig, 1);
Classification_matrix_distance_based_cells = num2cell(Classification_matrix_distance_based, 1);

% ---- visualization
final_class_b = visualize_classification_matrix( ...
    labels_orig, S_mask, Classification_matrix_orig_cells{:});

final_class_d = visualize_classification_matrix( ...
    labels_distance_based, S_mask, Classification_matrix_distance_based_cells{:});


% Report total elapsed time for the whole script
elapsed = toc; 
hours   = floor(elapsed / 3600);
minutes = floor(mod(elapsed, 3600) / 60);
seconds = floor(mod(elapsed, 60));

fprintf("Total runtime: %02d:%02d:%02d (h:m:s)\n", ...
     hours, minutes, seconds);