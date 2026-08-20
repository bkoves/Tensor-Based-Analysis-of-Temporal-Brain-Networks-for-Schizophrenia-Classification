% This code is designed to help you find the most suitable features for classification.

%% Initialisation
clear; close all; clc;

tic;

addpath('./Functions');

%% Data set selection

% Load the three condition tensors and the healthy/schizophrenic mask
load('PreProcData/tensorCondition1_9.mat');
load('PreProcData/tensorCondition2_9.mat');
load('PreProcData/tensorCondition3_9.mat');
load('PreProcData/S_mask_9.mat');
scalpMapCoordinates = 'PreProcData/electrodeInfo_9.elp';

% Patients to be excluded from the 9-channel dataset (people included in the multichannel dataset)
patient_unselect=[1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81];
all_patients=1:81;
patient_select = setdiff(all_patients, patient_unselect);
S_mask=S_mask(patient_select);
tensorCondition1 = tensorCondition1(patient_select,:,:);
tensorCondition2 = tensorCondition2(patient_select,:,:);
tensorCondition3 = tensorCondition3(patient_select,:,:);

% Reorder subjects so that healthy (S_mask==0) come before schizophrenic (S_mask==1)
idx0 = find(S_mask == 0);
idx1 = find(S_mask == 1);
new_order = [idx0; idx1];
tensorCondition1 = tensorCondition1(new_order, :, :);
tensorCondition2 = tensorCondition2(new_order, :, :);
tensorCondition3 = tensorCondition3(new_order, :, :);
S_mask=S_mask(new_order);
S_mask_orig=S_mask;   % keep the full, ordered mask for later per-iteration subsampling

% Normalization
tensorCondition1=normalise_tensor(tensorCondition1);
tensorCondition2=normalise_tensor(tensorCondition2);
tensorCondition3=normalise_tensor(tensorCondition3);

% Correlation / Imaginary Coherence parameters
windowSize=200;
overlap=100;
band=[4 40];

% Start (or reuse) a parallel pool for the decomposition runs below
if isempty(gcp('nocreate'))
    parpool('local', 8); 
end


%% Repeat the whole pipeline on random subject subsets for feature stability
for it=1:50

% Randomly pick 20 out of the 41 subjects for this iteration
patient_select2=sort(randperm(41, 20));
S_mask=S_mask_orig(patient_select2);
tensorCondition1_sub = tensorCondition1(patient_select2,:,:);
tensorCondition2_sub = tensorCondition2(patient_select2,:,:);
tensorCondition3_sub = tensorCondition3(patient_select2,:,:);

% Sliding-window correlation matrices per condition
C1=computeCorrelationMatrices(tensorCondition1_sub, windowSize, overlap);
C2=computeCorrelationMatrices(tensorCondition2_sub, windowSize, overlap);
C3=computeCorrelationMatrices(tensorCondition3_sub, windowSize, overlap);

% Alternative: Imaginary Coherence instead of correlation
% C1=computeImaginaryCoherenceMatrices(tensorCondition1_sub, windowSize, overlap, band);
% C2=computeImaginaryCoherenceMatrices(tensorCondition2_sub, windowSize, overlap, band);
% C3=computeImaginaryCoherenceMatrices(tensorCondition3_sub, windowSize, overlap, band);

% Stack per-window matrices of all subjects into one tensor per condition
C1_con=concatenate_subject_windows(C1);
C2_con=concatenate_subject_windows(C2);
C3_con=concatenate_subject_windows(C3);


%% Decomposition

%% LL1 (single run, currently unused - kept for reference/debugging)

% [Uhat_1, output_1]=LL1_cor(C1_con, 2, 2, 'Uniform');
% [Uhat_2, output_2]=LL1_cor(C2_con, 2, 2, 'Uniform');
% [Uhat_3, output_3]=LL1_cor(C3_con, 2, 2, 'Uniform');
% 
% LL1_plot(Uhat_1, 2, scalpMapCoordinates, length(S_mask), size(C1_con,1)/length(S_mask), S_mask, 0.5);
% LL1_plot(Uhat_2, 2, scalpMapCoordinates, length(S_mask), size(C2_con,1)/length(S_mask), S_mask, 0.5);
% LL1_plot(Uhat_3, 2, scalpMapCoordinates, length(S_mask), size(C3_con,1)/length(S_mask), S_mask, 0.5);

%% LL1 (multiple runs), to assess stability across random initialisations
iterations=50;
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

% Reshape the subject-mode factors into per-subject feature vectors (subjects x features)
patient_C1_weights_1 = reshape(Uhat_1{1}{3}, size(C1_con,1)/length(S_mask), length(S_mask))';
patient_C1_weights_2 = reshape(Uhat_1{2}{3}, size(C1_con,1)/length(S_mask), length(S_mask))';

patient_C2_weights_1 = reshape(Uhat_2{1}{3}, size(C2_con,1)/length(S_mask), length(S_mask))';
patient_C2_weights_2 = reshape(Uhat_2{2}{3}, size(C2_con,1)/length(S_mask), length(S_mask))';

patient_C3_weights_1 = reshape(Uhat_3{1}{3}, size(C2_con,1)/length(S_mask), length(S_mask))';
patient_C3_weights_2 = reshape(Uhat_3{2}{3}, size(C2_con,1)/length(S_mask), length(S_mask))';


% Classification: feature selection via clustering (K-means on feature subsets)
Kmeans_max_iter=3; % maximum combination depth
[best_labels_C1_Kmeans1, best_distances_C1_Kmeans1, ~, best_features_C1_Kmeans1, ~] = K_means_d_centroids_acc(patient_C1_weights_1,2,Kmeans_max_iter, S_mask, 0);
[best_labels_C1_Kmeans2, best_distances_C1_Kmeans2, ~, best_features_C1_Kmeans2, ~] = K_means_d_centroids_acc(patient_C1_weights_2,2,Kmeans_max_iter, S_mask, 0);

[best_labels_C2_Kmeans1, best_distances_C2_Kmeans1, ~, best_features_C2_Kmeans1, ~] = K_means_d_centroids_acc(patient_C2_weights_1,2,Kmeans_max_iter, S_mask, 0);
[best_labels_C2_Kmeans2, best_distances_C2_Kmeans2, ~, best_features_C2_Kmeans2, ~] = K_means_d_centroids_acc(patient_C2_weights_2,2,Kmeans_max_iter, S_mask, 0);

[best_labels_C3_Kmeans1, best_distances_C3_Kmeans1, ~, best_features_C3_Kmeans1, ~] = K_means_d_centroids_acc(patient_C3_weights_1,2,Kmeans_max_iter, S_mask, 0);
[best_labels_C3_Kmeans2, best_distances_C3_Kmeans2, ~, best_features_C3_Kmeans2, ~] = K_means_d_centroids_acc(patient_C3_weights_2,2,Kmeans_max_iter, S_mask, 0);


% Store the selected feature indices for this iteration (one row per iteration)
best_features.C1_1(it,:) = best_features_C1_Kmeans1;
best_features.C1_2(it,:) = best_features_C1_Kmeans2;
best_features.C2_1(it,:) = best_features_C2_Kmeans1;
best_features.C2_2(it,:) = best_features_C2_Kmeans2;
best_features.C3_1(it,:) = best_features_C3_Kmeans1;
best_features.C3_2(it,:) = best_features_C3_Kmeans2;

% Report elapsed time after this iteration
elapsed = toc; 
hours   = floor(elapsed / 3600);
minutes = floor(mod(elapsed, 3600) / 60);
seconds = floor(mod(elapsed, 60));

fprintf("Run %d is done. Run time from start: %02d:%02d:%02d (h:m:s)\n", ...
    it, hours, minutes, seconds);


end
delete(gcp('nocreate'));   % shut down the parallel pool

% Aggregate feature selection counts across all iterations
bf_C1_1=sum(best_features.C1_1,1);
bf_C1_2=sum(best_features.C1_2,1);
bf_C2_1=sum(best_features.C2_1,1);
bf_C2_2=sum(best_features.C2_2,1);
bf_C3_1=sum(best_features.C3_1,1);
bf_C3_2=sum(best_features.C3_2,1);

figure

% Combine feature-selection frequencies for grouped bar plot
data = [
    bf_C1_1(:), ...
    bf_C1_2(:), ...
    bf_C2_1(:), ...
    bf_C2_2(:), ...
    bf_C3_1(:), ...
    bf_C3_2(:)
];

bar(1:length(bf_C1_1), data);

xlabel('Feature');
ylabel('Frequency');

legend("C1_K1","C1_K2","C2_K1","C2_K2","C3_K1","C3_K2");


% Report total elapsed time for the whole script
elapsed = toc; 
hours   = floor(elapsed / 3600);
minutes = floor(mod(elapsed, 3600) / 60);
seconds = floor(mod(elapsed, 60));

fprintf("Total runtime: %02d:%02d:%02d (h:m:s)\n", ...
     hours, minutes, seconds);
