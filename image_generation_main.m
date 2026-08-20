% This code is used to visualize the results of the tensor decomposition. 
% (This visualization goes a step further than the ones in the other main code files in that it highlights the windows 
% where there is a statistically significant difference between healthy individuals and those with schizophrenia.)

%% Initialisation
clear all; close all; clc;

addpath('./Functions');

%% Data set selection

% 21-channel dataset
load('PreProcData/tensorCondition1_21.mat');
load('PreProcData/tensorCondition2_21.mat');
load('PreProcData/tensorCondition3_21.mat');
load('PreProcData/S_mask_21.mat');
scalpMapCoordinates = 'PreProcData/electrodeInfo_21.elp';

% Reorder subjects so that healthy (S_mask==0) come before schizophrenic (S_mask==1)
idx0 = find(S_mask == 0);
idx1 = find(S_mask == 1);
new_order = [idx0; idx1];
tensorCondition1 = tensorCondition1(new_order, :, :);
tensorCondition2 = tensorCondition2(new_order, :, :);
tensorCondition3 = tensorCondition3(new_order, :, :);
S_mask=S_mask(new_order);

% Normalization
tensorCondition1=normalise_tensor(tensorCondition1);
tensorCondition2=normalise_tensor(tensorCondition2);
tensorCondition3=normalise_tensor(tensorCondition3);

%% Correlation matrices

% Sliding-window correlation matrices per condition
windowSize=200;
overlap=100;

C1=computeCorrelationMatrices(tensorCondition1, windowSize, overlap);
C2=computeCorrelationMatrices(tensorCondition2, windowSize, overlap);
C3=computeCorrelationMatrices(tensorCondition3, windowSize, overlap);

% Stack per-window matrices of all subjects into one tensor per condition
C1_con=concatenate_subject_windows(C1);
C2_con=concatenate_subject_windows(C2);
C3_con=concatenate_subject_windows(C3);

%% Decomposition (LL1, single run)

[Uhat_1, output_1]=LL1_cor(C1_con, 2, 2, 'Uniform');
[Uhat_2, output_2]=LL1_cor(C2_con, 2, 2, 'Uniform');
[Uhat_3, output_12]=LL1_cor(C3_con, 2, 2, 'Uniform');

%% Extract per-subject temporal factors, split by group

C_groups1=LL1_extract_C_groups(Uhat_1, 2, length(S_mask), size(C1_con,1)/length(S_mask), S_mask);
C_groups2=LL1_extract_C_groups(Uhat_2, 2, length(S_mask), size(C2_con,1)/length(S_mask), S_mask);
C_groups3=LL1_extract_C_groups(Uhat_3, 2, length(S_mask), size(C3_con,1)/length(S_mask), S_mask);

%% Statistical comparison between groups (healthy vs. schizophrenic)

alpha=0.05;

% Uncorrected per-window group comparison
C_groups_compare1=LL1_compare_C_groups(C_groups1, alpha);
C_groups_compare2=LL1_compare_C_groups(C_groups2, alpha);
C_groups_compare3=LL1_compare_C_groups(C_groups3, alpha);

% Same comparison with Benjamini-Hochberg FDR correction across windows
C_groups_compare1m=LL1_compare_C_groups_multicomp(C_groups1, alpha);
C_groups_compare2m=LL1_compare_C_groups_multicomp(C_groups2, alpha);
C_groups_compare3m=LL1_compare_C_groups_multicomp(C_groups3, alpha);

%% Plot components with significance overlays

LL1_plot_stats(Uhat_1, 2, scalpMapCoordinates, length(S_mask), size(C1_con,1)/length(S_mask), S_mask, 0.5, C_groups_compare1, C_groups_compare1m, alpha);
LL1_plot_stats(Uhat_2, 2, scalpMapCoordinates, length(S_mask), size(C2_con,1)/length(S_mask), S_mask, 0.5, C_groups_compare2, C_groups_compare2m, alpha);
LL1_plot_stats(Uhat_3, 2, scalpMapCoordinates, length(S_mask), size(C3_con,1)/length(S_mask), S_mask, 0.5, C_groups_compare3, C_groups_compare3m, alpha);
