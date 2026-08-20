function [cluster_labels, cluster_representatives, decomp_big, decomp_best] = analyze_clusters(coordsND, distMat, all_decomps, recErrors, method, plot_flag)
% ANALYZE_CLUSTERS Clusters repeated decompositions and selects representative runs.
%
% Inputs:
%   coordsND   - High-dimensional vector representation of each decomposition.
%   distMat    - Pairwise distance matrix between decomposition runs.
%   all_decomps - Cell array containing all fitted decompositions.
%   recErrors  - Reconstruction error for each decomposition run.
%   method     - Decomposition method identifier: 'CPD', 'BTD', or 'LL1'.
%   plot_flag  - Logical flag controlling diagnostic visualization.
%
% Outputs:
%   cluster_labels          - Cluster assignment for each decomposition run.
%   cluster_representatives - Index of the medoid representative of each cluster.
%   decomp_big              - Selected run from the largest cluster.
%   decomp_best             - Selected run from the lowest-error cluster.

    nRuns = size(coordsND,1);

    % Select the number of clusters in the high-dimensional space 
    maxClusters = min(10, nRuns-1);
    bestK = 1; bestSil = -Inf;

    for k = 2:maxClusters
        labels = kmeans(coordsND, k, 'Replicates',10, 'Display','off');
        s = mean(silhouette(coordsND, labels));
        if s > bestSil
            bestSil = s;
            bestK = k;
        end
    end

    fprintf('Optimal cluster number (by silhouette in ND space): %d\n', bestK);

    % Perform the final clustering 
    cluster_labels = kmeans(coordsND, bestK, 'Replicates',10, 'Display','off');

    % Select cluster representatives using medoids 
    cluster_representatives = zeros(1, bestK);

    for k = 1:bestK
        members = find(cluster_labels == k);

        if numel(members) == 1
            cluster_representatives(k) = members;
            continue;
        end

        subDist = distMat(members, members);
        meanDist = mean(subDist, 2);

        [~, idx] = min(meanDist);
        cluster_representatives(k) = members(idx);
    end

    fprintf('\nCluster representatives:\n');
    disp(cluster_representatives);

    % Compute cluster statistics (size and accuracy) 
    clusterSize = zeros(1, bestK);
    clusterMeanAcc = zeros(1, bestK);

    fprintf('\n=== Cluster Statistics ===\n');
    for k = 1:bestK
        members = find(cluster_labels == k);
        clusterSize(k) = numel(members);

        % accuracy = 1 - reconstruction error
        acc = 1 - recErrors(members);
        clusterMeanAcc(k) = mean(acc);

        fprintf('Cluster %d  |  Number of elements: %d  |  average accuracy: %.4f\n', ...
            k, clusterSize(k), clusterMeanAcc(k));
    end
    fprintf('===========================\n\n');


    %% Largest clusters
    maxSize = max(clusterSize);
    largestClusters = find(clusterSize == maxSize);

    % if multiple largest clusters → choose the one with highest mean accuracy
    if numel(largestClusters) > 1
        meanAccSubset = clusterMeanAcc(largestClusters);
        bestAcc = max(meanAccSubset);
        idxBestCluster = largestClusters(meanAccSubset == bestAcc);

        % if still multiple -> random choose
        if numel(idxBestCluster) > 1
            idxBestCluster = idxBestCluster(randi(numel(idxBestCluster)));
        end
    else
        idxBestCluster = largestClusters;
    end

    % members of chosen cluster
    members = find(cluster_labels == idxBestCluster);
    accMembers = 1 - recErrors(members);

    % find highest accuracy
    bestAcc = max(accMembers);
    bestMembers = members(accMembers == bestAcc);

    % if several equal-best -> choose random
    if numel(bestMembers) > 1
        bestMembers = bestMembers(randi(numel(bestMembers)));
    end

    decomp_big = bestMembers;

    fprintf('Selected decomp_big (largest cluster best member): %d\n', decomp_big);


    %% Cluster with highest average accuracy
    maxClusterAcc = max(clusterMeanAcc);
    bestClusters = find(clusterMeanAcc == maxClusterAcc);

    % if multiple equally good clusters -> choose the larger one
    if numel(bestClusters) > 1
        sizes = clusterSize(bestClusters);
        maxSz = max(sizes);
        idx2 = bestClusters(sizes == maxSz);

        if numel(idx2) > 1
            idx2 = idx2(randi(numel(idx2)));
        end
        bestCluster = idx2;
    else
        bestCluster = bestClusters;
    end

    % best cluster members
    members = find(cluster_labels == bestCluster);
    accMembers = 1 - recErrors(members);

    % best accuracy inside best cluster
    bestAcc = max(accMembers);
    bestMembers = members(accMembers == bestAcc);

    % if tie -> random
    if numel(bestMembers) > 1
        bestMembers = bestMembers(randi(numel(bestMembers)));
    end

    decomp_best = bestMembers;

    fprintf('Selected decomp_best (best cluster best member): %d\n', decomp_best);




    vars = evalin('base', 'who');
    requiredVars = ["scalpMapCoordinates","S_mask","threshold","C1"];

    for v = requiredVars
        if ~ismember(v, vars)
            error("A(z) '%s' változó nincs a workspace-ben!", v);
        end
    end

    scalpMapCoordinates = evalin('base','scalpMapCoordinates');
    S_mask    = evalin('base','S_mask');
    threshold = evalin('base','threshold');
    C1        = evalin('base','C1');

    if plot_flag == true
        for k = 1:bestK
            idx = cluster_representatives(k);
            Uhat = all_decomps{idx};
    
            figure('Name', sprintf('Cluster %d  |  Run %d', k, idx), ...
                   'NumberTitle', 'off');
    
            switch upper(method)
                case 'CPD'
                    CPD_plot(Uhat, 2, scalpMapCoordinates, size(C1,1), size(C1,2), S_mask, threshold);
                    sgtitle(sprintf('CPD  - Cluster %d (Run %d)', k, idx));
    
                case 'BTD'
                    BTD_plot(Uhat, 2, scalpMapCoordinates, size(C1,1), size(C1,2), S_mask, threshold);
                    sgtitle(sprintf('BTD  - Cluster %d (Run %d)', k, idx));
    
                case 'LL1'
                    LL1_plot(Uhat, 2, scalpMapCoordinates, size(C1,1), size(C1,2), S_mask, threshold);
                    sgtitle(sprintf('LL1  - Cluster %d (Run %d)', k, idx));
            end
        end
    end
end
