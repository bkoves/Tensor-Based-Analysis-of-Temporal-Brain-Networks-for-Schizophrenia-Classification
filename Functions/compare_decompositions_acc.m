function [all_decomps, coords2D, distMat, recErrors, coordsND, NDdistMat] = compare_decompositions_acc(tensor, method, rank1, rank2, initType, nRuns)
% COMPARE_DECOMPOSITIONS_ACC Repeats and compares tensor decompositions in parallel.
%
% Inputs:
%   tensor   - Connectivity tensor supplied to the selected decomposition method.
%   method   - Decomposition method: 'CPD', 'BTD', or 'LL1'.
%   rank1    - CPD rank or number of BTD/LL1 components.
%   rank2    - BTD core size or LL1 block rank; unused for CPD.
%   initType - Initialization distribution passed to the decomposition function.
%   nRuns    - Number of independent decomposition runs.
%
% Outputs:
%   all_decomps - Cell array containing all fitted decompositions.
%   coords2D    - Two-dimensional embedding of pairwise decomposition distances.
%   distMat     - Pairwise correlation-based distance matrix.
%   recErrors   - Reconstruction error for each run.
%   coordsND    - High-dimensional vector representation of each decomposition.
%   NDdistMat   - Euclidean distance matrix in the high-dimensional representation.

    if nargin < 6, error('Usage: compare_decompositions_acc(tensor,method,rank1,rank2,initType,nRuns)'); end

    upperMethod = upper(method);
    switch upperMethod
        case 'CPD'
            mode = 'CPD';
        case 'BTD'
            mode = 'BTD';
        case 'LL1'
            mode = 'LL1';
        otherwise
            error('Unknown method. Choose CPD, BTD, or LL1.');
    end

    % Run decompositions in parallel 
    all_decomps = cell(1, nRuns);
    recErrors   = nan(1, nRuns);

    parfor i = 1:nRuns
        try
            Uhat = run_decomp_quiet(upperMethod, tensor, rank1, rank2, initType);
        catch ME
            error('Error while running decomposition on run %d: %s', i, ME.message);
        end
        all_decomps{i} = Uhat;

        % compute reconstruction error 
        try
            Xhat = reconstruct_tensor(Uhat, mode);
            frob_diff = norm(tensor - Xhat, 'fro');
            recErrors(i) = frob_diff / (norm(Xhat, 'fro') + eps);
        catch ME
            warning('Could not compute reconstruction error for run %d: %s', i, ME.message);
            recErrors(i) = NaN;
        end
    end
    recErrors = recErrors';

    % Compute the pairwise distance matrix (1 - average correlation) by rows 
    nRuns = numel(all_decomps);
    distMat = zeros(nRuns, nRuns);
    parfor i = 1:nRuns
        rowVec = zeros(1, nRuns);
        for j = i+1:nRuns
            try
                [~, avg_corr] = compare_two(all_decomps{i}, all_decomps{j}, mode);
            catch ME
                error('Error comparing run %d and %d: %s', i, j, ME.message);
            end
            rowVec(j) = max(0, 1 - avg_corr);
        end
        distMat(i,:) = rowVec;
    end
    distMat = distMat + distMat';  % Symmetrize while keeping a zero diagonal

    % Compute a two-dimensional embedding for visualization 
    try
        coords2D = cmdscale(distMat, 2);
        if size(coords2D,2) < 2
            coords2D(:,2) = 0;
        end
    catch
        opts = statset('MaxIter',1000,'Display','off');
        coords2D = mdscale(distMat, 2, 'Replicates',5, 'Options',opts);
    end

    % Vectorize each decomposition for the high-dimensional representation 
    coordsND_cell = cell(1, nRuns);
    parfor i = 1:nRuns
        Uhat = all_decomps{i};
        switch upperMethod
            case 'CPD'
                v = [Uhat{1}(:); Uhat{2}(:); Uhat{3}(:)];
            case {'BTD','LL1'}
                v = [];
                R = numel(Uhat);
                for r = 1:R
                    A = Uhat{r}{1}; B = Uhat{r}{2}; C = Uhat{r}{3}; G = Uhat{r}{4};
                    M = A*G*B';
                    v = [v; M(:); C(:)];
                end
            otherwise
                error('Unknown method');
        end
        coordsND_cell{i} = v;
    end
    maxLen = max(cellfun(@numel, coordsND_cell));

    % Zero-pad vectors to a common length
    coordsND = zeros(nRuns, maxLen);
    for i = 1:nRuns
        v = coordsND_cell{i};
        coordsND(i,1:numel(v)) = v;
    end

    %Compute the high-dimensional distance matrix by rows 
    NDdistMat = zeros(nRuns);
    parfor i = 1:nRuns
        rowVec = zeros(1, nRuns);
        for j = i+1:nRuns
            rowVec(j) = norm(coordsND(i,:) - coordsND(j,:));
        end
        NDdistMat(i,:) = rowVec;
    end
    NDdistMat = NDdistMat + NDdistMat';

    % Create the optional two-dimensional diagnostic plot outside parfor 
    figure('Visible','off');
    scatter(coords2D(:,1), coords2D(:,2), 80, recErrors, 'filled');
    text(coords2D(:,1)+eps, coords2D(:,2)+eps, string(1:nRuns), 'FontSize',9);
    xlabel('MDS dim 1'); ylabel('MDS dim 2');
    title(sprintf('%s decomposition stability (n=%d)', upper(method), nRuns));
    colorbar; ylabel(colorbar, 'Reconstruction error');
    grid on; axis equal;

end

%% ----------------- helper: quiet decomposition call (evalc wrapper) ----
function Uhat = run_decomp_quiet(upperMethod, tensor, rank1, rank2, initType)
    % evalc cannot be called directly in the parfor body, so the quiet
    % decomposition call is placed in this local helper function. parfor
    % analyzes the loop body but not the implementation of called functions,
    % which allows evalc to be used here.
    switch upperMethod
        case 'CPD'
            evalc('[Uhat, out] = CPD_cor(tensor, rank1, initType);'); %#ok<NASGU>
        case 'BTD'
            evalc('[Uhat, out] = BTD_cor(tensor, rank1, rank2, initType);'); %#ok<NASGU>
        case 'LL1'
            evalc('[Uhat, out] = LL1_cor(tensor, rank1, rank2, initType);'); %#ok<NASGU>
    end
end


%% ----------------- helper: compare two decompositions -----------------
function [comp_diffs, avg_corr] = compare_two(Uhat_1, Uhat_2, mode)
    epsv = eps;
    switch mode
        case 'CPD'
            F1 = Uhat_1; F2 = Uhat_2;  
            R = size(F1{1},2);
            simMat = zeros(R,R);
            for r = 1:R
                for s = 1:R
                    ca = abs(dot(F1{1}(:,r), F2{1}(:,s)) / (norm(F1{1}(:,r))*norm(F2{1}(:,s)) + epsv));
                    cb = abs(dot(F1{2}(:,r), F2{2}(:,s)) / (norm(F1{2}(:,r))*norm(F2{2}(:,s)) + epsv));
                    cc = abs(dot(F1{3}(:,r), F2{3}(:,s)) / (norm(F1{3}(:,r))*norm(F2{3}(:,s)) + epsv));
                    simMat(r,s) = ca * cb * cc;
                end
            end

        case {'BTD','LL1'}
            R = numel(Uhat_1);
            simMat = zeros(R,R);
            for r = 1:R
                %  component 1 
                A1 = Uhat_1{r}{1};
                B1 = Uhat_1{r}{2};
                C1 = Uhat_1{r}{3};
                G1 = Uhat_1{r}{4};
                M1 = A1 * G1 * B1';  % Spatial block
                vM1 = M1(:) / (norm(M1(:)) + epsv);
                vC1 = C1(:) / (norm(C1(:)) + epsv);

                for s = 1:R
                    %  component 2 
                    A2 = Uhat_2{s}{1};
                    B2 = Uhat_2{s}{2};
                    C2 = Uhat_2{s}{3};
                    G2 = Uhat_2{s}{4};
                    M2 = A2 * G2 * B2';
                    vM2 = M2(:) / (norm(M2(:)) + epsv);
                    vC2 = C2(:) / (norm(C2(:)) + epsv);

                    %  Component similarity 
                    sim_spatial = abs(dot(vM1, vM2));
                    sim_temporal = abs(dot(vC1, vC2));
                    simMat(r,s) = sim_spatial * sim_temporal;
                end
            end

        otherwise
            error('Unknown mode in compare_two');
    end

    %  Component assignment 
    costMat = 1 - simMat;
    [assignment, ~] = munkres(costMat);
    if isnumeric(assignment) && isvector(assignment)
        match = assignment(:)';
    else
        match = zeros(1, size(costMat,1));
        for r = 1:size(costMat,1)
            idx = find(assignment(r,:),1);
            if ~isempty(idx), match(r) = idx; else match(r) = NaN; end
        end
    end

    %  Average correlation 
    R = size(costMat,1);
    comp_corrs = nan(1,R);
    for r = 1:R
        s = match(r);
        if isnan(s), continue; end
        if strcmp(mode,'CPD')
            % Already handled above
        else
            % Correlation based on the reconstructed M and C factors
            A1 = Uhat_1{r}{1}; B1 = Uhat_1{r}{2}; C1 = Uhat_1{r}{3}; G1 = Uhat_1{r}{4};
            A2 = Uhat_2{s}{1}; B2 = Uhat_2{s}{2}; C2 = Uhat_2{s}{3}; G2 = Uhat_2{s}{4};
            M1 = A1 * G1 * B1'; M2 = A2 * G2 * B2';
            sim_spatial = abs(dot(M1(:), M2(:)) / (norm(M1(:))*norm(M2(:)) + epsv));
            sim_temporal = abs(dot(C1(:), C2(:)) / (norm(C1(:))*norm(C2(:)) + epsv));
            comp_corrs(r) = mean([sim_spatial, sim_temporal]);
        end
    end

    comp_diffs = 1 - comp_corrs;
    avg_corr = nanmean(comp_corrs);
end



%% ----------------- helper: robust full_block -----------------
function X = full_block(block)
    if isnumeric(block) && ndims(block) == 3
        X = block; return;
    end
    if iscell(block)
        mats = block(cellfun(@isnumeric, block));
        if numel(mats) >= 3
            A = mats{1}; B = mats{2}; C = mats{3};
            if numel(mats) >= 4
                S = mats{4};
            else
                if size(A,2)==1 && size(B,2)==1 && size(C,2)==1
                    X = outerProduct(A(:,1), B(:,1), C(:,1)); return;
                else
                    L1 = size(A,2); L2 = size(B,2); L3 = size(C,2);
                    S = zeros(L1,L2,L3); m = min([L1,L2,L3]);
                    for t = 1:m, S(t,t,t) = 1; end
                end
            end
            [L1,L2,L3] = size(S); I = size(A,1); J = size(B,1); K = size(C,1);
            X = zeros(I,J,K);
            for p = 1:L1
                for q = 1:L2
                    for r = 1:L3
                        coef = S(p,q,r);
                        if coef ~= 0
                            X = X + coef * outerProduct(A(:,p), B(:,q), C(:,r));
                        end
                    end
                end
            end
            return;
        end
    end
    if isstruct(block)
        if isfield(block,'U')
            X = full_block(block.U); return;
        elseif all(isfield(block,{'A','B','C'}))
            A = block.A; B = block.B; C = block.C;
            if isfield(block,'S'), S = block.S;
            else
                L1 = size(A,2); L2 = size(B,2); L3 = size(C,2);
                S = zeros(L1,L2,L3); m = min([L1,L2,L3]);
                for t=1:m, S(t,t,t)=1; end
            end
            [L1,L2,L3] = size(S); I = size(A,1); J = size(B,1); K = size(C,1);
            X = zeros(I,J,K);
            for p=1:L1, for q=1:L2, for r=1:L3
                coef=S(p,q,r);
                if coef~=0, X=X+coef*outerProduct(A(:,p),B(:,q),C(:,r)); end
            end, end, end
            return;
        end
    end
    error('full_block: Unknown block type/format.');
end


%% ----------------- helper: outer product for rank-1 -----------------
function X = outerProduct(a,b,c)
    la=numel(a); lb=numel(b); lc=numel(c);
    X=zeros(la,lb,lc);
    for i=1:la, for j=1:lb, for k=1:lc
        X(i,j,k)=a(i)*b(j)*c(k);
    end, end, end
end


%% ----------------- helper: reconstruct tensor from decomposition ----
function Xhat = reconstruct_tensor(Uhat, mode)
    switch mode
        case 'CPD'
            A = Uhat{1}; B = Uhat{2}; C = Uhat{3};
            R = size(A,2); 
            I=size(A,1);
            J=size(B,1); 
            K=size(C,1);
            Xhat = zeros(I,J,K);
            for r=1:R
                Xhat = Xhat + outerProduct(A(:,r),B(:,r),C(:,r));
            end
        case {'BTD','LL1'}
            R = numel(Uhat);
            Xhat = 0;
            for r=1:R
                Xhat = Xhat + full_block(Uhat{r});
            end
        otherwise
            error('Unknown mode in reconstruct_tensor');
    end
    Xhat=permute(Xhat, [3,1,2]);
end
