function statsResults = LL1_compare_C_groups_multicomp(C_groups, alpha)
% LL1_COMPARE_C_GROUPS_MULTICOMP Group comparison with FDR-corrected significance.
%
% Same per-test procedure as LL1_compare_C_groups (normality check, then
% t-test or Wilcoxon rank-sum), but .significant is corrected for multiple
% comparisons using Benjamini-Hochberg FDR across all component x window
% tests, instead of a raw per-test alpha threshold.
%
% Inputs:
%   C_groups - 2 x R cell array of temporal-factor matrices.
%              C_groups{1,r} = healthy subjects     [numHealthy x numWindows]
%              C_groups{2,r} = schizophrenic subjects [numSchizo x numWindows]
%   alpha    - Significance level / FDR level (default: 0.05).
%
% Output:
%   statsResults - R x numWindows struct array, same fields as
%                  LL1_compare_C_groups, with .significant reflecting the
%                  FDR-corrected decision.

if nargin < 2
    alpha = 0.05;
end

R = size(C_groups, 2);
numWindows = size(C_groups{1,1}, 2);

statsResults = struct();
pMatrix = NaN(R, numWindows);

for r = 1:R

    C_healthy = C_groups{1,r};
    C_schizo  = C_groups{2,r};

    for w = 1:numWindows

        x = C_healthy(:,w);
        y = C_schizo(:,w);

        % Drop NaNs (e.g. from excluded subjects) before testing
        x = x(~isnan(x));
        y = y(~isnan(y));

        % Normality check per group (Lilliefors test)
        if numel(x) >= 4
            [hNormX, pNormX] = lillietest(x, 'Alpha', alpha);
            normalX = ~hNormX;
        else
            pNormX = NaN;
            normalX = false;
        end

        if numel(y) >= 4
            [hNormY, pNormY] = lillietest(y, 'Alpha', alpha);
            normalY = ~hNormY;
        else
            pNormY = NaN;
            normalY = false;
        end

        % Group comparison: parametric if both groups pass normality,
        % otherwise fall back to the non-parametric test
        if normalX && normalY
            [~, p] = ttest2(x, y, 'Alpha', alpha);
            testName = 'two-sample t-test';
        else
            p = ranksum(x, y, 'Alpha', alpha);
            testName = 'Wilcoxon rank-sum / Mann-Whitney U';
        end

        % Keep raw p-values in matrix form for the FDR correction below
        pMatrix(r,w) = p;

        % Store per-test results; .significant is a placeholder until
        % the FDR correction below overwrites it
        statsResults(r,w).component = r;
        statsResults(r,w).window = w;

        statsResults(r,w).normalHealthy = normalX;
        statsResults(r,w).normalSchizo = normalY;

        statsResults(r,w).normalityPHealthy = pNormX;
        statsResults(r,w).normalityPSchizo = pNormY;

        statsResults(r,w).testName = testName;
        statsResults(r,w).pValue = p;

        statsResults(r,w).significant = false;

        statsResults(r,w).meanHealthy = mean(x);
        statsResults(r,w).meanSchizo = mean(y);

        statsResults(r,w).medianHealthy = median(x);
        statsResults(r,w).medianSchizo = median(y);

        statsResults(r,w).nHealthy = numel(x);
        statsResults(r,w).nSchizo = numel(y);

    end
end

% Benjamini-Hochberg FDR correction across all component x window tests
pVec = pMatrix(:);
validIdx = ~isnan(pVec);
pValid = pVec(validIdx);

m = numel(pValid);

sigVec = false(size(pVec));

if m > 0
    % Sort p-values and find the largest rank still below its BH threshold
    [pSorted, sortIdx] = sort(pValid);
    thresholds = (1:m)' / m * alpha;

    belowThreshold = pSorted <= thresholds;

    if any(belowThreshold)
        maxIdx = find(belowThreshold, 1, 'last');
        pCrit = pSorted(maxIdx);

        % Every p-value at or below the critical value is significant
        sigValid = pValid <= pCrit;
    else
        sigValid = false(size(pValid));
    end

    sigVec(validIdx) = sigValid;
end

sigMatrix = reshape(sigVec, R, numWindows);

% Overwrite the placeholder .significant with the FDR-corrected decision
for r = 1:R
    for w = 1:numWindows
        statsResults(r,w).significant = sigMatrix(r,w);
    end
end

end
