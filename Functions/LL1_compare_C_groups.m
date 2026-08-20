function statsResults = LL1_compare_C_groups(C_groups, alpha)
% LL1_COMPARE_C_GROUPS Tests healthy vs. schizophrenic groups per component/window.
%
% For every component and time window, checks normality of both groups
% (Lilliefors test) and then runs the appropriate two-sample test
% (t-test if both groups are normal, Wilcoxon rank-sum otherwise).
% No correction for multiple comparisons is applied here; see
% LL1_compare_C_groups_multicomp for the FDR-corrected version.
%
% Inputs:
%   C_groups - 2 x R cell array of temporal-factor matrices.
%              C_groups{1,r} = healthy subjects     [numHealthy x numWindows]
%              C_groups{2,r} = schizophrenic subjects [numSchizo x numWindows]
%   alpha    - Significance level (default: 0.05).
%
% Output:
%   statsResults - R x numWindows struct array with per-test fields:
%                  normalHealthy, normalSchizo, normalityPHealthy,
%                  normalityPSchizo, testName, pValue, significant,
%                  meanHealthy, meanSchizo, medianHealthy, medianSchizo,
%                  nHealthy, nSchizo.

if nargin < 2
    alpha = 0.05;
end

R = size(C_groups, 2);
numWindows = size(C_groups{1,1}, 2);

statsResults = struct();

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
        % MATLAB's h == 1 means normality is rejected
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
            [h, p] = ttest2(x, y, 'Alpha', alpha);
            testName = 'two-sample t-test';
        else
            p = ranksum(x, y, 'Alpha', alpha);
            h = p < alpha;
            testName = 'Wilcoxon rank-sum / Mann-Whitney U';
        end

        % Store all results for this component/window pair
        statsResults(r,w).component = r;
        statsResults(r,w).window = w;

        statsResults(r,w).normalHealthy = normalX;
        statsResults(r,w).normalSchizo = normalY;

        statsResults(r,w).normalityPHealthy = pNormX;
        statsResults(r,w).normalityPSchizo = pNormY;

        statsResults(r,w).testName = testName;
        statsResults(r,w).pValue = p;
        statsResults(r,w).significant = logical(h);

        statsResults(r,w).meanHealthy = mean(x);
        statsResults(r,w).meanSchizo = mean(y);

        statsResults(r,w).medianHealthy = median(x);
        statsResults(r,w).medianSchizo = median(y);

        statsResults(r,w).nHealthy = numel(x);
        statsResults(r,w).nSchizo = numel(y);

    end
end

end
