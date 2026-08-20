function fig = LL1_plot_stats(Uhat, R, scalpMapCoordinates, ...
    numPatients, numWindows, S_mask, threshold, statsResults_raw, statsResults_multicomp, alpha)
% LL1_PLOT_STATS Visualizes LL1 components and marks statistically significant windows.
%
% Same spatial/temporal layout as LL1_plot (topoplot + temporal factor per
% component), but overlays the group-comparison results from
% LL1_compare_C_groups / LL1_compare_C_groups_multicomp on the temporal
% panel:
%   Solid red line  - significant after multiple-comparison (FDR) correction
%   Dashed red line - significant only before multiple-comparison correction
%
% Inputs:
%   Uhat                    - LL1 decomposition returned by LL1_cor.
%   R                       - Number of LL1 components.
%   scalpMapCoordinates     - Electrode-location file accepted by EEGLAB readlocs.
%   numPatients             - Number of subjects represented in the temporal mode.
%   numWindows              - Number of time windows per subject.
%   S_mask                  - Group labels, where 0 denotes healthy and 1 schizophrenia.
%   threshold               - Minimum absolute normalized connection strength to display.
%                             Default: 0.5.
%   statsResults_raw        - Uncorrected per-window stats from LL1_compare_C_groups.
%   statsResults_multicomp  - FDR-corrected per-window stats from
%                             LL1_compare_C_groups_multicomp.
%   alpha                   - Significance level used for the stats (display only).
%                             Default: 0.05.
%
% Output:
%   fig - Handle to the generated figure.

if nargin < 7 || isempty(threshold)
    threshold = 0.5;
end

if nargin < 10 || isempty(alpha)
    alpha = 0.05;
end

% STD shading settings
k_std = 0.5;               % Number of standard deviations used for shading

shade_all     = false;      % All subjects
shade_healthy = true;      % Healthy controls
shade_schizo  = true;      % Subjects with schizophrenia

locs = readlocs(scalpMapCoordinates);
channelLabels = {locs.labels};

for i = 1:length(channelLabels)
    channelLabels{i} = sprintf('%s [%d]', channelLabels{i}, i);
end

M_scaled = cell(R,1);
C_scaled = cell(R,1);
max_M_global = 0;

%% Preprocessing: build sign-aligned, scaled spatial and temporal factors
for r = 1:R

    A = Uhat{r}{1};
    B = Uhat{r}{2};
    C = Uhat{r}{3};
    G = Uhat{r}{4};

    C_matrix = reshape(C, numWindows, numPatients)';
    C_avg = mean(C_matrix, 1);

    % Flip sign if the overall temporal average is negative, so components
    % are comparable across runs/conditions
    if mean(C_avg) < 0
        A = -A;
        C = -C;
        C_matrix = -C_matrix;
    end

    % Normalize the temporal factor to its own peak amplitude
    C_scale = max(abs(C_matrix), [], 'all');
    if C_scale < eps
        C_scale = 1;
    end

    C_norm = C_matrix / C_scale;
    C_scaled{r} = C_norm;

    % Rebuild the connectivity matrix and track the global peak for
    % consistent color scaling across components
    M = A * G * B';
    M = M * C_scale;
    M_scaled{r} = M;

    M_max = max(abs(M), [], 'all');
    if M_max > max_M_global
        max_M_global = M_max;
    end
end

fig = figure;
globalLimits = [-1 1];

for r = 1:R

    M = M_scaled{r} / max_M_global;
    C_matrix = C_scaled{r};

    % Split subjects into healthy / schizophrenic groups for the temporal panel
    C_matrix_h = C_matrix(S_mask == 0, :);
    C_matrix_s = C_matrix(S_mask == 1, :);

    C_avg   = mean(C_matrix, 1);
    C_avg_h = mean(C_matrix_h, 1);
    C_avg_s = mean(C_matrix_s, 1);

    C_std   = std(C_matrix, 0, 1);
    C_std_h = std(C_matrix_h, 0, 1);
    C_std_s = std(C_matrix_s, 0, 1);

    % Keep only connections above threshold (upper triangle, no self-loops)
    [row, col] = find(triu(abs(M) > threshold, 1));
    connStrength = M(sub2ind(size(M), row, col));
    chanPairs = [row col];

    fprintf('\n=== Component %d ===\n', r);
    for k = 1:length(row)
        fprintf('%s <-> %s : %.3f\n', ...
            channelLabels{row(k)}, channelLabels{col(k)}, connStrength(k));
    end

    displayStruct.chanPairs = chanPairs;
    displayStruct.connectStrength = connStrength;
    displayStruct.connectStrengthLimits = globalLimits;

    colormap jet;
    caxis(globalLimits);

    % Left: TOPOPLOT
    subplot(R, 2, (r-1)*2 + 1);
    topoplot_connect(displayStruct, locs);
    title(['Comp ', num2str(r), ' connections']);

    % Right: TEMPORAL + LEGEND
    ax = subplot(R, 2, (r-1)*2 + 2);
    hold on;

    % Collect graphics handles only for the current component
    hPlot = [];
    hFill = [];
    hSigRawOnly = [];
    hSigCorrected = [];

    x = 1:numWindows;

    % Shaded variability bands
    if shade_healthy
        hFill(end+1) = fill([x fliplr(x)], ...
            [C_avg_h + k_std*C_std_h, fliplr(C_avg_h - k_std*C_std_h)], ...
            [1 0.75 0.4], ...
            'FaceAlpha', 0.3, 'EdgeColor', 'none', ...
            'DisplayName', sprintf('Healthy \\pm %.1f\\sigma', k_std));
    end

    if shade_schizo
        hFill(end+1) = fill([x fliplr(x)], ...
            [C_avg_s + k_std*C_std_s, fliplr(C_avg_s - k_std*C_std_s)], ...
            [0.2 0.7 0.2], ...
            'FaceAlpha', 0.3, 'EdgeColor', 'none', ...
            'DisplayName', sprintf('Schizo \\pm %.1f\\sigma', k_std));
    end

    if shade_all
        hFill(end+1) = fill([x fliplr(x)], ...
            [C_avg + k_std*C_std, fliplr(C_avg - k_std*C_std)], ...
            [0.6 0.8 1], ...
            'FaceAlpha', 0.3, 'EdgeColor', 'none', ...
            'DisplayName', sprintf('Avg \\pm %.1f\\sigma', k_std));
    end

    % Mean curves
    hPlot(end+1) = plot(C_avg_h, '--', 'Color', [1 0.5 0], ...
        'LineWidth', 2, 'DisplayName', ['Comp ', num2str(r), ' Healthy']);

    hPlot(end+1) = plot(C_avg_s, '-.', 'Color', [0.2 0.9 0.2], ...
        'LineWidth', 2, 'DisplayName', ['Comp ', num2str(r), ' Schizo']);

    hPlot(end+1) = plot(C_avg, 'k', ...
        'LineWidth', 3, 'DisplayName', ['Comp ', num2str(r), ' Avg']);

    %% Mark statistically significant windows
    % Pull the per-window significance flags for this component from both
    % the raw and FDR-corrected results
    sigRaw = false(1, numWindows);
    sigCorrected = false(1, numWindows);

    for w = 1:numWindows
        sigRaw(w) = statsResults_raw(r,w).significant;
        sigCorrected(w) = statsResults_multicomp(r,w).significant;
    end

    % Windows significant only before correction (not after FDR)
    sigRawOnly = sigRaw & ~sigCorrected;

    yl = ylim;

    % Raw-only significant windows: dashed red (only the first gets a
    % legend entry, the rest are hidden from the legend)
    for w = find(sigRawOnly)
        h = xline(w, 'r--', 'LineWidth', 1.3, ...
            'Alpha', 0.7, ...
            'DisplayName', sprintf('Uncorrected significant, \\alpha = %.3g', alpha));

        if isempty(hSigRawOnly)
            hSigRawOnly = h;
        else
            h.Annotation.LegendInformation.IconDisplayStyle = 'off';
        end
    end

    % FDR-corrected significant windows: solid red (only the first gets a
    % legend entry, the rest are hidden from the legend)
    for w = find(sigCorrected)
        h = xline(w, 'r-', 'LineWidth', 1.8, ...
            'Alpha', 0.8, ...
            'DisplayName', sprintf('FDR significant, \\alpha = %.3g', alpha));

        if isempty(hSigCorrected)
            hSigCorrected = h;
        else
            h.Annotation.LegendInformation.IconDisplayStyle = 'off';
        end
    end

    ylim(yl);

    % Component-specific legend, including significance markers if present
    legendHandles = [hPlot hFill];

    if ~isempty(hSigRawOnly)
        legendHandles = [legendHandles hSigRawOnly];
    end

    if ~isempty(hSigCorrected)
        legendHandles = [legendHandles hSigCorrected];
    end

    legend(ax, legendHandles, 'Location', 'best');

    title(sprintf('Comp %d temporal factor, \\alpha = %.3g', r, alpha));
    xlabel('Time Windows');
    ylabel('Normalized weight');

end

sgtitle(sprintf('LL1 Components, significance level \\alpha = %.3g', alpha));

colormap jet;
hcb = colorbar('Position', [0.1 0.1 0.02 0.8]);
ylabel(hcb, 'Connection Strength');
caxis(globalLimits);

end
