function fig = BTD_plot(Uhat, R, scalpMapCoordinates, numPatients, numWindows, S_mask, threshold)
% BTD_PLOT Visualizes spatial and temporal factors from a BTD model.
%
% Inputs:
%   Uhat                - Block-term decomposition returned by BTD_cor.
%   R                   - Number of block terms.
%   scalpMapCoordinates - Electrode-location file accepted by EEGLAB readlocs.
%   numPatients         - Number of subjects represented in the temporal mode.
%   numWindows          - Number of time windows per subject.
%   S_mask              - Group labels, where 0 denotes healthy and 1 schizophrenia.
%   threshold           - Minimum absolute normalized connection strength to display.
%                         Default: 0.5.
%
% Output:
%   fig - Handle to the generated figure.

if nargin < 7
    threshold = 0.5;
end

% electrode info
locs = readlocs(scalpMapCoordinates);
channelLabels = {locs.labels};
for i = 1:length(channelLabels)
    channelLabels{i} = sprintf('%s [%d]', channelLabels{i}, i);
end

% FIRST PASS: sign fixing + scaling + global max
M_scaled = cell(R,1);
C_scaled = cell(R,1);
max_M_global = 0;

for r = 1:R
    A = Uhat{r}{1};
    B = Uhat{r}{2};
    C = Uhat{r}{3};
    G = Uhat{r}{4};

    % reshape temporal factor
    C_matrix = reshape(C, numWindows, numPatients)';
    C_avg = mean(C_matrix,1);

    % sign consistency (temporal avg positive)
    if mean(C_avg) < 0
        A = -A;
        C = -C;
        C_matrix = -C_matrix;
    end

    % temporal normalization
    C_scale = max(abs(C_matrix), [], 'all');
    if C_scale < eps
        C_scale = 1;
    end
    C_norm = C_matrix / C_scale;

    % spatial reconstruction & rescaling
    M = A * G * B';
    M = M * C_scale;

    % store
    C_scaled{r} = C_norm;
    M_scaled{r} = M;

    % track global max
    M_max = max(abs(M), [], 'all');
    if M_max > max_M_global
        max_M_global = M_max;
    end
end


% SECOND PASS: plotting

fig = figure;
globalLimits = [-1 1];

for r = 1:R
    M = M_scaled{r} / max_M_global;
    C_matrix = C_scaled{r};

    % split groups
    C_h = C_matrix(S_mask == 0,:);
    C_s = C_matrix(S_mask == 1,:);
    C_avg = mean(C_matrix,1);
    C_avg_h = mean(C_h,1);
    C_avg_s = mean(C_s,1);

    % thresholded connections
    [row,col] = find(triu(abs(M) > threshold,1));
    connStrength = M(sub2ind(size(M),row,col));

    % print connections
    fprintf('\n=== BTD Component %d ===\n', r);
    for k = 1:length(row)
        fprintf('%s <-> %s : %.3f\n', ...
            channelLabels{row(k)}, ...
            channelLabels{col(k)}, ...
            connStrength(k));
    end

    % topoplot
    displayStruct.chanPairs = [row col];
    displayStruct.connectStrength = connStrength;
    displayStruct.connectStrengthLimits = globalLimits;
    
    colormap jet;
    caxis([-1 1]);

    subplot(R,2,(r-1)*2+1);
    topoplot_connect(displayStruct, locs);
    title(['BTD Comp ', num2str(r), ' connections']);
    % colormap jet;
    % caxis(globalLimits);

    % temporal plot
    subplot(R,2,(r-1)*2+2);
    hold on;
    plot(C_avg,'LineWidth',3,'DisplayName','Avg');
    plot(C_avg_h,'--','LineWidth',2,'DisplayName','Healthy');
    plot(C_avg_s,'-.','LineWidth',2,'DisplayName','Schizo');
    xlabel('Time Windows');
    ylabel('Normalized weight');
end

legend show;
sgtitle('BTD Components (LL1-style normalization)');

% global colorbar
colormap jet;
h = colorbar('Position',[0.1 0.1 0.02 0.8]);
ylabel(h,'Connection Strength');
caxis(globalLimits);

end
