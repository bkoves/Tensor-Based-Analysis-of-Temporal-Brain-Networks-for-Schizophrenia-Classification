function fig = CPD_plot(Uhat, R, scalpMapCoordinates, numPatients, numWindows, S_mask, threshold)
% CPD_PLOT Visualizes spatial and temporal factors from a CPD model.
%
% Inputs:
%   Uhat                - CPD factor matrices returned by CPD_cor.
%   R                   - Number of CPD components.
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

    % STD shading settings
    k_std = 0.5;          % how many std to shade

    shade_all     = false;
    shade_healthy = true;
    shade_schizo  = true;


    locs = readlocs(scalpMapCoordinates);
    channelLabels = {locs.labels};
    for i = 1:length(channelLabels)
        channelLabels{i} = sprintf('%s [%d]', channelLabels{i}, i);
    end
    numChannels = length(channelLabels);

    A = Uhat{1}; % channels x R
    B = Uhat{2}; % channels x R
    C = Uhat{3}; % (windows*patients) x R

    % Global scaling
    max_M = 0;

    for r = 1:R
        C_matrix = reshape(C(:,r), numWindows, numPatients)';  % [patients x windows]
        C_avg = mean(C_matrix,1);

        % sign convention
        if mean(C_avg) < 0
            C_matrix = -C_matrix;
        end

        M = A(:,r) * B(:,r)';          % [ch x ch]
        M_max = max(abs(M), [], 'all');
        if M_max > max_M
            max_M = M_max;
        end
    end

    globalLimits = [-1 1]; 

    % Plot
    fig = figure;

    for r = 1:R
        % rebuild per component
        C_matrix = reshape(C(:,r), numWindows, numPatients)';  % [patients x windows]
        C_avg = mean(C_matrix,1);

        % enforce consistent sign
        Ar = A(:,r);
        Br = B(:,r);
        if mean(C_avg) < 0
            Ar = -Ar;
            C_matrix = -C_matrix;
        end

        % split groups
        C_matrix_h = C_matrix(S_mask==0,:);
        C_matrix_s = C_matrix(S_mask==1,:);

        % means
        C_avg   = mean(C_matrix,1);
        C_avg_h = mean(C_matrix_h,1);
        C_avg_s = mean(C_matrix_s,1);

        % stds (for shading)
        C_std   = std(C_matrix,0,1);
        C_std_h = std(C_matrix_h,0,1);
        C_std_s = std(C_matrix_s,0,1);

        % connectivity matrix
        M = Ar * Br';
        M_normalised = M / max_M;

        [row,col] = find(triu(abs(M_normalised) > threshold, 1));
        chanPairs = [row col];
        connStrength = M_normalised(sub2ind(size(M_normalised), row, col));

        % Information printout
        fprintf('\n=== Block %d ===\n', r);
        for k = 1:length(row)
            ch1 = channelLabels{row(k)};
            ch2 = channelLabels{col(k)};
            strength = connStrength(k);
            fprintf('%s <-> %s : %.3f\n', ch1, ch2, strength);
        end

        displayStruct.chanPairs = chanPairs;
        displayStruct.connectStrength = connStrength;
        displayStruct.connectStrengthLimits = globalLimits;

        colormap jet;
        caxis(globalLimits);

        % Left: TOPOPLOT
        subplot(R,2,(r-1)*2+1);
        topoplot_connect(displayStruct, locs);
        title(['Component ', num2str(r), ' - connections']);

        % Right: TEMPORAL
        ax = subplot(R,2,(r-1)*2+2);
        hold on;

        x = 1:numWindows;

        % handle collections for component-specific legend
        hPlot = [];
        hFill = [];

        % Shading
        if shade_healthy && ~isempty(C_matrix_h)
            hFill(end+1) = fill([x fliplr(x)], ...
                [C_avg_h + k_std*C_std_h, fliplr(C_avg_h - k_std*C_std_h)], ...
                [1 0.75 0.4], ...
                'FaceAlpha',0.3,'EdgeColor','none', ...
                'DisplayName', sprintf('Healthy \\pm %.1f\\sigma', k_std));
        end

        if shade_schizo && ~isempty(C_matrix_s)
            hFill(end+1) = fill([x fliplr(x)], ...
                [C_avg_s + k_std*C_std_s, fliplr(C_avg_s - k_std*C_std_s)], ...
                [0.2 0.7 0.2], ...
                'FaceAlpha',0.3,'EdgeColor','none', ...
                'DisplayName', sprintf('Schizo \\pm %.1f\\sigma', k_std));
        end

        if shade_all
            hFill(end+1) = fill([x fliplr(x)], ...
                [C_avg + k_std*C_std, fliplr(C_avg - k_std*C_std)], ...
                [0.6 0.8 1], ...
                'FaceAlpha',0.3,'EdgeColor','none', ...
                'DisplayName', sprintf('Avg \\pm %.1f\\sigma', k_std));
        end

        % Mean curves
        hPlot(end+1) = plot(C_avg_h,'--','Color',[1 0.5 0],'LineWidth',2, ...
            'DisplayName',['Comp ', num2str(r),' Healthy']);
        hPlot(end+1) = plot(C_avg_s,'-.','Color',[0.2 0.9 0.2],'LineWidth',2, ...
            'DisplayName',['Comp ', num2str(r),' Schizo']);
        hPlot(end+1) = plot(C_avg,'k','LineWidth',3, ...
            'DisplayName',['Comp ', num2str(r),' Avg']);

        title('Temporal Profile');
        xlabel('Time Windows');
        ylabel('Weight');

        % component-specific legend
        legend(ax, [hPlot hFill], 'Location','best');
        hold off;
    end

    sgtitle('CPD Components');

    % global colorbar
    colormap jet;
    h = colorbar('Position',[0.1 0.1 0.02 0.8]);
    ylabel(h,'Connection Strength');
    caxis(globalLimits);
end
