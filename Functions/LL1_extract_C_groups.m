function C_groups = LL1_extract_C_groups(Uhat, R, numPatients, numWindows, S_mask)
% LL1_EXTRACT_C_GROUPS Splits an LL1 temporal factor into healthy/schizo groups.
%
% Reshapes the subject-mode (C) factor of each LL1 component into a
% subjects x windows matrix, applies the same sign convention used in
% LL1_plot (flip if the overall average is negative), and splits the
% result into healthy and schizophrenic subgroups according to S_mask.
%
% Inputs:
%   Uhat        - LL1 decomposition (cell array of R components).
%   R           - Number of LL1 components.
%   numPatients - Number of subjects represented in the temporal mode.
%   numWindows  - Number of time windows per subject.
%   S_mask      - Group labels, where 0 denotes healthy and 1 schizophrenia.
%
% Output:
%   C_groups - 2 x R cell array of temporal-factor matrices.
%              C_groups{1,r} = healthy subjects' C matrix     [numHealthy x numWindows]
%              C_groups{2,r} = schizophrenic subjects' C matrix [numSchizo x numWindows]

C_groups = cell(2, R);

for r = 1:R

    % Extract the subject-mode (C) factor for this component
    C = Uhat{r}{3};

    % Reshape into subjects x windows
    C_matrix = reshape(C, numWindows, numPatients)';

    % Sign alignment, matching the convention used in LL1_plot
    C_avg = mean(C_matrix, 1);

    if mean(C_avg) < 0
        C_matrix = -C_matrix;
    end

    % Split subjects into healthy / schizophrenic groups via S_mask
    C_healthy = C_matrix(S_mask == 0, :);
    C_schizo  = C_matrix(S_mask == 1, :);

    % Store both groups for this component
    C_groups{1, r} = C_healthy;
    C_groups{2, r} = C_schizo;

end

end
