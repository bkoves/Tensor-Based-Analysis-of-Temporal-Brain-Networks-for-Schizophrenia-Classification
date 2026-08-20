function X_concat = concatenate_subject_windows(X)
% CONCATENATE_SUBJECT_WINDOWS Stacks subject windows into a three-dimensional tensor.
%
% Input:
%   X - Four-dimensional tensor of size
%       [subjects x windows x channels x channels].
%
% Output:
%   X_concat - Tensor of size [(subjects * windows) x channels x channels],
%              with the windows of each subject stored consecutively.

    if ndims(X) ~= 4
        error('Input must be a 4D tensor [subject x window x channel x channel].');
    end

    [S, W, C1, C2] = size(X);
    if C1 ~= C2
        error('Last two dimensions must be square (channel x channel).');
    end

    % Reorder to [window x subject x channel x channel]
    X_perm = permute(X, [2 1 3 4]);

    % Now reshape to [(S*W) x C x C], where subject windows are stacked sequentially
    X_concat = reshape(X_perm, S * W, C1, C2);
end
