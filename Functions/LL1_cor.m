function [Uhat, output] = LL1_cor(tensor, R, L, init)
% LL1_COR Computes an LL1 block-term decomposition of a connectivity tensor.
%
% Inputs:
%   tensor - Connectivity tensor of size [(windows * subjects) x channels x channels].
%   R      - Number of LL1 block terms.
%   L      - Rank used for the first and second modes of each block.
%   init   - Initialization distribution: 'Normal' or 'Uniform'. Default: 'Uniform'.
%
% Outputs:
%   Uhat   - Estimated LL1 factor matrices and core tensors.
%   output - Optimization information returned by btd_nls.

X = permute(tensor, [2, 3, 1]); % Convert to [channels x channels x (windows*patients)]
X_fmt = fmt(X);                

% LL1 Settings
size_tensor = size(X_fmt);
size_core = repmat(L, 1, R);

% Initialization
switch lower(init)
    case 'normal'
        U0 = ll1_rnd(size_tensor, size_core);
    case 'uniform'
        U0 = ll1_rnd_uniform(size(X_fmt), size_core);
    otherwise
        error("Invalid 'init' value. Use 'Normal' or 'Uniform'.");
end

options.Display = true;
options.MaxIter = 1000;
options.TolFun = 1e-10;
options.TolX = 1e-10;

[Uhat, output] = ll1_nls(X_fmt, U0, options);

% Relative Error
residual = ll1res(X_fmt, Uhat);
rel_error = frob(residual) / frob(X_fmt);
fprintf('Relative Error: %.6f\n', rel_error);

end
