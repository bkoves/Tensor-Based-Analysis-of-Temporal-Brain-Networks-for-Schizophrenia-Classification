function [Uhat, output] = BTD_cor(tensor, R, K, init)
% BTD_COR Computes a block term decomposition of a connectivity tensor.
%
% Inputs:
%   tensor - Connectivity tensor of size [(windows * subjects) x channels x channels].
%   R      - Number of block terms.
%   K      - Core size used for the first and second modes of each block.
%   init   - Initialization distribution: 'Normal' or 'Uniform'. Default: 'Uniform'.
%
% Outputs:
%   Uhat   - Estimated block-term factor matrices and core tensors.
%   output - Optimization information returned by btd_nls.

if nargin < 4
    init = 'Uniform';
end

X = permute(tensor, [2, 3, 1]);    % [channels x channels x (windows*patients)]
X_fmt = fmt(X);                    % Format into 3-way tensor

% BTD Settings 
core_size = [K, K, 1];
size_core = repmat({core_size}, 1, R);

% Initialization 
init_opts = struct();
switch lower(init)
    case 'normal'
        init_opts.Real = @randn;
    case 'uniform'
        init_opts.Real = @rand;
    otherwise
        error("Invalid 'init' value. Use 'Normal' or 'Uniform'.");
end

U0 = btd_rnd(size(X_fmt), size_core, init_opts);

options.Display = true;
options.MaxIter = 1000;
options.TolFun = 1e-10;
options.TolX = 1e-10;

[Uhat, output] = btd_nls(X_fmt, U0, options);

% Relative Error 
residual = btdres(X_fmt, Uhat);
rel_error = frob(residual) / frob(X_fmt);
fprintf('Relative Error: %.6f\n', rel_error);
end
