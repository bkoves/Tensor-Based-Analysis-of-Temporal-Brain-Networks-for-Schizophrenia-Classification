function [Uhat, output] = CPD_cor(tensor, R, init)
% CPD_COR Computes a canonical polyadic decomposition of a connectivity tensor.
%
% Inputs:
%   tensor - Connectivity tensor of size [(windows * subjects) x channels x channels].
%   R      - CPD rank.
%   init   - Initialization distribution: 'Normal' or 'Uniform'. Default: 'Uniform'.
%
% Outputs:
%   Uhat   - Estimated CPD factor matrices.
%   output - Optimization information returned by cpd_nls.

if nargin < 3
    init = 'Uniform';
end

% Prepare Tensor 
X = permute(tensor, [2, 3, 1]);       
X_fmt = fmt(X);                       

% Initialization Options 
init_opts = struct();
switch lower(init)
    case 'normal'
        init_opts.Real = @randn;
    case 'uniform'
        init_opts.Real = @rand;
    otherwise
        error("Invalid 'init' value. Use 'Normal' or 'Uniform'.");
end

% CPD Initialization 
U0 = cpd_rnd(size(X_fmt), R, init_opts);

% CPD Options 
options.Display = true;
options.MaxIter = 1000;
options.TolFun  = 1e-10;
options.TolX    = 1e-10;

% Run CPD 
[Uhat, output] = cpd_nls(X_fmt, U0, options);

% Relative Error 
residual = cpdres(X_fmt, Uhat);
rel_error = frob(residual) / frob(X_fmt);
fprintf('Relative Error: %.6f\n', rel_error);
end
