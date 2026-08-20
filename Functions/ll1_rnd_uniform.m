function U0 = ll1_rnd_uniform(szX, size_core)
% LL1_RND_UNIFORM Initializes LL1 factors with uniformly distributed values.
%
% Inputs:
%   szX       - Size of the input tensor as [I J N].
%   size_core - Core-size specification used to determine the number and size
%               of LL1 blocks.
%
% Output:
%   U0 - Cell array in which each element contains {A, B, C, G} for one block.

R = numel(size_core);
U0 = cell(1, R);

for r = 1:R
    K1 = size_core(1);
    K2 = size_core(2);
    K3 = 1;

    A = rand(szX(1), K1);
    B = rand(szX(2), K2);
    C = rand(szX(3), K3);
    G = eye(K1, K2);

    U0{r} = {A, B, C, G};
end
end
