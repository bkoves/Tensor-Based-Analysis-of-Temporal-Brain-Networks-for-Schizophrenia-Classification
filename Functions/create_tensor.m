function tensor = create_tensor(T, condition)
% CREATE_TENSOR Constructs a three-dimensional tensor from ERP table data.
%
% Input:
%   T         - Table containing ERP data with columns for 'subject', 
%               'condition', and channel values.
%   condition - Integer specifying the target condition to filter by.
%
% Output:
%   tensor    - 3D matrix of size [subjects x channels x time_samples] 
%               containing the extracted data for the specified condition.

    for i = 1:81
        idx = T.subject == i & T.condition == condition;
        for j = 1:9
            tensor(i, j, :) = table2array(T(idx, j+2));
        end
    end
end
