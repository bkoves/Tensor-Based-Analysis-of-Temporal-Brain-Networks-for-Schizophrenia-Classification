function tensor = normalise_tensor(T)
% NORMALISE_TENSOR Normalizes each subject slice and the complete tensor.
%
% Input:
%   T - Input tensor whose first dimension indexes subjects.
%
% Output:
%   tensor - Tensor obtained by dividing each subject slice by its standard
%            deviation and then scaling the complete tensor to unit Frobenius norm.

    for i=1:size(T,1)
        e=squeeze(T(i,:,:));
        std_dev=std(e(:));
        T(i,:,:)=T(i,:,:)/std_dev;
    end
    frob_norm=frob(T);
    tensor=T/frob_norm;
end
