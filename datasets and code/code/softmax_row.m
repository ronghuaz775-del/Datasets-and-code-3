function S = softmax_row(A)
% A: [N x N] dlarray (或 batch: N x N x B)
% compute row-wise softmax in dlarray-friendly way
% returns same shape as A
% For stability, subtract max per row

% note: dlarray supports max with dim arg
row_max = max(A,[],2);           % [N x 1] or [N x 1 x B]
A_shift = A - row_max;           % broadcasting
expA = exp(A_shift);
sum_row = sum(expA,2);           % [N x 1]
S = expA ./ (sum_row + eps);
end