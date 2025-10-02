function S = softmax_stable(A)
    epsilon = 1e-9;
    expA = exp(A - max(A,[],2));
    S = expA ./ (sum(expA,2) + epsilon);
end