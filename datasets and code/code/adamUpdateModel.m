function [model, state] = adamUpdateModel(model, gradients, learnables, state, iter, lr)
% 使用 Adam 优化器（支持 dlarray / cell）
beta1 = 0.9; beta2 = 0.999; eps = 1e-8;
if nargin < 6, lr = 1e-3; end
for i = 1:numel(learnables)
    name = learnables{i};
    g = gradients.(name);
    p = model.(name);

    if iscell(p)
        if ~isfield(state, name), state.(name) = cell(size(p)); end
        for j = 1:numel(p)
            gj = extractdata(g{j});
            if isempty(state.(name){j})
                state.(name){j}.m = zeros(size(gj), 'like', gj);
                state.(name){j}.v = zeros(size(gj), 'like', gj);
            end
            state.(name){j}.m = beta1*state.(name){j}.m + (1-beta1)*gj;
            state.(name){j}.v = beta2*state.(name){j}.v + (1-beta2)*(gj.^2);
            m_hat = state.(name){j}.m / (1 - beta1^iter);
            v_hat = state.(name){j}.v / (1 - beta2^iter);
            update = dlarray(lr * m_hat ./ (sqrt(v_hat) + eps));
            model.(name){j} = p{j} - update;
        end
    else
        gv = extractdata(g);
        if ~isfield(state, name)
            state.(name).m = zeros(size(gv), 'like', gv);
            state.(name).v = zeros(size(gv), 'like', gv);
        end
        state.(name).m = beta1*state.(name).m + (1-beta1)*gv;
        state.(name).v = beta2*state.(name).v + (1-beta2)*(gv.^2);
        m_hat = state.(name).m / (1 - beta1^iter);
        v_hat = state.(name).v / (1 - beta2^iter);
        update = dlarray(lr * m_hat ./ (sqrt(v_hat) + eps));
        model.(name) = p - update;
    end
end
end