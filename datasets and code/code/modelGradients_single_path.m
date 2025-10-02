function [loss, grads] = modelGradients_single_path(L, X_dl, M_dl, Y_dl, params, s)
% 只对L（单通路参数）反传
pred = forward_model_single_path(L, X_dl, M_dl, params, s);
target = squeeze(Y_dl(:,:,s)); % [N,K]
pred   = squeeze(pred);        % [N,K]
mse_loss = mean((pred - target).^2,'all');
reg_loss = dlarray(0.0);
flds = fieldnames(L);
for i = 1:numel(flds)
    reg_loss = reg_loss + 1e-6 * mean(L.(flds{i}).^2,'all');
end
loss = mse_loss + reg_loss;
disp(['mse_loss: ', num2str(mse_loss)]);
disp(['reg_loss: ', num2str(reg_loss)]);
disp(['total_loss: ', num2str(loss)]);
grads = dlgradient(loss, L);

assert(~isnan(mse_loss), 'mse_loss NaN');
assert(~isnan(reg_loss), 'reg_loss NaN');
assert(~isnan(loss), 'loss NaN');
if any(structfun(@(x) any(isnan(x(:))), grads))
    error('Grads has NaN');
end
flds = fieldnames(grads);
for i = 1:numel(flds)
    if any(isnan(grads.(flds{i})(:)))
        disp(['梯度NaN出现在参数: ', flds{i}]);
        disp(['最小: ', num2str(min(grads.(flds{i})(:))), ', 最大: ', num2str(max(grads.(flds{i})(:)))]);
    end
end
end