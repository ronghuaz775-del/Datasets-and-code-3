function [loss, gradients] = modelLossAndGradients(model, X_dl, mask_feat_dl, Y_dl)
% X_dl:         [L×N×F×B]
% mask_feat_dl: [L×F×B]
% Y_dl:         [B×H]

% -------- 前向 --------
[Y_pred, feature_weights] = forward_model_batch(model, X_dl, mask_feat_dl);  % Y_pred:[B×H], feature_weights:[L×N×F×B]
mse_loss = mean((Y_pred - Y_dl).^2, 'all');  % 主损失

%% ===== 正则（稳定而不致均匀）=====
lambda_tv   = single(1e-3);   % CHG: 时间平滑强度（不要再被覆盖）
lambda_ent  = single(0.0);   % CHG: "目标熵"正则强度（避免过度均匀/过度尖锐）
H_target    = single(0.6);    % CHG: 归一化熵的目标值（0~1 之间，0.6~0.8常用）

[L, N, F, B] = size(feature_weights);

% 扩展掩码到 [L×N×F×B]
mask4 = repmat(reshape(mask_feat_dl, [L 1 F B]), [1 N 1 1]);   % [L×N×F×B]

% --- TV 平滑（相邻时间）---
if L > 1
    D     = feature_weights(2:end,:,:,:) - feature_weights(1:end-1,:,:,:);
    maskD = mask4(2:end,:,:,:) .* mask4(1:end-1,:,:,:);
    tv    = sum((D.^2) .* maskD, 'all') / (sum(maskD,'all') + eps);
else
    tv = dlarray(0,'like',mse_loss);
end

% --- 目标熵：让每行分布“既不太均匀也不太尖锐” ---
% 归一化熵 H_norm ∈ [0,1]，目标设为 H_target（如 0.7）
E    = -feature_weights .* log(feature_weights + 1e-8);             % [L×N×F×B]
H    = sum(E .* mask4, 3) ./ (sum(mask4,3) + eps('single'));        % [L×N×B]
Hn   = H ./ log(single(F));                                          % 归一化熵
Lent = mean( (Hn - H_target).^2 , 'all');                            % 二次偏差

% 合成总损失
loss = mse_loss + lambda_tv * tv + lambda_ent * Lent;  % CHG: 不再覆盖 lambda_tv，不再误用符号

% -------- 反向（包含特征注意力参数）--------
paramsList = { model.Wq, model.Wk, model.W_in, model.W_gnn{:}, ...
               model.W_tcn{:}, model.W_out, model.b_out, model.alpha, ...
               model.Wq_f, model.Wk_f, model.tau_f };

[gradsList{1:numel(paramsList)}] = dlgradient(loss, paramsList{:});

% 打包
gradients = struct(); gidx = 1;
gradients.Wq   = gradsList{gidx}; gidx = gidx + 1;
gradients.Wk   = gradsList{gidx}; gidx = gidx + 1;
gradients.W_in = gradsList{gidx}; gidx = gidx + 1;

gradients.W_gnn = cell(1, numel(model.W_gnn));
for k = 1:numel(model.W_gnn)
    gradients.W_gnn{k} = gradsList{gidx}; gidx = gidx + 1;
end

gradients.W_tcn = cell(1, numel(model.W_tcn));
for k = 1:numel(model.W_tcn)
    gradients.W_tcn{k} = gradsList{gidx}; gidx = gidx + 1;
end

gradients.W_out = gradsList{gidx}; gidx = gidx + 1;
gradients.b_out = gradsList{gidx}; gidx = gidx + 1;
gradients.alpha = gradsList{gidx}; gidx = gidx + 1;

gradients.Wq_f  = gradsList{gidx}; gidx = gidx + 1;
gradients.Wk_f  = gradsList{gidx}; gidx = gidx + 1;
gradients.tau_f = gradsList{gidx};
end



% function [loss, gradients] = modelLossAndGradients(model, X_dl, mask_feat_dl, Y_dl)
% % X_dl:         [L×N×F×B]
% % mask_feat_dl: [L×F×B]  （时间×特征掩码）
% % Y_dl:         [B×H]
% 
% % -------- 前向 --------
% [Y_pred, feature_weights] = forward_model_batch(model, X_dl, mask_feat_dl);  % Y_pred:[B×H], feature_weights:[L×N×F×B]
% mse_loss = mean((Y_pred - Y_dl).^2, 'all');  % 主损失，避免 DataFormat 误用
% 
% % ====== 正则项（稳住时变特征重要性）======
% % 可调强度（建议起始：tv=1e-3, ent=5e-4；看曲线再微调）
% lambda_tv  = 2e-3;   % 时间平滑（相邻时间步差异惩罚）
% lambda_ent = 5e-4;   % 熵鼓励（分布更平滑，抗抖）
% 
% [L, N, F, B] = size(feature_weights);
% 
% % 把 [L×F×B] 的特征掩码扩到 [L×N×F×B]，仅在“有效特征”处计入正则
% mask4 = repmat(reshape(mask_feat_dl, [L 1 F B]), [1 N 1 1]);   % [L×N×F×B]
% 
% % --- 1) 时间平滑（TV/L2）---
% if L > 1
%     D     = feature_weights(2:end,:,:,:) - feature_weights(1:end-1,:,:,:);      % [L-1×N×F×B]
%     maskD = mask4(2:end,:,:,:) .* mask4(1:end-1,:,:,:);                         % 只对相邻都有效的点惩罚
%     tv    = sum((D.^2) .* maskD, 'all') / (sum(maskD,'all') + eps);             % 归一化的 L2 差分
% else
%     tv = dlarray(0,'like',mse_loss);
% end
% 
% % --- 2) 熵鼓励（归一化到 0~1）---
% lambda_tv  = single(1e-3);      % 你也可以继续用 2e-3
% loss = mse_loss + lambda_tv * tv;
% 
% % -------- 反向（包含特征注意力参数）--------
% paramsList = { model.Wq, model.Wk, model.W_in, model.W_gnn{:}, ...
%                model.W_tcn{:}, model.W_out, model.b_out, model.alpha, ...
%                model.Wq_f, model.Wk_f, model.tau_f };
% 
% [gradsList{1:numel(paramsList)}] = dlgradient(loss, paramsList{:});
% 
% % 打包为结构体，方便自定义 Adam 更新
% gradients = struct(); gidx = 1;
% gradients.Wq   = gradsList{gidx}; gidx = gidx + 1;
% gradients.Wk   = gradsList{gidx}; gidx = gidx + 1;
% gradients.W_in = gradsList{gidx}; gidx = gidx + 1;
% 
% gradients.W_gnn = cell(1, numel(model.W_gnn));
% for k = 1:numel(model.W_gnn)
%     gradients.W_gnn{k} = gradsList{gidx}; gidx = gidx + 1;
% end
% 
% gradients.W_tcn = cell(1, numel(model.W_tcn));
% for k = 1:numel(model.W_tcn)
%     gradients.W_tcn{k} = gradsList{gidx}; gidx = gidx + 1;
% end
% 
% gradients.W_out = gradsList{gidx}; gidx = gidx + 1;
% gradients.b_out = gradsList{gidx}; gidx = gidx + 1;
% gradients.alpha = gradsList{gidx}; gidx = gidx + 1;
% 
% gradients.Wq_f  = gradsList{gidx}; gidx = gidx + 1;
% gradients.Wk_f  = gradsList{gidx}; gidx = gidx + 1;
% gradients.tau_f = gradsList{gidx};
% end




% function [loss, gradients] = modelLossAndGradients(model, X_dl, mask_feat_dl, Y_dl)
% % X_dl:         [L×N×F×B]
% % mask_feat_dl: [L×F×B]  （时间×特征掩码）
% % Y_dl:         [B×H]
% 
% [Y_pred, feature_weights] = forward_model_batch(model, X_dl, mask_feat_dl);  % [B×H]
% loss = mean((Y_pred - Y_dl).^2, 'all');  % 避免 DataFormat 误用
% 
% % 需要反传的参数（包含特征注意力）
% paramsList = { model.Wq, model.Wk, model.W_in, model.W_gnn{:}, ...
%                model.W_tcn{:}, model.W_out, model.b_out, model.alpha, ...
%                model.Wq_f, model.Wk_f, model.tau_f };
% 
% [gradsList{1:numel(paramsList)}] = dlgradient(loss, paramsList{:});
% 
% % 打包为结构体，方便自定义 Adam 更新
% gradients = struct(); gidx = 1;
% gradients.Wq   = gradsList{gidx}; gidx = gidx + 1;
% gradients.Wk   = gradsList{gidx}; gidx = gidx + 1;
% gradients.W_in = gradsList{gidx}; gidx = gidx + 1;
% 
% gradients.W_gnn = cell(1, numel(model.W_gnn));
% for k = 1:numel(model.W_gnn)
%     gradients.W_gnn{k} = gradsList{gidx}; gidx = gidx + 1;
% end
% 
% gradients.W_tcn = cell(1, numel(model.W_tcn));
% for k = 1:numel(model.W_tcn)
%     gradients.W_tcn{k} = gradsList{gidx}; gidx = gidx + 1;
% end
% 
% gradients.W_out = gradsList{gidx}; gidx = gidx + 1;
% gradients.b_out = gradsList{gidx}; gidx = gidx + 1;
% gradients.alpha = gradsList{gidx}; gidx = gidx + 1;
% 
% gradients.Wq_f  = gradsList{gidx}; gidx = gidx + 1;
% gradients.Wk_f  = gradsList{gidx}; gidx = gidx + 1;
% gradients.tau_f = gradsList{gidx};
% end




% function [loss, gradients] = modelLossAndGradients(model, X_dl, mask_dl, Y_dl)
% % Compute forward loss and gradients for selected parameters
% %
% % X_dl: [L × N × F × B]
% % mask_dl: [L × N × B]
% % Y_dl: [B × H]   (只保留最后一个特征的目标)
% 
% Y_pred = forward_model_batch(model, X_dl, mask_dl); % B × H
% 
% loss = mse(Y_pred, Y_dl, 'DataFormat','BC');
% 
% % Collect parameters to compute gradients
% paramsList = { model.Wq, model.Wk, model.W_in, model.W_gnn{:}, ...
%                model.W_tcn{:}, model.W_out, model.b_out, model.alpha };
% 
% [gradsList{1:numel(paramsList)}] = dlgradient(loss, paramsList{:});
% 
% % Pack gradients into struct aligned with model fields
% gradients = struct();
% gidx = 1;
% gradients.Wq = gradsList{gidx}; gidx = gidx + 1;
% gradients.Wk = gradsList{gidx}; gidx = gidx + 1;
% gradients.W_in = gradsList{gidx}; gidx = gidx + 1;
% 
% % W_gnn
% gradients.W_gnn = cell(1, numel(model.W_gnn));
% for k = 1:numel(model.W_gnn)
%     gradients.W_gnn{k} = gradsList{gidx}; gidx = gidx + 1;
% end
% 
% % W_tcn
% gradients.W_tcn = cell(1, numel(model.W_tcn));
% for k = 1:numel(model.W_tcn)
%     gradients.W_tcn{k} = gradsList{gidx}; gidx = gidx + 1;
% end
% 
% gradients.W_out = gradsList{gidx}; gidx = gidx + 1;
% gradients.b_out = gradsList{gidx}; gidx = gidx + 1;
% gradients.alpha = gradsList{gidx};
% 
% end