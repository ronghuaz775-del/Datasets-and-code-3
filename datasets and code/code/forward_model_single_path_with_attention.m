function [pred_params, feature_weights] = forward_model_single_path_with_attention(L, X_dl, M_dl, params, s)
% 针对单通路（s），返回预测和特征注意力权重
% X_dl: [N,P,F,G,4]
% M_dl: [N,P,F,G]
% 返回:
%   pred_params: [N,K] (K=pred_grains)
%   feature_weights: [N,P,F]  每样本、每时间段、每特征的注意力权重

N = size(X_dl,1);
F = params.F_in;
H = params.H;
Fout = params.Fout;

xs = X_dl(:,:,:,:,s); % [N,P,F,G]
M  = M_dl;

[N,P,~,G] = size(xs);

% 粒子编码
x_flat = reshape(xs, [N*P*F*G, 1]);
h1 = relu(x_flat*L.enc_W1 + L.enc_b1);
h2 = h1*L.enc_W2 + L.enc_b2;
H_enc = reshape(h2, [N,P,F,G,H]); % [N,P,F,G,H]

% ====== 特征注意力机制 ======
% 对G维聚合（有效粒子的平均）
valid_mask = sum(M,4) > 0; % [N,P,F]
H_feat = zeros(N,P,F,H,'like',H_enc);
for n = 1:N
    for p = 1:P
        for f = 1:F
            mask = squeeze(M(n,p,f,:)); % [G,1]
            if any(mask)
                tmp = squeeze(H_enc(n,p,f,:,:)); % [G,H]
                H_feat(n,p,f,:) = sum(tmp .* mask,1) / (sum(mask)+1e-8); % [1,H]
            end
        end
    end
end

% ====== 新 attention 机制 ======
Wf = L.Wf; % [H,Hf]
bf = L.bf; % [1,Hf]
vf = L.vf; % [Hf,1]

H_feat_reshaped = reshape(H_feat, [], H); % [N*P*F, H]
temp = tanh(H_feat_reshaped * Wf + bf);   % [N*P*F, Hf]
score = temp * vf;                        % [N*P*F, 1]
score = reshape(score, N, P, F);

score(~valid_mask) = -1e9;
exp_score = exp(score - max(score,[],3));
feature_weights = exp_score ./ (sum(exp_score,3)+1e-8); % [N,P,F]% =================== 后续主干流程 ===================

% 融合
spatial_batch = repmat(reshape(L.spatial_embed,[1,1,F,G,H]), [N,P,1,1,1]);
Z_cat = cat(5, H_enc, spatial_batch); % [N,P,F,G,2H]
Z_fused = apply_linear_lastdim(Z_cat, L.fusion_W, L.fusion_b); % [N,P,F,Fout]

% Mask 聚合
if s == 4
    Z_node = masked_pool_fg(Z_fused, M, 'sum');
else
    Z_node = masked_pool_fg(Z_fused, M, 'mean');
end

% TCN
Z = Z_node;
for i = 1:length(params.tcn_dilations)
    W = L.(['tcn_W',num2str(i)]);
    b = L.(['tcn_b',num2str(i)]);
    Zx = permute(Z, [2,3,1]);
    Zx = dlconv(Zx, W, b, ...
            'Padding','same', ...
            'DilationFactor', params.tcn_dilations(i), ...
            'DataFormat','SCB');
    Zx = relu(Zx);
    Z  = permute(Zx, [3,1,2]);
end
Z_tcn = Z;

% 时间池化
[N_,P_,D] = size(Z_tcn);
Z_2D = reshape(Z_tcn, [N_*P_,D]);
score_time = tanh(Z_2D*L.time_attn_W + L.time_attn_b);
score_reshaped = reshape(score_time, [N_,P_]);
alpha = exp(score_reshaped - max(score_reshaped,[],2));
alpha = alpha ./ (sum(alpha,2)+1e-8);
alpha_2D = reshape(alpha, [N_*P_,1]);
Z_weighted = Z_2D .* alpha_2D;
Z_weighted = reshape(Z_weighted, [N_,P_,D]);
Z_pool = sum(Z_weighted,2);
Z_pool = squeeze(Z_pool); % [N,D]

% 预测头
h = relu(Z_pool*L.head_W1 + L.head_b1);
pred_raw = h*L.head_W2 + L.head_b2;
if s==4
    pred_params = log(1 + exp(pred_raw)) + params.min_len;
    pred_params = min(pred_params, params.max_len);
else
    pred_params = pred_raw;
end

end