function [Yhat_series, model, start_idx, Yhat_windows, Y_next] = ...
    fit_predict_gnn_tcn_fulltrain_TN(XTN, L, H, varargin)
% XTN : [T×N] （默认最后一列为目标）
% L,H : 输入窗口、预测步长
% 可选: 'TargetNode', N

% ---------- 解析参数 ----------
p = inputParser;
[T, N] = size(XTN);
addParameter(p,'TargetNode', N, @(x)isscalar(x)&&x>=1&&x<=N);
parse(p, varargin{:});
tgtN = p.Results.TargetNode;

% ---------- 构造滑窗样本（F=1；mask 全 1） ----------
num_samples = T - L - H + 1;
assert(num_samples >= 1, '样本数不足：请减小 L 或 H。');

X_all    = zeros(num_samples, L, N, 1, 'single');   % [B×L×N×F]
Y_all    = zeros(num_samples, H,     'single');     % [B×H]
mask_all = ones( num_samples, L, 1,  'single');     % [B×L×F]
start_idx = (L : L + num_samples - 1).';

for i = 1:num_samples
    Xi = XTN(i:i+L-1, :);                     % [L×N]
    X_all(i,:,:,1) = single(Xi);
    Y_all(i,:)     = single(XTN(i+L:i+L+H-1, tgtN)).';
end

% ---------- 组网/初始化 ----------
model = struct();
model.d_gnn    = 16;
model.d_tcn    = 16;
model.K_tcn    = 2;
model.Kernel   = 3;
model.dilations= [1,2];
model.K_gnn    = 1;
model.target_node = tgtN;      % << 目标节点
model.use_feat_att = false;    % << F=1 时建议关闭

% 静态邻接
Xm     = squeeze(mean(mean(X_all,2),4));      % [B×N]
A_init = abs(corr(Xm)); A_init(isnan(A_init)) = 0;
A_init = A_init ./ (sum(A_init,2)+eps);

F = 1; rng(0);
model.alpha    = dlarray(single(0.5));
model.A_static = dlarray(single(A_init));
model.W_in     = dlarray(single(randn(F, model.d_gnn)*0.01));
model.W_gnn    = { dlarray(single(randn(model.d_gnn, model.d_gnn)*0.01)) };
model.W_tcn    = cell(model.K_tcn,1);
for k=1:model.K_tcn
    model.W_tcn{k} = dlarray(single(randn(model.Kernel, model.d_gnn, model.d_tcn)*0.01));
end
model.W_out    = dlarray(single(randn(model.d_tcn, H)*0.01));
model.b_out    = dlarray(single(zeros(1,H,'single')));
model.Wq       = dlarray(single(randn(F, model.d_gnn)*0.01));
model.Wk       = dlarray(single(randn(F, model.d_gnn)*0.01));

% 若未来要开特征注意力（F>1）再用到
model.d_f   = 16;
model.tau_f = dlarray(single(0.7));
model.Wq_f  = dlarray(single(randn(F, model.d_f)*0.05));
model.Wk_f  = dlarray(single(randn(F, model.d_f)*0.05));

% ---------- 训练尺度标准化 ----------
M4   = ones(size(X_all), 'single');
numX = sum(X_all .* M4, [1 2 3]);
denX = sum(M4,            [1 2 3]);
X_mu = numX ./ max(denX,1);                                        % [1×1×1×F]
X_sd = sqrt( sum(((X_all - X_mu).*M4).^2, [1 2 3]) ./ max(denX,1) );
X_sd = max(X_sd, 1e-6);

X_all = (X_all - X_mu) ./ X_sd;

y_mu = mean(Y_all(:)); y_sd = std(Y_all(:)) + 1e-6;
Y_all = (Y_all - y_mu) / y_sd;

model.X_mu = dlarray(single(X_mu)); % [1×1×1×F]
model.X_sig= dlarray(single(X_sd));
model.y_mu = single(y_mu);
model.y_sig= single(y_sd);

% ---------- 训练 ----------
num_epochs = 50; lr = 1e-4; batch_size = 32;
learnables = {'Wq','Wk','W_in','W_gnn','W_tcn','W_out','b_out','alpha', ...
              'Wq_f','Wk_f','tau_f'};
adamState = struct();
B = num_samples; num_iters = ceil(B/batch_size); globalIter=0;

for ep = 1:num_epochs
    order = 1:B; epoch_loss = 0;
    for it = 1:num_iters
        idx = order((it-1)*batch_size+1 : min(it*batch_size,B));
        Xb  = single(X_all(idx,:,:,:));    % [Bb×L×N×1]
        Mb  = single(mask_all(idx,:,:));   % [Bb×L×1]
        Yb  = single(Y_all(idx,:));        % [Bb×H]

        X_dl = dlarray(permute(Xb,[2 3 4 1]));   % [L×N×F×B]
        M_dl = dlarray(permute(Mb,[2 3 1]));     % [L×F×B]
        Y_dl = dlarray(Yb);                      % [B×H]

        globalIter = globalIter + 1;
        [loss, grads] = dlfeval(@modelLossAndGradients1, model, X_dl, M_dl, Y_dl);
        [model, adamState] = adamUpdateModel(model, grads, learnables, adamState, globalIter, lr);
        epoch_loss = epoch_loss + double(gather(extractdata(loss)));
    end
    fprintf('Epoch %d/%d  Loss=%.6f\n', ep, num_epochs, epoch_loss/num_iters);
end

% ---------- 训练窗预测 -> 折回 ----------
X_all_dl = dlarray(permute(single(X_all), [2 3 4 1]));   % [L×N×F×B]
M_all_dl = dlarray(permute(single(mask_all), [2 3 1]));  % [L×F×B]
Yhat_windows = predict_GNN1(model, X_all_dl, M_all_dl);
Yhat_windows = Yhat_windows * model.y_sig + model.y_mu;   % 反标

Yhat_series = nan(T,1,'single');
sumv = zeros(T,1,'single'); cntv = zeros(T,1,'single');
for b = 1:num_samples
    for h = 1:H
        tau = start_idx(b) + h;
        if tau>=1 && tau<=T
            sumv(tau) = sumv(tau) + Yhat_windows(b,h);
            cntv(tau) = cntv(tau) + 1;
        end
    end
end
nz = cntv>0;
Yhat_series(nz) = sumv(nz) ./ cntv(nz);

% ---------- “最后一个输入窗”外推未来 H 步 ----------
X_last_seq = single(reshape(XTN(end-L+1:end, :), [1, L, N, 1])); % [1×L×N×1]
mask_last  = ones(1, L, 1, 'single');                             % [1×L×1]

muX  = single(gather(extractdata(model.X_mu)));
sdX  = single(gather(extractdata(model.X_sig)));
X_last_seq = (X_last_seq - muX) ./ max(sdX, 1e-6);

X_test = dlarray(permute(X_last_seq,[2 3 4 1]));  % [L×N×F×1]
M_test = dlarray(permute(mask_last,  [2 3 1]));   % [L×F×1]
Y_next = predict_GNN1(model, X_test, M_test);
Y_next = Y_next * model.y_sig + model.y_mu;       % [1×H]
end