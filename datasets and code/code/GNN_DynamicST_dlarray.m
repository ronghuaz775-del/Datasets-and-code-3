function [model, train_loss_hist, feat_weights_all, Y_pred_test] = GNN_DynamicST_dlarray(X_all, Y_all, masks, L, H, X1, m1)
% GNN_DynamicST_dlarray
%   GNN + 动态邻接矩阵 + TCN 实现的时空预测模型
%
% 输入:
%   X_all : [num_samples × L × N × F] double  （样本输入）
%   Y_all : [num_samples × H ] double      （样本目标）
%   masks : [num_samples × L × F] double      （掩码 0/1）
%   L, H  : 输入窗口长度、预测步长
%   X1,m1 : 测试数据（cell存储，每个时间步每个节点的特征和mask）
%
% 输出:
%   model              - 训练好的模型
%   train_loss_hist    - 每epoch的loss
%   feat_weights_train - 训练集特征时变重要性 [N × P × F]
%   Y_pred_test        - 测试集预测结果



%% ===== 尺寸检查 =====
[B, Lx, N, F] = size(X_all);
assert(Lx == size(masks,2), 'masks第二维应等于L');
assert(all(size(Y_all) == [B, size(Y_all,2)]), 'Y_all 需为 [B×H]');
H = size(Y_all,2); % 覆盖外部H

%% ===== 超参数 =====
num_epochs  = 50;
lr          = 1e-4;
batch_size  = 32;

%% ===== 静态邻接（基于节点相关性）=====
% 取样本维度上对L和F做均值，得到 [B×N]，再按列求相关得到 [N×N]
Xm = squeeze(mean(mean(X_all, 2), 4));  % [B×N]
A_init = abs(corr(Xm));
A_init(isnan(A_init)) = 0;
A_init = A_init ./ (sum(A_init,2) + eps);

%% ===== 初始化参数 =====
rng(0);
model = struct();
model.d_gnn   = 16;
model.d_tcn   = 16;
model.K_tcn   = 2;
model.Kernel  = 3;
model.dilations = [1,2];
model.K_gnn   = 1;

% 邻接融合
model.alpha   = dlarray(single(0.5));
model.A_static= dlarray(single(A_init));           % [N×N]

% 输入->GNN通道
model.W_in    = dlarray(single(randn(F, model.d_gnn) * 0.01));   % [F×d_g]
model.W_gnn   = { dlarray(single(randn(model.d_gnn, model.d_gnn) * 0.01)) };

% TCN
model.W_tcn   = cell(model.K_tcn,1);
for k = 1:model.K_tcn
    model.W_tcn{k} = dlarray(single(randn(model.Kernel, model.d_gnn, model.d_tcn) * 0.01)); % [K×d_g×d_t]
end

% 输出层（目标节点 -> 预测H步）
model.W_out   = dlarray(single(randn(model.d_tcn, H) * 0.01));
model.b_out   = dlarray(single(zeros(1,H,'single')));

% 动态邻接的Q/K（基于节点表示）
model.Wq      = dlarray(single(randn(F, model.d_gnn) * 0.01));
model.Wk      = dlarray(single(randn(F, model.d_gnn) * 0.01));

% ===== 特征注意力（NEW，学习“时变特征重要性”）=====
model.d_f     = 16;
model.tau_f   = dlarray(single(0.7));         % 温度，<1尖锐，>1平滑
model.Wq_f    = dlarray(single(randn(F, model.d_f) * 0.05));   % [F×d_f]
model.Wk_f    = dlarray(single(randn(F, model.d_f) * 0.05));   % [F×d_f]

%% 数据标准化处理
% X_all: [B×L×N×F], masks: [B×L×F] -> 扩到 [B×L×N×F] 做掩码
M4 = repmat(permute(single(masks), [1 2 4 3]), [1 1 N 1]);   % [B×L×N×F]
numX = sum(X_all .* M4, [1 2 3]);                            % [1×1×1×F]
denX = sum(M4,            [1 2 3]);                          % [1×1×1×F]
X_mu = numX ./ max(denX, 1);                                 % [1×1×1×F]
X_sig= sqrt( sum(((X_all - X_mu).*M4).^2, [1 2 3]) ./ max(denX,1) );   % [1×1×1×F]
X_sig = max(X_sig, 1e-6);                                    % 防0

X_all = (X_all - X_mu) ./ X_sig;

% 目标标准化（如果你的评估要回到原尺度，后面再反标准化）
y_mu = mean(Y_all(:));
y_sig= std(Y_all(:)) + 1e-6;
Y_all = (Y_all - y_mu) / y_sig;

% 存到 model 里，测试时复用
model.X_mu  = dlarray(single(squeeze(X_mu)));   % [1×1×1×F]
model.X_sig = dlarray(single(squeeze(X_sig)));
model.y_mu  = single(y_mu);
model.y_sig = single(y_sig);


%% ===== 训练 =====
learnables = {'Wq','Wk','W_in','W_gnn','W_tcn','W_out','b_out','alpha', ...
              'Wq_f','Wk_f','tau_f'};
adamState = struct();
num_iters = ceil(B / batch_size);
train_loss_hist = zeros(num_epochs,1);
globalIter = 0;

for epoch = 1:num_epochs
    order = 1:B; % 需要打乱可改为 randperm(B)
    epoch_loss = 0;

    for it = 1:num_iters
        batch_idx  = order((it-1)*batch_size + 1 : min(it*batch_size, B));
        Bb = numel(batch_idx);

        X_batch    = single(X_all(batch_idx,:,:,:)); % [Bb×L×N×F]
        M_batch    = single(masks(batch_idx,:,:));    % [Bb×L×F]
        Y_batch    = single(Y_all(batch_idx,:));      % [Bb×H]

        % 转 dlarray 并排列维度
        X_dl = dlarray(permute(X_batch,[2 3 4 1]));   % [L×N×F×B]
        M_dl = dlarray(permute(M_batch,[2 3 1]));     % [L×F×B]   ★按特征的掩码
        Y_dl = dlarray(Y_batch);                      % [B×H]

        % 前向+反传
        globalIter = globalIter + 1;
        [loss, gradients] = dlfeval(@modelLossAndGradients, model, X_dl, M_dl, Y_dl);

        [model, adamState] = adamUpdateModel(model, gradients, learnables, adamState, globalIter, lr);
        epoch_loss = epoch_loss + double(gather(extractdata(loss)));
    end

    train_loss_hist(epoch) = epoch_loss / num_iters;
    fprintf('Epoch %d/%d  Loss=%.6f\n', epoch, num_epochs, train_loss_hist(epoch));
end

%% ===== 导出训练集“时变特征重要性” =====
fprintf('训练完成，汇总特征重要性...\n');
X_all_dl   = dlarray(permute(single(X_all), [2 3 4 1]));   % [L×N×F×B]
M_all_dl   = dlarray(permute(single(masks),  [2 3 1]));    % [L×F×B]
[~, feat_weights_all] = predict_GNN(model, X_all_dl, M_all_dl);  % [L×N×F×B]

% [Lt, Nn, Ff, Bb] = size(feat_weights_all); %#ok<NASGU,ASGLU>
% feat_weights_train = reshape(permute(feat_weights_all,[2 1 3 4]), [N, Lt*Bb, F]);




%% ===== 测试预测 =====
X_test_seq = zeros(1,Lx,N,F,'single');
mask_test  = zeros(1,Lx,F,'single');

for t = 1:Lx
    for n = 1:N
        x_tmp = X1{end-Lx+t, n};
        if isrow(x_tmp), x_tmp = x_tmp'; end
        X_test_seq(1,t,n,:) = x_tmp;
    end
    m_tmp = m1{end-Lx+t, n};
    mask_test(1,t,:) = m_tmp;  % 保持 [1,L,N]
end

% 标准化测试输入
X_test_seq = (X_test_seq - gather(extractdata(reshape(model.X_mu,[1 1 1 F])))) ./ ...
             max(gather(extractdata(reshape(model.X_sig,[1 1 1 F]))), 1e-6);

X_test = dlarray(permute(X_test_seq,[2 3 4 1])); % [L×N×F×1]
mask_test1 = dlarray(permute(mask_test,[2 3 1])); % [L×F×1]  <-- 注意维度

[Y_pred_test, ~] = predict_GNN(model, X_test, mask_test1);

% 反标准化到原尺度
Y_pred_test = gather(Y_pred_test);  % 这里已经是 numeric，无需 extractdata

% 如果你在训练阶段对 Y 做过标准化并在 model 里存了统计量，则在这里反标准化；
% 否则就不要乘加，这两行会报未定义字段。
if isfield(model,'y_mu') && isfield(model,'y_sig')
    Y_pred_test = Y_pred_test * model.y_sig + model.y_mu;
end
end




% function [model, train_loss_hist, Y_pred_test] = GNN_DynamicST_dlarray(X_all, Y_all, masks, L, H, X1, m1)
% % GNN_DynamicST_dlarray
% %   GNN + 动态邻接矩阵 + TCN 实现的时空预测模型
% %
% % 输入:
% %   X_all : [num_samples × L × N × F] double  （样本输入）
% %   Y_all : [num_samples × H ] double      （样本目标）
% %   masks : [num_samples × L × F] double      （掩码 0/1）
% %   L, H  : 输入窗口长度、预测步长
% %   X1,m1 : 测试数据（cell存储，每个时间步每个节点的特征和mask）
% %
% % 输出:
% %   model              - 训练好的模型
% %   train_loss_hist    - 每epoch的loss
% %   feat_weights_train - 训练集特征时变重要性 [N × P × F]
% %   Y_pred_test        - 测试集预测结果
% 
% 
% 
% %% ===== 尺寸检查 =====
% [B, Lx, N, F] = size(X_all);
% assert(Lx == size(masks,2), 'masks第二维应等于L');
% assert(all(size(Y_all) == [B, size(Y_all,2)]), 'Y_all 需为 [B×H]');
% H = size(Y_all,2); % 覆盖外部H
% 
% %% ===== 超参数 =====
% num_epochs  = 30;
% lr          = 1e-4;
% batch_size  = 32;
% 
% %% ===== 静态邻接（基于节点相关性）=====
% % 取样本维度上对L和F做均值，得到 [B×N]，再按列求相关得到 [N×N]
% Xm = squeeze(mean(mean(X_all, 2), 4));  % [B×N]
% A_init = abs(corr(Xm));
% A_init(isnan(A_init)) = 0;
% A_init = A_init ./ (sum(A_init,2) + eps);
% 
% %% ===== 初始化参数 =====
% rng(0);
% model = struct();
% model.d_gnn   = 16;
% model.d_tcn   = 16;
% model.K_tcn   = 2;
% model.Kernel  = 3;
% model.dilations = [1,2];
% model.K_gnn   = 1;
% 
% % 邻接融合
% model.alpha   = dlarray(single(0.5));
% model.A_static= dlarray(single(A_init));           % [N×N]
% 
% % 输入->GNN通道
% model.W_in    = dlarray(single(randn(F, model.d_gnn) * 1));   % [F×d_g]
% model.W_gnn   = { dlarray(single(randn(model.d_gnn, model.d_gnn) * 1)) };
% 
% % TCN
% model.W_tcn   = cell(model.K_tcn,1);
% for k = 1:model.K_tcn
%     model.W_tcn{k} = dlarray(single(randn(model.Kernel, model.d_gnn, model.d_tcn) * 1)); % [K×d_g×d_t]
% end
% 
% % 输出层（目标节点 -> 预测H步）
% model.W_out   = dlarray(single(randn(model.d_tcn, H) * 1));
% model.b_out   = dlarray(single(zeros(1,H,'single')));
% 
% % 动态邻接的Q/K（基于节点表示）
% model.Wq      = dlarray(single(randn(F, model.d_gnn) * 1));
% model.Wk      = dlarray(single(randn(F, model.d_gnn) * 1));
% 
% % ===== 特征注意力（NEW，学习“时变特征重要性”）=====
% model.d_f     = 16;
% model.tau_f   = dlarray(single(1.0));         % 温度，<1尖锐，>1平滑
% model.Wq_f    = dlarray(single(randn(F, model.d_f) * 1));   % [F×d_f]
% model.Wk_f    = dlarray(single(randn(F, model.d_f) * 1));   % [F×d_f]
% 
% %% ===== 训练 =====
% learnables = {'Wq','Wk','W_in','W_gnn','W_tcn','W_out','b_out','alpha', ...
%               'Wq_f','Wk_f','tau_f'};
% adamState = struct();
% num_iters = ceil(B / batch_size);
% train_loss_hist = zeros(num_epochs,1);
% globalIter = 0;
% 
% for epoch = 1:num_epochs
%     order = 1:B; % 需要打乱可改为 randperm(B)
%     epoch_loss = 0;
% 
%     for it = 1:num_iters
%         batch_idx  = order((it-1)*batch_size + 1 : min(it*batch_size, B));
%         Bb = numel(batch_idx);
% 
%         X_batch    = single(X_all(batch_idx,:,:,:)); % [Bb×L×N×F]
%         M_batch    = single(masks(batch_idx,:,:));    % [Bb×L×F]
%         Y_batch    = single(Y_all(batch_idx,:));      % [Bb×H]
% 
%         % 转 dlarray 并排列维度
%         X_dl = dlarray(permute(X_batch,[2 3 4 1]));   % [L×N×F×B]
%         M_dl = dlarray(permute(M_batch,[2 3 1]));     % [L×F×B]   ★按特征的掩码
%         Y_dl = dlarray(Y_batch);                      % [B×H]
% 
%         % 前向+反传
%         globalIter = globalIter + 1;
%         [loss, gradients] = dlfeval(@modelLossAndGradients, model, X_dl, M_dl, Y_dl);
% 
%         [model, adamState] = adamUpdateModel(model, gradients, learnables, adamState, globalIter, lr);
%         epoch_loss = epoch_loss + double(gather(extractdata(loss)));
%     end
% 
%     train_loss_hist(epoch) = epoch_loss / num_iters;
%     fprintf('Epoch %d/%d  Loss=%.6f\n', epoch, num_epochs, train_loss_hist(epoch));
% end
% 
% %% ===== 测试预测 =====
% X_test_seq = zeros(1,Lx,N,F,'single');
% mask_test  = zeros(1,Lx,F,'single');
% 
% for t = 1:Lx
%     for n = 1:N
%         x_tmp = X1{end-Lx+t, n};
%         if isrow(x_tmp), x_tmp = x_tmp'; end
%         X_test_seq(1,t,n,:) = x_tmp;
%     end
%     m_tmp = m1{end-Lx+t, n};
%     mask_test(1,t,:) = m_tmp;  % 保持 [1,L,N]
% end
% 
% X_test = dlarray(permute(X_test_seq,[2 3 4 1])); % [L×N×F×1]
% mask_test1 = dlarray(permute(mask_test,[2 3 1])); % [L×N×1]
% 
% [Y_pred_test, ~] = predict_GNN(model, X_test, mask_test1);
% 
% end

% function [Y_pred_test,feat_weights_train] = GNN_DynamicST_dlarray(X_all, Y_all, masks, L, H,X1,m1)
% % GNN_DynamicST_dlarray
% %   GNN + 动态邻接矩阵 + TCN 实现的时空预测模型
% %
% % 输入:
% %   X_all : [num_samples × L × N × F] double  （样本输入）
% %   Y_all : [num_samples × H × N] double      （样本目标）
% %   masks : [num_samples × L × N] double      （掩码 0/1，标记是否有效）
% %   L, H : 输入窗口长度、预测步长
% %   num_epochs, lr, batch_size : 训练超参
% %
% % 输出:
% %   model : 训练后模型 (权重均为 dlarray)
% %   train_loss_hist : 每 epoch 的 MSE loss
% 
% % if nargin < 8, batch_size = 8; end
% 
% num_epochs=50;
% lr=1e-4;
% batch_size=32;
% 
% 
% [num_samples, ~, N, F] = size(X_all);
% 
% %% ===== 静态邻接矩阵 A_static (基于皮尔逊相关系数) =====
% X_mean = squeeze(mean(X_all,2));  % [num_samples × N × F]去掉第二个维度的影响
% X_mean = squeeze(mean(X_mean,3)); % [num_samples × N]
% A_init = abs(corr(X_mean));
% A_init(isnan(A_init)) = 0;
% A_init = A_init ./ (sum(A_init,2) + eps);  % 行归一化
% 
% %% ===== 超参数 =====
% model.d_gnn = 16;       % GNN 隐藏维度
% model.d_tcn = 16;       % TCN 输出维度
% model.K_tcn = 2;        % TCN 层数
% model.Kernel = 3;       % 卷积核大小
% model.dilations = [1,2];% 每层扩张率
% model.alpha_init = 0.5; % 静态/动态图融合权重
% 
% %% ===== 初始化模型参数 =====
% d_gnn=model.d_gnn ;
% d_tcn=model.d_tcn;
% K_tcn=model.K_tcn;
% Kernel=model.Kernel;
% dilations=model.dilations;
% alpha_init=model.alpha_init;
% 
% 
% rng(0);
% model.Wq = dlarray(single(randn(F, d_gnn) * 0.01));
% model.Wk = dlarray(single(randn(F, d_gnn) * 0.01));
% model.alpha = dlarray(single(alpha_init));
% model.A_static = dlarray(single(A_init)); % [N×N]
% 
% model.W_in = dlarray(single(randn(F, d_gnn) * 0.01));
% model.W_gnn = { dlarray(single(randn(d_gnn, d_gnn) * 0.01)) };
% model.K_gnn = 1;
% 
% % TCN 权重
% model.W_tcn = cell(K_tcn,1);
% for k = 1:K_tcn
%     model.W_tcn{k} = dlarray(single(randn(Kernel, d_gnn, d_tcn) * 0.01));
% end
% 
% model.W_out = dlarray(single(randn(d_tcn, H) * 0.01));
% model.b_out = dlarray(single(zeros(1,H)));
% 
% %% 训练准备
% % num_epochs=50;
% adamState = struct();
% num_iters = ceil(num_samples / batch_size);
% train_loss_hist = zeros(num_epochs,1);
% globalIter = 0;
% 
% for epoch = 1:num_epochs%对每一个批次
%     idx =1:num_samples;%对每一个样本
%     epoch_loss = 0;
%     for it = 1:num_iters
%         batch_idx = idx((it-1)*batch_size + 1 : min(it*batch_size, num_samples));
%         B = numel(batch_idx);
% 
%         % ===== 构造 batch =====
%         X_batch = single(X_all(batch_idx,:,:,:));  % [B × L × N × F]
%         mask_batch = single(masks(batch_idx,:,:)); % [B × L × N]
%         Y_batch = single(Y_all(batch_idx,:));    % [B × H × N]
% 
%         % 转 dlarray (permute 到 [L × N × F × B])
%         X_dl = dlarray(permute(X_batch,[2 3 4 1]));
%         mask_dl = dlarray(permute(mask_batch,[2 3 1]));
%         Y_dl = dlarray(Y_batch);
% 
%         % 前向 + 梯度
%         globalIter = globalIter + 1;
%         [loss, gradients] = dlfeval(@modelLossAndGradients, model, X_dl, mask_dl, Y_dl);
% 
%         % Adam 更新
%         learnables = {'Wq','Wk','W_in','W_gnn','W_tcn','W_out','b_out','alpha'};
%         [model, adamState] = adamUpdateModel(model, gradients, learnables, adamState, globalIter, lr);
%         epoch_loss = epoch_loss + double(gather(extractdata(loss)));
%     end
% 
%     train_loss_hist(epoch) = epoch_loss / num_iters;
%     fprintf('Epoch %d/%d  Loss=%.6f\n', epoch, num_epochs, train_loss_hist(epoch));
% end
% 
%  % 使用 predict_GNN (改造后的版本，能返回特征权重)
%     [~, feat_weights_all] = predict_GNN(model, X_dl,mask_dl);
% 
%     [L,N,F,B] = size(feat_weights_all);
%     P = L*B;  % 时间段数
%     feat_weights_train = reshape(permute(feat_weights_all,[2 1 3 4]), [N, P, F]);
% 
%     fprintf('特征时变重要性矩阵维度: %s\n', mat2str(size(feat_weights_train)));
% 
%     % feat_weights_train: [N × P × F]
%     fprintf('特征时变重要性矩阵维度: %s\n', mat2str(size(feat_weights_train)));
% 
% 
% % 构造测试数据
% for t = 1:L
%     for n = 1:N %对每个传感器
%         x_tmp = X1{end-L+t, n};   % [F] or [1×F]
%         if isrow(x_tmp)
%             x_tmp = x_tmp';        % 列向量
%         end
%         X_test_seq(1,t,n,:) = x_tmp;    % [L×N×F]
%         m_tmp = m1{end-L+t, n};   % [1] or [L×1]
%         if isrow(m_tmp)
%             m_tmp = m_tmp';        % 列向量
%         end
%         mask_test(1,t,:) = m_tmp; % 仅取当前时间步的mask（如全局mask则取第1个）
%     end
% end
% X_test = dlarray(permute(X_test_seq,[2 3 4 1]));
% mask_test1 = dlarray(permute(mask_test,[2 3 1]));
% 
% % 使用训练好的模型预测
% [Y_pred_test,~] = predict_GNN(model, X_test, mask_test1);
% end


% function [model, train_loss_hist] = GNN_DynamicST_dlarray(X_all, Y_all, masks, L, H, num_epochs, lr)
% % % 输入:
% %   X_all : [num_samples × N] cell，每个 cell 里是 [L × F] 的填充向量
% %   Y_all : [num_samples × 1] double
% %   masks : [num_samples × N] cell，每个 cell 里是 [L × 1] mask 向量
% %   L     : 输入序列长度
% %   H     : 预测步长
% % 输出:
% %   model : 训练好的参数
% %   train_loss_hist : 每个 epoch 的训练 loss
% 
% num_samples = size(X_all,1);%样本数量
% N = size(X_all,2);
% F = size(X_all{1,1},2);
% 
% % ----------------- 初始化图结构 -----------------
% % 用所有样本第一个时间步近似构造相似度矩阵
% X_static = zeros(num_samples, N);
% for i = 1:num_samples
%     for n = 1:N
%         x_tmp = X_all{i,n};
%         if ~isempty(x_tmp)
%             X_static(i,n) = mean(x_tmp(:)); % 简单取均值特征
%         end
%     end
% end
% A_init = abs(corr(X_static)); % [N×N]
% 
% % ----------------- 超参数 -----------------
% d_gnn = 8; d_tcn = 8; K_gnn = 2; K_tcn = 2; Kernel = 3;
% dilations = [1,2];
% 
% % ----------------- 参数初始化 -----------------
% model.Wq = randn(F, d_gnn) * 0.01;
% model.Wk = randn(F, d_gnn) * 0.01;
% model.alpha = 0.5;
% model.A_static = A_init;
% model.W_gnn = randn(F+d_gnn, d_gnn, K_gnn) * 0.01;
% model.W_tcn = cell(K_tcn,1);
% for k = 1:K_tcn
%     model.W_tcn{k} = randn(Kernel, d_gnn, d_tcn) * 0.01;
% end
% model.W_out = randn(d_tcn, H) * 0.01;
% model.b_out = zeros(1,H);
% 
% model.d_gnn = d_gnn;
% model.d_tcn = d_tcn;
% model.K_gnn = K_gnn;
% model.K_tcn = K_tcn;
% model.Kernel = Kernel;
% model.dilations = dilations;
% 
% % ----------------- 训练循环 -----------------
% train_loss_hist = zeros(num_epochs,1);
% for epoch = 1:num_epochs
%     epoch_loss = 0;
%     for i = 1:num_samples
%         % -------- 拼装输入 --------
%         X_sample = zeros(L, N, F);
%         mask_sample = zeros(L,1);
%         for n = 1:N
%             X_sample(:,n,:) = X_all{i,n};   % [L×F]
%             m_tmp = masks{i,n};            % [L×1]
%             mask_sample = mask_sample | m_tmp; % 只要有一个节点有效，就认为该时间步有效
%         end
%         Y_true = Y_all(i,:); % [1×H]
% 
%         % -------- 前向 --------
%         [Y_pred, cache] = forward_gnn_st_masked(X_sample, mask_sample, model);
% 
%         % -------- 损失 --------
%         loss = mean((Y_pred(:) - Y_true(:)).^2);
%         epoch_loss = epoch_loss + loss;
% 
%         % -------- 数值梯度 --------
%         grads = numerical_gradient(@(params) forward_loss_masked(X_sample, Y_true, mask_sample, params), model);
% 
%         % -------- 参数更新 --------
%         fields = fieldnames(model);
%         for f = 1:numel(fields)
%             param = model.(fields{f});
%             grad = grads.(fields{f});
%             if iscell(param)
%                 for k = 1:numel(param)
%                     model.(fields{f}){k} = param{k} - lr * grad{k};
%                 end
%             elseif isnumeric(param)
%                 model.(fields{f}) = param - lr * grad;
%             end
%         end
%     end
%     train_loss_hist(epoch) = epoch_loss / num_samples;
%     fprintf('Epoch %d, Loss: %.6f\n', epoch, train_loss_hist(epoch));
% end
% % end