function learnables = initialize_parameters_single_path(params, s)
% 仅初始化第s条通路的全部参数（完全独立，不共享）
H = params.H;
F = params.F_in;
Fout = params.Fout;
K = params.pred_grains;
G = params.G;
d = 64;

learnables = struct();

if ~isfield(params, 'Hf')
    params.Hf = 8; % attention隐层，默认8
end
Hf = params.Hf;

% 两层粒编码器
if s == 4 % 长度通路
    learnables.enc_W1 = dlarray(0.1 * randn(1, d, 'single'));
    learnables.enc_b1 = dlarray(ones(1,d,'single')*0.1);
    learnables.enc_W2 = dlarray(0.1 * randn(d, H, 'single'));
    learnables.enc_b2 = dlarray(ones(1,H,'single')*0.1);
else
    learnables.enc_W1 = dlarray(randn(1, d, 'single') * sqrt(2.0));
    learnables.enc_b1 = dlarray(zeros(1,d,'single'));
    learnables.enc_W2 = dlarray(randn(d, H, 'single') * sqrt(2.0/d));
    learnables.enc_b2 = dlarray(zeros(1,H,'single'));
end

% 投影层
learnables.proj_W = dlarray(randn(H,H,'single') * sqrt(2.0/H));
learnables.proj_b = dlarray(zeros(1,H,'single'));

% 融合
learnables.spatial_embed = dlarray(0.01*randn(F,G,H,'single'));
learnables.fusion_W = dlarray(randn(2*H,Fout,'single') * sqrt(2.0/(2*H)));
learnables.fusion_b = dlarray(zeros(1,Fout,'single'));

% TCN
for i = 1:length(params.tcn_dilations)
    learnables.(['tcn_W',num2str(i)]) = dlarray(0.02*randn(params.tcn_kernel,Fout,Fout,'single'));
    learnables.(['tcn_b',num2str(i)]) = dlarray(zeros(1,1,Fout,'single'));
end

% 预测头
learnables.head_W1 = dlarray(randn(Fout,64,'single') * sqrt(2.0/Fout));
learnables.head_b1 = dlarray(zeros(1,64,'single'));
learnables.head_W2 = dlarray(randn(64,K,'single') * sqrt(2.0/64));
learnables.head_b2 = dlarray(zeros(1,K,'single'));

% 时间注意力池化参数
learnables.time_attn_W = dlarray(randn(Fout,1,'single') * sqrt(2.0/Fout));
learnables.time_attn_b = dlarray(zeros(1,1,'single'));

% === 新增：特征注意力参数 ===
learnables.Wf = dlarray(randn(H, Hf, 'single') * sqrt(2.0/H));    % [H,Hf]
learnables.bf = dlarray(zeros(1, Hf, 'single'));                  % [1,Hf]
learnables.vf = dlarray(randn(Hf, 1, 'single') * sqrt(2.0/Hf));   % [Hf,1]
end