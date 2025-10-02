tic
clc;
clear all;
close all;
% load('C:\Users\dell\Desktop\数据集最终\PEMS07.mat')
% data=data(1:8224,:,1);
Data=readmatrix('C:\Users\dell\Desktop\第三篇数据集\PEMSO7.xlsx')
%如果是多个特征，就进行平铺
% Data_perm = permute(Data, [1, 3, 2]);  % [6992 × 3 × 20]

% % Step 2: 调整特征顺序 → [速度(2), 占有率(3), 流量(1)]8224
% Data_reordered = Data_perm(:, [2, 3, 1], :);  % [6992 × 3 × 20]

% Step 3: reshape → [6992 × (20×3)]，按 sensor 维度展开
% Input = reshape(Data, 6992, 20 * 3);  % [6992 × 60]\
%% 划分数据集
train_ratio=0.9;
train_num=round(size(Data,1)*train_ratio);
Input=Data(1:train_num,:);
test_data=Data(train_num+1:end,:);
%% 特征重要时变性转折点识别
%步骤一：分割-造粒（相当于对于每个特征来说，我都要调整L1的参数）
%步骤二：分段
%步骤三：调整粒度结构
%步骤四:基于预测模型生成特征重要性排名
%步骤五：基于特征重要时变转折点进行分段

y_target=Data(:,end);
%趋势拐点提取及造粒
for i=1:size(Input,2)
    x=Input(:,i);
    total_trend{i}=total(x);
    [PL{i},result{i}]=piece(total_trend{i});%趋势提取-分段线性表示
    x=[];
end

%多线性趋势模糊信息粒
grainCell=PL;
MG=multi_graular(grainCell);
mG=MG(:,1:end-1);

%提取目标变量的数值序列
for i=1:size(MG,1)
    idx=1:MG{i,end}(end);
    M_target{i}=y_target(idx);
    y_target(idx)=[];
end

per=cell(1,size(mG,2));%
iinput=Input(:,1:end-1);
%对齐（特征间）
for i=1:size(mG,1)
    for j=1:size(mG,2)
        NU(j)=size(mG{i,j},1);
    end
    for j=1:size(mG,2)
        s=sum(MG{i,end}(:,end));
        per{j}=iinput(1:s,j);
    end
    iinput(1:sum(MG{i,end}(:,end)),:)=[];
    if sum(NU)>size(mG,2)*min(NU) %进行下列的对齐
     b=find(NU==max(NU));
    GG(i,:)=align(mG(i,:),b,per);
    else 
        GG(i,:)=mG(i,:) ;
    end
    per(:)=[];
end

INput=[GG MG(:,end)];

%输入数据处理%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%若效果不好调粒
slope=[];interce=[];devia=[];len=[];
for i=1:size(GG,2)
   s=[];in=[];de=[];l=[];
    for j=1:size(GG,1)
        s=[s;GG{j,i}(:,1)];
        in=[in;GG{j,i}(:,2)];
        de=[de;GG{j,i}(:,3)];
        l=[l;GG{j,i}(:,4)];
    end
    slope=[slope s];
    interce=[interce in];
    devia=[devia de];
    len=[len l];
end%平铺版本

for i=1:size(GG,1)
    for j=1:size(GG,2)
          GS{i,j}=GG{i,j}(:,1);
          GI{i,j}=GG{i,j}(:,2);
          GD{i,j}=GG{i,j}(:,3);
          GL{i,j}=GG{i,j}(:,4);
    end
end%保留结构版本

%标记有效粒
for i=1:size(INput,1), numG(i)=size(INput{i,1},1); end
l=max(numG);
L=max(numG)*14;
H=90;
% for i=1:4
%     [X_slope,M_slope]=mask(GS,l);
%     [X_inter,M_inter]=mask(GI,l);
%     [X_var,M_var]=mask(GD,l);
%     [X_len,M_len]=mask(GL,l);
% end
for i=1:4
    [Xg{1},Mg{1}]=mask(GS,l);
    [Xg{2},Mg{2}]=mask(GI,l);
    [Xg{3},Mg{3}]=mask(GD,l);
    [Xg{4},Mg{4}]=mask(GL,l);
end
%目标变量序列
Y_all=MG(:,end);
for i=1:size(Y_all,1)
    Y_slope(i,1)=Y_all{i}(1);Yg{1}= Y_slope;
    Y_inter(i,1)=Y_all{i}(2);Yg{2}= Y_inter;
    Y_var(i,1)=Y_all{i}(3);Yg{3}= Y_var;
    Y_len(i,1)=Y_all{i}(4);Yg{4}= Y_len;
end

%% 基于特征时变重要性进行时间序列分段
% [segments2,avg_weight]=feature_analysis(INput,test_data,M_target);
[x1, y1, mask1,start_idx] = build_samples(Xg{1}, Yg{1}, Mg{1}, L, H);

[~,~,feat_weights_all] = GNN_DynamicST_dlarray(x1, y1, mask1, L, H,Xg{1}, Mg{1});
%基于特征时变重要性分段之后，形成分段   对于分段后的数据，分别进行基于聚类的特征选择 对于得到的数据，再进行处理 
[CellFeat, CellAgg_global] = cell_level_importance(feat_weights_all, mask1, start_idx, size(mG,1), 'global');

NodeImp = CellAgg_global;                      % [T×N]

NodeImp_sm = movmean(NodeImp, 5, 1);

% 方案B：指数平滑（更“黏”一些）
alpha = 0.9;                                  % 可调 0.7~0.9
NodeImp_sm = filter(1-alpha, [1 -alpha], NodeImp, NodeImp(1,:), 1);

% 行归一化 + 排名
NodeImp_sm = NodeImp_sm ./ (sum(NodeImp_sm,2) + eps(class(NodeImp_sm)));
[~, rankN_all] = sort(NodeImp_sm, 2, 'descend');   % [T×N] 每行一个时段的传感器排名
[segments, group_id, sim_series] = segment_by_rank(rankN_all, ...
    'TopK', 20, 'Thresh', 0.6, 'MinLen', 5);

% 然后把 segments 喂给你的聚合函数
[segNodeImp, segNodeRank, segFeatImp, segFeatRank, ...
    topKNodes, topKFeats, seg_id, seg_bounds] = ...
    aggregate_segment_importance(CellFeat, segments, ...
        'NodeAgg','mean','FeatAgg','mean','RowNorm',true,'TopK',20);

%   segNodeImp  : [G×N]  每段的传感器总体权重
%   segNodeRank : [G×N]  每段传感器排名（降序）
%   segFeatImp  : [G×F]  每段的特征通道总体权重
%   segFeatRank : [G×F]  每段特征通道排名（降序）
%   topKNodes   : 1×G cell，每段 TopK 的传感器索引（可选）
%   topKFeats   : 1×G cell，每段 TopK 的特征通道索引（可选）


for i=1:length(topKNodes)
    sdata{i}=GG(seg_bounds(i,1):seg_bounds(i,2),1:size(GG,2));   
end

% %% 形成时间序列分段
% for i=1:length(segments2)
%     sdata{i}=GG(segments2{i}(1):segments2{i}(end),:);
% end
% 
for i=1:length(sdata)
    for j=1:size(sdata{i},2)%对每个特征
          Sdata{j}=sdata{i}(:,j);
          Shdata{i}{j}=Sdata{j}{1};
        for k=2:size(Sdata{j},1)
           Shdata{i}{j}=[Shdata{i}{j};Sdata{j}{k}];
        end
    end
end
% 
%% 聚类
num_clusters = 40;

for i=1:length(Shdata)
    [results, prototypes, membership] =  cluster_feature_sequence(Shdata{i}, num_clusters,segNodeImp(i,:));
    seg{i}=prototypes;
end

if length(seg)>1
    [alignedCell, AnchorSeq, assign_idx] = align_segments_sameN(segCell, ...
        'G0',64, 'MaxRefine',2, 'SummaryMetric','cos', 'SmoothWin',0, 'Verbose',true);
end

%% 分通路
for i=1:num_clusters
    Seg{1,i}=seg{1}(i);
end
for i=2:length(seg)
    for j=1:num_clusters
       Seg{1,i}=[Seg{1,i};seg{i}(j)];
    end
end

%提取各通路数据
slope=[];interce=[];devia=[];len=[];
for i=1:size(Seg,2)
   s=[];in=[];de=[];l=[];
    for j=1:size(Seg,1)
        s=[s;Seg{j,i}{1}(:,1)];
        in=[in;Seg{j,i}{1}(:,2)];
        de=[de;Seg{j,i}{1}(:,3)];
        l=[l;Seg{j,i}{1}(:,4)];
    end
    slope=[slope s];
    interce=[interce in];
    devia=[devia de];
    len=[len l];
end%平铺版本

%% 预测(四通路预测）
[Khat, ~, ~, ~, K_next] = fit_predict_gnn_tcn_fulltrain_TN(slope, L, H);
[bhat, ~, ~, ~, b_next] = fit_predict_gnn_tcn_fulltrain_TN(interce, L, H);
[dhat, ~, ~, ~, d_next] = fit_predict_gnn_tcn_fulltrain_TN(devia, L, H);
[That, ~, ~, ~, T_next] = fit_predict_gnn_tcn_fulltrain_TN(len, L, H);

T_next=round(T_next);

y_final=[];
for i=1:length(K_next)
    for j=1:T_next(i)
      aa(j)=K_next(i).*j+b_next(i);
    end
      y_final=[y_final aa];
      aa=[];
end

diff = y_final(1:size(test_data,1))' - test_data(1:size(test_data,1),end);
c=test_data(1:size(test_data,1),end);
MAE = mean(abs(diff(:)));
RMSE = sqrt(mean(diff(:).^2));
MSE = mean(diff(:).^2);
MAPE = mean(abs(diff(:) ./ (c(:) + eps))) * 100;
        
for i=1:length(diff)
    RMSE(i,1)=(mean(diff(1:i).^2)).^0.5;
    MAE(i,1)=mean(abs(diff(1:i)));
    MedAE(i,1)=median(abs(diff(1:i)));
    MAPE(i,1) = mean(abs(diff(1:i) ./ (c(1:i) + eps))) * 100;
    MSE(i,1) = mean(diff(1:i).^2);
    SS_res = sum(diff(1:i).^2);
    SS_tot = sum((c(1:i) - mean(c(1:i))).^2);
    R2(i,1) = 1 - SS_res / (SS_tot + eps);

    % 归一化误差
    NRMSE_mean(i,1) = RMSE(i,1) / (mean(c(1:i)) + eps);
    NRMSE_range(i,1) = RMSE(i,1) / (max(c(1:i)) - min(c(1:i)) + eps);

end
toc

Fin=[RMSE(end) MAE(end)  MedAE(end) MAPE(end)  MSE(end) SS_res SS_tot R2(end)  NRMSE_mean(end) NRMSE_range(end)];

load('C:\Users\dell\Desktop\traffic+flow+forecasting-1\traffic_dataset.mat')
tra_Y_tr=tra_Y_tr';
%RMSE
FIN(1,1)=RMSE(1); FIN(1,2)=RMSE(round(size(test_data,1)/2)); FIN(1,3)=RMSE(size(test_data,1));
FIN(2,1)=MAE(1); FIN(2,2)=MAE(round(size(test_data,1)/2)); FIN(2,3)=MAE(size(test_data,1));
FIN(3,1)=MedAE(1); FIN(3,2)=MedAE(round(size(test_data,1)/2)); FIN(3,3)=MedAE(size(test_data,1));
FIN(4,1)= NRMSE_range(1); FIN(4,2)= NRMSE_range(round(size(test_data,1)/2)); FIN(4,3)= NRMSE_range(size(test_data,1));

FIN=FIN';



% for i=1:length(Xg)
%     [X_seq{i}, Y_seq{i}, mask_slope{i},~] = build_samples(Xg{i}, Yg{i}, Mg{i}, L, H);
%     Y_pred_slope{i}=GNN_DynamicST_dlarray(X_seq{i}, Y_seq{i}, mask_slope{i}, L, H, Xg{i}, Mg{i});
% end
% Y_pred_slope{i}=round(Y_pred_slope{i});


   
    
    






















            

% clusdata=GG(4,:);
% 
% %% 设置模糊C均值参数
% c = 5;          % 聚类中心数
% m = 2;          % 模糊指数，一般为2
% maxIter = 100;  % 最大迭代次数
% epsilon = 1e-5; % 收敛阈值
% 
% %% 初始化隶属度矩阵 和 聚类中心
% N = size(clusdata,2);
% U = rand(N,c);
% U = U ./ sum(U,2); % 每行归一化，使得隶属度和为1
% 
% for i=1:size(clusdata,2)
%     for j=1:size(clusdata,2)
%         DIS(i,j)=DTW(clusdata{i},clusdata{j});
%     end
% end
% %随机化第一个聚类中心
% random_num = randi([1, 306], 1);
% cluster=cell(1,c);
% cluster{1}=clusdata{random_num};
% for i=2:c
%     [~,index]=max(DIS(random_num,:));
%     cluster{i}=clusdata{index};
%     random_num=index;
% end
% 
% %% FCM迭代
% for iter = 1:maxIter
%     % 计算加权后的隶属度矩阵
%     U_m = U.^m; % N × c
% 
%     % 计算距离矩阵 D
%     D = zeros(N,c);
%     for i=1:N
%         for j=1:c
%             D(i,j)=DTW(clusdata{i},cluster{j});
%         end
%     end
% 
%    %隶属度的更新
%    for i=1:N
%        SUM=0;
%        for j=1:c
%            u(i,j)=SUM+(D(i,j)/sum(D(:,j)))^(2/(m-1));
%        end
%    end
% 
% 
%     for j = 1:c
%         D(:,j) = sqrt(sum((X - centers(j,:)).^2,2));
%     end
%     % 避免除零
%     D(D==0) = eps;
% 
%     % 更新隶属度矩阵 U
%     tmp = D.^(-2/(m-1));
%     U_new = tmp ./ sum(tmp,2);
% 
%     % 检查收敛
%     if max(abs(U_new(:) - U(:))) < epsilon
%         break;
%     end
%     U = U_new;
% end
% 
% %% 输出聚类结果
% [~, cluster_labels] = max(U,[],2);
% 
% 





 





