function [clustering_results, prototypes, membership_matrix, objHistory] = cluster_feature_sequence(data, num_clusters, feature_weights, varargin)
% 聚类主循环（多特征融合、每个聚类中心为2244x4）
% data: {F} cell，每个cell为2244x4特征序列
% num_clusters: 聚类数
% feature_weights: F×1特征权重（如rank分数/归一化重要性）
% varargin: 可选参数('MaxIter', 'Tolerance', 'FuzzificationParameter', 'RandomSeed', 'alpha', 'beta', 'lambda')
% 输出:
%   clustering_results: F×1，每个特征所属聚类编号
%   prototypes: {c} cell，每个cell为2244x4聚类中心
%   membership_matrix: F×c 隶属度矩阵
%   objHistory: 目标函数值历史

%% 参数解析
% p = inputParser;
% addParameter(p, 'MaxIter', 100, @(x) isnumeric(x) && x > 0);
% addParameter(p, 'Tolerance', 1e-4, @(x) isnumeric(x) && x > 0);
% addParameter(p, 'FuzzificationParameter', 2, @(x) isnumeric(x) && x > 1);
% addParameter(p, 'RandomSeed', [], @(x) isempty(x) || isnumeric(x));
% addParameter(p, 'alpha', 1, @(x) isnumeric(x));
% addParameter(p, 'beta', 1, @(x) isnumeric(x));
% addParameter(p, 'lambda', 0.7, @(x) isnumeric(x) && x>=0 && x<=1);
% parse(p, varargin{:});
% max_iter = p.Results.MaxIter;
% tolerance = p.Results.Tolerance;
% m = p.Results.FuzzificationParameter;
% seed = p.Results.RandomSeed;
% alpha = p.Results.alpha;
% beta = p.Results.beta;
% lambda = p.Results.lambda;
%% 相关参数
max_iter=100;
tolerance=1e-4;
m=2;
alpha=1;
beta=1;
lambda=0.8;


F = length(data); % 特征数
N = size(data{1}, 1); % 每个特征的颗粒数
c = num_clusters;

% if ~isempty(seed), rng(seed); end

%% 初始化聚类中心（用特征权重/远离法选c个特征做初始center）
% init_idx = initialize_centers_by_importance(feature_weights, c);
prototypes = initialize_prototypes(data, c, feature_weights);
% for k = 1:c
%     prototypes{k} = data{init_idx(k)};
% end

%% 初始化隶属度矩阵 F × c
membership_matrix = rand(F, c);
membership_matrix = membership_matrix ./ sum(membership_matrix, 2);

objHistory = zeros(max_iter,1);

fprintf('开始多特征融合聚类...\n');
fprintf('特征数: %d, 聚类数: %d\n', F, c);

%% 主迭代
for iter = 1:max_iter
    old_membership = membership_matrix;

    % 1. 更新隶属度矩阵
    membership_matrix = update_membership_matrix(data, prototypes, m);

    % 2. 更新聚类中心（多特征融合，支持关联子集）
    prototypes = update_prototypes_feature_sequence_with_associations(data, prototypes, membership_matrix, m, feature_weights, alpha, beta, lambda);

    % 3. 计算目标函数
    objHistory(iter) = calculate_objective(data, prototypes, membership_matrix, m);

    % 收敛性检查
    membership_change = norm(membership_matrix - old_membership, 'fro');
    fprintf('迭代 %d: ΔU = %.6f, Obj = %.6f\n', iter, membership_change, objHistory(iter));

    if membership_change < tolerance
        fprintf('收敛，迭代结束。\n');
        objHistory = objHistory(1:iter);
        break;
    end
end

%% 最终聚类结果
[~, clustering_results] = max(membership_matrix, [], 2);

fprintf('聚类完成！\n');
for k = 1:c
    n = sum(clustering_results == k);
    fprintf('聚类 %d: %d 个特征 (%.2f%%)\n', k, n, n/F*100);
end

end