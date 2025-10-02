function new_prototypes = update_prototypes(data, prototypes, U, m, eta, theta,rank)
%% 聚类中心初始化相关可调参数
alpha=1;%控制重要性的影响
beta=1;%控制隶属度影响
lambda=0.8;%聚类中心所占权重

%% 初始化过程
c = length(prototypes);
new_prototypes = cell(c,1);
for i=1:c  %对于每一个聚类原型
    fprintf('  更新原型 %d...\n', i);
    assoc_sets = {}; % 省略细节：同你已有的分裂逻辑
    % wDBA 更新
    new_prototypes{i} = weighted_DBA_update_with_DTW(data, prototypes{i}, U(:,i), m,rank,alpha, beta, lambda);
    % 合并
    new_prototypes{i} = granule_merging_algorithm(new_prototypes{i}, data, theta);
end
end

%weighted_DBA_update_with_DTW(data, current_proto, membership, m, feature_weights, alpha, beta, lambda)


