function proto = weighted_DBA_update_with_DTW(data, current_proto, membership, m, feature_weights, alpha, beta, lambda)
% data: cell {F x N}, F特征, N样本, 每个cell为粒度时间序列 Gx4
% current_proto: {F x 1}，每个特征的当前聚类中心 Gx4
% membership: N x 1，隶属度
% feature_weights: F x 1，特征重要性权重
% alpha, beta: 权重幂次
% lambda: 保留主特征比例

F = length(data); % 特征数
N = length(data{1}); % 样本数
G = size(current_proto,1); % 每个中心的粒度数

proto = cell(F,1);

for f = 1:F
    % 对每个特征聚类中心进行融合更新
    new_center = zeros(G,4);
    for g = 1:G
        % 关联子集收集各特征下的粒度
        numerator = zeros(1,4);
        denominator = 0;
        for ff = 1:F
            w = feature_weights(ff)^alpha;
            mu = mean(membership(:))^beta; % 可自定义关联度
            % 主特征粒度取当前中心
            if ff == f
                x = current_proto{ff}(g,:);
            else
                % 关联子集融合：取所有样本的该特征下第g个粒度的加权平均
                x = zeros(1,4); tw = 0;
                for n = 1:N
                    if size(data{ff}{n},1) >= g
                        x = x + (membership(n)^m) * data{ff}{n}(g,:);
                        tw = tw + (membership(n)^m);
                    end
                end
                if tw > 0, x = x ./ tw; end
            end
            numerator = numerator + w*mu*x;
            denominator = denominator + w*mu;
        end
        if denominator > 0
            zi = numerator / denominator;
        else
            zi = current_proto{f}(g,:);
        end
        % 公式2：主特征保留比例融合
        new_center(g,:) = lambda * current_proto{f}(g,:) + (1-lambda)*zi;
    end
    new_center(:,4) = max(1,round(new_center(:,4))); % 长度取整
    proto{f} = new_center;
end
end










% function proto = weighted_DBA_update_with_DTW(data, current_proto, membership, m)
%     N = length(data);
%     G = size(current_proto,1);
%     accum = zeros(G,4); weights = zeros(G,1);
%     for j=1:N
%         if membership(j) < 1e-6, continue; end
%         [~, path] = dtw_path(data{j}, current_proto);
%         for p=1:size(path,1)
%             idx_data = path(p,1);
%             idx_proto = path(p,2);
%             w = membership(j)^m;
%             accum(idx_proto,:) = accum(idx_proto,:) + w * data{j}(idx_data,:);
%             weights(idx_proto) = weights(idx_proto) + w;
%         end
%     end
%     proto = accum ./ max(weights,1e-6);
%     proto(:,4) = max(1,round(proto(:,4))); % 长度取整
% end