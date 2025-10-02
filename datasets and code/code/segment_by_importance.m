function [segments, changeScore, featureOrder] = segment_by_importance(A, method, thresh)
% 基于特征时变重要性进行时间序列分段 + 分段内特征排序
%
% 输入:
%   A      : [T,F] 注意力权重矩阵 (T=时间段数, F=特征数)
%   method : 分段方法 ('threshold' 或 'zscore')
%   thresh : 阈值 (如果 method='threshold'，建议0.05~0.2之间；如果='zscore'，建议2~3之间)
%
% 输出:
%   segments     : 分段点索引（cell，记录每一段的范围）
%   changeScore  : 每个时间点的变化度量
%   featureRanks : 每段特征索引排序（按重要性由大到小排序）
%   featureOrder : 每段特征排名（与原始特征顺序对应，数值表示名次）

    [T,F] = size(A);

    % Step 1: 计算相邻时间段的权重变化
    dA = diff(A,1,1);               % (T-1)×F
    changeScore = mean(abs(dA),2);  % (T-1)×1, 平均变化幅度

    % Step 2: 标记拐点
    switch method
        case 'threshold'
            % 直接阈值法
            changeIdx = find(changeScore > thresh);
        case 'zscore'
            % 标准化法
            z = (changeScore - mean(changeScore)) / std(changeScore);
            changeIdx = find(z > thresh);
        otherwise
            error('未知分段方法');
    end

    % Step 3: 构造分段
    cutPoints = unique([1; changeIdx+1; T]);  
    segments = cell(length(cutPoints)-1,1);
    featureRanks = cell(length(cutPoints)-1,1);
    featureOrder = cell(length(cutPoints)-1,1);

    for i = 1:length(cutPoints)-1
        segIdx = cutPoints(i):cutPoints(i+1);   % 当前分段索引
        segments{i} = segIdx;

        % Step 4: 计算分段内的平均权重
        segWeights = mean(A(segIdx,:),1);       % 1×F

        % Step 5: 排序（从大到小）
        [~, rankIdx] = sort(segWeights,'descend');
        featureRanks{i} = rankIdx;  % 特征索引（按重要性由大到小）

        % Step 6: 得到每个特征的排名（与原始顺序对应）
        order = zeros(1,F);
        order(rankIdx) = 1:F;  
        featureOrder{i} = order;   % 原始特征顺序下的排名（数值越小越重要）
    end
end