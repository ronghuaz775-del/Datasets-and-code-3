function prototypes = initialize_prototypes(ssdata,c,feature_weights)  %初始化原型
    N = length(ssdata);
    prototypes = cell(c,1);
    selected = zeros(1,c);

    % ---- 第1个原型：选择排名=1的特征 ----
    [~, rank] = sort(feature_weights, 'descend');
    [~, first_idx] = min(rank);  % 找到排名=1的特征索引
    selected(1) = first_idx;
    prototypes{1} = ssdata{first_idx};

    % ---- 后续原型 ----
    for i = 2:c 
        max_score = -inf; best = 1;

        for j = 1:N
            if ismember(j,selected), continue; end

            % 与已有原型的最小DTW距离
            mind = inf;
            for k = 1:i-1
                d = calculate_dtw_distance(ssdata{j}, prototypes{k});
                mind = min(mind, d);
            end

            % 重要性权重 (排名越小越重要)
            importance = (N - rank(j) + 1) / N;

            % 综合评分：远且重要
            score = mind * importance;

            if score > max_score
                max_score = score;
                best = j;
            end
        end

        selected(i) = best;
        prototypes{i} = ssdata{best};
    end

    fprintf('初始化原型索引: %s\n', mat2str(selected));
end

    







% [~, rank] = sort(feature_weights, 'descend');
% 
%   if nargin < 4, segments = 300; end
%     if nargin < 5, w = 50; end
% 
%     N = length(ssdata);
%     prototypes = cell(c,1);
%     selected = zeros(1,c);
% 
%     % ===== Step 1: PAA 压缩所有特征 =====
%     reducedData = cell(N,1);
%     for i = 1:N
%         reducedData{i} = paa_multivariate(ssdata{i}, segments);
%     end
% 
%     % ===== Step 2: 预计算 pairwise DTW 距离矩阵 =====
%     distMat = inf(N,N);
%     parfor i = 1:N
%         localDist = inf(1,N);
%         Xi = reducedData{i};
%         for j = i+1:N
%             d = dtw_multivariate(Xi, reducedData{j}, w);
%             localDist(j) = d;
%         end
%         distMat(i,:) = localDist;
%     end
%     % 对称化
%     distMat = distMat + distMat';
% 
%     % ===== Step 3: 初始化原型 =====
%     % 第1个原型：选择排名=1的特征
%     [~, first_idx] = min(rank);
%     selected(1) = first_idx;
%     prototypes{1} = ssdata{first_idx};
% 
%     % 后续原型
%     for i = 2:c
%         max_score = -inf; best = 1;
%         for j = 1:N
%             if ismember(j, selected), continue; end
% 
%             % mind = 与已有原型的最小距离
%             mind = min(distMat(j, selected(1:i-1)));
% 
%             % 重要性权重 (排名越小越重要)
%             importance = (N - rank(j) + 1) / N;
% 
%             % 综合评分
%             score = mind * importance;
%             if score > max_score
%                 max_score = score;
%                 best = j;
%             end
%         end
%         selected(i) = best;
%         prototypes{i} = ssdata{best};
%     end

% % data: 特征序列（cell，长度 N）
    % c: 聚类个数
    % rank: 各特征的排名 (rank(i) = 第i个特征的重要性排名，1=最重要)


% N = length(data);
%     prototypes = cell(c,1);
%     selected = zeros(1,c);
%     prototypes{1} = data{selected};
%     for i=2:c
%         max_min = -inf; best = 1;
%         for j=1:N
%             if ismember(j,selected), continue; end
%             mind = inf;
%             for k=1:i-1
%                 d = calculate_dtw_distance(data{j},prototypes{k});
%                 mind = min(mind,d);
%             end
%             if mind > max_min
%                 max_min = mind; best = j;
%             end
%         end
%         selected(i) = best;
%         prototypes{i} = data{best};
%     end
%     fprintf('初始化原型索引: %s\n', mat2str(selected));
% end