% function dtw_dist = calculate_dtw_distance(gs1, gs2)
%     n1 = size(gs1,1); n2 = size(gs2,1);
%     dist_matrix = zeros(n1,n2);
%     for i=1:n1
%         for j=1:n2
%             dist_matrix(i,j) = calculate_dlfig_distance(gs1(i,:), gs2(j,:));
%         end
%     end
%     cum_dist = zeros(n1,n2);
%     cum_dist(1,1) = dist_matrix(1,1);
%     for i=2:n1, cum_dist(i,1) = dist_matrix(i,1)+cum_dist(i-1,1); end
%     for j=2:n2, cum_dist(1,j) = dist_matrix(1,j)+cum_dist(1,j-1); end
%     for i=2:n1
%         for j=2:n2
%             cum_dist(i,j) = dist_matrix(i,j) + min([cum_dist(i-1,j), cum_dist(i,j-1), cum_dist(i-1,j-1)]);
%         end
%     end
%     dtw_dist = cum_dist(n1,n2);
% end
function dtw_dist = calculate_dtw_distance(gs1, gs2, w)
% 多维 DTW + Sakoe-Chiba 窗口
% gs1, gs2: [n1 x d], [n2 x d] 多维粒度序列
% w: Sakoe-Chiba 窗口大小（默认 50）

if nargin < 3
    w = 50; % 默认窗口
end

n1 = size(gs1,1);
n2 = size(gs2,1);
d = size(gs1,2);

% % 初始化累积距离矩阵
% cum_dist = inf(n1+1, n2+1);
% cum_dist(1,1) = 0;
% 
% % 逐步计算
% for i = 1:n1
%     j_start = max(1, i-w);
%     j_end   = min(n2, i+w);
%     for j = j_start:j_end
%         % 当前格子的距离
%         dist_ij = calculate_dlfig_distance(gs1(i,:), gs2(j,:));
%         % 累积最小距离
%         cum_dist(i+1,j+1) = dist_ij + min([cum_dist(i,j+1), cum_dist(i+1,j), cum_dist(i,j)]);
%     end
% end
for i=1:n1
    dis(i)=calculate_dlfig_distance(gs1(i,:), gs2(i,:));
end

% 返回 DTW 距离
dtw_dist =sum(dis);
end