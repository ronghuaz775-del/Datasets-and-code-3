function [cost,path] = dtw_path_dlfig(seq1, seq2)
% DTW_PATH_DLFIG 计算两个DLFIG序列之间的DTW路径
% seq1, seq2: Gx4 矩阵

m = size(seq1, 1);
n = size(seq2, 1);

% 构建距离矩阵
dist_matrix = zeros(m, n);
for i = 1:m
 
        dist_matrix(i) = calculate_dlfig_distance(seq1(i, :), seq2(i, :));
 
end

cost=sum(dist_matrix);
% 构建累积距离矩阵

D = inf(m, n);
D(1, 1) = dist_matrix(1, 1);

% 初始化边界条件
for i = 2:m
    D(i, 1) = dist_matrix(i, 1) + D(i-1, 1);
end
for j = 2:n
    D(1, j) = dist_matrix(1, j) + D(1, j-1);
end

% 填充累积距离矩阵
for i = 2:m
    for j = 2:n
        D(i, j) = dist_matrix(i, j) + min([D(i-1, j), D(i, j-1), D(i-1, j-1)]);
    end
end

cost = D(m, n);

% 回溯路径
path = [];
i = m; j = n;
while i > 1 || j > 1
    path = [i, j; path];

    if i == 1
        j = j - 1;
    elseif j == 1
        i = i - 1;
    else
        [~, idx] = min([D(i-1, j-1), D(i-1, j), D(i, j-1)]);
        if idx == 1
            i = i - 1; j = j - 1;
        elseif idx == 2
            i = i - 1;
        else
            j = j - 1;
        end
    end
end
path = [1, 1; path];
% end