function assoc_idx = find_granule_association_dtw(proto_seq, feature_seq, l)
% proto_seq: 聚类中心的序列（2244 x 4）
% feature_seq: 某特征的序列（2244 x 4）
% l: 聚类中心的第l个粒
% 返回feature_seq中所有与proto_seq第l个粒DTW配对的下标

[~, path] = dtw_path_dlfig(feature_seq, proto_seq); % path(:,1): feature_seq下标, path(:,2): proto_seq下标
assoc_idx = path(path(:,2) == l, 1); % 所有与proto_seq第l个粒配对的下标
end