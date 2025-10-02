function display_clustering_results(results,c)
    fprintf('\n聚类结果:\n');
    for i=1:c
        n=sum(results==i);
        fprintf('聚类 %d: %d 个样本 (%.1f%%)\n', i,n,n/length(results)*100);
    end
end