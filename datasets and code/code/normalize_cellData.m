function [cellData_norm, normParams] = normalize_cellData(cellData)
% 对 609x307 cell 数据进行四通路归一化，并记录归一化参数
% 每个 cell 元素为 [N x 4] 矩阵，列依次是 斜率、截距、标准差、长度
%
% 输入：
%   cellData : {609x307} cell，每个 cell 内为 [N x 4] 矩阵
% 输出：
%   cellData_norm : {609x307} cell，归一化后的数据
%   normParams    : struct，保存每个通路的 min/max，用于反归一化

    [numSeg, numFeat] = size(cellData);

    %%%%%%步骤一：首先找到最大值和最小值

    %通路数据提取
    for i=1:numSeg
        for j=1:numFeat
            cellslope{i,j}=cellData{i,j}(:,1);
            cellintercept{i,j}=cellData{i,j}(:,2);
            cellvar{i,j}=cellData{i,j}(:,3);
            celllength{i,j}=cellData{i,j}(:,4);
        end
    end

    %最大最小值识别
    [normParams.slope.min, normParams.slope.max] = find_cell_minmax(cellslope);
    [normParams.intercept.min, normParams.intercept.max] = find_cell_minmax(cellintercept);
    [normParams.std.min, normParams.std.max] = find_cell_minmax(cellvar);
    [normParams.len.min, normParams.len.max] = find_cell_minmax(celllength);

    for i=1:numSeg
        for j=1:numFeat
            for k=1:length(cellslope{i,j})
                Cellslope{i,j}(k)=(cellslope{i,j}(k) - normParams.slope.min) / (normParams.slope.max - normParams.slope.min);
               Cellintercept{i,j}(k)=(cellintercept{i,j}(k) - normParams.intercept.min) / (normParams.intercept.max - normParams.intercept.min);
                Cellvar{i,j}(k)=(cellvar{i,j}(k) - normParams.std.min) / (normParams.std.max - normParams.std.min);
                Celllength{i,j}(k)=(celllength{i,j}(k) - normParams.len.min) / (normParams.len.max - normParams.len.min);
            end
        end
    end

    for i=1:numSeg
        for j=1:numFeat
            cellData_norm{i,j}(:,1)=Cellslope{i,j};
            cellData_norm{i,j}(:,2)= Cellintercept{i,j};
            cellData_norm{i,j}(:,3)=Cellvar{i,j};
            cellData_norm{i,j}(:,4)=Celllength{i,j};
        end
    end




% 
%      for i=1:numSeg
%         for j=1:numFeat
%             cellslope{i,j}=cellData{i,j}(:,1);
%             cellintercept{i,j}=cellData{i,j}(:,2);
%             cellvar{i,j}=cellData{i,j}(:,3);
%             celllength{i,j}=cellData{i,j}(:,4);
%         end
%     end
% 
%     % 收集所有通路数据
%     allSlope = []; allIntercept = []; allStd = []; allLen = [];
%     for i = 1:numSeg
%         for j = 1:numFeat
%             if ~isempty(cellData{i,j})
%     %             allSlope     = [allSlope;     cellData{i,j}(:,1)];
%     %             allIntercept = [allIntercept; cellData{i,j}(:,2)];
%     %             allStd       = [allStd;       cellData{i,j}(:,3)];
%                 allLen       = [allLen;       cellData{i,j}(:,4)];
%             end
%         end
%     end
%     % 
%     % % min-max 参数
%     % normParams.slope.min     = min(allSlope);     normParams.slope.max     = max(allSlope);
%     % normParams.intercept.min = min(allIntercept); normParams.intercept.max = max(allIntercept);
%     % normParams.std.min       = min(allStd);       normParams.std.max       = max(allStd);
%     % normParams.len.min       = min(allLen);       normParams.len.max       = max(allLen);
%     % 
%     % % 归一化写回
%     % cellData_norm = cell(size(cellData));
%     % for i = 1:numSeg
%     %     for j = 1:numFeat
%     %         if ~isempty(cellData{i,j})
%     %             X = cellData{i,j};
%     %             Xnorm = zeros(size(X));
%     %             Xnorm(:,1) = (X(:,1) - normParams.slope.min)    / (normParams.slope.max - normParams.slope.min + eps);
%     %             Xnorm(:,2) = (X(:,2) - normParams.intercept.min)/ (normParams.intercept.max - normParams.intercept.min + eps);
%     %             Xnorm(:,3) = (X(:,3) - normParams.std.min)      / (normParams.std.max - normParams.std.min + eps);
%     %             Xnorm(:,4) = (X(:,4) - normParams.len.min)      / (normParams.len.max - normParams.len.min + eps);
%     %             cellData_norm{i,j} = Xnorm;
%     %         end
%     %     end
%     % end
% end