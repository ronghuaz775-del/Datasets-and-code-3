function [Y_pred, feat_weights] = predict_GNN(model, X_seq, mask_seq)
% 输出:
%   Y_pred       - 预测结果
%   feat_weights - 特征时变重要性 [L × N × F × B]
  
    X_dl   = dlarray(single(X_seq));
    mask_dl= dlarray(single(mask_seq));

    [Y_dl, feat_weights_dl] = forward_model_batch(model, X_dl, mask_dl);

    Y_pred      = extractdata(Y_dl);
    feat_weights= extractdata(feat_weights_dl);
end


% function [Y_pred, feat_weights] = predict_GNN(model, X_seq, mask_seq)
% 输出:
%   Y_pred       - 预测结果
%   feat_weights - 特征时变重要性 [L × N × F × B]
% 
%     X_dl   = dlarray(single(X_seq));
%     mask_dl= dlarray(single(mask_seq));
% 
%     [Y_dl, feat_weights_dl] = forward_model_batch(model, X_dl, mask_dl);
% 
%     Y_pred      = extractdata(Y_dl);
%     feat_weights= extractdata(feat_weights_dl);
% end


% function Y_pred = predict_GNN(model, X_seq, mask_seq)
% %PREDICT_GNN 使用训练好的 GNN 模型进行预测
% %
% % 输入:
% %   model    - 训练好的 GNN 参数结构体
% %   X_seq    - 输入序列 (数值数组, 大小和训练一致)
% %   mask_seq - 掩码信息 (数值数组, 大小和训练一致)
% %
% % 输出:
% %   Y_pred   - 预测结果 (数值数组)
% 
%     % 转换为 dlarray
%     X_dl = dlarray(single(X_seq));
%     mask_dl = dlarray(single(mask_seq));
% 
%     % 前向传播
%     Y_dl = forward_model_batch(model, X_dl, mask_dl);  % 你已有的前向函数
% 
%     % 从 dlarray 转为数值
%     Y_pred = extractdata(Y_dl);
% end

% function [Y_pred, feat_weights] = predict_GNN(model, X_seq, mask_seq)
% %PREDICT_GNN 使用训练好的 GNN 模型进行预测 + 输出特征时变重要性
% %
% % 输入:
% %   model    - 训练好的 GNN 参数结构体
% %   X_seq    - 输入序列
% %   mask_seq - 掩码信息
% %
% % 输出:
% %   Y_pred       - 预测结果
% %   feat_weights - 特征时变重要性 [N × P × F]
% 
%     % 转换为 dlarray
%     X_dl = dlarray(single(X_seq));
%     mask_dl = dlarray(single(mask_seq));
% 
%     % 前向传播 (带 attention)
%     [Y_dl, feat_weights_dl] = forward_model_batch(model, X_dl, mask_dl);
% 
%     % 转为数值
%     Y_pred = extractdata(Y_dl);
%     feat_weights = extractdata(feat_weights_dl);
% 
% end
