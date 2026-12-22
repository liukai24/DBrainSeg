function [reducedAlphas, reducingLookupTable] = kvlReduceAlphas(originalAlphas, compressionLookupTableFileName, sameGaussianParameters)

    [FreeSurferLabels, names, ~] = kvlReadCompressionLookupTable(compressionLookupTableFileName);
    
    % 计算减少后的标签数量
    numberOfReducedLabels = length(sameGaussianParameters);
    
    % 初始化减少后的alpha值和查找表
    reducedAlphas = zeros(size(originalAlphas, 1), numberOfReducedLabels, 'single');
    reducingLookupTable = zeros(size(originalAlphas, 2), 1, 'int32');
    
    % 将FreeSurferLabels转换为列表，以便使用索引
    fslabels = FreeSurferLabels;
    
    % 减少标签
    for reducedLabel = 1:numberOfReducedLabels
        sameGaussians = sameGaussianParameters{reducedLabel};
        for i = 1:length(sameGaussians)
            label = sameGaussians(i);
            % 找到压缩标签的索引
            [~, compressedLabel] = ismember(label, fslabels);
            reducedAlphas(:, reducedLabel) = reducedAlphas(:, reducedLabel) + originalAlphas(:, compressedLabel);
            reducingLookupTable(compressedLabel) = reducedLabel;
        end
    end
    alphaSum = sum(reducedAlphas, 2);
    maxDiff = max(abs(alphaSum - 1));


    % 确保类别总和为1
    if max(abs(sum(reducedAlphas, 2) - 1)) > 1e-5
            % 找出最大差异的位置
        [maxDiffValue, maxDiffIndex] = max(abs(alphaSum - 1));
        
        % 输出详细信息
        fprintf('检测到总和错误:\n');
        fprintf('最大差异值: %e (阈值: 1e-5)\n', maxDiffValue);
        fprintf('最大差异位置索引: %d\n', maxDiffIndex);
        fprintf('该位置的总和: %f\n', alphaSum(maxDiffIndex));
        
        % 输出所有总和的统计信息
        fprintf('所有总和的统计信息:\n');
        fprintf('最小值: %f\n', min(alphaSum));
        fprintf('最大值: %f\n', max(alphaSum));
        fprintf('平均值: %f\n', mean(alphaSum));
        fprintf('标准差: %f\n', std(alphaSum));
        
        % 输出不满足条件的总和数量
        invalidSums = sum(abs(alphaSum - 1) > 1e-5);
        fprintf('不满足条件的总和数量: %d (总数: %d)\n', invalidSums, length(alphaSum));
        
        % 如果不满足条件的数量较少，可以输出它们的具体值
        if invalidSums < 10
            invalidIndices = find(abs(alphaSum - 1) > 1e-5);
            fprintf('不满足条件的总和值:\n');
            for i = 1:length(invalidIndices)
                fprintf('索引 %d: %f\n', invalidIndices(i), alphaSum(invalidIndices(i)));
            end
        end
        error('网格节点中的先验概率向量在所有类别上的总和必须始终为1');
    end
end