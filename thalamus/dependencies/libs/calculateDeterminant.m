function det_values = calculateDeterminants(d)
    % calculateDeterminants - 计算 n 个 3x3 对称矩阵的行列式
    %
    % 输入:
    %   d - n x 6 张量，每行表示一个 3x3 对称矩阵的上三角部分
    %
    % 输出:
    %   det_values - n x 1 向量，每个点对应的行列式值
    %
    % 示例:
    %   d = [1, 0.5, 0.2, 1, 0.3, 2;
    %        0.8, 0.4, 0.1, 1.2, 0.5, 1.8];
    %   det_values = calculateDeterminants(d);

    % 检查输入尺寸
    if size(d, 2) ~= 6
        error('输入矩阵的列数必须为 6，每行表示一个 3x3 对称矩阵的上三角部分。');
    end

    % 获取点数 n
    n = size(d, 1);

    % 初始化行列式存储向量
    det_values = zeros(n, 1);

    % 循环计算每个点的行列式
    for i = 1:n
        % 构造 3x3 对称矩阵
        D = [d(i, 1), d(i, 2), d(i, 3);
             d(i, 2), d(i, 4), d(i, 5);
             d(i, 3), d(i, 5), d(i, 6)];
        
        % 计算行列式
        det_values(i) = det(D);
    end
end