function mask = removeNegativeEigenMask(imageBuffer, mask)
% imageBuffer: H*W*L*6, 6为对称3x3矩阵的上三角元素
% mask: H*W*L 的逻辑数组
% 输出: 修改后的mask

[H, W, L, ~] = size(imageBuffer);

for i = 1:H
    for j = 1:W
        for k = 1:L
            if mask(i,j,k)
                % 提取6个元素
                A11 = imageBuffer(i,j,k,1);
                A12 = imageBuffer(i,j,k,2);
                A13 = imageBuffer(i,j,k,3);
                A22 = imageBuffer(i,j,k,4);
                A23 = imageBuffer(i,j,k,5);
                A33 = imageBuffer(i,j,k,6);
                % 重构对称矩阵
                tensor = [A11, A12, A13;
                          A12, A22, A23;
                          A13, A23, A33];
                % 计算特征值
                eigvals = eig(tensor);
                % 如果有负特征值，mask设为false
                if any(eigvals < 0)
                    mask(i,j,k) = false;
                end
            end
        end
    end
end
end
