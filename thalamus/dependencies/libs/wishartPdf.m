% function pdf_values = wishartPdf(degreeOfFreedom, scaleMatrices, diffusionTensors)
%     numPoints = size(diffusionTensors, 1);
%     totalComponents = size(scaleMatrices, 1);
%     p = 3; % 3x3矩阵
% 
%     pdf_values = zeros(numPoints, totalComponents);
% 
%     for pointIdx = 1:numPoints
%         % 还原3x3扩散张量
%         d = diffusionTensors(pointIdx, :);
% 
%         D = [d(1) d(4) d(5);
%              d(4) d(2) d(6);
%              d(5) d(6) d(3)];
%         
%         D = D + 1e-8*eye(3); % 防止奇异
% 
%         det_D = det(D);
% 
%         for compIdx = 1:totalComponents
%             nu = degreeOfFreedom(compIdx);
%             b = scaleMatrices(compIdx, :);
%             B = reshape(b, [3, 3]);
%             B = B + 1e-8*eye(3); % 防止奇异
% 
%             B_inv = inv(B);
%             det_B = det(B);
% 
%             trace_term = trace(B_inv * D);
% 
%             gamma_p = multivariate_gamma(p, nu/2);
% 
%             % 威沙特概率密度
%             pdf = (det_D^((nu - p - 1)/2) * exp(-0.5 * trace_term)) / ...
%                   (2^(nu*p/2) * det_B^(nu/2) * gamma_p);
% 
%             pdf_values(pointIdx, compIdx) = pdf;
%         end
%     end
% end
% function pdf_values = wishartPdf(degreeOfFreedom, scaleMatrices, diffusionTensors)
%     numPoints = size(diffusionTensors, 1);
%     totalComponents = size(scaleMatrices, 1);
%     p = 3; % 3x3矩阵
% 
%     pdf_values = zeros(numPoints, totalComponents);
% 
%     for pointIdx = 1:numPoints
%         % 还原3x3扩散张量（对称）
%         d = diffusionTensors(pointIdx, :);
%         D = [d(1) d(4) d(5);
%              d(4) d(2) d(6);
%              d(5) d(6) d(3)];
%         D = D + 1e-8*eye(3); % 防止奇异
%         det_D = det(D);
% 
%         for compIdx = 1:totalComponents
%             nu = degreeOfFreedom(compIdx);
%             b = scaleMatrices(compIdx, :);
%             % 还原3x3对称尺度矩阵
%             B = [b(1) b(4) b(5);
%                  b(4) b(2) b(6);
%                  b(5) b(6) b(3)];
%             B = B + 1e-8*eye(3); % 防止奇异
% 
%             B_inv = inv(B);
%             det_B = det(B);
% 
%             trace_term = trace(B_inv * D);
% 
%             gamma_p = multivariate_gamma(p, nu/2);
% 
%             % 威沙特概率密度
%             pdf = (det_D^((nu - p - 1)/2) * exp(-0.5 * trace_term)) / ...
%                   (2^(nu*p/2) * det_B^(nu/2) * gamma_p);
% 
%             pdf_values(pointIdx, compIdx) = pdf;
%         end
%     end
% end

% function pdf_values = wishartPdf(degreeOfFreedom, scaleMatrices, diffusionTensors, dets)
%     % degreeOfFreedom: m x 1
%     % scaleMatrices:   m x 3 x 3
%     % diffusionTensors: n x 3 x 3
%     % dets: n x 1, diffusionTensors的行列式（提前算好）
%     % 输出: pdf_values: n x m
% 
%     numPoints = size(diffusionTensors, 1);   % n
%     totalComponents = size(scaleMatrices, 1); % m
%     p = 3; % 3x3矩阵
% 
%     pdf_values = zeros(numPoints, totalComponents);
% 
%     for pointIdx = 1:numPoints
%         D = squeeze(diffusionTensors(pointIdx, :, :));
%         D = D + 1e-8 * eye(3); % 防止奇异
%         det_D = dets(pointIdx); % 直接用传进来的行列式
% 
%         for compIdx = 1:totalComponents
%             nu = degreeOfFreedom(compIdx);
%             B = squeeze(scaleMatrices(compIdx, :, :));
%             B = B + 1e-8 * eye(3); % 防止奇异
% 
%             B_inv = inv(B);
%             det_B = det(B);
% 
%             trace_term = trace(B_inv * D);
% 
%             gamma_p = multivariate_gamma(p, nu/2);
% 
%             % Wishart概率密度
%             pdf = (det_D^((nu - p - 1)/2) * exp(-0.5 * trace_term)) / ...
%                   (2^(nu*p/2) * det_B^(nu/2) * gamma_p);
% 
%             pdf_values(pointIdx, compIdx) = pdf;
%         end
%     end
% end

function pdf_values = wishartPdf(degreeOfFreedom, scaleMatrices, diffusionTensors, dets)
    numPoints = size(diffusionTensors, 1);   % n
    totalComponents = size(scaleMatrices, 1); % m
    p = 3; % 3x3矩阵

    pdf_values = zeros(numPoints, totalComponents);

    % 预先计算所有尺度矩阵的逆和行列式
    B_invs = zeros(totalComponents, 3, 3);
    det_Bs = zeros(totalComponents, 1);
    gamma_ps = zeros(totalComponents, 1);
    
    for compIdx = 1:totalComponents
        B = squeeze(scaleMatrices(compIdx, :, :)) + 1e-8 * eye(3);
        B_invs(compIdx, :, :) = inv(B);
        det_Bs(compIdx) = det(B);
        gamma_ps(compIdx) = multivariate_gamma(p, degreeOfFreedom(compIdx)/2);
    end
    
    % 使用parfor并行处理外层循环
    parfor pointIdx = 1:numPoints
        D = squeeze(diffusionTensors(pointIdx, :, :)) + 1e-8 * eye(3);
        det_D = dets(pointIdx);
        
        for compIdx = 1:totalComponents
            nu = degreeOfFreedom(compIdx);
            B_inv = squeeze(B_invs(compIdx, :, :));
            det_B = det_Bs(compIdx);
            gamma_p = gamma_ps(compIdx);
            
            trace_term = trace(B_inv * D);
            
            % Wishart概率密度
            pdf = (det_D^((nu - p - 1)/2) * exp(-0.5 * trace_term)) / ...
                  (2^(nu*p/2) * det_B^(nu/2) * gamma_p);
                  
            pdf_values(pointIdx, compIdx) = pdf;
        end
    end
end

