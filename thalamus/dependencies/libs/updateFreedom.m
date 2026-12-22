function updatedFreedom = updateFreedom(alpha, beta, q, logdet, mean_tensor)
    % q: n × K
    % logdet: n × 1，d的行列式的对数
    % mean_tensor: K × 3 × 3

    log_multigamma = @(v) 1.5*log(pi) + gammaln(v) + gammaln(v-0.5) + gammaln(v-1);

    [n, K] = size(q);

    % 计算 mean_tensor_logdet
    mean_tensor_logdet = zeros(K, 1);
    for k = 1:K
        mt = squeeze(mean_tensor(k, :, :));
        mean_tensor_logdet(k) = log(det(mt));
    end

    updatedFreedom = zeros(K,1);
    v_grid = linspace(1.51, 30, 500);

    for k = 1:K
        qk = q(:,k);                      % n×1
        qlogdetsSum = sum(qk .* logdet);  % 标量
        qSum = sum(qk);                   % 标量
        mtdet_log = mean_tensor_logdet(k);% 标量

        obj_fun = @(v) (alpha-1)*log(v-1) - beta*v + ...
            (v-2)*qlogdetsSum + ...
            (3*v*log(v) -3*v -v*mtdet_log -log_multigamma(v)) * qSum;

        vals = arrayfun(obj_fun, v_grid);
        [~, idx] = max(vals);
        v_opt = v_grid(idx);

        updatedFreedom(k) = 2 * v_opt;
    end
end

% function updatedFreedom = updateFreedom(alpha, beta, q, d, mean_tensor)
%     % q: n×K
%     % d: n×6
%     % mean_tensor: K×6
% 
%     log_multigamma = @(v) 1.5*log(pi) + gammaln(v) + gammaln(v-0.5) + gammaln(v-1);
% 
%     mean_tensor_dets = calculateDets(mean_tensor); % K×1
%     dets = calculateDets(d); % n×1
%     logdets = log(dets);     % n×1
%     [n, K] = size(q);
% 
%     updatedFreedom = zeros(K,1);
%     v_grid = linspace(3.01, 30, 500);
% 
%     for k = 1:K
%         qk = q(:,k);              % n×1
%         qlogdetsSum = sum(qk .* logdets); % 标量
%         qSum = sum(qk);           % 标量
%         mtdet = mean_tensor_dets(k); % 标量
% 
%         obj_fun = @(v) (alpha-1)*log(v-1) - beta*v + ...
%             (v-2)*qlogdetsSum + ...
%             (3*v*log(v) -3*v -v*log(mtdet) -log_multigamma(v)) * qSum;
% 
%         vals = arrayfun(obj_fun, v_grid);
%         [~, idx] = max(vals);
%         v_opt = v_grid(idx);
% 
%         updatedFreedom(k) = 2 * v_opt;
%     end
% end



% function updatedFreedom = updateFreedom(alpha, beta, q, d, mean_tensor)
%     % update following equation S.10
%     % 输入:
%     %   alpha - 参数 \alpha
%     %   beta  - 参数 \beta
%     %   q     - 权重矩阵 (大小为 V x component)
%     %   d     - 原始张量 d，用于计算 \bar{d} (大小为 V x 6)
%     %   mean_tensor - 
%     %
%     % 输出:
%     %   updatedFreedom - 更新后的wishart分布的自由度
%     log_multigamma = @(v) 1.5*log(pi) + gammaln(v) + gammaln(v-0.5) + gammaln(v-1);
% 
%     mean_tensor_dets = calculateDets(mean_tensor);
%     dets = calculateDets(d);
% 
%     logdets = log(dets);
%     qlogdetsSum = sum( q .* logdets, 1);
%     qSum = sum(q, 1);
% 
%     [n, K] = size(q);
%     updatedFreedom = zeros(K, 1);
%     v_grid = linspace(3.01, 30, 500):
%     for k = 1:K
%         qk = q(:,k);
%         qlogdetsSum = sum(qk .* logdets);
%         qSum = sum(qk);
%         mtdet = mean_tensor_dets(k);
%         
% 
%     obj_fun = @(v) (alpha-1)*log(v-1) - beta*v + ...
%         (v-2)*qlogdetsSum + ...
%         (3*v*log(v) -3*v -v*log(mean_tensor_dets) -log_multigamma(v)) * qSum;
% 
%     v_grid = linspace(3.01, 30, 500);
%     vals = arrayfun(obj_fun, v_grid);
%     [~, idx] = max(vals);
%     v_opt = v_grid(idx);
% 
%     updatedFreedom = 2 * v_opt;
% end
% 
% 
% 
%     [n, nComponents] = size(q);
%     p = 3;
%     updatedFreedom = zeros(K, 1);
% 
%     % 1. 预先计算每个张量的行列式
%     dets = zeros(n,1);
%     D_list = cell(n,1);
%     for i = 1:n
%         d = diffusionTensors(i,:);
%         D = [d(1) d(4) d(5);
%              d(4) d(2) d(6);
%              d(5) d(6) d(3)];
%         D = D + 1e-8*eye(3);
%         dets(i) = det(D);
%         D_list{i} = D;
%     end
% 
%     mean_tensor_dets = 
% 
%     % 2. 多元Gamma函数的对数
%     log_multigamma = @(v) 1.5*log(pi) + gammaln(v) + gammaln(v-0.5) + gammaln(v-1);
% 
%     % 3. 对每个分量求解自由度
%     for k = 1:K
%         obj_fun = @(v) (alpha-1)*log(v-1)-beta*v+
% 
% 
% 
% 
% 
%     % 检查输入合法性
%     [V, component] = size(q);
%     if length(dv) ~= V
%         error('dv 的长度必须等于 q 的行数。');
%     end
%     if size(d, 1) ~= V
%         error('d 的行数必须等于 q 的行数。');
%     end
% 
%     % 常量定义
%     mean_d = mean(dv); % \bar{d} (行列式的均值)
% 
%     % 初始化输出
%     nd = zeros(component, 1);
%     vd = zeros(component, 1);
% 
%     % 对每个 component 进行计算
%     for j = 1:component
%         % 当前 component 的权重
%         qj = q(:, j);
% 
%         % 定义目标函数 (公式 S.9)
%         objective_function = @(v) ...
%             (alpha - 1) * log(v - 1) - beta * v + ...
%             (v - 2) * sum(qj .* log(abs(dv))) + ...
%             sum(qj) * (3 * v * log(v) - 3 * v - v * log(mean_d) - log(gamma(3 * v)));
% 
%         % 优化求解 \hat{v}_j^d
%         v_initial = 5.0; % 初始值
%         lb = 2.01; % 确保 v > 1
%         ub = 100; % 上界
%         options = optimoptions('fmincon', 'Display', 'off', 'Algorithm', 'interior-point');
%         v_opt = fmincon(@(v) -objective_function(v), v_initial, [], [], [], [], lb, ub, [], options);
% 
%         % 计算 \hat{n}_j^d (公式 S.9)
%         nd(j) = 2 * v_opt;
% 
%         % 计算 \hat{v}_j^d (公式 S.10)
%         vd(j) = mean_d / nd(j);
%     end
% end