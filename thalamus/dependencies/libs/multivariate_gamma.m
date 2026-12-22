function val = multivariate_gamma(p, a)
    % 多元伽马函数 Γ_p(a)
    val = pi^(p*(p-1)/4);
    for j = 1:p
        val = val * gamma(a + (1-j)/2);
    end
end
