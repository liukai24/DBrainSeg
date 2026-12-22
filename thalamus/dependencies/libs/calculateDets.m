function dets = calculateDets(tensors)
    K = size(tensors, 1);
    dets = zeros(K, 1);
    for k = 1:K
        d = tensors(k,:);
        D = [d(1) d(4) d(5);
             d(4) d(2) d(6);
             d(5) d(6) d(3)];
        dets(k) = det(D);
    end
end

