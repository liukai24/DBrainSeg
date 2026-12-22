% This functions crops a 3d volume using the boundaries provided by
% CropLabelVol
% Icropped=applyCropping(I,cropping)
%function Icropped=applyCropping(I,cropping)


%i1=cropping(1);
%j1=cropping(2);
%k1=cropping(3);

%i2=cropping(4);
%j2=cropping(5);
%k2=cropping(6);

%Icropped=I(i1:i2,j1:j2,k1:k2);


% This function crops a 3D or 4D volume using the boundaries provided by
% CropLabelVol
% Icropped = applyCropping(I, cropping)
function Icropped = applyCropping(I, cropping)

    % Extract cropping indices for the first 3 dimensions
    i1 = cropping(1);
    j1 = cropping(2);
    k1 = cropping(3);

    i2 = cropping(4);
    j2 = cropping(5);
    k2 = cropping(6);

    % Check if the input is 3D or 4D
    if ndims(I) == 3
        % For 3D data, crop directly
        Icropped = I(i1:i2, j1:j2, k1:k2);
    elseif ndims(I) == 4
        % For 4D data, crop the first 3 dimensions and keep the 4th dimension intact
        Icropped = I(i1:i2, j1:j2, k1:k2, :);
    else
        error('Input data must be either 3D or 4D');
    end
end