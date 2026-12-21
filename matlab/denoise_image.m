function out = denoise_image(img, method)
%DENOISE_IMAGE Traditional denoising (Image Processing Toolbox).
%   out = denoise_image(img, method)
%   method: 'median' | 'gaussian' | 'bilateral' | 'nlm'
%   Note: DnCNN (AI) denoising is implemented in Python/PyTorch; MATLAB
%   Deep Learning Toolbox can import it via importONNXNetwork if exported.
    if nargin < 2, method = 'median'; end
    switch lower(method)
        case 'median'
            if size(img, 3) == 3
                out = cat(3, medfilt2(img(:,:,1), [5 5]), ...
                             medfilt2(img(:,:,2), [5 5]), ...
                             medfilt2(img(:,:,3), [5 5]));
            else
                out = medfilt2(img, [5 5]);
            end
        case 'gaussian'
            out = imgaussfilt(img, 1.0, 'FilterSize', 5);
        case 'bilateral'
            out = imbilatfilt(img, 0.1, 2);   % degree of smoothing, spatial sigma
        case 'nlm'
            if size(img, 3) == 3
                out = zeros(size(img), 'like', img);
                for c = 1:3
                    out(:,:,c) = imnlmfilt(img(:,:,c));
                end
            else
                out = imnlmfilt(img);
            end
        otherwise
            error('denoise_image:badMethod', 'Unknown method: %s', method);
    end
end
