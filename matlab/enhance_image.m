function out = enhance_image(img, method)
%ENHANCE_IMAGE Traditional low-light enhancement.
%   method: 'gamma' | 'histeq' | 'clahe' | 'brightness'
%   Note: Zero-DCE (AI) enhancement is implemented in Python/PyTorch.
    if nargin < 2, method = 'clahe'; end
    switch lower(method)
        case 'gamma'
            out = imadjust(img, [], [], 0.5);        % gamma < 1 brightens
        case 'histeq'
            if size(img, 3) == 3
                ycbcr = rgb2ycbcr(img);
                ycbcr(:,:,1) = histeq(ycbcr(:,:,1));
                out = ycbcr2rgb(ycbcr);
            else
                out = histeq(img);
            end
        case 'clahe'
            if size(img, 3) == 3
                lab = rgb2lab(img);
                lab(:,:,1) = adapthisteq(lab(:,:,1)/100, ...
                    'ClipLimit', 0.02, 'NumTiles', [8 8]) * 100;
                out = lab2rgb(lab, 'OutputType', 'uint8');
            else
                out = adapthisteq(img, 'ClipLimit', 0.02, 'NumTiles', [8 8]);
            end
        case 'brightness'
            out = imadjust(img, stretchlim(img, [0.01 0.99]), []);
        otherwise
            error('enhance_image:badMethod', 'Unknown method: %s', method);
    end
end
