function out = deblur_image(img, method)
%DEBLUR_IMAGE Classical deblurring. Needs an assumed PSF; see report for limits.
%   method: 'wiener_gaussian' | 'wiener_motion' | 'unsharp'
    if nargin < 2, method = 'wiener_gaussian'; end
    switch lower(method)
        case 'wiener_gaussian'
            psf = fspecial('gaussian', 15, 3);
            out = deconvwnr(img, psf, 0.01);         % NSR = 0.01
        case 'wiener_motion'
            psf = fspecial('motion', 15, 0);         % length 15, angle 0
            out = deconvwnr(img, psf, 0.01);
        case 'unsharp'
            out = imsharpen(img, 'Radius', 2, 'Amount', 1.5);
        otherwise
            error('deblur_image:badMethod', 'Unknown method: %s', method);
    end
end
