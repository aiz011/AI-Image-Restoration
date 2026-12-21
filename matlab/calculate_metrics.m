function metrics = calculate_metrics(reference, restored)
%CALCULATE_METRICS MSE, PSNR and SSIM against a clean reference image.
%   Both images must be the same size and the same scene; otherwise an
%   error is raised instead of returning a meaningless number.
    if ~isequal(size(reference), size(restored))
        error('calculate_metrics:sizeMismatch', ...
            'Reference and restored images must have identical size.');
    end
    diff = double(reference) - double(restored);
    metrics.mse  = mean(diff(:).^2);
    if metrics.mse == 0
        metrics.psnr = Inf;
    else
        metrics.psnr = 10 * log10(255^2 / metrics.mse);
    end
    metrics.ssim = ssim(restored, reference);   % Image Processing Toolbox
    fprintf('MSE = %.4f | PSNR = %.2f dB | SSIM = %.4f\n', ...
        metrics.mse, metrics.psnr, metrics.ssim);
end
