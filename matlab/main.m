%MAIN Hybrid AI-Based Image Restoration System - MATLAB implementation.
%   Standalone and independently testable. Run from the matlab/ folder:
%       main
%   It creates a synthetic test image (or loads matlab_input.png exported
%   from the Python app), applies traditional DIP restoration, evaluates
%   against ground truth where available, and saves outputs to ../outputs/.
%   AI models (DnCNN, Zero-DCE) run in the Python/PyTorch application.
clear; clc; close all;

inputPath = fullfile('..', 'matlab_input.png');
if exist(inputPath, 'file')
    img = imread(inputPath);
    groundTruth = [];
    fprintf('Loaded exported input: %s\n', inputPath);
else
    % Synthetic ground truth so metrics below are valid and reproducible.
    [x, y] = meshgrid(1:256, 1:256);
    groundTruth = uint8(cat(3, x, y, 128 + 60 * sin(x / 18) .* cos(y / 18)));
    groundTruth(60:120, 60:120, :) = 220;
    circle = (x - 180).^2 + (y - 170).^2 <= 40^2;   % filled circle, no extra toolbox
    for c = 1:3
        channel = groundTruth(:,:,c);
        vals = [30 160 200]; channel(circle) = vals(c);
        groundTruth(:,:,c) = channel;
    end
    img = imnoise(groundTruth, 'gaussian', 0, 0.01);   % sigma ~ 25
    fprintf('No matlab_input.png found - using synthetic noisy test image.\n');
end

tic; denoised = denoise_image(img, 'median');    t1 = toc;
tic; enhanced = enhance_image(img, 'clahe');     t2 = toc;
blurred  = imgaussfilt(img, 3, 'FilterSize', 15);
tic; deblurred = deblur_image(blurred, 'wiener_gaussian'); t3 = toc;
fprintf('Median denoise: %.3f s | CLAHE: %.3f s | Wiener deblur: %.3f s\n', t1, t2, t3);

if ~exist(fullfile('..', 'outputs'), 'dir'), mkdir(fullfile('..', 'outputs')); end
imwrite(denoised,  fullfile('..', 'outputs', 'matlab_denoised.png'));
imwrite(enhanced,  fullfile('..', 'outputs', 'matlab_enhanced.png'));
imwrite(deblurred, fullfile('..', 'outputs', 'matlab_deblurred.png'));

if ~isempty(groundTruth)
    fprintf('Noisy input vs ground truth:  '); calculate_metrics(groundTruth, img);
    fprintf('Median denoised vs GT:        '); calculate_metrics(groundTruth, denoised);
end
compare_results(img, denoised, 'Median denoised (MATLAB)');
fprintf('Done. Outputs saved in ../outputs/ (matlab_*.png).\n');
