function compare_results(original, restored, restoredTitle)
%COMPARE_RESULTS Side-by-side figure + histograms, saved to outputs/.
    if nargin < 3, restoredTitle = 'Restored'; end
    fig = figure('Name', 'Original vs Restored', 'NumberTitle', 'off');
    subplot(2, 2, 1); imshow(original); title('Original');
    subplot(2, 2, 2); imshow(restored); title(restoredTitle);
    subplot(2, 2, 3);
    if size(original, 3) == 3
        histogram(original(:,:,1), 'FaceColor', 'r'); hold on;
        histogram(original(:,:,2), 'FaceColor', 'g');
        histogram(original(:,:,3), 'FaceColor', 'b'); hold off;
    else
        histogram(original);
    end
    title('Original histogram'); xlabel('Intensity'); ylabel('Pixels');
    subplot(2, 2, 4);
    if size(restored, 3) == 3
        histogram(restored(:,:,1), 'FaceColor', 'r'); hold on;
        histogram(restored(:,:,2), 'FaceColor', 'g');
        histogram(restored(:,:,3), 'FaceColor', 'b'); hold off;
    else
        histogram(restored);
    end
    title('Restored histogram'); xlabel('Intensity'); ylabel('Pixels');
    if ~exist(fullfile('..', 'outputs'), 'dir')
        mkdir(fullfile('..', 'outputs'));
    end
    saveas(fig, fullfile('..', 'outputs', 'matlab_comparison.png'));
end
