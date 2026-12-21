# Project Report Outline (BS Data Science)
## Chapter 1 - Introduction
Background (noise, low light, blur in everyday imaging); problem statement;
objectives (three restoration tasks, hybrid AI + traditional DIP, honest
evaluation, CPU-only); scope and limitations.
## Chapter 2 - Literature Review
Traditional restoration (median/Gaussian/bilateral/NLM, HE/CLAHE/gamma,
Wiener deconvolution); deep denoising (DnCNN residual learning, Zhang et
al. 2017); low-light enhancement (Zero-DCE zero-reference curve estimation,
Guo et al. 2020); related work and gaps. Cite only papers you actually read.
## Chapter 3 - Methodology
Datasets (SIDD, LOL, BSDS500 + synthetic benchmark); algorithms (equations
for Wiener filter, gamma, CLAHE, DnCNN residual, Zero-DCE curve);
architecture diagram; implementation (Python/Streamlit/PyTorch + MATLAB);
evaluation metrics (MSE/PSNR/SSIM definitions, reference requirement).
## Chapter 4 - Results and Discussion
Use `scripts/evaluate.py` output (synthetic benchmark) + your own runs on
SIDD/LOL subsets. Tables: method vs PSNR/SSIM/time. Figures: before/after
and comparison-slider screenshots. Discuss where AI beats traditional
(Gaussian noise, low light) and where it does not (salt-and-pepper,
over-enhancement, PSF mismatch). Never copy paper numbers as your results.
## Chapter 5 - Conclusion and Future Work
Achievements vs objectives; limitations; future work (deep deblurring,
fine-tuning on SIDD, Zero-DCE++, batch/API, ONNX/MATLAB import).
## References
Zhang et al. 2017 (DnCNN); Guo et al. 2020 (Zero-DCE); Buades et al. 2005
(NLM); Zuiderveld 1994 (CLAHE); Wang et al. 2004 (SSIM); dataset papers
(SIDD - Abdelhamed et al. 2018; LOL - Wei et al. 2018; BSDS500 - Arbelaez
et al. 2011). Verify each citation before submission.
