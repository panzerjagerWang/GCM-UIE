# Predictions for the fresh LSUI test set (written before any model was evaluated on it)

Written 2026-12-08, before `eval_fresh.py` was run. Test set: the 1,548 LSUI pairs of the original release that do not
match any image of the benchmark compilation (`fresh_lsui_split.json`). All models are the frozen 40-epoch runs of the
manuscript (last checkpoint), with all of their seeds; nothing is retrained or tuned.

Comparisons (paired per image, hierarchical bootstrap over seeds and images, Wilcoxon with Holm over the family):

1. With Shallow-UWNet and UWCNN, the in-network global branch raises PSNR against the network alone, and its interval
   excludes zero.
2. With both networks, the in-network branch exceeds WPC, and the interval of the difference excludes zero.
3. WPC added to the in-network branch changes PSNR by less than 0.2 dB in either direction (equivalence margin 0.2 dB:
   the 95% interval of the difference lies inside -0.2 to +0.2 dB).
4. The global-only colour correction gains at least as much as WPC (its difference to WPC is not below -0.2 dB).
5. The per-image PSNR change of WPC against the network alone correlates positively with the measured red attenuation
   (Spearman rho > 0), and images in the top third of red attenuation gain more than images in the bottom third.
6. With FA+Net and the hybrid network, WPC does not raise PSNR (interval includes zero or lies below it).

The equivalence margin of 0.2 dB is fixed here, before the evaluation, and is used for all equivalence statements on
this test set.
