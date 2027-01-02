# Does two-sided guidance ask for an in-between, or just for an undecided image?   2 Jan 2027
Same pilot denoisers (one seed), same data, 120 samples per cell, 3 classifiers averaged. Only the classifier changes.
"+broken" adds a third class made by damaging TRAINING images (blank, cut, doubled, faded). No in-between is ever shown.
Strict pilot score, % correct in-betweens at weights 1 / 3 / 10 / 30:
| | 2-class | +broken |
|---|---|---|
| position | 0 / 0 / 0 / 0 | 0 / 2 / 17 / 30 |
| rotation | 0 / 0 / 1 / 0 | 0 / 2 / 1 / 0 |
| length (control) | 57 / 88 / 84 / 63 | 34 / 90 / 95 / 87 |
Prediction was: position >=20% (met only at weight 30), rotation up (FAILED), length >=70% at some weight (met).
Reward log p(A)+log p(B) under the +broken classifiers at noise 0.1, higher = more "halfway", medians:
| | real in-between | what guidance made (weight 10) |
|---|---|---|
| position | -13.9 | -15.5 |
| rotation | -8.9 | -6.6 |
| length | -7.3 | -5.8 |
Rotation output mixes a flat piece and an upright piece (L, T or detached), and scores ABOVE a real tilted bar.
NOTE length also scores above its real in-between yet succeeds, so "real one must score best" is NOT the full rule. What matters may be whether the best-scoring image is itself a valid one.
Limits: one denoiser seed, weights not tuned, rule not tested on new attributes.
Files: broken.py (experiment), probe3.py (reward), PRED_BROKEN.md (predictions written first). Needs data.py, data2.py, net.py, clf_lib.py from the earlier pilot zip.
