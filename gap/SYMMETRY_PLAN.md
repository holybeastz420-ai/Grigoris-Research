# Separating the classifier and the horizontal nuisance

The initial fixed-center classifier controls **failed** on the cyclic network even after bar recentering by template search. At λ = 3, 119/120 length samples were valid up to translation but only 21/120 were intermediate. The coordinate variant scored 109/120 up to translation and 101/120 with the original judge. The same unmodified position classifiers gave 58/120 middles on the cyclic network and 0/120 on the coordinate variant. Until a length control passes for a specified protocol, the corresponding position difference cannot establish that guidance works.

## Nuisance-aware control, prior to testing it

When x is a nuisance (length), train the **same** three classifiers with uniformly rolled bars, one deterministic random integer offset per training example. Do not change the denoiser, steps, optimizer, labels, classifier architecture, σ distribution, λ, or position classifiers. Use these same length classifiers on the cyclic and coordinate models, and on the pilot. For position, rolling x would change the task. The position arms therefore remain exactly the same. This is a new control for the original position test and does not supersede the first failed control. Evaluate endpoint classification on fresh centered and rolled images at several noise levels, then sample the full original λ grid on seed 0. Keep λ = 3 as the primary value throughout. Record the original validity and middle count, and length after the fixed first-moment recentering in orbit.py (no template-dependent choice of shift). Require ≥70% valid and ≥40% middle after that recentering. Also compare literal template scores before recentering. Hypothesis: supplying x as a nuisance at classifier training will recover middle lengths under separate guidance. If it fails, retain the negative result.

## Replication and inference

Repeat pilot, cyclic and coordinate denoisers on fresh seeds 1–4, sharing data seeds, classifiers and evaluation noise within the comparison. Report seed 0 separately from the confirmation where relevant. For the separate classifier retain λ = 0 and 3 for all repeats, using both original and augmented length classifiers. Hold the same three classifiers fixed across all five fits so variability concerns the denoisers. Use generated counts and paired seed differences, with Student intervals (n = 5, df = 4). Distinguish three questions.

- Does removing x access raise the **absolute** rate of valid novel positions by 20 points or more?
- How much of that increase was already present before applying guidance? Report the difference of differences, gated on the same-procedure length check.
- Does either arm exceed the success expected under uniformly random translations of its own images? Report all-draw and per-orbit rates. A centered ordinary dot is a translated endpoint, so an architecture forcing uniform x can create it by construction.
