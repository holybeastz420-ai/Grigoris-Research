# What the judges can and cannot see

**Disclosure before reverse sampling.** The scoring freeze is commit `d3e55ec`. The [calibration counts](results/dev/controls.csv) and [per-image rows](results/dev/calibration/) use rendered images only. Fitting has started. There are zero new halfway sample arrays at the time of this addition. No success score, cutoff, guidance strength or hypothesis will change.

The strict judge found all 1,536 true centers (z in [.35,.65]) and accepted none of the 3,072 clean end examples as middle. Shift tolerance recovered 192/256 displaced true bars and 256/256 displaced centers for each other attribute. It does not undo subpixel sampling and edge effects. Both judges can call black a valid non-middle on some tasks. Count missing objects independently of the judge's category.

Both accepted 119/256 averages of paired short and long bars and 47/256 averages of paired dot spacings as middles. Matching the expected connected-component count removed none of these. All 256 averages on brightness are actual physical middles by linearity. The two-strip heuristic fired on all nine synthetic elbows, but also on **125/256 intact centered oblique bars**. It is inadequate by itself for estimating a mixture frequency. Report it as a flag. The exclusive “mixed” category is an accounting convention and does not certify a semantic mixture.

## Additional diagnostic, fixed now in response to these problems

For the six original tasks only, report how many hits violate simple necessary geometric conditions. These are sensitivity checks. They never promote a failure or enter the frozen tests. A rendered binary shape has exact intensities whereas a learned sample is noisy. A small violation may be visually benign. Passing a condition cannot verify a shape.

* At 4× supersampling a 2.5-pixel-thick horizontal bar contains a whole pixel row in its thickness. Its maximum intensity by column therefore has at most two partial columns, one at each end. Flag >2 column maxima strictly between .25 and .75 on the [0,1] display scale. An ideal middle has length >5.25 and at least four fully covered columns. Also flag <4 columns above .75.
* In the central spacing interval the centers are >5.75 pixels apart. A radius-1.5 disc contains the nearest pixel in full, since the farthest point in that pixel is at most √2 from the center. Thus two pixels above .75 must be separated by ≥5 columns. Test this and the usual component count. Require a peak >.75 on the other binary white-object tasks as well.
* Every lit pixel center of a straight bar has a point of that bar within √2/2. Projecting onto the width axis shows all centers fit in a strip of width ≤2.5+√2. Compute minimum width over directions normal to edges of the convex hull of pixels above .4. The minimum for a planar convex polygon occurs in such a direction, since between consecutive changes of supporting vertex the width is a positive sinusoid with negative second derivative. Flag a larger width. Count separately the conjunction of this violation and the original two-strip test. It excludes an ideal straight bar but could still be caused by unrelated artifacts, including stray light.
* For intensity just check component count in these additional diagnostics. Retain the analytic faded-image audit of the training labels. None of these task-specific checks is a forecast for unseen attributes.

[Implementation](physical.py). Also compare the flags on the exact same known calibration images as before. No further revisions in response to those checks.
## Result of the added checks

[Counts](results/dev/physical_controls.csv). They left all 1,536 true central renders unflagged. They flagged 119/119 of the original scored bar averages, 46/47 of the spacing averages and 0/256 of the true brightness averages. The joint width and strip check flagged all nine synthetic elbows and no intact central rotation. These are in-sample calibration checks. Thresholds, diagnostics and reporting order are now fixed. No generated sample was inspected for this decision.
