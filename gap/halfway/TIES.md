# Did the generated image even look undecided to the classifier?

**Secondary measurement declared before any new halfway draws.** The guidance objective has a maximum at a binary tie. A finite sampler may fail to reach one. It would be misleading to call every guided failure an equally rewarded solution. This check uses only the fixed draws. It never affects training, sampling, the success metric or selection of a forecast.

Take the *actual final output*, including all three quantized channels for the scaled DDPM. Re-noise it six times at the low noise level σ = .1 from the uploaded reward check. Use the nearest channel-mean scale for the DDPM, as in the reward check. Use a separate stream (51000 + seed), paired across arms and classifiers. This is a probe of the final image, with no claim that the same classifier probabilities held during generation.

Compute $q=p_A/(p_A+p_B)$ and the absolute difference $|q-.5|$ separately for each noisy image and classifier. Average the absolute differences over the six copies and, for the pilot, the three classifiers. Opposing confident votes therefore do not register as a tie. For each arm use the network that guided it. Evaluate unguided outputs with the binary network or networks. For the two modes of the reject network retain its third probability even if this logit was switched off during sampling. Report the log reward with the original normalization for each arm.

* The near-tie group has average absolute difference ≤ .10. The average can include individual differences above .10. Show its size even if it is empty. It can have a high reject probability.
* As a check when ties are rare, take the most balanced fifth within each run of 120 (24 images, breaking exact ties by sample index). This is **relative**. Compare to all 120. Record the maximum difference in each fifth. A low rank need not mean a near tie.
* Report counts for the two geometric judges plus missing, extra and wrong numbers of components, apparent doubles, and the rotation diagnostics where available. Report the total and number of successes per denoiser seed. The groups overlap, and no randomization or inference about mechanism follows from conditioning on a final outcome. Keep binary, renormalized and full reject separate. A high score on geometry with a confident classifier or a low score with a near tie are both informative.

The [algebra](WHY_TIES.md) explains why a tie is underdetermined. The [forecast](FORECAST_PLAN.md) uses only the two known ends and fixed weights. None of the measurements on this page can enter the forecast.
