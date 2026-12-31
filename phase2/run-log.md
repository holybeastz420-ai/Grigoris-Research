# Run history

This record includes development runs that changed the computations. Source inspection, plotting and summaries of existing tables are not additional fits. Times are in UTC on 31 December 2026. All research data are synthetic and generated locally. The [protocol](protocol.md) was pushed at fe7d6d2 before any experiment.

| Time | Run | Disposition |
|---|---|---|
| 16:50 | First kernel suite, one thread, 7.4 s | All configured cells. Six shared large-circle misses with the explicit inverse. [Original regular and irregular tables](../code/results/kernel/explicit_inverse/) are kept. The remaining outputs are in [kernel/](../code/results/kernel/). |
| 16:51 | Same suite plus factored eigenbasis application on every circle design, 10.2 s | Every original CSV reproduced byte for byte. Only the multiplication order was changed for the extra solver evaluation. [Factored output](../code/results/kernel/circle.csv) met the fixed threshold. Both methods ship in the command. |
| 16:52 | Independent endpoint integral for the 100 Laplace ratios | Worst absolute difference from the full matrix method was about $2.2\times10^{-15}$. Implemented in [verify.py](../code/verify.py). |
| 16:53 | Fresh full kernel command including verification and plotting, 10.8 s | All CSVs again matched byte for byte. Used this run's figure. |

| Time | Run | Disposition |
|---|---|---|
| 16:56 | 410 nonlinear fits, three workers, 115 s | 240 main and 170 controls. [Seed table](../code/results/training/fits.csv), [trajectories](../code/results/training/fits_trace.csv), [predictions](../code/results/training/fits_predictions.npz). 377 stopped at tolerance. All 33 cap stops retained, including the 30 outside the fit criterion. |
| 16:57 | 25 disk and quadrant fits, one worker alongside the main sweep, 191 s | All ran 50 epochs. [Seed table](../code/results/training/support.csv), [trajectories](../code/results/training/support_trace.csv), [predictions](../code/results/training/support_predictions.npz). MLP gradient check had maximum discrepancy $3.68\times10^{-10}$ or less. |
| 17:00 | Explanatory checks added after observing the results | [Expected initial-output error](../code/results/training/initialization_risk.csv), [training floors and conditioning](../code/results/training/fit_diagnostics.csv). Replayed the ten primary fits to inspect [individual derivative jumps](../code/results/training/local_jumps.csv) and retain [trained parameters](../code/results/training/primary_weights.npz). No output change in replay. These runs supply no additional independent seeds. |
| 17:03 | One-command full reproduction, three workers, 200.2 s | Fresh directory. Ran both kernel solvers, all 410 main and control fits, all 25 support fits and the ten primary inspections. All 15 kernel and 16 training artifacts, including arrays and figures, matched byte for byte. |

All 435 distinct training runs appear in the reported data. Repetitions verify reproduction and are excluded from sample counts. No optimizer settings, seeds, targets or criteria were changed after trials began.
