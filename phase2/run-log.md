# Run history

This record includes development runs that changed the computations. Source inspection, plotting and summaries of existing tables are not additional fits. Times are in UTC on 31 December 2026. All research data are synthetic and generated locally. The [protocol](protocol.md) was pushed at fe7d6d2 before any experiment.

| Time | Run | Disposition |
|---|---|---|
| 16:50 | First kernel suite, one thread, 7.4 s | All configured cells. Six shared large-circle misses with the explicit inverse. [Original regular and irregular tables](../code/results/kernel/explicit_inverse/) are kept. The remaining outputs are in [kernel/](../code/results/kernel/). |
| 16:51 | Same suite plus factored eigenbasis application on every circle design, 10.2 s | Every original CSV reproduced byte for byte. Only the multiplication order was changed for the extra solver evaluation. [Factored output](../code/results/kernel/circle.csv) met the fixed threshold. Both methods ship in the command. |
| 16:52 | Independent endpoint integral for the 100 Laplace ratios | Worst absolute difference from the full matrix method was about $2.2\times10^{-15}$. Implemented in [verify.py](../code/verify.py). |
| 16:53 | Fresh full kernel command including verification and plotting, 10.8 s | All CSVs again matched byte for byte. Used this run's figure. |
