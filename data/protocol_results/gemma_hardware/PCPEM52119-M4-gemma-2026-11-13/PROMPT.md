# Launching prompt for this run

Run requested by floswald, driven by a Claude Code session started over SSH
on this Mac mini, as part of the Gemma hardware-reproducibility campaign
(PR #25/#28/#33, HARDWARE-GEMMA-REPORTING.md). This machine was originally
planned as 'the M1 Mac mini' but turned out to be Apple M4 (base, 10-core:
4P+6E) -- a second M4 data point alongside the M4 Max (Mac Studio) already
tested.

Deviation from HARDWARE-GEMMA-REPORTING.md by explicit instruction: no
START/progress/END comments posted on PR #33. Reporting goes directly into
this run's results PR body and this README, nowhere else.

Note: the Claude Code session that drove step 2/3/6 was interrupted by an
SSH disconnect after step 6 finished (exit 0, all outputs written) but
before the git commit / results-PR step. That bookkeeping step was
completed afterwards by a second Claude Code session, run remotely over
SSH from floswald's laptop, using the already-completed run's output files
unchanged.

3ee413fcab0f2d04dea760a0c7196e9c88a3d632
