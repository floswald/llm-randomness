"""Compare this run's raw Gemma outputs with the paper (data/ at cd9c146) and the
2026-11-10 runs on the same machine (branch run/gemma-local-2026-11-10).
Usage: python compare.py this.csv paper.csv ref.csv latest.csv"""
import sys, pandas as pd
k = ["firm", "temperature", "run"]
this, *others = [pd.read_csv(p) for p in sys.argv[1:5]]
names = ["paper (cd9c146)", "2026-11-10 venv-reference", "2026-11-10 venv-latest"]
for n, o in zip(names, others):
    m = this.merge(o, on=k, suffixes=("", "_o"))
    for t, g in m.groupby("temperature"):
        print(f"this vs {n:28s} T={t}: rows={len(g)} identical output={(g.output == g.output_o).mean():.1%}")
