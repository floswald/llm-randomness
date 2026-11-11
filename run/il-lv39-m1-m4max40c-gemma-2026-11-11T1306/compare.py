"""Compare this run's raw Gemma outputs with other runs.
Usage: python compare.py this.csv label1=path1.csv [label2=path2.csv ...]"""
import sys, pandas as pd
k = ["firm", "temperature", "run"]
this = pd.read_csv(sys.argv[1])
for arg in sys.argv[2:]:
    n, p = arg.split("=", 1)
    m = this.merge(pd.read_csv(p), on=k, suffixes=("", "_o"))
    for t, g in m.groupby("temperature"):
        print(f"this vs {n:52s} T={t}: rows={len(g)} identical output={(g.output == g.output_o).mean():.1%}")
