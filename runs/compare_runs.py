"""Compare committed paper Gemma outputs (be9fd02) with runs/venv-latest and
runs/venv-reference. Run from the repo root: python runs/compare_runs.py"""
import io, subprocess, sys
import pandas as pd
sys.path.insert(0, "src")
from llm_randomness.providers import gemma as gm

def git_csv(path, rev="be9fd02"):
    return pd.read_csv(io.StringIO(subprocess.check_output(["git", "show", f"{rev}:{path}"]).decode()))

C = "gemma_200runs_2temps_combined.csv"; R = "gemma_sentiment_regressions.csv"
gen = {"paper (be9fd02)": git_csv(f"data/{C}"),
       "venv-latest": pd.read_csv(f"runs/venv-latest/data/{C}"),
       "venv-reference": pd.read_csv(f"runs/venv-reference/data/{C}")}
reg = {"paper (be9fd02)": git_csv(f"data/{R}"),
       "venv-latest": pd.read_csv(f"runs/venv-latest/data/{R}"),
       "venv-reference": pd.read_csv(f"runs/venv-reference/data/{R}")}
for d in gen.values():
    d["tone"] = d["output"].map(gm.digitize_sentiment)

print("== Tone counts ==")
for k, d in gen.items():
    print(f"{k:16}", {t: d[d.temperature == t].tone.value_counts().sort_index().to_dict() for t in (0.0, 1.5)})

print("\n== Temperature 0: per-firm tone (constant across runs?) ==")
t0 = {}
for k, d in gen.items():
    g = d[d.temperature == 0.0].groupby("firm")
    print(f"{k:16} firms with >1 distinct tone over 200 runs: {(g.tone.nunique() > 1).sum()}; "
          f"distinct raw outputs at T=0: {sorted(d[d.temperature == 0.0].output.unique())}")
    t0[k] = g.tone.first()
t0 = pd.DataFrame(t0)
for a, b in [("paper (be9fd02)", "venv-latest"), ("paper (be9fd02)", "venv-reference"), ("venv-latest", "venv-reference")]:
    diff = t0[t0[a] != t0[b]]
    print(f"T=0 tone differs, {a} vs {b}: {len(diff)} firms {diff.to_dict('index') if len(diff) else ''}")

print("\n== Temperature 1.5: raw output identical row-by-row (firm, run)? ==")
key = ["firm", "temperature", "run"]
for a, b in [("paper (be9fd02)", "venv-latest"), ("paper (be9fd02)", "venv-reference"), ("venv-latest", "venv-reference")]:
    m = gen[a][gen[a].temperature == 1.5].merge(gen[b][gen[b].temperature == 1.5], on=key, suffixes=("_a", "_b"))
    print(f"{a} vs {b}: {len(m)} rows, tone equal {(m.tone_a == m.tone_b).mean():.3%}, raw output equal {(m.output_a == m.output_b).mean():.3%}")

print("\n== Regressions ==")
for k, r in reg.items():
    s = r.groupby("temperature").agg(coef_mean=("coef", "mean"), coef_sd=("coef", "std"), t_mean=("t", "mean"),
                                     share_p_lt_10=("p", lambda p: (p < 0.10).mean()), n=("n", "median"))
    print(k); print(s.round(6).to_string())

print("\n== Returns snapshots (same-day downloads) ==")
s1 = pd.read_csv("runs/venv-latest/reanalysis/gemma_returns_snapshot.csv", index_col="firm")
s2 = pd.read_csv("runs/venv-reference/data/gemma_returns_snapshot.csv", index_col="firm")
print(f"latest {s1.fetched_at_utc.iloc[0]} vs reference {s2.fetched_at_utc.iloc[0]}: same tickers {set(s1.index) == set(s2.index)}, "
      f"max |diff| {(s1['return'] - s2['return']).abs().max():.2e}")
rl = pd.read_csv("runs/venv-latest/reanalysis/gemma_sentiment_regressions.csv")
print("venv-latest reanalysis vs original venv-latest regressions, max |coef diff|:",
      (rl.set_index(["temperature", "run"]).coef - reg["venv-latest"].set_index(["temperature", "run"]).coef).abs().max())

print("\n== Decomposition at T=0: paper tones x today's returns ==")
sent = gen["paper (be9fd02)"]
r = gm.regress_one_run(sent, s2["return"], 0.0, 0)
print(f"paper T=0 tones with 2026-11-10 returns: coef {r['coef']:.6f}, n {r['n']}  "
      f"(paper reported {reg['paper (be9fd02)'].query('temperature == 0').coef.iloc[0]:.6f}, "
      f"n {reg['paper (be9fd02)'].query('temperature == 0').n.iloc[0]})")
