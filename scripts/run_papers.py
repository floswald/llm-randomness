#!/usr/bin/env python3
"""Part 1 -- LLM mentions in the academic literature. Reproduces Figures 1, A1, A2.

Ported from the original notebook, no longer shipped (the config/setup/fetch/QA/plot cells,
in the same order). Needs OPENALEX_API_KEY (free) to page past 200 results per query.
The query covers publications from 2020-01-01 to the fixed end date 2026-10-31.

Usage:
    python scripts/run_papers.py                 # fetch (resumable), then plot
    python scripts/run_papers.py --fetch-only    # fetch only, no figures
    python scripts/run_papers.py --skip-fetch    # plot from the shipped data/llm_mentions.xlsx, offline
    python scripts/run_papers.py --sleep 0.1
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from llm_randomness.papers import fetch as F
from llm_randomness.papers import market_share as M


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sleep", type=float, default=0.2, help="seconds between OpenAlex requests. Default: 0.2")
    p.add_argument("--start-date", default=F.START, help=f"OpenAlex publication-date window start. Default: {F.START}")
    p.add_argument("--end-date", default=F.END, help=f"OpenAlex publication-date window end (fixed). Default: {F.END}")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fetch-only", action="store_true", help="query OpenAlex and stop before the figures")
    mode.add_argument("--skip-fetch", action="store_true",
                      help="make no OpenAlex request; plot from the existing workbook")
    return p.parse_args()


def main():
    args = parse_args()

    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    wb_path = str(data_dir / "llm_mentions.xlsx")

    print("OpenAlex Premium key:", "set (limit tied to key, not IP)" if M.API_KEY else "not set (free polite pool)")
    selected = F.load_journals()
    print(f"{len(selected)} journals | {len(M.MODELS)} models + {len(M.CONCEPTS)} concepts "
          f"| years {M.YEARS[0]}-{M.YEARS[-1]}")
    print("workbook ->", wb_path)

    # fetch -- resumable, safe to interrupt and re-run; writes ONLY the xlsx workbook
    if args.skip_fetch:
        if not os.path.exists(wb_path):
            raise SystemExit(f"--skip-fetch: {wb_path} does not exist")
        print("Skipping the OpenAlex fetch (--skip-fetch)")
    else:
        F.fetch_workbook(wb_path, sleep=args.sleep, start_date=args.start_date, end_date=args.end_date)
    if args.fetch_only:
        print("Stopping after the fetch (--fetch-only)")
        return

    # load, compute the denominator, and drop near-certain false positives
    xl = pd.read_excel(wb_path, sheet_name=None)
    papers_raw, totals = xl["papers"].drop_duplicates(), xl["totals"]
    den = totals.assign(papers=pd.to_numeric(totals["papers"])).groupby("year")["papers"].sum()

    flagged = F.flag_matches(papers_raw)
    papers = flagged[~(flagged["pre_release"] | flagged["stale_match"])].copy()
    print(f"{papers_raw['openalex_id'].nunique()} papers matched | false-positive filter dropped "
          f"{len(papers_raw) - len(papers)} of {len(papers_raw)} rows")
    print("\npapers per year (the denominator):")
    print(den.astype(int).to_string())

    plot_umbrella_adoption(papers, den, M, fig_dir)
    plot_open_vs_closed(papers, den, fig_dir)
    plot_provider_mindshare(papers, den, M, fig_dir)
    print(f"\nFigures saved to {fig_dir}")


def plot_umbrella_adoption(papers, den, M, fig_dir):
    """Figure 1 -- term frequency by year (foundation model -> replaced by 'any model name')."""
    import matplotlib.pyplot as plt

    concepts = papers[papers["provider"] == M.CONCEPT_PROVIDER]
    concepts = concepts[concepts["model"] != "foundation model"]
    cshare = (concepts.drop_duplicates(["openalex_id", "model"])
              .groupby(["model", "year"])["openalex_id"].nunique()
              .unstack(fill_value=0).reindex(columns=den.index, fill_value=0))
    cshare_pct = (100 * cshare.div(den, axis=1)).round(2)
    models_df = papers[papers["provider"] != M.CONCEPT_PROVIDER]
    cshare_pct.loc["any model name"] = (
        100 * models_df.groupby("year")["openalex_id"].nunique() / den
    ).reindex(den.index).fillna(0).round(2)

    union = pd.concat([concepts[["openalex_id", "year"]], models_df[["openalex_id", "year"]]]).drop_duplicates()
    any_concept = (100 * union.groupby("year")["openalex_id"].nunique() / den).reindex(den.index).fillna(0).round(2)

    ax = cshare_pct.T.plot(marker="o", figsize=(8, 4), alpha=0.6)
    any_concept.plot(ax=ax, color="black", linewidth=2.5, marker="o", zorder=5, label="any of the above")
    ax.set_ylabel("% of papers", fontsize=13)
    ax.set_xlabel("")
    ax.legend(loc="upper left", fontsize=10)
    ax.xaxis.label.set_visible(False)
    ax.tick_params(axis="both", labelsize=13)
    plt.tight_layout()
    ax.figure.savefig(fig_dir / "umbrella_adoption.pdf", bbox_inches="tight")
    plt.close(ax.figure)


def plot_open_vs_closed(papers, den, fig_dir):
    """Figure A1 -- open- vs closed-weights adoption over time."""
    import matplotlib.pyplot as plt

    mw = papers[papers["weights"].isin(["open", "closed"])]
    opn = mw[mw["weights"] == "open"].groupby("year")["openalex_id"].nunique()
    cls = mw[mw["weights"] == "closed"].groupby("year")["openalex_id"].nunique()
    wpct = pd.DataFrame({"open-weights": 100 * opn / den, "closed-weights": 100 * cls / den}
                         ).reindex(den.index).fillna(0).round(2)
    ax = wpct.plot(marker="o", figsize=(8, 4), color={"open-weights": "tab:green", "closed-weights": "tab:red"})
    ax.set_ylabel("% of papers")
    ax.set_xlabel("")
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    ax.figure.savefig(fig_dir / "open_vs_closed.pdf", bbox_inches="tight")
    plt.close(ax.figure)


def plot_provider_mindshare(papers, den, M, fig_dir):
    """Figure A2 -- provider mindshare among model mentions, stacked area."""
    import matplotlib.pyplot as plt

    TOP_N = 7
    models = papers[papers["provider"] != M.CONCEPT_PROVIDER]
    pp = models.drop_duplicates(["openalex_id", "provider"])
    py = pp.groupby(["provider", "year"]).size().unstack(fill_value=0)
    share = 100 * py.div(py.sum(0), axis=1)
    RANK_YEARS = 2
    recent = sorted(share.columns)[-RANK_YEARS:]
    top = list(share.reindex(columns=recent).fillna(0).sum(1).sort_values(ascending=False).index[:TOP_N])
    mind = share.loc[top].copy()
    if len(share) > TOP_N:
        mind.loc["Other"] = share.drop(index=top).sum(0)
    mind = mind.reindex(columns=den.index).fillna(0)
    provs = [p for p in mind.index if p != "Other"]
    order = provs + (["Other"] if "Other" in mind.index else [])
    ALPHA = 0.69
    n = len(provs)
    cmap = plt.cm.viridis
    palette = [cmap(i / max(n - 1, 1)) for i in range(n)]
    colors = palette + (["0.85"] if "Other" in mind.index else [])
    ax = mind.loc[order].T.plot.area(figsize=(8, 4), color=colors, linewidth=0, alpha=ALPHA)
    ax.set_ylim(0, 100)
    ax.set_ylabel("mention share (%)")
    ax.set_xlabel("year")
    ax.xaxis.label.set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    plt.tight_layout()
    ax.figure.savefig(fig_dir / "provider_share.pdf", bbox_inches="tight")
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
