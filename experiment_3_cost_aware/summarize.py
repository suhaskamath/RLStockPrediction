"""Matched-date strategy comparisons and figures for the two SPY test periods."""
from pathlib import Path
import numpy as np
import pandas as pd

from market import BASE_FEE, CAPITAL, PERIODS, sharpe
from model import AWARE, DOUBLE

REPLICATES = 4000
BLOCK = 21


def bootstrap_sharpe(a, b, seed=27):
    """Percentile CI for the primary ensemble minus comparator, resampling dates together."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n != len(b) or n < BLOCK:
        raise ValueError("Paired series must have the same length and cover one full block.")
    rng = np.random.default_rng(seed)
    diffs = []
    for first in range(0, REPLICATES, 100):
        count = min(100, REPLICATES - first)
        starts = rng.integers(n, size=(count, int(np.ceil(n / BLOCK)), 1))
        idx = ((starts + np.arange(BLOCK)) % n).reshape(count, -1)[:, :n]
        def scores(values):
            samples = values[idx]
            sd = samples.std(axis=1, ddof=1)
            return np.divide(np.sqrt(252) * samples.mean(axis=1), sd,
                             where=sd > 1e-12, out=np.zeros(count))
        diffs.extend(scores(a) - scores(b))
    return sharpe(a) - sharpe(b), *np.quantile(diffs, [0.025, 0.975])


def paired_intervals(daily):
    records = []
    for (ticker, period, fee), frame in daily.groupby(["ticker", "period", "fee"]):
        if fee != BASE_FEE:
            continue
        for panel in ("primary", "repeat"):
            series = frame[frame.group.isin([panel, "benchmark"])].pivot(
                index="date", columns="method", values="net_return").sort_index()
            if series.isna().any().any():
                raise ValueError("Comparator trading dates differ")
            for opponent in (DOUBLE, "Buy and hold", "MA 5/20"):
                delta, low, high = bootstrap_sharpe(series[AWARE], series[opponent])
                records.append(dict(ticker=ticker, period=period, fee=fee, panel=panel,
                                    comparator=opponent, delta_sharpe=delta, lower95=low,
                                    upper95=high, sessions=len(series)))
    return pd.DataFrame(records)


def spy_figure(daily, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    colors = {AWARE: "#00695c", DOUBLE: "#60759b", "Buy and hold": "#302e35", "MA 5/20": "#c06513"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.5), height_ratios=[3.2, 1], sharex="col")
    for col, label in enumerate(PERIODS):
        group = daily[(daily.ticker == "SPY") & (daily.period == label) &
                      (daily.fee == BASE_FEE) & daily.group.isin(["primary", "benchmark"])]
        for method, color in colors.items():
            data = group[group.method == method].sort_values("date")
            ax, exposure = axes[:, col]
            ax.plot(data.date, data.equity, color=color, label=method,
                    lw=1.9 if method == AWARE else 1.2, ls="--" if method == DOUBLE else "-")
            if method == AWARE:
                # Monthly fraction of sessions exposed after execution at the open.
                held = data.set_index("date").position.resample("MS").mean()
                exposure.bar(held.index, held * 100, width=21, align="edge", color=color)
        ax.set_title("2020–2024  ·  previously studied" if col == 0 else "2025  ·  additional holdout",
                     loc="left", fontsize=12, weight="bold")
        ax.axhline(CAPITAL, color="#999999", lw=0.6, zorder=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x/1000:g}k"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        other = ax.secondary_yaxis("right", functions=(lambda x: 100*(x/CAPITAL-1),
                                                       lambda p: CAPITAL*(1+p/100)))
        other.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
        other.set_ylabel("Cumulative return", fontsize=9)
        exposure.set_ylim(0, 105)
        exposure.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
        for a in (ax, exposure):
            a.grid(axis="y", alpha=.2)
            a.spines[["top", "right"]].set_visible(False)
            a.tick_params(labelsize=9)
    axes[0, 0].set_ylabel("Portfolio value")
    axes[1, 0].set_ylabel("Sessions long\neach month")
    fig.suptitle("SPY • Net performance at a 0.10% one-way fee",
                 fontsize=17, weight="bold", x=.07, ha="left")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.065,.94),
               ncol=4, frameon=False, fontsize=10)
    fig.subplots_adjust(top=.81, left=.08, right=.93, bottom=.10, hspace=.18, wspace=.31)
    fig.savefig(out / "spy_performance.png", dpi=150, facecolor="white")
    plt.close(fig)


def summarize(out):
    out = Path(out)
    daily = pd.read_csv(out / "daily.csv.gz", parse_dates=["date"],
                        dtype={"period": str}, keep_default_na=True)
    stats = pd.read_csv(out / "metrics.csv", dtype={"period": str})
    stats[stats.group.isin(["primary", "repeat", "benchmark"])].to_csv(
        out / "ensemble_and_benchmarks.csv", index=False)
    columns = ["total_return", "sharpe", "ann_vol", "max_drawdown", "trades", "fees_usd", "turnover", "exposure"]
    seeds = stats[stats.group == "single"].groupby(["ticker", "period", "fee", "method"])[columns]
    seed_summary = seeds.agg(["mean", "std"])
    seed_summary.columns = ["_".join(key) for key in seed_summary.columns]
    seed_summary.reset_index().to_csv(out / "seed_summary.csv", index=False)
    paired_intervals(daily).to_csv(out / "paired_sharpe.csv", index=False)
    spy_figure(daily, out)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    summarize(parser.parse_args().results)
