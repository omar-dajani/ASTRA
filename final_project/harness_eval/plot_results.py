"""The report's main plot: mean input tokens per case, per task and variant, with the spread of the three trial means.

    python3 plot_results.py         # writes results/input_tokens.png (needs matplotlib)
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from summarize import HERE, cases, summary  # noqa: E402

VARIANTS = [("base", "base (NanoAgent unchanged)", "#2a78d6"), ("stop", "stop rule", "#eb6834"), ("minhash", "MinHash filter", "#1baf7a")]
TASKS = ["solve-problem", "tag-concepts", "pack-context", "audit-trace", "audit-run"]
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a66", "#e6e5e0", "#fcfcfb"


def main() -> None:
    table = {(r["task"], r["variant"]): r for r in summary(cases())}
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    width = 0.26
    for i, (key, label, color) in enumerate(VARIANTS):
        xs, ys, lo, hi = [], [], [], []
        for t, task in enumerate(TASKS):
            r = table.get((task, key))
            if r is None:
                continue
            xs.append(t + (i - 1) * (width + 0.02))
            ys.append(r["input_tokens"])
            lo.append(r["input_tokens"] - r["input_tokens_trial_min"])
            hi.append(r["input_tokens_trial_max"] - r["input_tokens"])
        ax.bar(xs, ys, width, color=color, label=label, zorder=2)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
        if key == "stop":  # selective direct labels: the stop rule's change against base
            for x, task in zip(xs, [t for t in TASKS if (t, key) in table]):
                change = table[(task, key)]["input_vs_base"]
                top = table[(task, key)]["input_tokens_trial_max"]
                ax.text(x, top * 1.02 + 400, change, ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(TASKS)), TASKS, color=INK)
    ax.set_ylabel("Input tokens per case (mean)", color=INK)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK)
    ax.set_title("Input tokens per case by harness variant (DeepSeek V4 Flash, 3 trials of 3 cases)\n"
                 "Bars: mean over 9 cases. Whiskers: lowest and highest trial mean. Labels: stop rule vs. base.",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    out = HERE / "results" / "input_tokens.png"
    fig.savefig(out, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
