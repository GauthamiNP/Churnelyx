"""Static charts for the report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEAL, ORANGE, INK, MUTED, GRID = "#0d9488", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12,
})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def leakage(table, path):
    names, x, w = [n.replace(" (", "\n(") for n in table], np.arange(len(table)), 0.36
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for shift, key, color, label in (
        (-0.19, "leaky_f1", ORANGE, "Random split (copies leak into the test)"),
        (0.19, "cv_f1", TEAL, "Split by customer (honest)"),
    ):
        bars = ax.bar(x + shift, [row[key] for row in table.values()], w, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=2, color=INK)
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1.05), ylabel="F1 score (cross-validated)")
    ax.set_title("Copied customers make models look better than they are", pad=34)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False)
    _save(fig, path)


def importance(values, path):
    top = values.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bars = ax.barh(top.index, top.values, 0.6, color=TEAL)
    ax.bar_label(bars, fmt="%.2f", padding=3, color=INK)
    ax.set_title("What the model relies on most")
    ax.set_xlabel("Drop in average precision when the feature is shuffled")
    _save(fig, path)


def churn_by(X, y, path):
    tenure = pd.cut(X["Tenure"], [-1, 1, 6, 12, 24, 100],
                    labels=["0-1", "2-6", "7-12", "13-24", "25+"])
    complained = X["Complain"].map({0: "No", 1: "Yes"})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True, width_ratios=[5, 2])
    for ax, key, title in ((axes[0], tenure, "Months as a customer"),
                           (axes[1], complained, "Complained last month")):
        rate = y.groupby(key, observed=True).mean() * 100
        bars = ax.bar(rate.index.astype(str), rate.values, 0.6, color=TEAL)
        ax.bar_label(bars, fmt="%.0f%%", padding=2, color=INK)
        ax.set_xlabel(title)
    axes[0].set_ylabel("Customers who left (%)")
    axes[0].set_ylim(0, 60)
    axes[0].set_title("New customers and complainers leave most")
    _save(fig, path)


def gains(y, p, path):
    hits = np.asarray(y)[np.argsort(-p, kind="stable")]
    share = np.arange(len(hits) + 1) / len(hits) * 100
    found = np.r_[0, hits.cumsum()] / hits.sum() * 100
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(share, found, color=TEAL, lw=2)
    ax.plot([0, 100], [0, 100], color=MUTED, lw=1, ls="--")
    ax.text(66, 56, "Contacting at random", color=MUTED)
    at = round(len(hits) * 0.2)
    ax.plot(20, found[at], "o", color=TEAL, ms=8, mec="white", mew=2)
    ax.annotate(f"Riskiest 20% of customers\ncontain {found[at]:.0f}% of\nthose who leave",
                (20, found[at]), xytext=(25, found[at] - 6), va="top", color=INK)
    ax.set(xlim=(0, 100), ylim=(0, 103), xlabel="Customers contacted, riskiest first (%)",
           ylabel="Leaving customers found (%)")
    ax.set_title("A short contact list finds most of the customers who leave")
    _save(fig, path)
