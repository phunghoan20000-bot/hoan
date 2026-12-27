"""
Statistical analysis of tensile and flexural strength
Thesis: Effect of Nano-SiO2 on the Mechanical, Thermal and Flame-Retardant
        Properties of Glass Fiber Reinforced Bulk Molding Compound
Author: Thai-Hoan Phung, Minghsin University of Science and Technology

What the script does
  1. Converts the raw test data (maximum load in kgf, specimen width and
     thickness in mm) into tensile and flexural strength (MPa).
  2. Reports mean ± SD (n = 5, sample SD) and the change relative to 0 wt%.
  3. Checks normality (Shapiro-Wilk) and equal variance (Levene).
  4. Compares the formulations by one-way ANOVA and Tukey's HSD (alpha = 0.05)
     and converts the Tukey results into the letters used in the thesis.
  5. Repeats steps 2-4 for the control experiment (0 wt%, C1.0, 1.0 wt%,
     C2.0, 2.0 wt%; five-group Tukey test).
  6. Draws the bar charts (Figures 4.11, 4.12) and the relative-change chart,
     and saves all numbers to an Excel file.

Requirements: Python >= 3.9, numpy, pandas, scipy >= 1.8, matplotlib, openpyxl
Run:          python thesis_statistics.py
"""

from itertools import combinations
from string import ascii_lowercase

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

G = 9.80665          # m/s^2, converts kgf to N
SPAN = 64.0          # mm, support span of the three-point bending test
ALPHA = 0.05

# ---------------------------------------------------------------------------
# 1. Raw data: (maximum load [kgf], width [mm], thickness [mm]) per specimen
# ---------------------------------------------------------------------------
TENSILE_RAW = {
    "0":    [(507.3, 24.82, 3.88), (638.1, 24.83, 3.41), (602.0, 24.86, 3.67), (678.0, 24.85, 3.54), (603.6, 24.87, 3.70)],
    "0.5":  [(570.5, 24.80, 3.62), (656.4, 24.87, 3.73), (671.5, 24.86, 3.55), (627.0, 24.84, 3.63), (627.3, 24.85, 3.60)],
    "1.0":  [(749.4, 24.82, 3.60), (713.5, 24.85, 3.70), (802.6, 24.90, 3.54), (708.8, 24.89, 3.49), (759.0, 24.87, 3.50)],
    "1.5":  [(597.0, 24.85, 3.50), (565.0, 24.90, 3.30), (557.8, 24.92, 3.40), (660.8, 24.86, 3.35), (653.9, 24.87, 3.40)],
    "2.0":  [(538.4, 24.84, 3.60), (541.6, 24.83, 3.64), (623.4, 24.88, 3.70), (521.3, 24.86, 3.58), (621.2, 24.85, 3.63)],
    "C1.0": [(554.8, 24.82, 3.60), (552.8, 24.85, 3.70), (527.0, 24.90, 3.54), (489.5, 24.89, 3.49), (509.8, 24.87, 3.50)],
    "C2.0": [(576.0, 24.84, 3.60), (627.3, 24.83, 3.64), (549.1, 24.88, 3.70), (617.1, 24.86, 3.58), (655.0, 24.85, 3.63)],
}
FLEXURAL_RAW = {
    "0":    [(32.9, 9.93, 4.11), (34.7, 9.95, 4.07), (31.6, 9.96, 4.12), (37.4, 9.97, 4.08), (35.3, 9.98, 4.10)],
    "0.5":  [(42.5, 9.96, 4.12), (42.5, 9.90, 4.08), (43.0, 9.86, 4.10), (39.2, 9.89, 4.06), (39.8, 9.94, 4.09)],
    "1.0":  [(43.3, 9.87, 4.13), (46.7, 9.97, 4.08), (46.0, 9.95, 4.07), (46.1, 9.97, 4.12), (45.5, 9.96, 4.11)],
    "1.5":  [(39.4, 9.91, 4.14), (40.2, 9.97, 4.12), (40.5, 9.88, 4.11), (36.9, 9.85, 4.09), (43.8, 9.96, 4.15)],
    "2.0":  [(38.6, 9.87, 4.17), (35.3, 9.95, 4.10), (41.7, 9.88, 4.14), (35.7, 9.92, 4.16), (34.2, 9.93, 4.13)],
    "C1.0": [(33.0, 9.87, 4.13), (34.3, 9.97, 4.08), (28.5, 9.95, 4.07), (29.1, 9.97, 4.12), (34.3, 9.96, 4.11)],
    "C2.0": [(39.2, 9.87, 4.17), (40.5, 9.95, 4.10), (38.3, 9.88, 4.14), (39.3, 9.92, 4.16), (43.9, 9.93, 4.13)],
}

MAIN = ["0", "0.5", "1.0", "1.5", "2.0"]            # Nano-SiO2 series (wt%)
CONTROL = ["0", "C1.0", "1.0", "C2.0", "2.0"]       # control experiment


# ---------------------------------------------------------------------------
# 2. Strength calculations
# ---------------------------------------------------------------------------
def tensile_strength(p_kgf, w, t):
    """sigma_t = P / (W * t), P converted from kgf to N -> MPa."""
    return p_kgf * G / (w * t)


def flexural_strength(p_kgf, w, h, span=SPAN):
    """sigma_f = 3 P L / (2 W h^2), three-point bending -> MPa."""
    return 3 * p_kgf * G * span / (2 * w * h ** 2)


def strengths(raw, func):
    return {k: np.array([func(*s) for s in v]) for k, v in raw.items()}


# ---------------------------------------------------------------------------
# 3. Statistics
# ---------------------------------------------------------------------------
def compact_letters(groups, means, pvals, alpha=ALPHA):
    """Letters from Tukey p-values: groups sharing a letter do not differ.
    'a' is given to the set containing the lowest mean, as in the thesis."""
    names = list(groups)
    nonsig = lambda a, b: pvals[(a, b)] >= alpha
    # maximal sets of groups that are all pairwise non-significant
    cliques = []
    for r in range(len(names), 0, -1):
        for sub in combinations(names, r):
            if all(nonsig(a, b) for a, b in combinations(sub, 2)):
                if not any(set(sub) <= set(c) for c in cliques):
                    cliques.append(sub)
    cliques.sort(key=lambda c: sorted(means[g] for g in c))
    letters = {g: "" for g in names}
    for letter, clique in zip(ascii_lowercase, cliques):
        for g in clique:
            letters[g] += letter
    return letters


def analyse(data, order, label):
    """Descriptive statistics, assumption checks, ANOVA and Tukey HSD."""
    samples = [data[g] for g in order]
    means = {g: data[g].mean() for g in order}
    ref = means[order[0]]

    shapiro = {g: stats.shapiro(data[g]).pvalue for g in order}
    levene = stats.levene(*samples, center="mean")      # classical Levene test
    anova = stats.f_oneway(*samples)
    tukey = stats.tukey_hsd(*samples)

    pvals = {}
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            pvals[(a, b)] = tukey.pvalue[i, j]
    letters = compact_letters(order, means, pvals)

    table = pd.DataFrame({
        "Group": order,
        "Mean (MPa)": [means[g] for g in order],
        "SD (MPa)": [data[g].std(ddof=1) for g in order],
        "n": [len(data[g]) for g in order],
        "Change vs 0 wt% (%)": [(means[g] - ref) / ref * 100 for g in order],
        "Tukey letter": [letters[g] for g in order],
        "Shapiro-Wilk p": [shapiro[g] for g in order],
    })
    pairs = pd.DataFrame(
        [(a, b, means[b] - means[a], pvals[(a, b)], "yes" if pvals[(a, b)] < ALPHA else "no")
         for a, b in combinations(order, 2)],
        columns=["Group A", "Group B", "Mean B - A (MPa)", "Tukey p", "Significant"])

    df_between, df_within = len(order) - 1, sum(len(s) for s in samples) - len(order)
    print(f"\n=== {label} ===")
    print(table.round(3).to_string(index=False))
    print(f"Levene: W = {levene.statistic:.3f}, p = {levene.pvalue:.3f}")
    print(f"One-way ANOVA: F({df_between}, {df_within}) = {anova.statistic:.2f}, p = {anova.pvalue:.2e}")
    print(pairs.round(4).to_string(index=False))
    summary = pd.DataFrame({
        "Test": ["Levene W", "Levene p", f"ANOVA F({df_between},{df_within})", "ANOVA p"],
        "Value": [levene.statistic, levene.pvalue, anova.statistic, anova.pvalue]})
    return table, pairs, summary


# ---------------------------------------------------------------------------
# 4. Figures
# ---------------------------------------------------------------------------
def bar_chart(table, ylabel, filename):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    x = np.arange(len(table))
    ax.bar(x, table["Mean (MPa)"], yerr=table["SD (MPa)"], capsize=5,
           color="#7f93a8", edgecolor="black", linewidth=0.8)
    for xi, (m, s, l) in enumerate(zip(table["Mean (MPa)"], table["SD (MPa)"], table["Tukey letter"])):
        ax.text(xi, m + s + 0.02 * ax.get_ylim()[1], l, ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_xticks(x, table["Group"])
    ax.set_xlabel("Nano-SiO$_2$ content (wt%)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, (table["Mean (MPa)"] + table["SD (MPa)"]).max() * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def relative_change_chart(ten, fle, filename):
    x = np.array([0, 0.5, 1.0, 1.5, 2.0])
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    ax.axhline(0, color="grey", lw=1)
    for d, name, color, off in [(fle, "Flexural", "#12A579", 0.025), (ten, "Tensile", "#2477D6", -0.025)]:
        ref = d["0"].mean()
        y = [(d[g].mean() - ref) / ref * 100 for g in MAIN]
        e = [d[g].std(ddof=1) / ref * 100 for g in MAIN]
        ax.errorbar(x + off, y, yerr=e, marker="o", capsize=4, color=color, label=name)
        yc = [(d[c].mean() - ref) / ref * 100 for c in ["C1.0", "C2.0"]]
        ec = [d[c].std(ddof=1) / ref * 100 for c in ["C1.0", "C2.0"]]
        ax.errorbar(np.array([1.0, 2.0]) + off + 0.12, yc, yerr=ec, ls="none", marker="o",
                    mfc="white", color=color, capsize=3)
    ax.plot([], [], ls="none", marker="o", mfc="white", color="grey", label="Controls (same ATH, no Nano-SiO$_2$)")
    ax.set_xticks(x)
    ax.set_xlabel("Nano-SiO$_2$ content (wt%)")
    ax.set_ylabel("Change relative to 0 wt% (%)")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ten = strengths(TENSILE_RAW, tensile_strength)
    fle = strengths(FLEXURAL_RAW, flexural_strength)

    results = {
        "Tensile": analyse(ten, MAIN, "Tensile strength, Nano-SiO2 series"),
        "Flexural": analyse(fle, MAIN, "Flexural strength, Nano-SiO2 series"),
        "Tensile_controls": analyse(ten, CONTROL, "Tensile strength, control experiment"),
        "Flexural_controls": analyse(fle, CONTROL, "Flexural strength, control experiment"),
    }

    # specimen-level strengths
    rows = []
    for prop, d in [("Tensile", ten), ("Flexural", fle)]:
        for g, vals in d.items():
            for i, v in enumerate(vals, 1):
                rows.append((prop, g, i, v))
    specimens = pd.DataFrame(rows, columns=["Property", "Group", "Specimen", "Strength (MPa)"])

    with pd.ExcelWriter("thesis_statistics_results.xlsx") as xw:
        specimens.to_excel(xw, sheet_name="Specimens", index=False)
        for name, (table, pairs, summary) in results.items():
            table.to_excel(xw, sheet_name=name, index=False)
            summary.to_excel(xw, sheet_name=name, index=False, startrow=len(table) + 2)
            pairs.to_excel(xw, sheet_name=name, index=False, startrow=len(table) + len(summary) + 5)

    bar_chart(results["Tensile"][0], "Tensile strength (MPa)", "fig_tensile.png")
    bar_chart(results["Flexural"][0], "Flexural strength (MPa)", "fig_flexural.png")
    relative_change_chart(ten, fle, "fig_relative_change.png")
    print("\nSaved: thesis_statistics_results.xlsx, fig_tensile.png, fig_flexural.png, fig_relative_change.png")
