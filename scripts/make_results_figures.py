import math, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 10.5,
    "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "svg.fonttype": "path",
})
GRAY, BLUE, RED = "#bfc5cc", "#2b5c8a", "#b5553c"

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return p, p - (c - h), (c + h) - p

out = "docs/figures/"

# Figure 4: direction accuracy
fig, ax = plt.subplots(figsize=(6.2, 3.1))
groups = [("Left hazard\n(n = 26)", (4, 26), (11, 26)), ("Right hazard\n(n = 39)", (14, 39), (19, 39))]
w = 0.34
for i, (lab, a, b) in enumerate(groups):
    for j, ((k, n), col, name) in enumerate([(a, GRAY, "Plain image"), (b, BLUE, "Image with clock lines")]):
        p, lo, hi = wilson(k, n)
        x = i + (j - 0.5) * w
        ax.bar(x, p*100, w*0.92, color=col, label=name if i == 0 else None, zorder=2)
        ax.errorbar(x, p*100, yerr=[[lo*100], [hi*100]], fmt="none", ecolor="#333", elinewidth=0.9, capsize=3, zorder=3)
        ax.text(x, (p+hi)*100 + 2.5, f"{k}/{n}", ha="center", va="bottom", fontsize=8.5, color="#333")
ax.set_xticks([0, 1]); ax.set_xticklabels([g[0] for g in groups])
ax.set_ylabel("Direction accuracy (%)\nwithin ±1 clock hour")
ax.set_ylim(0, 75); ax.yaxis.grid(True, color="#e6e6e6", lw=0.6, zorder=0); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9)
fig.tight_layout(); fig.savefig(out + "results_direction.svg")

# Figure 5: WalkStream re-evaluation
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
metrics = ["ROUGE-1", "ROUGE-L"]; ws = [0.405, 0.371]; fixed = [0.413, 0.382]
for i in range(2):
    a1.bar(i - w/2, ws[i], w*0.92, color=BLUE, label="WalkStream (released)" if i == 0 else None, zorder=2)
    a1.bar(i + w/2, fixed[i], w*0.92, color=RED, label="One fixed sentence" if i == 0 else None, zorder=2)
    a1.text(i - w/2, ws[i] + 0.008, f"{ws[i]:.3f}", ha="center", fontsize=8.5)
    a1.text(i + w/2, fixed[i] + 0.008, f"{fixed[i]:.3f}", ha="center", fontsize=8.5)
a1.set_xticks([0, 1]); a1.set_xticklabels(metrics); a1.set_ylim(0, 0.6)
a1.set_title("(a) Word-overlap score, n = 1,007", loc="left")
a1.yaxis.grid(True, color="#e6e6e6", lw=0.6); a1.set_axisbelow(True)
a1.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
names = ["WalkStream\n(released)", "Always answer\n“11 o’clock”"]
for i, col in enumerate([BLUE, RED]):
    p, lo, hi = wilson(416, 734)
    a2.bar(i, p*100, 0.55, color=col, zorder=2)
    a2.errorbar(i, p*100, yerr=[[lo*100], [hi*100]], fmt="none", ecolor="#333", elinewidth=0.9, capsize=3, zorder=3)
    a2.text(i, (p+hi)*100 + 2.5, "416/734", ha="center", fontsize=8.5)
a2.set_xticks([0, 1]); a2.set_xticklabels(names); a2.set_ylim(0, 75)
a2.set_ylabel("Direction accuracy (%)")
a2.set_title("(b) Direction accuracy, n = 734", loc="left")
a2.yaxis.grid(True, color="#e6e6e6", lw=0.6); a2.set_axisbelow(True)
fig.tight_layout(w_pad=2.5); fig.savefig(out + "results_walkstream.svg")
