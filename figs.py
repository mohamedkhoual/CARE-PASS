"""Figures 2-4 for the revised manuscript (vector PDF + 600 dpi PNG)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import *

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE = "#1f4e8c"; GREYS = ["white", "#c8c8c8", "#7f7f7f"]
D = json.load(open("results/results.json"))
OUT = "figs/"
import os; os.makedirs(OUT, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT + name + ".pdf", bbox_inches="tight")
    fig.savefig(OUT + name + ".png", dpi=600, bbox_inches="tight")
    plt.close(fig)


# ---------------- Figure 2: need identification
need = D["need"]
fig, ax = plt.subplots(figsize=(6.3, 2.6))
groups = ["Overall", "Financial difficulty", "Academic difficulty"]
keys = ["overall", "fin", "aca"]
labs = [("V1", "V1 raw positive SHAP", GREYS[0], "////"), ("V2", "V2 raw absolute SHAP", GREYS[1], None),
        ("V3", "V3 train-mean normalized (CARE-PASS)", BLUE, None)]
w = 0.26
for j, (v, lab, col, hatch) in enumerate(labs):
    vals = [100 * need[v][k] for k in keys]
    xs = np.arange(3) + (j - 1) * w
    ax.bar(xs, vals, w, color=col, edgecolor="black", linewidth=0.6, hatch=hatch, label=lab)
    for x, val in zip(xs, vals):
        ax.text(x, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(np.arange(3)); ax.set_xticklabels(groups)
ax.set_ylabel("Proxy-consistency accuracy (%)"); ax.set_ylim(0, 112)
ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18), fontsize=7.5)
save(fig, "fig2_need_identification")

# ---------------- recompute per-scenario gains (same seeds as analyses.py)
X, y, prot = load()
r = Run(X, y, 42)
te = r.te; yt = y[te]; R = r.R_te; caps = r.caps(); K = caps.sum()
P = np.argsort(-R, kind="stable")[:K]
q_all = r.q("te", "V3"); qP = q_all[P]; E = eff(qP)
a_main, _, _ = solve_assign(R[P][:, None] * E, caps)
g_main = greedy(R[P], qP, caps)
Xt = X.iloc[te]
low25 = (Xt["Age at enrollment"].to_numpy() >= 25)[P]
evening = (Xt["Daytime/evening attendance"].astype(int).to_numpy() == 0)[P]
FORMS = ["linear_param", "concave", "convex", "threshold", "saturating", "interaction", "negative_baseline",
         "compliance", "heterogeneous"]


def draw_params(rng):
    return {s_: (rng.uniform(0.10, 0.50), rng.uniform(0.0, 0.10)) for s_ in S}


def scenario_E(form, rng, params):
    ex = {}; f = form
    if form == "linear_param": f = "linear"
    elif form == "threshold": ex["tau"] = rng.uniform(0.25, 0.60)
    elif form == "interaction": ex["gamma"] = rng.uniform(0.2, 1.0)
    elif form == "saturating": ex["k"] = rng.uniform(2, 10)
    elif form == "negative_baseline":
        f = "linear"; params = {s_: (params[s_][0], rng.uniform(-0.05, 0.02)) for s_ in S}
    elif form == "compliance":
        f = "linear"; ex["compliance"] = [rng.uniform(0.4, 1.0) for _ in S]
    elif form == "heterogeneous":
        f = "linear"; h = np.ones((len(P), 3))
        for grp in (low25, evening):
            h[grp] = h[grp] * rng.uniform(0.3, 1.7, 3)
        ex["hetero"] = h
    return eff(qP, params, f, ex)


G = {}
for form in FORMS:
    rng = np.random.default_rng(500 + FORMS.index(form))
    re_, fx = [], []
    for _ in range(500):
        Es = scenario_E(form, rng, draw_params(rng))
        a_re, _, _ = solve_assign(R[P][:, None] * Es, caps)
        Bg = benefit(yt[P], Es, g_main)
        re_.append(100 * (benefit(yt[P], Es, a_re) / Bg - 1)); fx.append(100 * (benefit(yt[P], Es, a_main) / Bg - 1))
    G[form] = (np.array(re_), np.array(fx))
json.dump({k: [v[0].tolist(), v[1].tolist()] for k, v in G.items()}, open("results/form_gains.json", "w"))
check = {k: (int((v[0] > 0).sum()), round(v[0].mean(), 3), int((v[1] > 0).sum()), round(v[1].mean(), 3)) for k, v in G.items()}
print(check)

# ---------------- Figure 3: capacity settings + scenario distribution
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1.25, 1]})
cs = D["capacity"]; order = ["main", "tight_fin", "scarce", "generous"]
lab = {"main": "main\n(15/5/5%)", "tight_fin": "tight financial\n(15/3/5%)", "scarce": "scarce\n(10/3/2%)", "generous": "generous\n(20/8/5%)"}
pols = [("Random", "white", "////"), ("Expert", GREYS[1], None), ("Greedy", GREYS[2], None), ("CARE", BLUE, None)]
names = {"Random": "Random", "Expert": "Expert rule", "Greedy": "Greedy", "CARE": "CARE-PASS"}
w = 0.2
for j, (p, col, hatch) in enumerate(pols):
    vals = [cs[o][p] for o in order]
    xs = np.arange(4) + (j - 1.5) * w
    a1.bar(xs, vals, w, color=col, edgecolor="black", linewidth=0.6, hatch=hatch, label=names[p])
    if p == "CARE":
        for x, v in zip(xs, vals):
            a1.text(x, v + 0.8, f"{v:.1f}", ha="center", fontsize=6.5)
a1.set_xticks(range(4)); a1.set_xticklabels([lab[o] for o in order], fontsize=7)
a1.set_ylabel("Simulated expected benefit"); a1.set_ylim(0, 62)
a1.legend(ncol=4, frameon=False, fontsize=6.5, loc="upper left", handlelength=1.2, columnspacing=0.8)
a1.set_title("(a) Capacity settings", fontsize=9, style="italic", loc="left")
gl = G["linear_param"][0]
a2.hist(gl, bins=30, color=BLUE, edgecolor="white", linewidth=0.4)
reps = [100 * (rr["CARE"] / rr["Greedy"] - 1) for rr in D["repeated"]]
yl = a2.get_ylim()[1]
for v in reps:
    a2.plot([v, v], [-0.06 * yl, -0.01 * yl], color="#c0392b", lw=1.2)
a2.set_ylim(-0.08 * yl, yl * 1.05)
a2.set_xlabel("Gain of CARE-PASS over Greedy (%)"); a2.set_ylabel("Number of scenarios")
a2.text(0.98, 0.95, f"500 scenarios\nmin {gl.min():.1f}%\nmean {gl.mean():.1f}%\nmax {gl.max():.1f}%\n\nred ticks:\n10 repeated splits",
        transform=a2.transAxes, ha="right", va="top", fontsize=7)
a2.set_title("(b) Effectiveness scenarios", fontsize=9, style="italic", loc="left")
fig.tight_layout()
save(fig, "fig3_capacity_robustness")

# ---------------- Figure 4: functional-form stress test
lab4 = {"linear_param": "Linear (main form)", "concave": "Concave (square root)", "convex": "Convex (quadratic)",
        "threshold": "Threshold", "saturating": "Saturating", "interaction": "Need interaction",
        "negative_baseline": "Zero/negative baseline", "compliance": "Partial compliance", "heterogeneous": "Subgroup-heterogeneous"}
fig, ax = plt.subplots(figsize=(6.6, 3.3))
ypos = np.arange(len(FORMS))[::-1]
for k, form in enumerate(FORMS):
    re_, fx = G[form]
    for arr, off, col, nm in [(re_, 0.17, BLUE, "re-optimized under the true form"), (fx, -0.17, GREYS[2], "fixed linear-form allocation")]:
        bp = ax.boxplot(np.clip(arr, -10, 60), positions=[ypos[k] + off], vert=False, widths=0.28, patch_artist=True,
                        showfliers=False, whis=(0, 100), medianprops=dict(color="black", lw=0.8),
                        boxprops=dict(facecolor=col, edgecolor="black", lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
ax.axvline(0, color="black", lw=0.6, ls="--")
ax.set_yticks(ypos); ax.set_yticklabels([lab4[f] for f in FORMS])
ax.set_xlabel("Gain of CARE-PASS over Greedy (%), 500 scenarios per mechanism (whiskers: min-max; threshold max clipped at 60%)", fontsize=7.5)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=BLUE, edgecolor="black", label="CARE-PASS re-optimized under the evaluated mechanism"),
                   Patch(facecolor=GREYS[2], edgecolor="black", label="CARE-PASS fixed (optimized under the main linear form)")],
          frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
ax.set_xlim(-10, 62)
save(fig, "fig4_functional_forms")
print("figs done")
