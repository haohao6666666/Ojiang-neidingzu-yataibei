"""Figure 16 - sensitivity of the three tasks: rank r (Task 1), mixing constant T_mix (Task 2),
duct-volume error (Task 3). Width 1.0. Inputs are frozen result tables copied into data/."""
import os

import numpy as np
import pandas as pd

from style import DATA, W_AMBER, W_DARK, W_LABEL, W_ORANGE, W_PEACH, W_RED, ms, save, use_warm

use_warm()
CO, CO2, MODEL, LAVENDER, GOLD, LABEL = W_ORANGE, W_DARK, W_DARK, W_AMBER, W_PEACH, W_LABEL

rank = pd.read_csv(os.path.join(DATA, "q1_rank_selection.csv"))
tmix = pd.read_csv(os.path.join(DATA, "q2_tmix_identifiability_sensitivity.csv"))
dvs = pd.read_csv(os.path.join(DATA, "q3_delay_misestimation_sensitivity.csv"))

fig, (a, b, c) = ms.subplots(1, 3, frac=1.0, aspect=0.33, gridspec_kw={"wspace": 0.12, "width_ratios": [1, 1.12, 1]})

# (a) Task 1: hold-out error versus rank
for h, ls in ((3, "-"), (8, "--")):
    r = rank[rank.heat == h]
    a.plot(r["rank"], r["holdout_rmse_log"], ls, color=LAVENDER, lw=1.0, marker="o", ms=2.6, label=f"Heat {h}")
m = rank.groupby("rank")["holdout_rmse_log"].mean()
a.plot(m.index, m.values, "-", color=MODEL, lw=1.6, marker="o", ms=3.4, label="Mean")
a.axvspan(2.6, 3.4, color=GOLD, alpha=0.9, lw=0)
a.annotate(f"$r$ = 3: {m.loc[3]:.3f}", xy=(3, m.loc[3]), xytext=(4.6, 0.078), fontsize=7, color=MODEL, weight="bold",
           arrowprops=dict(arrowstyle="-", color=MODEL, lw=0.5))
a.set(xlabel="Rank $r$", ylabel="Hold-out RMSE (log)", xlim=(0.5, 10.5), ylim=(0, 0.14))
a.set_xticks(range(1, 11))
a.legend(loc="upper right", fontsize=6.4, handlelength=1.5, labelspacing=0.25)
ms.panel_label(a, "(a)", loc="below")

# (b) Task 2: T_mix trades off against the duct volume; total delay at 4.5 m3/s
x = tmix["T_mix_fixed_s"].to_numpy()
b.plot(x, tmix["dV_pipe_m3"], "o-", color=MODEL, lw=1.6, ms=3.6, label=r"$\Delta V_{\mathrm{pipe}}$ (left)")
b.set(xlabel=r"Mixing constant $T_{\mathrm{mix}}$ (s)", ylabel=r"$\Delta V_{\mathrm{pipe}}$ (m³)", xlim=(1, 11), ylim=(115, 140))
b.set_xticks([2, 5, 10])
b2 = b.twinx()
b2.plot(x, tmix["Tau_Eff_Total_at_4.5m3s"], "s--", color=W_RED, lw=1.3, ms=3.4, label=r"$\tau$ at 4.5 m³/s (right)")
b2.set_ylim(25, 45)
b2.set_ylabel(r"Total delay $\tau$ (s)", color=LABEL)
b2.grid(False)
for s in b2.spines.values():
    s.set_visible(False)
b2.tick_params(length=0, labelsize=7.5)
h1, l1 = b.get_legend_handles_labels()
h2, l2 = b2.get_legend_handles_labels()
b.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.4, handlelength=1.6, labelspacing=0.25)
ms.panel_label(b, "(b)", loc="below")

# (c) Task 3: duct-volume error versus LOHO R2
f = np.array([0.9, 1.0, 1.1])
modes = (("Combined_SoftGated_Hybrid", "-", "o", "zero probe"), ("Hybrid_Smith_Pulse_60s_99.2pctSave", "--", "s", r"Smith, $N_{\mathrm{p}}$ = 60 s"))
for mode, ls, mk, name in modes:
    d = dvs[dvs["mode"] == mode].set_index("factor").loc[f]
    c.plot((f - 1) * 100, d["CO"], ls, marker=mk, color=CO, lw=1.4, ms=3.4, label=f"CO, {name}")
    c.plot((f - 1) * 100, d["CO2"], ls, marker=mk, color=CO2, lw=1.4, ms=3.4, label=f"CO$_2$, {name}")
c.set(xlabel=r"Error in $\Delta V_{\mathrm{pipe}}$ (%)", ylabel=r"Mean LOHO $R^2$", xlim=(-13, 13), ylim=(0.22, 1.0))
c.set_xticks([-10, 0, 10])
c.legend(loc="lower center", fontsize=6.0, handlelength=1.7, labelspacing=0.2, ncol=1, borderaxespad=0.3)
ms.panel_label(c, "(c)", loc="below")
fig.set_layout_engine("none")
for ax, x0, w in ((a, 0.075, 0.235), (b, 0.405, 0.215), (c, 0.778, 0.215)):
    ax.set_position([x0, 0.215, w, 0.765])
b2.set_position(b.get_position())
save(fig, "fig16_sensitivity")
