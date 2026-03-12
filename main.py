"""
Real-Time AAPL Monte Carlo Option Pricing Dashboard
====================================================
Run:  python main.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

from utils import (
    fetch_aapl_realtime,
    simulate_gbm_paths,
    monte_carlo_option_price,
    black_scholes_price,
    compute_greeks,
    percentile_band,
)

# ──────────────────────────────────────────────
# Theme
# ──────────────────────────────────────────────
BG     = "#0d1117"
PANEL  = "#161b22"
GREEN  = "#00e676"
RED    = "#ff5252"
YELLOW = "#ffd600"
BLUE   = "#40c4ff"
WHITE  = "#e6edf3"
GREY   = "#8b949e"

def set_dark_theme():
    plt.style.use("dark_background")
    plt.rcParams.update({
        "figure.facecolor":  BG,
        "axes.facecolor":    PANEL,
        "axes.edgecolor":    "#30363d",
        "axes.labelcolor":   GREY,
        "xtick.color":       GREY,
        "ytick.color":       GREY,
        "grid.color":        "#21262d",
        "grid.linewidth":    0.6,
        "font.family":       "monospace",
        "savefig.facecolor": BG,
        "text.usetex":       False,
    })

# ──────────────────────────────────────────────
# 1. Fetch live AAPL data
# ──────────────────────────────────────────────
print("=" * 55)
print("  AAPL Real-Time Monte Carlo Dashboard")
print("=" * 55)
print("  Fetching live data from Yahoo Finance ...")

S0, sigma, hist_close = fetch_aapl_realtime()

K       = round(S0 / 5) * 5
r       = 0.05
T       = 1.0
steps   = 252
n_paths = 1000
N_SHOW  = 20

print(f"  Current Price : ${S0:.2f}")
print(f"  Strike (ATM)  : ${K}")
print(f"  Volatility    : {sigma*100:.2f}%  (annualised, 60-day)")
print(f"  Simulating {n_paths:,} paths x {steps} steps ...")

# ──────────────────────────────────────────────
# 2. Simulation & pricing
# ──────────────────────────────────────────────
t_grid, paths = simulate_gbm_paths(S0, r, sigma, T, steps, n_paths)

mc_call = monte_carlo_option_price(paths, K, r, T, "call")
mc_put  = monte_carlo_option_price(paths, K, r, T, "put")
bs_call = black_scholes_price(S0, K, r, sigma, T, "call")
bs_put  = black_scholes_price(S0, K, r, sigma, T, "put")
greeks  = compute_greeks(S0, K, r, sigma, T)

p10, p50, p90 = percentile_band(paths)
final_prices  = paths[:, -1]
pct_itm       = np.mean(final_prices > K) * 100

print(f"  BS  Call / Put : ${bs_call:.2f} / ${bs_put:.2f}")
print(f"  MC  Call / Put : ${mc_call:.2f} / ${mc_put:.2f}")
print("=" * 55)

# ──────────────────────────────────────────────
# 3. Figure layout
# ──────────────────────────────────────────────
set_dark_theme()
fig = plt.figure(figsize=(16, 9), constrained_layout=False)
fig.patch.set_facecolor(BG)

# No emoji, no bare $ — both trigger matplotlib's math parser on Windows
fig.suptitle(
    f"AAPL  {S0:.2f}  |  Monte Carlo Option Pricer"
    f"  |  vol={sigma*100:.1f}pct  K={K}",
    fontsize=13, color=WHITE, x=0.01, ha="left", y=0.98
)

gs = gridspec.GridSpec(
    2, 2, figure=fig,
    left=0.06, right=0.97,
    top=0.93, bottom=0.07,
    hspace=0.38, wspace=0.30
)

ax_sim  = fig.add_subplot(gs[0, :])
ax_dist = fig.add_subplot(gs[1, 0])
ax_tbl  = fig.add_subplot(gs[1, 1])

# ── Top panel: GBM paths ──────────────────────
ax_sim.set_title(
    "GBM Path Simulation  (20 sample paths + 10/50/90 percentile bands)",
    fontsize=10, color=GREY, loc="left", pad=6
)
ax_sim.set_xlabel("Time (years)", fontsize=9)
ax_sim.set_ylabel("AAPL Price (USD)", fontsize=9)
ax_sim.set_xlim(0, T)
ax_sim.set_ylim(
    np.percentile(paths, 0.5) * 0.93,
    np.percentile(paths, 99.5) * 1.05
)
ax_sim.grid(True, alpha=0.4)

# No bare $ in legend labels
ax_sim.axhline(K,  color=YELLOW, lw=1.2, ls="--", alpha=0.7,
               label=f"Strike  {K:.0f}")
ax_sim.axhline(S0, color=BLUE,   lw=1.0, ls=":",  alpha=0.5,
               label=f"Start   {S0:.0f}")

ax_sim.fill_between(t_grid, p10, p90, color=BLUE, alpha=0.07,
                    label="10-90th pct")
band_p50, = ax_sim.plot([], [], color=BLUE, lw=1.8, alpha=0.5,
                        label="Median path")
band_p10, = ax_sim.plot([], [], color=BLUE, lw=0.8, alpha=0.3, ls="--")
band_p90, = ax_sim.plot([], [], color=BLUE, lw=0.8, alpha=0.3, ls="--")

above_idx = [j for j in range(n_paths) if paths[j, -1] >= K][:N_SHOW // 2]
below_idx = [j for j in range(n_paths) if paths[j, -1] <  K][:N_SHOW // 2]
all_idx   = above_idx + below_idx

lines_above = [ax_sim.plot([], [], lw=0.9, alpha=0.45, color=GREEN)[0]
               for _ in above_idx]
lines_below = [ax_sim.plot([], [], lw=0.9, alpha=0.45, color=RED)[0]
               for _ in below_idx]
all_lines   = lines_above + lines_below

vline = ax_sim.axvline(x=0, color=WHITE, lw=0.8, alpha=0.25)

ax_sim.legend(fontsize=8, facecolor=PANEL, edgecolor="#30363d",
              labelcolor=WHITE, loc="upper left", ncol=5)

day_label = ax_sim.text(
    0.99, 0.96, "", transform=ax_sim.transAxes,
    fontsize=9, color=WHITE, ha="right", va="top", fontfamily="monospace"
)

# ── Bottom-left: distribution ─────────────────
ax_dist.set_title("Final Price Distribution  (1 year)",
                  fontsize=10, color=GREY, loc="left", pad=6)
ax_dist.set_xlabel("AAPL Price (USD)", fontsize=9)
ax_dist.set_ylabel("Frequency", fontsize=9)
ax_dist.grid(True, alpha=0.4)

bins = np.linspace(final_prices.min(), final_prices.max(), 45)
ax_dist.hist(final_prices[final_prices >= K], bins=bins,
             color=GREEN, alpha=0.75, label=f"ITM  ({pct_itm:.1f}pct)")
ax_dist.hist(final_prices[final_prices <  K], bins=bins,
             color=RED,   alpha=0.75, label=f"OTM  ({100-pct_itm:.1f}pct)")
ax_dist.axvline(K, color=YELLOW, lw=1.5, ls="--",
                label=f"Strike {K:.0f}")
ax_dist.axvline(np.median(final_prices), color=WHITE, lw=1.2,
                ls="-", alpha=0.6,
                label=f"Median {np.median(final_prices):.0f}")
ax_dist.legend(fontsize=8, facecolor=PANEL, edgecolor="#30363d",
               labelcolor=WHITE)

# ── Bottom-right: pricing table + greeks ──────
ax_tbl.axis("off")
ax_tbl.set_title("Pricing  &  Greeks", fontsize=10, color=GREY,
                 loc="left", pad=6)

def draw_table(ax):
    rows = [
        ("",           "CALL",                         "PUT"),
        ("MC Price",   f"{mc_call:.3f}",               f"{mc_put:.3f}"),
        ("BS Price",   f"{bs_call:.3f}",               f"{bs_put:.3f}"),
        ("Diff MC-BS", f"{mc_call - bs_call:+.3f}",    f"{mc_put - bs_put:+.3f}"),
        ("",           "",                             ""),
        ("Delta",      f"{greeks['delta_call']:+.4f}", f"{greeks['delta_put']:+.4f}"),
        ("Gamma",      f"{greeks['gamma']:.4f}",       "  --"),
        ("Vega /1pct", f"{greeks['vega']:.4f}",        "  --"),
        ("Theta /day", f"{greeks['theta_call']:+.4f}", f"{greeks['theta_put']:+.4f}"),
        ("Rho  /1pct", f"{greeks['rho_call']:+.4f}",   f"{greeks['rho_put']:+.4f}"),
    ]

    col_x = [0.02, 0.45, 0.74]
    row_h = 0.085
    y0    = 0.97

    for ci, header in enumerate(rows[0]):
        ax.text(col_x[ci], y0, header, transform=ax.transAxes,
                fontsize=9.5, color=YELLOW if ci > 0 else GREY,
                fontweight="bold", va="top", fontfamily="monospace")

    for ri, row in enumerate(rows[1:], start=1):
        y = y0 - ri * row_h
        label, call_val, put_val = row
        if label == "":
            continue
        label_color = GREY if ri <= 3 else BLUE
        ax.text(col_x[0], y, label,    transform=ax.transAxes,
                fontsize=8.5, color=label_color, va="top", fontfamily="monospace")
        ax.text(col_x[1], y, call_val, transform=ax.transAxes,
                fontsize=8.5, color=WHITE,       va="top", fontfamily="monospace")
        ax.text(col_x[2], y, put_val,  transform=ax.transAxes,
                fontsize=8.5, color=WHITE,       va="top", fontfamily="monospace")

    # Divider — use ax.plot with transAxes, NOT axhline
    divider_y = y0 - 4 * row_h - 0.01
    ax.plot([0.0, 1.0], [divider_y, divider_y],
            color="#30363d", lw=0.8, transform=ax.transAxes, clip_on=False)

    ax.text(0.02, 0.02,
            f"r={r*100:.0f}pct  T={T:.0f}yr  paths={n_paths:,}  steps={steps}",
            transform=ax.transAxes, fontsize=7.5, color=GREY,
            va="bottom", fontfamily="monospace")

draw_table(ax_tbl)

# ──────────────────────────────────────────────
# 4. Animation
# ──────────────────────────────────────────────
SKIP = 4

def animate(frame_idx):
    i = min(frame_idx * SKIP, steps)
    slice_t = t_grid[:i + 1]
    for line, j in zip(all_lines, all_idx):
        line.set_data(slice_t, paths[j, :i + 1])
    band_p50.set_data(slice_t, p50[:i + 1])
    band_p10.set_data(slice_t, p10[:i + 1])
    band_p90.set_data(slice_t, p90[:i + 1])
    vline.set_xdata([t_grid[i], t_grid[i]])
    day_label.set_text(f"Day {i:>3d} / {steps}")
    return all_lines + [band_p50, band_p10, band_p90, vline, day_label]

ani = animation.FuncAnimation(
    fig, animate,
    frames=steps // SKIP + 1,
    interval=35,
    blit=True,
    repeat=True,
    repeat_delay=1500,
)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()