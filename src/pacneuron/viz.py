"""Figures (matplotlib, PNG) and steering videos (MP4/GIF) generated only from results/*.json and recorded games.

Local: a small house style (reference data-viz palette: blue/orange/aqua categorical slots, blue sequential ramp,
blue<->red diverging with a gray midpoint, hairline grids, thin marks) plus one function per figure.
Global: `pacneuron.report` calls these so every figure in README/paper/site regenerates with one command.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3 (validated all-pairs in the reference palette)
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASE, SURF = "#e1e0d9", "#c3c2b7", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("bluered", ["#184f95", "#6da7ec", "#f0efec", "#ec835a", "#b83232"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#6da7ec", "#2a78d6", "#104281"])


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": BASE,
        "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "lines.linewidth": 2, "legend.frameon": False})


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def clean_fraction_bars(summary: dict, path: Path, title: str) -> None:
    """Clean ('one job') fraction of the agent's fc units vs the three controls, with 95% bootstrap CIs."""
    style()
    order = [("agent", "agent fc units"), ("random_dirs", "random directions"),
             ("nonneg_mix", "non-neg. unit mixtures"), ("untrained", "untrained network")]
    vals = [summary[k]["clean_frac"] for k, _ in order]
    errs = [summary[k].get("ci", [v, v]) for (k, _), v in zip(order, vals)]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    y = np.arange(len(order))[::-1]
    colors = [SERIES[0]] + [MUTED] * 3  # emphasis: the agent; controls recede
    ax.barh(y, vals, color=colors, height=0.55)
    for yi, (lo, hi) in zip(y, errs):
        ax.plot([lo, hi], [yi, yi], color=INK, lw=1)
    for yi, v, (_lo, hi) in zip(y, vals, errs):
        ax.text(max(v, hi) + 0.003, yi, f"{100 * v:.1f}%", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, [lbl for _, lbl in order])
    ax.set_xlabel("fraction of units with one main job (R²_all ≥ 0.3, best single feature ≥ 70% of it)")
    ax.set_xlim(0, max(1e-3, max(hi for _, hi in errs)) * 1.3)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left")
    save(fig, path)


def r2_scatter(sets: dict[str, tuple[np.ndarray, np.ndarray]], path: Path, title: str) -> None:
    """Per unit: x = R²_all (explainable at all), y = best single-feature R²; clean region = upper right wedge."""
    style()
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    for (name, (rall, rbest)), col in zip(sets.items(), SERIES):
        ax.scatter(np.clip(rall, -0.05, 1), np.clip(rbest, -0.05, 1), s=9, color=col, alpha=0.6, label=name,
                   edgecolors=SURF, linewidths=0.4)
    xs = np.linspace(0.3, 1, 10)
    ax.plot(xs, 0.7 * xs, color=INK2, lw=1)
    ax.axvline(0.3, color=INK2, lw=1)
    ax.text(0.33, 0.62, "one-job region:\nabove the line and\nright of R²_all = 0.3", fontsize=7.5, color=INK2)
    ax.set_xlabel("R²_all  (all 40 features, gradient boosting)")
    ax.set_ylabel("best single-feature R²")
    ax.set_xlim(-0.05, 1)
    ax.set_ylim(-0.05, 1)
    ax.legend(loc="upper left", fontsize=8, markerscale=1.6)
    ax.set_title(title, loc="left")
    save(fig, path)


def effect_vs_null(cands: list[dict], path: Path, title: str, xlabel: str) -> None:
    """Paired effect (95% CI, 50 games) of each candidate on its own row, and the matched null units' effects (20 games
    each, gray dots) on the row below, so that no null point is hidden behind the candidate marker. The dashed line is
    the null's 95th percentile in the predicted direction (preregistration §6 criterion 2), given as c["q95"]."""
    style()
    fig, ax = plt.subplots(figsize=(5.8, 1.1 + 1.0 * len(cands)))
    ticks, labels = [], []
    for k, c in enumerate(cands):
        y = 2 * (len(cands) - 1 - k) + 1
        null = np.asarray(c.get("null", []), float)
        if len(null):
            jitter = np.random.default_rng(k).uniform(-0.18, 0.18, len(null))
            ax.scatter(null, y - 1 + jitter, s=10, color=MUTED, alpha=0.6, label="null units (20 games each)" if k == 0 else None)
            ticks.append(y - 1)
            labels.append(f"{len(null)} null units")
        if c.get("q95") is not None:
            ax.plot([c["q95"]] * 2, [y - 1.35, y + 0.35], color=INK2, lw=1, ls="--",
                    label="null 95th percentile (predicted direction)" if k == 0 else None)
        lo, hi = c["ci"]
        ax.plot([lo, hi], [y, y], color=SERIES[0], lw=2)
        ax.scatter([c["delta"]], [y], s=40, color=SERIES[0], zorder=3, edgecolors=SURF, linewidths=1.5,
                   label="candidate (95% CI, 50 games)" if k == 0 else None)
        ticks.append(y)
        labels.append(c["label"])
    ax.axvline(0, color=BASE, lw=1)
    ax.set_yticks(ticks, labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.7, 2 * len(cands) + 0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.35), fontsize=8, frameon=False, ncol=1)
    ax.set_title(title, loc="left")
    save(fig, path)


def side_by_side_video(left: list[np.ndarray], right: list[np.ndarray], path: Path, labels=("baseline", "steered"),
                       box: tuple | None = None, fps: int = 15, scale: int = 2) -> None:
    """MP4 + GIF of two synchronized replays; `box` = (x0, y0, x1, y1) screen rectangle drawn on the right panel."""
    import imageio.v2 as imageio
    n = min(len(left), len(right))
    frames = []
    for t in range(n):
        panels = []
        for k, f in enumerate((left[t], right[t])):
            im = Image.fromarray(f[:172]).resize((160 * scale, 172 * scale), Image.NEAREST)
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 160 * scale, 14], fill=(11, 11, 11))
            dr.text((4, 2), f"{labels[k]}  t={t}", fill=(240, 239, 236))
            if box is not None and k == 1:
                x0, y0, x1, y1 = (v * scale for v in box)
                dr.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=2)
            panels.append(np.asarray(im))
        gap = np.full((172 * scale, 6, 3), 252, np.uint8)
        frames.append(np.concatenate([panels[0], gap, panels[1]], 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path.with_suffix(".mp4"), frames, fps=fps, macro_block_size=1)
    imageio.mimsave(path.with_suffix(".gif"), frames[::3], duration=3 / fps, loop=0)  # full size, every 3rd frame


def occupancy_maps(frame: np.ndarray, base: np.ndarray, steered: np.ndarray, cell: tuple, path: Path, title: str) -> None:
    """Three panels on the maze: baseline occupancy, steered occupancy (sequential blue), and their difference
    (diverging, 0 = gray), each lattice node drawn as a dot sized/coloured by its share of in-control steps."""
    from pacneuron.maze import COLS, PELLET_X, ROWS
    style()
    xs = np.tile(PELLET_X + 2, ROWS)
    ys = np.repeat(7 + 12 * np.arange(ROWS) + 1, COLS)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), constrained_layout=True)
    diff = steered - base
    vmax = float(max(base.max(), steered.max()))
    dmax = float(np.abs(diff).max()) or 1.0
    i, j = cell
    box = ((8 * j + 10) * 160 / 84, (8 * i + 10) * 210 / 84, (8 * j + 26) * 160 / 84, (8 * i + 26) * 210 / 84)
    for ax, vals, cmap, lo, hi, ttl in ((axes[0], base, SEQUENTIAL, 0, vmax, "baseline"),
                                        (axes[1], steered, SEQUENTIAL, 0, vmax, "steered"),
                                        (axes[2], diff, DIVERGING, -dmax, dmax, "steered − baseline")):
        ax.imshow(frame[:172], extent=(0, 160, 172, 0), alpha=0.35)
        sc = ax.scatter(xs, ys, c=vals.ravel(), cmap=cmap, vmin=lo, vmax=hi, s=28, edgecolors="none")
        ax.add_patch(plt.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, ec=INK, lw=1.5))
        ax.set_xlim(0, 160)
        ax.set_ylim(172, 0)
        ax.axis("off")
        ax.set_title(ttl, loc="left")
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=7)
    fig.suptitle(title + "\ncolour = share of in-control steps at each maze node", x=0.01, ha="left",
                 fontweight="bold", fontsize=9)
    save(fig, path)


def cell_delta_heatmap(frame: np.ndarray, delta: np.ndarray, cell: tuple, path: Path, title: str) -> None:
    """Post-hoc specificity map: paired Δ approach rate toward the target node of every conv3 cell, drawn as 7x7
    tiles over a gray maze frame (tile = the 8-obs-px stride around the cell's receptive-field centre, mapped to the
    screen). Diverging colours centred at 0 (blue = approached less); the steered cell is outlined. If the steering
    effect were local, only tiles at and near the outlined cell would be blue."""
    style()
    fig, ax = plt.subplots(figsize=(4.2, 4.6))
    ax.imshow(frame[:180].mean(-1), extent=(0, 160, 180, 0), cmap="gray", vmin=0, vmax=255)  # bottom tiles end ~174
    vmax = float(np.abs(delta).max()) or 1.0
    sx, sy = 160 / 84, 210 / 84
    for i in range(7):
        for j in range(7):
            x0, y0 = (8 * j + 13.5) * sx, (8 * i + 13.5) * sy
            ax.add_patch(plt.Rectangle((x0, y0), 8 * sx, 8 * sy, color=DIVERGING(0.5 + 0.5 * delta[i, j] / vmax),
                                       alpha=0.8, lw=0))
    i, j = cell
    ax.add_patch(plt.Rectangle(((8 * j + 13.5) * sx, (8 * i + 13.5) * sy), 8 * sx, 8 * sy, fill=False, ec=INK, lw=2))
    k = int(np.argmin(delta))
    for (a, b), txt in (((i, j), f"steered\n{delta[i, j]:+.3f}"), (divmod(k, 7), f"largest drop\n{delta.flat[k]:+.3f}")):
        ax.text((8 * b + 17.5) * sx, (8 * a + 17.5) * sy, txt, ha="center", va="center", fontsize=6.5, color=INK,
                bbox={"boxstyle": "round,pad=0.15", "fc": SURF, "ec": "none", "alpha": 0.85})
    sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(-vmax, vmax))
    fig.colorbar(sm, ax=ax, fraction=0.045, pad=0.02, label="Δ approach rate (steered − baseline)")
    ax.set_xlim(0, 160)
    ax.set_ylim(180, 0)
    ax.axis("off")
    ax.set_title(title + "\npaired Δ approach toward each conv3 cell's target node\n(tiles at the cells' receptive-field "
                 "centres; the maze edges lie outside all of them)", loc="left", fontsize=9)
    save(fig, path)


def occlusion_overlay(frame: np.ndarray, occ: np.ndarray, path: Path, title: str, patch: int = 12, stride: int = 6) -> None:
    """Occlusion map (activation drop when a patch is replaced by the mean frame) over one top-activating frame.

    Patch (a, b) covers obs rows/cols [stride*a, stride*a + patch); obs 84x84 spans the full 210x160 screen.
    Diverging colours: red = occluding here lowers the unit's activation (the unit relies on it), blue = raises it.
    """
    style()
    fig, ax = plt.subplots(figsize=(3.8, 4.6))
    # gray background: the maze's own pink/blue would otherwise be confused with the red/blue diverging overlay
    ax.imshow(frame.mean(-1), extent=(0, 160, 210, 0), cmap="gray", vmin=0, vmax=255)
    n = occ.shape[0]
    acc, cnt = np.zeros((84, 84)), np.zeros((84, 84))
    for a in range(n):
        for b in range(n):
            acc[stride * a:stride * a + patch, stride * b:stride * b + patch] += occ[a, b]
            cnt[stride * a:stride * a + patch, stride * b:stride * b + patch] += 1
    m = acc / np.maximum(cnt, 1)
    vmax = float(np.abs(m).max()) or 1.0
    im = ax.imshow(m, extent=(0, 160, 210, 0), cmap=DIVERGING, vmin=-vmax, vmax=vmax, alpha=0.55)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="activation drop when occluded")
    ax.set_title(title + "\nocclusion map: mean over the unit's 50 top states,\ndrawn on its top state", loc="left",
                 fontsize=9)
    save(fig, path)


# ------------------------------------------------------------------------------ summary figures (README, paper, poster)
PALE = "#dbe8f8"  # pale blue box fill (tint of SERIES[0])
PEACH = "#fbe1d6"  # pale orange box fill (tint of SERIES[1]): marks the intervention sites


def _box(ax, x: float, y: float, w: float, h: float, text: str, fc: str = PALE, ec: str | None = None,
         fs: float = 8.5, weight: str = "normal") -> None:
    """Rounded box centred at (x, y) in data units with centred multi-line text (FancyBboxPatch, matplotlib docs:
    https://matplotlib.org/stable/api/_as_gen/matplotlib.patches.FancyBboxPatch.html)."""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec or BASE, lw=1.4))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, weight=weight, color=INK, linespacing=1.35)


def _arrow(ax, p: tuple, q: tuple, color: str = INK2, ls: str = "-", text: str | None = None, rad: float = 0.0,
           dy: float = 0.13) -> None:
    """Arrow p -> q (annotate with arrowprops), optionally labelled at its midpoint."""
    ax.annotate("", xy=q, xytext=p, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.3, "ls": ls,
                                                 "connectionstyle": f"arc3,rad={rad}", "shrinkA": 1, "shrinkB": 1})
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, text, ha="center", va="center", fontsize=7, color=color)


def architecture_diagram(path: Path) -> None:
    """Paper-style diagram: the agent's network (layer shapes and conv hyperparameters read from a forward pass of
    `model.SFActorCritic`, not typed by hand), the closed control loop with the Atari emulator, and the study around
    it: RAM ground truth -> audit of fc units (H1); interventions on conv3 cells / fc units -> paired steering games
    (H2, H3)."""
    import torch

    from pacneuron.config import STICKY
    from pacneuron.model import SFActorCritic
    m = SFActorCritic()
    with torch.no_grad():
        out = m(torch.zeros(1, 4, 84, 84, dtype=torch.uint8))  # shapes only: weights are irrelevant here
    frames = m.conv1.in_channels

    def conv_text(k: str) -> str:
        c = getattr(m, k)
        return (f"{k} + ReLU\n{c.out_channels} filters {c.kernel_size[0]}×{c.kernel_size[1]}\nstride {c.stride[0]}\n"
                f"→ {'×'.join(map(str, out[k].shape[1:]))}")

    style()
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0.2, 5.6)
    ax.axis("off")
    y, hh = 3.55, 1.35  # network row: centre and box height
    net = {"env": (1.0, 1.75), "obs": (2.95, 1.75), "conv1": (4.75, 1.45), "conv2": (6.35, 1.45),
           "conv3": (8.1, 1.8), "fc": (9.9, 1.45)}  # name: (centre x, width)
    _box(ax, net["env"][0], y, net["env"][1], hh, f"Atari Ms. Pac-Man\n(ALE emulator,\nsticky actions\np = {STICKY})",
         fc=SURF)
    _box(ax, net["obs"][0], y, net["obs"][1], hh, f"observation\n{frames}×84×84 grayscale\n({frames} stacked frames)")
    for k in ("conv1", "conv2"):
        _box(ax, net[k][0], y, net[k][1], hh, conv_text(k))
    _box(ax, net["conv3"][0], y, net["conv3"][1], hh, conv_text("conv3") + "\n(channel × 7×7 cells)", fc=PEACH,
         ec=SERIES[1])
    _box(ax, net["fc"][0], y, net["fc"][1], hh, f"fc + ReLU\n{out['fc'].shape[1]} units\n(the audited\nneurons)",
         fc=PEACH, ec=SERIES[1])
    hx = 11.85  # policy / value heads
    _box(ax, hx, y + 0.42, 1.55, 0.62, f"policy\n{out['logits'].shape[1]} action logits", fs=8)
    _box(ax, hx, y - 0.42, 1.55, 0.62, "value (critic)", fs=8)
    order = list(net)
    for a, b in zip(order, order[1:]):  # left-to-right data flow between adjacent boxes
        _arrow(ax, (net[a][0] + net[a][1] / 2, y), (net[b][0] - net[b][1] / 2, y))
    fr = net["fc"][0] + net["fc"][1] / 2
    _arrow(ax, (fr, y + 0.12), (hx - 0.78, y + 0.42))
    _arrow(ax, (fr, y - 0.12), (hx - 0.78, y - 0.42))
    top = 5.2  # closed loop: the sampled action goes back to the emulator
    ax.plot([hx, hx, net["env"][0], net["env"][0]], [y + 0.73, top, top, y + hh / 2 + 0.2], color=INK2, lw=1.3)
    _arrow(ax, (net["env"][0], y + hh / 2 + 0.22), (net["env"][0], y + hh / 2 + 0.01))
    ax.text(6.4, top + 0.15, "action sampled from the policy (per-game random seed) → next frame: closed-loop play",
            ha="center", fontsize=8.5, color=INK2)
    yb, hb = 1.15, 1.35  # study row
    _box(ax, 1.95, yb, 3.7, hb, "console RAM (128 bytes) → exact game state:\npositions, edible ghosts, pellets,\n"
         "power pills, maze lattice graph\n(ground truth for the labels)", fc=SURF)
    _box(ax, 6.0, yb, 3.9, hb, "audit (H1): out-of-sample R² of each unit\nfrom single features vs all features;\n"
         "controls: random directions, unit mixtures,\nuntrained network", fc=PALE)
    _box(ax, 10.65, yb, 4.3, hb, "steering (H2, H3): ablate or clamp one fc unit,\nor set one conv3 (channel, cell); "
         "games paired\nby seed with the unsteered baseline and\ncompared with null units given the same edit",
         fc=PEACH, ec=SERIES[1])
    _arrow(ax, (net["env"][0], y - hh / 2), (net["env"][0], yb + hb / 2))
    ax.text(net["env"][0] + 0.08, (y + yb) / 2, "RAM", fontsize=7.5, color=INK2)
    _arrow(ax, (3.8, yb), (4.05, yb))
    _arrow(ax, (net["fc"][0] - 0.3, y - hh / 2), (7.2, yb + hb / 2), rad=-0.15)
    ax.text(7.75, 2.38, "fc activations\n(recorded games)", fontsize=7.5, color=INK2, ha="right")
    _arrow(ax, (9.35, yb + hb / 2), (net["conv3"][0] + 0.2, y - hh / 2), color=SERIES[1], ls="--")
    _arrow(ax, (10.6, yb + hb / 2), (net["fc"][0] + 0.35, y - hh / 2), color=SERIES[1], ls="--")
    ax.text(8.8, 2.05, "patch", fontsize=8, color=SERIES[1], ha="right")
    ax.text(10.55, 2.3, "ablate / clamp", fontsize=8, color=SERIES[1])
    ax.text(0.1, 0.25, "Orange: sites where the study intervenes. The agents are three public Sample Factory APPO "
            "checkpoints trained on game reward only; nothing is trained in this repository.", fontsize=8, color=INK2)
    save(fig, path)


def returns_bars(rows: list[dict], path: Path) -> None:
    """Game score (unclipped return per game) of the unsteered baseline vs each steered arm, for every frozen
    candidate of every agent. Left: the two means on the same games (paired by seed); right: the paired difference
    with its 95% bootstrap CI. Each row: agent, label, base, arm, delta, ci, n."""
    style()
    k = len(rows)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10.5, 0.75 + 0.42 * k), sharey=True,
                                   gridspec_kw={"width_ratios": [1.15, 1]})
    yy = np.arange(k)[::-1]
    for yi, r in zip(yy, rows):
        ax0.plot([r["base"], r["arm"]], [yi, yi], color=BASE, lw=2, zorder=1)
        ax0.scatter([r["base"]], [yi], color=MUTED, s=36, zorder=2, label="baseline (unsteered)" if yi == yy[0] else None)
        ax0.scatter([r["arm"]], [yi], color=SERIES[1], s=36, zorder=3, label="steered" if yi == yy[0] else None)
        lo, hi = r["ci"]
        ax1.plot([lo, hi], [yi, yi], color=SERIES[1], lw=2)
        ax1.scatter([r["delta"]], [yi], color=SERIES[1], s=36, zorder=3, edgecolors=SURF, linewidths=1.2)
        ax1.text(hi, yi + 0.22, f"{r['delta']:+.0f} [{lo:+.0f}, {hi:+.0f}]", fontsize=7, color=INK2, ha="right")
    ax0.set_yticks(yy, [f"{r['agent']}: {r['label']}" for r in rows])
    ax0.set_xlabel(f"mean game score ({rows[0]['n']} held-out games per arm, same seeds)")
    ax0.set_xlim(0, None)
    ax0.legend(loc="lower left", fontsize=8, frameon=True, facecolor=SURF, edgecolor="none")
    ax1.axvline(0, color=INK2, lw=1)
    ax1.set_xlabel("Δ score, steered − baseline (95% CI, paired by game seed)")
    for a in (ax0, ax1):
        a.grid(axis="y", visible=False)
    fig.suptitle("Every frozen intervention lowers the game score (held-out games)", x=0.01, ha="left",
                 fontweight="bold", fontsize=10)
    save(fig, path)


def _wrap(text: str, width: int) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(text, width))


def summary_card(card: dict, path: Path) -> None:
    """One-image summary for an X/Twitter post, 1600×900 px (16:9, the in-stream size most posting guides
    recommend). Three panels: one-job fraction vs controls, the passing steering candidate vs its null units, and
    the score change of every intervention. All numbers arrive in `card` from `report.generate()`."""
    style()
    fig = plt.figure(figsize=(16, 9))
    fig.text(0.03, 0.95, card["title"], fontsize=27, weight="bold", va="top")
    fig.text(0.03, 0.875, card["subtitle"], fontsize=15, color=INK2, va="top")
    cols = [0.03, 0.36, 0.69]  # left edge of each column (panel title, tick labels, caption)
    axes = [fig.add_axes(r) for r in ([0.125, 0.27, 0.2, 0.43], [0.465, 0.27, 0.19, 0.43], [0.815, 0.27, 0.165, 0.43])]
    for ax, x, ttl in zip(axes, cols, card["titles"]):
        fig.text(x, 0.79, _wrap(ttl, 36), fontsize=15, weight="bold", va="top")
        ax.tick_params(labelsize=11)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    h1 = card["h1"]
    yy = np.arange(len(h1["values"]))[::-1]
    axes[0].barh(yy, h1["values"], color=[SERIES[0]] + [MUTED] * (len(yy) - 1), height=0.55)
    for yi, (lo, hi), v in zip(yy, h1["ci"], h1["values"]):
        axes[0].plot([lo, hi], [yi, yi], color=INK, lw=1.2)
        axes[0].text(max(v, hi) * 1.04 + 1e-4, yi, f"{100 * v:.1f}%", va="center", fontsize=11, color=INK2)
    axes[0].set_yticks(yy, h1["labels"])
    axes[0].set_xlim(0, max(1e-3, max(hi for _, hi in h1["ci"])) * 1.35)
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_xlabel("neurons (or directions) with one main job", fontsize=11)
    st = card["steer"]
    null = np.asarray(st["null"], float)
    axes[1].scatter(null, np.random.default_rng(0).uniform(-0.15, 0.15, len(null)), s=22, color=MUTED, alpha=0.7)
    axes[1].plot([st["q95"]] * 2, [-0.4, 1.4], color=INK2, ls="--", lw=1.2)
    axes[1].text(st["q95"], 1.45, "null 95th pct", fontsize=9.5, color=INK2, ha="center")
    axes[1].plot(st["ci"], [1, 1], color=SERIES[0], lw=3)
    axes[1].scatter([st["delta"]], [1], s=90, color=SERIES[0], zorder=3, edgecolors=SURF, linewidths=1.5)
    axes[1].axvline(0, color=BASE, lw=1)
    axes[1].set_yticks([0, 1], [f"{len(null)} null\nchannels", st["label"]])
    axes[1].set_ylim(-0.6, 1.6)
    axes[1].set_xlabel(st["xlabel"], fontsize=11)
    rt = card["returns"]
    yy = np.arange(len(rt["delta"]))[::-1]
    for yi, d, (lo, hi) in zip(yy, rt["delta"], rt["ci"]):
        axes[2].plot([lo, hi], [yi, yi], color=SERIES[1], lw=2.5)
        axes[2].scatter([d], [yi], s=60, color=SERIES[1], zorder=3, edgecolors=SURF, linewidths=1.2)
    axes[2].axvline(0, color=INK2, lw=1)
    axes[2].set_yticks(yy, rt["labels"])
    axes[2].set_xlabel("Δ game score vs baseline (95% CI)", fontsize=11)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    for x, key in zip(cols, ("h1", "steer", "returns")):
        fig.text(x, 0.17, _wrap(card[key]["caption"], 52), fontsize=12, va="top", color=INK, linespacing=1.4)
    fig.text(0.03, 0.025, card["footer"], fontsize=11, color=INK2)
    fig.savefig(path, dpi=100)  # fixed 1600x900 px: no bbox_inches="tight", which would change the aspect ratio
    plt.close(fig)


def poster(spec: dict, path: Path, width_in: float = 28.0) -> None:
    """Conference poster, landscape 140 cm × 90 cm aspect (NeurIPS 2026 main-conference size:
    https://neurips.cc/Conferences/2026/PosterInstructions), rendered at 100 dpi. `spec` holds the title, authors,
    a footer and columns of blocks; a block is a heading, bullet texts and an optional figure (PNG path)."""
    import textwrap
    style()
    w, h = width_in, width_in * 90 / 140
    fig = plt.figure(figsize=(w, h))
    fig.text(0.015, 0.978, _wrap(spec["title"], 80), fontsize=38, weight="bold", va="top", linespacing=1.2)
    fig.text(0.015, 0.875, spec["authors"], fontsize=21, color=INK2, va="top")
    cols = spec["columns"]
    gap = 0.014
    cw = (1 - gap * (len(cols) + 1)) / len(cols)
    chars = int(cw * w * 72 / (15 * 0.52))  # characters per line at 15 pt (mean glyph width ≈ 0.52 em)
    line = 15 * 1.45 / 72 / h  # line height as a figure fraction
    for c, blocks in enumerate(cols):
        x, y = gap + c * (cw + gap), 0.83
        for b in blocks:
            fig.text(x, y, b["heading"], fontsize=23, weight="bold", color=SERIES[0], va="top")
            y -= 0.036
            for t in b.get("text", []):
                for k, ln in enumerate(textwrap.wrap(t, chars - 3)):
                    fig.text(x + (0 if k == 0 else 0.009), y, ("• " if k == 0 else "") + ln, fontsize=15, va="top")
                    y -= line
                y -= line * 0.3
            if b.get("image") and Path(b["image"]).exists():  # optional figures (e.g. made by the videos phase)
                arr = plt.imread(b["image"])
                ih = min(cw * w * arr.shape[0] / arr.shape[1] / h, b.get("max_h", 0.45))
                ax = fig.add_axes([x, y - ih, cw, ih])
                ax.imshow(arr)
                ax.axis("off")
                y -= ih + 0.012
            y -= 0.02
    fig.text(0.015, 0.012, spec["footer"], fontsize=13, color=INK2)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def io_example(frame: np.ndarray, obs: np.ndarray, overlay: dict, probs: dict[str, np.ndarray], actions: list[str],
               path: Path, title: str) -> None:
    """One concrete input -> output example with ground truth: (a) the RGB screen with the RAM-decoded positions
    (Ms. Pac-Man, ghosts coloured by the RAM edible bit) and other RAM facts, (b) the stacked 4×84×84 observation the
    network actually receives, (c) the action probabilities of the unsteered and each steered network on that same
    observation (open loop)."""
    style()
    fig = plt.figure(figsize=(12.5, 4.8))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.45, 0.7, 0.7, 1.9], wspace=0.55, hspace=0.25)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(frame)
    px, py = overlay["player"]
    ax.add_patch(plt.Circle((px + 4, py + 4.5), 7, fill=False, ec="#ffd34d", lw=2))
    for gx, gy, edible in overlay["ghosts"]:
        ax.add_patch(plt.Rectangle((gx - 1, gy - 1), 11, 12, fill=False, lw=2, ec=SERIES[0] if edible else SERIES[1]))
    if overlay.get("cell") is not None:
        i, j = overlay["cell"]
        ax.add_patch(plt.Rectangle(((8 * j + 10) * 160 / 84, (8 * i + 10) * 210 / 84), 16 * 160 / 84, 16 * 210 / 84,
                                   fill=False, ec="white", lw=1.5, ls="--"))
    key = "circle: Ms. Pac-Man; boxes: ghosts (blue = RAM edible bit set,\norange = not set); dashed: patched conv3 cell"
    ax.text(0, 214, "\n".join(overlay["facts"]) + "\n" + key, fontsize=7, color=INK, va="top")
    ax.set_title("(a) screen + RAM ground truth", loc="left", fontsize=8)
    ax.axis("off")
    for k in range(4):  # the newest frame is appended last (env.ResizeGrayStack)
        a = fig.add_subplot(gs[k // 2, 1 + k % 2])
        a.imshow(obs[k], cmap="gray", vmin=0, vmax=255)
        a.set_title(f"step t{k - 3:+d}" if k < 3 else "step t (newest)", fontsize=8)
        a.axis("off")
    fig.text(0.335, 0.97, "(b) network input: 4×84×84 grayscale", fontsize=8, weight="bold", va="top")
    a = fig.add_subplot(gs[:, 3])
    n = len(probs)
    yy = np.arange(len(actions))[::-1]
    for k, (lbl, p) in enumerate(probs.items()):
        a.barh(yy + 0.8 * (0.5 - (k + 0.5) / n), p, height=0.8 / n, color=([MUTED] + SERIES)[k % 4], label=lbl)
    a.set_yticks(yy, actions)
    a.set_xscale("log")  # log scale keeps differences in the non-chosen actions visible next to a near-1 choice
    a.set_xlim(max(min(float(np.min(p)) for p in probs.values()) / 3, 1e-30), 1.5)  # span the smallest probability
    a.set_xlabel("action probability, log scale (same observation)")
    a.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.12), ncol=2, fontsize=7.5)
    a.grid(axis="y", visible=False)
    a.set_title("(c) output: policy over the 9 actions", loc="left", fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=10, y=1.04)
    save(fig, path)
