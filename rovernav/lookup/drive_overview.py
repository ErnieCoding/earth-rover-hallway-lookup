"""Figures for one recorded drive: a filmstrip of front + rear frames and the telemetry timeline.

    python -m rovernav.lookup.drive_overview logs/full/run_1.h5 --marks 0 40 60 110 165 230 --target-time 60
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .h5io import Run
from .style import INK, INK_2, ACCENT, SERIES, SHADE, plt
from ..config import OUTPUTS_DIR


def in_place_turns(run: Run, min_s: float = 0.5) -> list[tuple[float, float, int]]:
    """(start s, end s, +1 left / -1 right) where the driver turned with no forward command."""
    c = run.sensor("controls")
    t = c["timestamp"] - run.t0
    turning = (np.abs(c["angular"]) > 0.1) & (np.abs(c["linear"]) < 0.05)
    edges = np.flatnonzero(np.diff(np.r_[0, turning.astype(int), 0]))
    turns = []
    for a, b in zip(edges[::2], edges[1::2]):
        if t[b - 1] - t[a] >= min_s:
            turns.append((float(t[a]), float(t[b - 1]), int(np.sign(c["angular"][a]))))
    return turns


def nearest_frame(run: Run, seconds: float) -> int:
    return int(np.argmin(np.abs(run.elapsed - seconds)))


def filmstrip(run: Run, marks: list[float], labels: list[str], out: Path) -> None:
    fig, axes = plt.subplots(2, len(marks), figsize=(2.3 * len(marks), 2.35), gridspec_kw={"height_ratios": [1, 0.62]})
    for col, (seconds, label) in enumerate(zip(marks, labels)):
        index = nearest_frame(run, seconds)
        front = cv2.cvtColor(run.front(index), cv2.COLOR_BGR2RGB)
        axes[0, col].imshow(front)
        axes[0, col].set_title(f"{run.elapsed[index]:.0f} s · {label}", fontsize=9, color=INK, loc="left", pad=3)
        rear = run.rear(index)
        if rear is not None:
            axes[1, col].imshow(cv2.cvtColor(rear, cv2.COLOR_BGR2RGB))
        for ax in axes[:, col]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
    axes[0, 0].set_ylabel("front", color=INK_2, fontsize=9)
    axes[1, 0].set_ylabel("rear", color=INK_2, fontsize=9)
    fig.subplots_adjust(wspace=0.04, hspace=0.12)
    fig.savefig(out)
    plt.close(fig)


def telemetry(run: Run, out: Path, target_time: float | None) -> None:
    c = run.sensor("controls")
    tc = c["timestamp"] - run.t0
    w = run.sensor("rpms")
    tw = w["t"] - run.t0
    g = run.sensor("gyros")
    tg = g["t"] - run.t0
    turns = in_place_turns(run)
    duration = float(run.elapsed[-1])

    fig, axes = plt.subplots(3, 1, figsize=(10, 4.6), sharex=True, gridspec_kw={"hspace": 0.28})
    ax = axes[0]
    ax.step(tc, c["linear"], where="post", color=SERIES[0], lw=1.5)
    ax.step(tc, c["angular"], where="post", color=SERIES[1], lw=1.5)
    ax.text(duration + 2, 0.42, "linear", color=INK_2, fontsize=9, va="center")
    ax.text(duration + 2, -0.15, "angular", color=INK_2, fontsize=9, va="center")
    ax.plot([duration + 0.5, duration + 1.7], [0.42, 0.42], color=SERIES[0], lw=2)
    ax.plot([duration + 0.5, duration + 1.7], [-0.15, -0.15], color=SERIES[1], lw=2)
    ax.set_ylim(-0.6, 0.65)
    ax.set_ylabel("command")

    ax = axes[1]
    left = (w["front_left"] + w["rear_left"]) / 2
    right = (w["front_right"] + w["rear_right"]) / 2
    ax.scatter(tw, left, s=2.5, color=SERIES[0], lw=0)
    ax.scatter(tw, right, s=2.5, color=SERIES[1], lw=0)
    ax.text(duration + 2, 80, "left", color=INK_2, fontsize=9, va="center")
    ax.text(duration + 2, 30, "right", color=INK_2, fontsize=9, va="center")
    ax.scatter([duration + 1.1], [80], s=14, color=SERIES[0])
    ax.scatter([duration + 1.1], [30], s=14, color=SERIES[1])
    ax.set_ylabel("wheel rpm")

    ax = axes[2]
    ax.scatter(tg, g["z"], s=2.5, color=SERIES[0], lw=0)
    ax.set_ylabel("yaw rate (°/s)")
    ax.set_xlabel("time since start (s)")
    ax.set_xlim(0, duration + 12)

    for ax in axes:
        for start, end, direction in turns:
            ax.axvspan(start, end + 1.1, color=SHADE, lw=0, zorder=0)  # +1.1 s: commands land late
        if target_time is not None:
            ax.axvline(target_time, color=ACCENT, lw=1.2, ls="--", zorder=1)
    for k, (start, end, direction) in enumerate(turns, 1):
        axes[0].text(start - 1.0, 0.56, f"turn {k} {'L' if direction > 0 else 'R'}",
                     ha="right", fontsize=8.5, color=INK_2)
    if target_time is not None:
        axes[0].text(target_time + 1.5, -0.5, "target place", ha="left", fontsize=8.5, color=ACCENT)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--marks", nargs="+", type=float, default=[0, 40, 60, 110, 165, 230])
    parser.add_argument("--labels", nargs="+", default=["start, atrium", "approach", "corner 1", "corner 2", "corner 3", "end"])
    parser.add_argument("--target-time", type=float)
    parser.add_argument("--out", type=Path, default=OUTPUTS_DIR / "lookup" / "drive")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run = Run(args.run)
    stem = run.name.replace("/", "_")
    filmstrip(run, args.marks, args.labels, args.out / f"{stem}_filmstrip.png")
    telemetry(run, args.out / f"{stem}_telemetry.png", args.target_time)
    turns = in_place_turns(run)
    print(f"{run.name}: {len(run)} frames, {run.elapsed[-1]:.1f} s, turns {[(round(a, 1), round(b, 1), d) for a, b, d in turns]}")


if __name__ == "__main__":
    main()
