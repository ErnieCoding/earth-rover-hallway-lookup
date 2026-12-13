"""Figures for the target-lookup results (slides): matches, score curves, matched frames, comparisons.

    python -m rovernav.lookup.figures
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .evaluate import OUT, load_megaloc
from .h5io import Run, parse_target
from .style import INK, INK_2, INK_3, METHOD_COLORS, METHOD_LABELS, ACCENT, plt

FIG = OUT / "figures"
LG = OUT / "megaloc_lightglue"
FULL_RUNS = ["full/run_1", "full/run_2", "full/run_3", "full/run_4"]


def run_of(name: str) -> Run:
    return Run(Path("logs") / f"{name}.h5")


def header(image: np.ndarray, text: str) -> np.ndarray:
    """Dark caption bar above an image, as in the ORB demo figures."""
    bar = np.full((44, image.shape[1], 3), 24, np.uint8)
    cv2.putText(bar, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, image])


def draw_matches(target: np.ndarray, frame: np.ndarray, p0: np.ndarray, p1: np.ndarray, caption: str,
                 out: Path, max_lines: int = 70) -> None:
    """Target left, frame right, one coloured line per verified match (ORB-demo format)."""
    canvas = np.hstack([target, frame]).copy()
    rng = np.random.default_rng(0)
    keep = rng.permutation(len(p0))[:max_lines]
    offset = target.shape[1]
    for i in keep:
        color = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[rng.integers(0, 180), 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
        a = (int(p0[i, 0]), int(p0[i, 1]))
        b = (int(p1[i, 0]) + offset, int(p1[i, 1]))
        cv2.line(canvas, a, b, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, a, 6, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, b, 6, color, 2, cv2.LINE_AA)
    cv2.imwrite(str(out), header(canvas, caption), [cv2.IMWRITE_JPEG_QUALITY, 92])


def match_figures(pairs: list[tuple[str, int]]) -> None:
    from .models import LightGlueVerifier

    summary = json.loads((LG / "summary.json").read_text())
    target_path, target_index = parse_target(summary["target"])
    target = Run(target_path).front(target_index)
    verifier = LightGlueVerifier()
    verifier.set_target(target)
    for name, index in pairs:
        frame = run_of(name).front(index)
        v = verifier.verify(frame)
        caption = (f"target: short/run_1 #{target_index}   |   {name} #{index}   |   "
                   f"{v.inliers} verified matches (ALIKED + LightGlue + MAGSAC), {min(70, v.inliers)} shown")
        draw_matches(target, frame, v.target_points, v.frame_points, caption, FIG / f"match_{name.replace('/', '_')}_{index}.jpg")


def shortlist(name: str) -> list[dict]:
    path = LG / "shortlist" / f"{name.replace('/', '_')}.csv"
    return list(csv.DictReader(path.open()))


def thresholds() -> tuple[float, float]:
    metrics = json.loads((OUT / "metrics.json").read_text())
    return metrics["megaloc"]["calibrated_threshold"], metrics["megaloc_lightglue"]["calibrated_threshold"]


def is_match(row: dict, sim_thr: float, inl_thr: float) -> bool:
    return float(row["similarity"]) >= sim_thr and int(row["inliers"]) >= inl_thr


def curves(labels: dict) -> None:
    """Per full run: MegaLoc similarity of every frame (top) and LightGlue inliers of the shortlist (bottom)."""
    sim = load_megaloc(LG)
    sim_thr, inl_thr = thresholds()
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.0), sharex="col", gridspec_kw={"hspace": 0.16, "wspace": 0.2})
    color = METHOD_COLORS["megaloc_lightglue"]
    for col, name in enumerate(FULL_RUNS):
        run = run_of(name)
        gt_t = run.elapsed[labels["positives"][name]]
        t, s = sim[name]
        rows = shortlist(name)
        st = np.array([float(r["elapsed_s"]) for r in rows])
        ss = np.array([float(r["similarity"]) for r in rows])
        si = np.array([int(r["inliers"]) for r in rows])
        ax = axes[0, col]
        ax.plot(t, s, color=color, lw=1.1)
        ax.scatter(st, ss, s=12, color=INK, zorder=3, lw=0)
        ax.axhline(sim_thr, color=INK_3, lw=0.8, ls="--")
        ax.set_ylim(0, 1)
        ax.set_title(name.replace("full/run_", "full run "), loc="left", fontsize=14, color=INK)
        ax.text(0.98, 0.88, f"peak {s.max():.2f}", transform=ax.transAxes, ha="right", fontsize=12, color=INK_2)
        ax = axes[1, col]
        ax.vlines(st, 0, si, color=color, lw=1.2)
        ax.scatter(st, si, s=10, color=color, zorder=3, lw=0)
        best = int(np.argmax(si))
        ax.scatter([st[best]], [si[best]], s=42, color="#e34948", zorder=4, lw=0)
        ax.text(st[best] + 8, si[best] * 0.92, f"{si[best]} inliers", fontsize=12, color=INK_2, va="center")
        ax.axhline(inl_thr, color=INK_3, lw=0.8, ls="--")
        ax.set_ylim(0, 460)
        ax.set_xlim(0, t[-1])
        ax.set_xlabel("seconds")
        for a in axes[:, col]:
            a.axvline(gt_t, color=INK_3, lw=0.8, ls=":", zorder=0)
    axes[0, 0].set_ylabel("MegaLoc similarity\n(every frame)")
    axes[1, 0].set_ylabel("LightGlue inliers\n(top-20 only)")
    axes[0, 3].text(1.03, sim_thr / 1.0, f"gate {sim_thr:.2f}", transform=axes[0, 3].get_yaxis_transform(), fontsize=12, color=INK_2, va="center")
    axes[1, 3].text(1.03, inl_thr, f"gate {inl_thr:.0f}", transform=axes[1, 3].get_yaxis_transform(), fontsize=12, color=INK_2, va="center")
    fig.savefig(FIG / "curves_full_runs.png")
    plt.close(fig)


def matched_frames_sheet(name: str, k: int = 5) -> None:
    """'Matching frames out': the top-k verified frames of one run with their scores."""
    run = run_of(name)
    sim_thr, inl_thr = thresholds()
    rows = sorted(shortlist(name), key=lambda r: -int(r["inliers"]))[:k]
    rows.sort(key=lambda r: int(r["frame"]))
    fig, axes = plt.subplots(1, k, figsize=(3.1 * k, 2.3))
    for ax, row in zip(axes, rows):
        ax.imshow(cv2.cvtColor(run.front(int(row["frame"])), cv2.COLOR_BGR2RGB))
        verdict = "match" if is_match(row, sim_thr, inl_thr) else "no match"
        ax.set_title(f"#{row['frame']} · {float(row['elapsed_s']):.1f} s", fontsize=13, color=INK, loc="left")
        ax.set_xlabel(f"sim {float(row['similarity']):.2f} · {row['inliers']} inliers · {verdict}", fontsize=12, color=INK_2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(FIG / f"matched_frames_{name.replace('/', '_')}.png")
    plt.close(fig)


def timeline(labels: dict) -> None:
    """Every run on one chart: when the matched frames occur, next to the labelled target frame."""
    summary = json.loads((LG / "summary.json").read_text())
    sim_thr, inl_thr = thresholds()
    names = [n for n in summary["runs"] if n != "short/run_1"]
    order = sorted(names, key=lambda n: (n.split("/")[0] != "full", n.split("/")[0] == "stationary", n.endswith("FAILED"), len(n), n))
    sim = load_megaloc(LG)
    fig, ax = plt.subplots(figsize=(9.6, 0.42 * len(order) + 0.9))
    color = METHOD_COLORS["megaloc_lightglue"]
    for y, name in enumerate(order):
        t, s = sim[name]
        ax.plot([0, t[-1]], [y, y], color="#e6e5e1", lw=6, solid_capstyle="butt", zorder=0)
        matched = sorted(int(r["frame"]) for r in shortlist(name) if is_match(r, sim_thr, inl_thr))
        if matched:
            ax.scatter(t[matched], np.full(len(matched), y), marker="|", s=110, color=color, lw=2, zorder=2)
        if name in labels["positives"]:
            ax.scatter([t[labels["positives"][name]]], [y + 0.36], marker="v", s=28, color=INK, zorder=3, lw=0)
        n = len(matched)
        ax.text(t[-1] + 3, y, f"{n} frames, {t[matched[0]]:.0f}–{t[matched[-1]]:.0f} s" if n else "no match",
                fontsize=12, color=INK_2 if n else INK, va="center")
    ax.set_yticks(range(len(order)), [n.replace("_", " ") for n in order], fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel("seconds since start of run")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 285)
    fig.savefig(FIG / "timeline_all_runs.png")
    plt.close(fig)


def comparison(metrics: dict, labels: dict) -> None:
    """True peaks vs strongest wrong-place scores, each divided by that method's calibrated threshold."""
    rows = [("orb", "ORB", METHOD_COLORS["orb"]), ("sift", "SIFT", METHOD_COLORS["sift"]),
            ("megaloc", "MegaLoc only", "#a98ad6"), ("megaloc_lightglue", "MegaLoc + LightGlue", METHOD_COLORS["megaloc_lightglue"])]
    floor = 0.12
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    for y, (key, name, color) in enumerate(rows):
        m = metrics[key]
        thr = m["calibrated_threshold"]
        peaks = [v["peak"] / thr for r, v in m["runs"].items() if r in labels["positives"]]
        false = [max(v.get("background", v.get("max", 0)) / thr, floor) for v in m["runs"].values()]
        jitter = np.linspace(-0.12, 0.12, len(false))
        ax.scatter(false, y + 0.18 + jitter * 0.6, s=34, facecolors="none", edgecolors=INK_3, lw=1.2, zorder=2)
        ax.scatter(peaks, y - 0.18 + np.linspace(-0.12, 0.12, len(peaks)) * 0.6, s=34, color=color, zorder=3, lw=0)
        n_false = len(m["false_trigger_runs_at_calibrated_threshold"])
        ax.text(0.135, y + 0.42, f"{n_false} false-trigger run{'s' if n_false != 1 else ''}", fontsize=12.5, color=INK_2, va="center")
    ax.axvline(1, color=INK, lw=1.2)
    ax.text(1.06, len(rows) - 0.55, "threshold: fire above", fontsize=12.5, color=INK_2)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 40)
    ax.set_xticks([floor, 0.3, 1, 3, 10, 30], ["none", "0.3", "1", "3", "10", "30"])
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=13.5)
    ax.set_ylim(len(rows) - 0.35, -1.0)
    ax.set_xlabel("score ÷ that method’s calibrated threshold (log)")
    ax.grid(True, axis="x", color="#e6e5e1")
    ax.grid(False, axis="y")
    ax.scatter([2.2], [-0.8], s=34, color=INK_2, lw=0)
    ax.text(2.5, -0.8, "true peak, 14 runs", fontsize=12.5, color=INK_2, va="center")
    ax.scatter([2.2], [-0.52], s=34, facecolors="none", edgecolors=INK_3, lw=1.2)
    ax.text(2.5, -0.52, "best wrong-place score, 15 runs", fontsize=12.5, color=INK_2, va="center")
    fig.savefig(FIG / "comparison_thresholds.png")
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.size": 12.5})
    FIG.mkdir(parents=True, exist_ok=True)
    labels = json.loads(Path(__file__).with_name("labels.json").read_text())
    metrics = json.loads((OUT / "metrics.json").read_text())
    summary = json.loads((LG / "summary.json").read_text())
    pairs = [(n, summary["runs"][n]["best_frame"]) for n in ("full/run_1", "full/run_2", "full/run_3", "stationary/mae_door_2")]
    match_figures(pairs)
    curves(labels)
    matched_frames_sheet("full/run_2")
    timeline(labels)
    comparison(metrics, labels)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
