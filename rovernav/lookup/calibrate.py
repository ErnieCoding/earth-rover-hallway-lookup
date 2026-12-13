"""Calibrate the LightGlue inlier threshold on the target's own run, away from the target.

The two-stage pipeline only verifies shortlisted frames, so its hardest negatives are the frames MegaLoc
ranks highest that are NOT the target place. Verify the K most similar frames more than 10 s from the
target and set the threshold just above the best of them.

    python -m rovernav.lookup.calibrate
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .h5io import Run, parse_target
from .lookup import run_key
from .models import LightGlueVerifier
from .power import require_ac
from ..config import OUTPUTS_DIR

OUT = OUTPUTS_DIR / "lookup" / "megaloc_lightglue"


def main(k: int = 20, away_s: float = 10.0) -> None:
    require_ac()
    summary = json.loads((OUT / "summary.json").read_text())
    path, index = parse_target(summary["target"])
    run = Run(path)
    similarity = np.load(OUT / "megaloc_cache" / f"{run_key(run.name)}.npy").astype(np.float32) @ np.load(OUT / "target_descriptor.npy")
    far = np.flatnonzero(np.abs(run.elapsed - run.elapsed[index]) > away_s)
    hardest = far[np.argsort(-similarity[far])[:k]]
    verifier = LightGlueVerifier()
    verifier.set_target(run.front(index))
    rows = [(int(i), round(float(similarity[i]), 4), verifier.verify(run.front(int(i))).inliers) for i in hardest]
    best = max(r[2] for r in rows)
    result = {"run": run.name, "hardest_negatives": rows, "max_inliers": best, "threshold": best + 1,
              "max_similarity": max(r[1] for r in rows)}
    (OUT / "calibration.json").write_text(json.dumps(result, indent=2))
    print(f"hardest negatives in {run.name}: max similarity {result['max_similarity']:.3f}, max inliers {best} -> threshold {best + 1}")


if __name__ == "__main__":
    main()
