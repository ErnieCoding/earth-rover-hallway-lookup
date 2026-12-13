"""Where along the route is the rover? A probability over route position, updated every tick.

predict: shift the probability forward by the distance the wheels report (the rover only drives
         forward along the route) and blur it by the odometry uncertainty.
update:  multiply by how much the live frame looks like the map at each position (MegaLoc
         similarity, front and rear camera). A floor keeps one bad frame from erasing the truth;
         plain-wall frames update weakly because white corridors look alike.
The start can be anywhere: with a uniform prior the filter settles after a few metres of driving,
because a sequence of views is far less ambiguous than any single one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FilterConfig:
    bin_m: float = 0.5
    sigma_m: float = 0.15  # odometry noise per tick
    sigma_frac: float = 0.10  # plus 10% of the distance moved
    kappa: float = 14.0  # likelihood = exp(kappa * (similarity - best similarity))
    kappa_low_info: float = 5.0
    floor: float = 0.03
    rear_weight: float = 0.5  # rear-camera evidence counts half
    uniform_mix: float = 1e-3  # always keep a little probability everywhere (recovery)
    confident_mass: float = 0.6  # probability within +-confident_radius_m of the peak to call it localized
    confident_radius_m: float = 2.0


class RouteFilter:
    def __init__(self, route_map, cfg: FilterConfig | None = None, start_s: float | None = None,
                 start_sigma_m: float = 3.0, node_mask: np.ndarray | None = None) -> None:
        self.map = route_map
        self.cfg = cfg or FilterConfig()
        s = route_map.nodes["s"]
        self.lo, self.hi = float(np.floor(s.min())) - 2.0, float(np.ceil(s.max())) + 2.0
        self.centers = np.arange(self.lo, self.hi, self.cfg.bin_m) + self.cfg.bin_m / 2
        self.mask = np.ones(len(s), bool) if node_mask is None else node_mask
        self.node_bin = np.clip(((s - self.lo) / self.cfg.bin_m).astype(int), 0, len(self.centers) - 1)
        self.has_node = np.zeros(len(self.centers), bool)
        self.has_node[self.node_bin[self.mask]] = True
        self.front = route_map.front_f32()
        self.rear = route_map.rear_f32()
        self.reset(start_s, start_sigma_m)

    def reset(self, start_s: float | None = None, sigma: float = 3.0) -> None:
        if start_s is None:
            p = np.ones(len(self.centers))
        else:
            p = np.exp(-0.5 * ((self.centers - start_s) / sigma) ** 2) + 1e-6
        self.p = p / p.sum()

    def predict(self, ds: float) -> None:
        """Move forward by ds metres (odometry). The route does not wrap: probability that would pass
        the route end stays at the end (a U-turn there resets the filter)."""
        cfg = self.cfg
        shift = max(ds, 0.0) / cfg.bin_m
        whole = int(np.floor(shift))
        frac = shift - whole
        p = (1 - frac) * _shift(self.p, whole) + frac * _shift(self.p, whole + 1)
        sigma_bins = (cfg.sigma_m + cfg.sigma_frac * abs(ds)) / cfg.bin_m
        radius = max(1, int(3 * sigma_bins))
        kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / max(sigma_bins, 1e-3)) ** 2)
        p = np.convolve(p, kernel / kernel.sum(), mode="same") + 1e-12
        self.p = p / p.sum()

    def _bin_similarity(self, sims: np.ndarray) -> np.ndarray:
        best = np.full(len(self.centers), -1.0)
        np.maximum.at(best, self.node_bin[self.mask], sims[self.mask])
        # Bins with no keyframe borrow the nearest keyframe's similarity
        if not self.has_node.all():
            idx = np.flatnonzero(self.has_node)
            nearest = idx[np.clip(np.searchsorted(idx, np.arange(len(best))), 0, len(idx) - 1)]
            best = np.where(self.has_node, best, best[nearest])
        return best

    def likelihood(self, front_desc: np.ndarray, rear_desc: np.ndarray | None = None,
                   low_info: bool = False) -> np.ndarray:
        cfg = self.cfg
        kappa = cfg.kappa_low_info if low_info else cfg.kappa
        sim = self._bin_similarity(self.front @ front_desc)
        lik = cfg.floor + np.exp(kappa * (sim - sim.max()))
        if rear_desc is not None and self.rear is not None:
            rsim = self._bin_similarity(self.rear @ rear_desc)
            lik = lik * (cfg.floor + np.exp(kappa * (rsim - rsim.max()))) ** cfg.rear_weight
        return lik

    def update(self, front_desc: np.ndarray, rear_desc: np.ndarray | None = None, low_info: bool = False) -> None:
        p = self.p * self.likelihood(front_desc, rear_desc, low_info)
        p = p / p.sum()
        self.p = (1 - self.cfg.uniform_mix) * p + self.cfg.uniform_mix / len(p)

    def update_position(self, s: float, sigma_m: float) -> None:
        """A direct position measurement (e.g. a verified keyframe match)."""
        lik = self.cfg.floor + np.exp(-0.5 * ((self.centers - s) / sigma_m) ** 2)
        p = self.p * lik
        self.p = p / p.sum()

    def estimate(self) -> dict:
        cfg = self.cfg
        k = int(np.argmax(self.p))
        near = np.abs(self.centers - self.centers[k]) <= cfg.confident_radius_m
        mass = float(self.p[near].sum())
        window = np.abs(self.centers - self.centers[k]) <= 4.0
        w = self.p[window] / self.p[window].sum()
        mean = float(np.sum(self.centers[window] * w))
        spread = float(np.sqrt(np.sum(w * (self.centers[window] - mean) ** 2)))
        return {"s": mean, "peak_s": float(self.centers[k]), "spread_m": spread, "confidence": mass,
                "localized": mass >= cfg.confident_mass}


def _shift(p: np.ndarray, k: int) -> np.ndarray:
    """Shift probability k bins forward; what falls off the end is kept in the last bin."""
    if k <= 0:
        return p.copy()
    out = np.zeros_like(p)
    if k < len(p):
        out[k:] = p[:-k]
    out[-1] += p[max(len(p) - k, 0):].sum()
    return out
