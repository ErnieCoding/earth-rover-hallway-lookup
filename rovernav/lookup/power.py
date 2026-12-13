"""Refuse long compute on battery: full CPU+GPU load has hard-powered-off a laptop."""

from __future__ import annotations

import sys
from pathlib import Path

AC_ONLINE = Path("/sys/class/power_supply/AC/online")


def require_ac(allow_battery: bool = False) -> None:
    """Exit unless the laptop is on mains power (no-op where the Linux sysfs file is absent, e.g. macOS)."""
    if allow_battery or not AC_ONLINE.exists():
        return
    if AC_ONLINE.read_text().strip() != "1":
        sys.exit("On battery: plug in the charger (or pass --allow-battery) before running this long job.")


def battery_low(min_percent: int = 12) -> bool:
    """True when running on battery below min_percent (False where sysfs is absent)."""
    capacity = Path("/sys/class/power_supply/BAT0/capacity")
    if not AC_ONLINE.exists() or not capacity.exists() or AC_ONLINE.read_text().strip() == "1":
        return False
    return int(capacity.read_text()) < min_percent


def stop_if_unsafe(allow_battery: bool = False) -> None:
    """Call between GPU batches: exit cleanly if the charger drops out (or the battery runs low)."""
    on_battery = AC_ONLINE.exists() and AC_ONLINE.read_text().strip() != "1"
    if (on_battery and not allow_battery) or battery_low():
        sys.exit("Power lost or battery low: stopping; finished runs are saved, rerun to resume.")
