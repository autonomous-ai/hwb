"""Live stream of the time series while a run is still going.

Every sample the sampler takes is appended at once to ``<name>-live.jsonl`` in the run
directory (one JSON object per line, flushed each line), so a long run can be followed with
``tail -f`` or copied off the rig while it runs, and a crash or power loss keeps everything
up to the last second. The report still gets its downsampled copy at the end.

With ``hwb --live [SECONDS]`` (or ``-v``) the sampler also logs a one-line status every
SECONDS, and logs at once when a busy GPU's PCIe link drops or its error counter moves.
These lines go to the console and, with every field, to ``hwb.log.jsonl``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

LIVE_SUFFIX = "-live.jsonl"
DEFAULT_EVERY_S = 30.0
BUSY_PCT = 50.0  # the link is judged only while the GPU works; it drops a generation at idle

_every: float | None = None


def set_every(seconds: float | None) -> None:
    """Status line interval for every sampler of this process; None turns the lines off."""
    global _every
    _every = seconds if seconds and seconds > 0 else None


def every() -> float | None:
    return _every


def _r(v: Any) -> Any:
    return round(v, 2) if isinstance(v, float) else v


def record(
    row: dict[str, Any],
    *,
    phase: str | None,
    wall: float,
    nvidia: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """One sampler row as a flat, JSON-ready line. ``nvidia``: the newest nvidia-smi row per GPU."""
    gpus: dict[str, dict[str, Any]] = {}
    for g, s in (row.get("amd") or {}).items():
        gpus.setdefault(g, {}).update({k: _r(v) for k, v in s.items()})
    for g, s in (nvidia or {}).items():
        gpus.setdefault(g, {}).update(
            {k: _r(s.get(k)) for k in ("temp", "util", "power", "sm_mhz", "mem_mib")}
        )
        if s.get("reasons") is not None:
            gpus[g]["throttle_reasons"] = f"0x{s['reasons']:x}"
    for g, s in (row.get("pcie") or {}).items():
        gpus.setdefault(g, {}).update(
            pcie_gen=s.get("gen"), pcie_width=s.get("width"), pcie_errors=s.get("errors")
        )
    for g, fans in (row.get("gpu_fans") or {}).items():
        gpus.setdefault(g, {})["fans"] = [[_r(p), _r(rpm)] for p, rpm in fans]
    temps = {k: v for k, v in (row.get("temps") or {}).items() if v is not None}
    return {
        "ts": datetime.fromtimestamp(wall, timezone.utc).isoformat(timespec="seconds"),
        "t": round(row["t"], 1),
        "phase": phase,
        "cpu": {
            "util": _r(row.get("cpu_util")),
            "mhz": _r(row.get("cpu_mhz")),
            "power": _r(row.get("cpu_power")),
            "temp_max": max(temps.values()) if temps else None,
            "throttle": row.get("throttle"),
        },
        "mem_used": _r(row.get("mem_used")),
        "load1": _r(row.get("load1")),
        "temps": temps,
        "fans": {k: v for k, v in (row.get("fans") or {}).items() if v is not None},
        "gpus": dict(sorted(gpus.items())),
    }


def _hms(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def _num(v: Any, unit: str = "") -> str:
    return "-" if v is None else f"{v:.0f}{unit}"


def status_line(rec: dict[str, Any]) -> str:
    """``live 1h02m03s [chat c=4] CPU 64°C 45% | GPU0 74/94/95°C 299W 100% 2982MHz Gen5x16 ...``"""
    cpu = rec["cpu"]
    parts = [f"CPU {_num(cpu['temp_max'], '°C')} {_num(cpu['util'], '%')}"]
    for g, s in rec["gpus"].items():
        if "temp_junction" in s or "temp_mem" in s:  # AMD: edge/junction/memory
            temps = "/".join(_num(s.get(k)) for k in ("temp", "temp_junction", "temp_mem")) + "°C"
        else:
            temps = _num(s.get("temp"), "°C")
        text = (
            f"GPU{g} {temps} {_num(s.get('power'), 'W')} {_num(s.get('util'), '%')} "
            f"{_num(s.get('sm_mhz'), 'MHz')}"
        )
        if s.get("fan_rpm") is not None:
            text += f" fan {s['fan_rpm']:.0f}rpm"
        if s.get("pcie_gen") is not None:
            text += f" Gen{s['pcie_gen']}x{s.get('pcie_width') or '?'}"
        if s.get("pcie_errors"):
            text += f" {s['pcie_errors']} PCIe err"
        parts.append(text)
    phase = f" [{rec['phase']}]" if rec.get("phase") else ""
    return f"live {_hms(rec['t'])}{phase} " + " | ".join(parts)


def events(prev: dict[str, Any] | None, rec: dict[str, Any]) -> list[str]:
    """What changed for the worse since the previous sample: a busy GPU's link generation or
    width going down, its correctable error count going up."""
    if prev is None:
        return []
    out = []
    for g, s in rec["gpus"].items():
        p = prev["gpus"].get(g) or {}
        busy = (s.get("util") or 0) >= BUSY_PCT
        for key, label in (("pcie_gen", "generation"), ("pcie_width", "width")):
            now, before = s.get(key), p.get(key)
            if busy and now is not None and before is not None and now < before:
                out.append(f"GPU{g} PCIe link {label} dropped {before} -> {now} while busy")
        now, before = s.get("pcie_errors"), p.get("pcie_errors")
        if now is not None and before is not None and now > before:
            out.append(f"GPU{g} PCIe correctable errors {before} -> {now}")
    return out
