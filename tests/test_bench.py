"""Sampler probes, load generators, process teardown and the thermal judgement."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

from hwb.bench import analysis, load
from hwb.bench.options import scaled
from hwb.core import proc
from hwb.metrics import fans
from hwb.metrics import sampler as sm
from hwb.metrics.sampler import Timeseries


def _put(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


# ---------------------------------------------------------------- probes


def test_cpu_utilization_from_proc_stat(tmp_path: Path) -> None:
    _put(tmp_path, "proc/stat", "cpu  100 0 100 800 0 0 0 0 0 0\ncpu0 1 2 3 4\n")
    a = sm.cpu_times(tmp_path)
    _put(tmp_path, "proc/stat", "cpu  175 0 125 850 50 0 0 0 0 0\n")
    b = sm.cpu_times(tmp_path)
    assert sm.utilization(a, b) == pytest.approx(50.0)  # busy +100 of +200 (iowait is idle)
    assert sm.utilization(None, b) is None
    assert sm.cpu_times(tmp_path / "nope") is None


def test_clock_from_cpufreq_else_cpuinfo(tmp_path: Path) -> None:
    _put(tmp_path, "proc/cpuinfo", "cpu MHz\t\t: 2000.0\ncpu MHz\t\t: 3000.0\n")
    assert sm.cpu_mhz(tmp_path) == 2500.0
    for i, khz in enumerate((3_400_000, 3_000_000)):
        _put(tmp_path, f"sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq", f"{khz}\n")
    assert sm.cpu_mhz(tmp_path) == 3200.0


def test_temperature_sensors_prefer_package_and_tdie(tmp_path: Path) -> None:
    hw = "sys/class/hwmon"
    _put(tmp_path, f"{hw}/hwmon0/name", "coretemp")
    for n, (label, milli) in enumerate(
        (("Package id 0", 61000), ("Core 0", 58000), ("Package id 1", 64000)), 1
    ):
        _put(tmp_path, f"{hw}/hwmon0/temp{n}_label", label)
        _put(tmp_path, f"{hw}/hwmon0/temp{n}_input", str(milli))
        _put(tmp_path, f"{hw}/hwmon0/temp{n}_crit", "100000")
    _put(tmp_path, f"{hw}/hwmon1/name", "k10temp")
    _put(tmp_path, f"{hw}/hwmon1/temp1_label", "Tctl")
    _put(tmp_path, f"{hw}/hwmon1/temp1_input", "70000")
    _put(tmp_path, f"{hw}/hwmon1/temp2_label", "Tdie")
    _put(tmp_path, f"{hw}/hwmon1/temp2_input", "60000")
    _put(tmp_path, f"{hw}/hwmon2/name", "nvme")
    _put(tmp_path, f"{hw}/hwmon2/temp1_input", "40000")

    sensors = sm.find_cpu_temp_sensors(tmp_path)
    assert [s.label for s in sensors] == ["Package id 0", "Package id 1", "Tdie #1"]
    assert [sm.read_temp(s) for s in sensors] == [61.0, 64.0, 60.0]
    assert sensors[0].crit == 100.0  # from temp*_crit
    assert sensors[2].crit == 95.0  # k10temp publishes none: AMD Tctl throttle point


def test_single_amd_chip_is_just_tctl(tmp_path: Path) -> None:
    # What the Threadripper PRO 5955WX dev rig reports: only Tctl, no limit.
    _put(tmp_path, "sys/class/hwmon/hwmon1/name", "k10temp")
    _put(tmp_path, "sys/class/hwmon/hwmon1/temp1_label", "Tctl")
    _put(tmp_path, "sys/class/hwmon/hwmon1/temp1_input", "94125")
    (s,) = sm.find_cpu_temp_sensors(tmp_path)
    assert (s.label, s.crit, sm.read_temp(s)) == ("Tctl", 95.0, 94.125)


def test_rapl_power_handles_wraparound() -> None:
    assert sm.rapl_watts({"p0": 1_000_000}, {"p0": 3_000_000}, {}, 2.0) == 1.0
    assert sm.rapl_watts({"p0": 9_000_000}, {"p0": 1_000_000}, {"p0": 10_000_000}, 1.0) == 2.0
    assert sm.rapl_watts({}, {"p0": 1.0}, {}, 1.0) is None


def test_misc_probes(tmp_path: Path) -> None:
    _put(tmp_path, "proc/meminfo", "MemTotal: 1000 kB\nMemAvailable: 250 kB\n")
    _put(tmp_path, "proc/loadavg", "12.50 8.00 4.00 3/900 1234\n")
    for i in range(2):
        _put(tmp_path, f"sys/devices/system/cpu/cpu{i}/thermal_throttle/core_throttle_count", "3")
    assert sm.mem_used_pct(tmp_path) == 75.0
    assert sm.load1(tmp_path) == 12.5
    assert sm.throttle_events(tmp_path) == 6


def test_gpu_csv_parsing() -> None:
    wall0 = time.mktime(time.strptime("2026/10/20 07:00:00", "%Y/%m/%d %H:%M:%S"))
    text = (
        "0, 2026/10/20 07:00:01.500, 98, 77, 560.12, 2610, 30000, 4, 16, 0x0000000000000000\n"
        "1, 2026/10/20 07:00:01.501, 97, 89, 575.00, 2400, 30000, 3, 16, 0x0000000000000044\n"
        "garbage line\n"
    )
    rows = sm.parse_gpu_csv(text, wall0)
    assert [(r["index"], r["temp"], round(r["t"], 1)) for r in rows] == [
        ("0", 77.0, 1.5),
        ("1", 89.0, 1.5),
    ]
    assert rows[1]["reasons"] & sm.GPU_SLOWDOWN and rows[1]["reasons"] & sm.GPU_POWER_CAP
    assert (rows[0]["pcie_gen"], rows[1]["pcie_gen"]) == (4.0, 3.0)
    # A driver without the optional fields: parse with the reduced field list.
    old = tuple(f for f in sm.GPU_FIELDS if f not in sm.OPTIONAL_GPU_FIELDS)
    (row,) = sm.parse_gpu_csv("0, 2026/10/20 07:00:01.500, 98, 77, 560, 2610, 30000\n", wall0, old)
    assert row["pcie_gen"] is None and row["reasons"] is None


def test_report_form_downsamples_and_keeps_peaks() -> None:
    ts = Timeseries(1.0, t=[float(i) for i in range(10)])
    ts.add("cpu.temp.Package id 0", "CPU temp", "temperature")[:] = [
        50,
        90,
        50,
        50,
        50,
        50,
        50,
        50,
        50,
        50,
    ]
    ts.add("cpu.util", "CPU", "utilization")[:] = [0, 100, 0, 100, 0, 100, 0, 100, 0, 100]
    ts.add("cpu.power", "power", "power")[:] = [None] * 10  # all-missing series are dropped
    ts.phases = [{"name": "load", "start": 0.0, "end": 9.0}]
    out = ts.to_report(max_points=5)
    assert out["t"] == [0, 2, 4, 6, 8] and out["downsampled_from"] == 10 and out["interval_s"] == 2
    by_key = {s["key"]: s for s in out["series"]}
    assert by_key["cpu.temp.Package id 0"]["values"][0] == 90  # temperatures keep the max
    assert by_key["cpu.util"]["values"] == [50, 50, 50, 50, 50]
    assert by_key["cpu.util"]["unit"] == "%" and "cpu.power" not in by_key


def test_sampler_records_phases_and_csv(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _put(root, "proc/stat", "cpu  100 0 100 800 0 0 0 0\n")
    _put(root, "proc/meminfo", "MemTotal: 1000 kB\nMemAvailable: 500 kB\n")
    _put(root, "sys/class/hwmon/hwmon0/name", "coretemp")
    _put(root, "sys/class/hwmon/hwmon0/temp1_label", "Package id 0")
    _put(root, "sys/class/hwmon/hwmon0/temp1_input", "55000")
    with sm.Sampler(tmp_path, name="t", interval=0.05, gpus=False, root=root) as s:
        s.phase("idle")
        time.sleep(0.2)
        s.phase("load")
        time.sleep(0.2)
    ts = s.result
    assert [p["name"] for p in ts.phases] == ["idle", "load"]
    assert ts.phases[0]["start"] == 0.0  # the sample taken on entry belongs to "idle"
    assert len(ts.t) >= 4 and ts.values("mem.used")[0] == 50.0
    assert set(ts.values("cpu.temp.Package id 0")) == {55.0}
    header = (tmp_path / "t.csv").read_text().splitlines()[0]
    assert header.startswith("t_s,phase,cpu_util_pct") and "temp_c[Package id 0]" in header


def test_hwmon_fans_labelled_and_unconnected_headers_dropped(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _put(root, "proc/stat", "cpu  100 0 100 800 0 0 0 0\n")
    _put(root, "sys/class/hwmon/hwmon0/name", "nct6798")
    _put(root, "sys/class/hwmon/hwmon0/fan1_input", "1450")
    _put(root, "sys/class/hwmon/hwmon0/fan2_input", "0")  # nothing plugged in
    _put(root, "sys/class/hwmon/hwmon0/fan10_input", "900")
    _put(root, "sys/class/hwmon/hwmon1/name", "dell_smm")
    _put(root, "sys/class/hwmon/hwmon1/fan1_label", "CPU Fan")
    _put(root, "sys/class/hwmon/hwmon1/fan1_input", "2100")
    _put(root, "sys/class/hwmon/hwmon2/name", "nct6798")
    _put(root, "sys/class/hwmon/hwmon2/fan1_input", "700")
    labels = [f.label for f in fans.find_hwmon_fans(root)]
    assert labels == [
        "nct6798 fan1",
        "nct6798 fan2",
        "nct6798 fan10",
        "dell_smm CPU Fan",
        "nct6798 #1 fan1",
    ]
    with sm.Sampler(tmp_path, name="t", interval=0.05, gpus=False, root=root) as s:
        s.phase("load")
        time.sleep(0.15)
    ts = s.result
    assert set(ts.values("fan.nct6798 fan1")) == {1450.0} and "fan.nct6798 fan2" not in ts.series
    assert ts.series["fan.dell_smm CPU Fan"]["group"] == "fan"
    assert "fan_rpm[dell_smm CPU Fan]" in (tmp_path / "t.csv").read_text().splitlines()[0]
    assert {x["unit"] for x in ts.to_report()["series"] if x["key"].startswith("fan.")} == {"RPM"}


def test_no_nvml_means_no_gpu_fans() -> None:
    if sys.platform == "darwin":
        assert fans.NvmlFans.open() is None


def test_gpu_fan_samples_become_rpm_and_duty_series(tmp_path: Path) -> None:
    class Fake:
        def sample(self) -> dict[str, list[tuple[float | None, float | None]]]:
            return {"0": [(30.0, 0.0), (30.0, 1500.0)], "1": [(None, None)]}

        def close(self) -> None:
            pass

    root = tmp_path / "root"
    _put(root, "proc/stat", "cpu  100 0 100 800 0 0 0 0\n")
    s = sm.Sampler(tmp_path, name="t", interval=0.05, gpus=False, root=root)
    s._nvml = Fake()  # type: ignore[assignment]
    with s:
        s.phase("load")
        time.sleep(0.15)
    ts = s.result
    assert set(ts.values("gpu0.fan0.rpm")) == {0.0} and set(ts.values("gpu0.fan1.rpm")) == {1500.0}
    assert (
        set(ts.values("gpu0.fan0.pct")) == {30.0}
        and ts.series["gpu0.fan0.pct"]["group"] == "fan_duty"
    )
    assert "gpu1.fan0.rpm" not in {x["key"] for x in ts.to_report()["series"]}  # never reported
    assert "gpu0_fan0_pct,gpu0_fan0_rpm" in (tmp_path / "t.csv").read_text().splitlines()[0]
    (f,) = analysis.fan_findings(ts)
    assert f.level == "warn" and f.text.startswith(
        "GPU0 fan 0 reads 0 RPM while driven at up to 30%"
    )


def test_fan_findings() -> None:
    ts = Timeseries(1.0, t=[float(i) for i in range(10)])
    ts.add("gpu0.fan0.pct", "", "fan_duty")[:] = [10.0] * 10  # idle zero-RPM mode is fine
    ts.add("gpu0.fan0.rpm", "", "fan")[:] = [0.0] * 10
    ts.add("gpu1.fan0.pct", "", "fan_duty")[:] = [40.0] * 10
    ts.add("gpu1.fan0.rpm", "", "fan")[:] = [0.0, 0.0] + [2000.0] * 8  # spin-up, not a stall
    ts.add("fan.nct fan1", "nct fan1", "fan")[:] = [1200.0] * 5 + [0.0] * 5
    ts.add("fan.nct fan3", "nct fan3", "fan")[:] = [0.0] * 3 + [800.0] * 7
    (f,) = analysis.fan_findings(ts)
    assert f.text == "fan nct fan1 stopped during the run (0 RPM after spinning)"


# ---------------------------------------------------------------- load + processes


STRESS_NEW = """stress-ng: info:  [4242] dispatching hogs: 64 cpu
stress-ng: metrc: [4242] stressor       bogo ops real time  usr time  sys time   bogo ops/s     bogo ops/s
stress-ng: metrc: [4242]                           (secs)    (secs)    (secs)   (real time) (usr+sys time)
stress-ng: metrc: [4242] cpu             1234567     60.01   3836.80      0.30     20572.69         321.73
"""
STRESS_OLD = "stress-ng: info:  [99] cpu   5000   10.00   9.90   0.01   500.00   504.54\n"


def test_stress_ng_parsing() -> None:
    assert load.parse_stress_ng(STRESS_NEW) == (1234567, 20572.69)
    assert load.parse_stress_ng(STRESS_OLD) == (5000, 500.0)
    assert load.parse_stress_ng("stress-ng: error: oops") is None


def test_python_fallback_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(load, "method", lambda: "python")
    r = load.run_cpu(tmp_path, "t", 2, 0.3)
    assert r.method == "python" and r.error is None and r.ops_per_s and r.ops_per_s > 0
    assert not list(tmp_path.glob("pyload-*"))


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_spawn_tears_down_the_whole_process_group(tmp_path: Path) -> None:
    # The child forks a grandchild that would outlive a plain kill of the child.
    script = (
        "import os, subprocess, sys, time\n"
        "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print(g.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    out = tmp_path / "out"
    with proc.spawn([sys.executable, "-c", script], stdout=out) as child:
        for _ in range(100):
            if out.read_text().strip():
                break
            time.sleep(0.05)
        grandchild = int(out.read_text())
        assert child.returncode is None and _alive(grandchild)
    assert child.returncode is not None
    for _ in range(50):
        if not _alive(grandchild):
            break
        time.sleep(0.05)
    assert not _alive(grandchild)


def test_short_runs_shrink_side_phases() -> None:
    assert scaled(10, 60) == 10 and scaled(10, 600) == 10
    assert scaled(10, 6) == 1.0 and scaled(30, 30) == 15


# ---------------------------------------------------------------- judgement


def _thermal_ts(
    temps: list[float], mhz: list[float], crit: float = 100.0, **meta: object
) -> Timeseries:
    n = len(temps)
    ts = Timeseries(1.0, t=[float(i) for i in range(n)])
    ts.add("cpu.temp.Package id 0", "pkg", "temperature")[:] = temps
    ts.add("cpu.mhz", "clock", "clock")[:] = mhz
    ts.phases = [{"name": "load", "start": 0.0, "end": float(n - 1)}]
    ts.meta = {"cpu_crit_c": crit, **meta}
    return ts


def test_cool_steady_rig_passes() -> None:
    f, facts = analysis.thermal_findings(_thermal_ts([60.0] * 60, [3000.0] * 60), "load")
    assert analysis.verdict(f) == "pass" and facts["cpu_temp_margin_c"] == 40


def test_hitting_the_limit_fails() -> None:
    f, _ = analysis.thermal_findings(_thermal_ts([70.0] * 50 + [99.0] * 10, [3000.0] * 60), "load")
    assert analysis.verdict(f) == "fail" and "at its 100 °C limit" in f[0].text


def test_small_margin_throttling_sag_and_gpu_slowdown_warn() -> None:
    ts = _thermal_ts(
        [88.0] * 60,
        [3400.0] * 12 + [3000.0] * 36 + [2900.0] * 12,
        cpu_throttle_events=7,
        gpu_slowdown_samples={"0": 0, "1": 4},
    )
    f, facts = analysis.thermal_findings(ts, "load")
    texts = " | ".join(x.text for x in f)
    assert analysis.verdict(f) == "warn"
    assert "12 °C below" not in texts and "7 CPU thermal-throttle events" in texts
    assert "clocks sagged 15%" in texts and "GPU1 slowed down" in texts and "GPU0" not in texts
    assert facts["cpu_clock_sag_pct"] == pytest.approx(14.7, abs=0.1)


def test_still_rising_is_a_note_not_a_failure() -> None:
    temps = [50.0 + i * 0.1 for i in range(120)]  # +6 °C/min
    f, facts = analysis.thermal_findings(_thermal_ts(temps, [3000.0] * 120), "load")
    assert analysis.verdict(f) == "pass"
    assert [x.level for x in f] == ["note"] and facts[
        "cpu_temp_end_slope_c_per_min"
    ] == pytest.approx(6.0)


def test_no_sensors_means_no_temperature(tmp_path: Path) -> None:
    assert sm.find_cpu_temp_sensors(tmp_path) == []
    assert analysis.cpu_temp(Timeseries(1.0, t=[0.0, 1.0])) == [None, None]


def _amd_card(root: Path, rp: str, usp: str, dsp: str, gpu: str, card: str) -> None:
    """A Radeon behind its own PCIe switch, as sysfs shows it (bus/pci/devices are symlinks)."""
    chain = [rp, usp, dsp, gpu]
    real = root / "sys/devices" / f"pci0000:{rp[5:7]}"
    for addr, vendor, cls in zip(
        chain,
        ("0x8086", "0x1002", "0x1002", "0x1002"),
        ("0x060400", "0x060400", "0x060400", "0x030000"),
        strict=True,
    ):
        real = real / addr
        _put(real, "vendor", vendor)
        _put(real, "class", cls)
        _put(real, "current_link_speed", "32.0 GT/s PCIe")
        _put(real, "max_link_speed", "32.0 GT/s PCIe")
        _put(real, "current_link_width", "16")
        _put(real, "max_link_width", "16")
        link = root / "sys/bus/pci/devices" / addr
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(real)
    _put(real, "device", "0x7551")
    _put(real, "mem_info_vram_total", str(32 << 30))
    _put(real, "mem_info_vram_used", str(20 << 30))
    _put(real, "gpu_busy_percent", "97")
    hw = real / "hwmon/hwmon7"
    for n, label, milli in ((1, "edge", 61000), (2, "junction", 74000), (3, "mem", 80000)):
        _put(hw, f"temp{n}_label", label)
        _put(hw, f"temp{n}_input", str(milli))
    _put(hw, "power1_average", "287000000")
    _put(hw, "freq1_input", "2350000000")
    _put(hw, "fan1_input", "3200")
    drm = root / "sys/class/drm" / card
    drm.mkdir(parents=True)
    (drm / "device").symlink_to(real)


def test_amd_gpus_are_found_behind_their_switch_and_sampled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hwb.metrics import amdgpu

    root = tmp_path / "root"
    _put(root, "proc/stat", "cpu  100 0 100 800 0 0 0 0\n")
    _amd_card(root, "0000:6f:01.0", "0000:70:00.0", "0000:71:00.0", "0000:72:00.0", "card1")
    _amd_card(root, "0000:33:01.0", "0000:34:00.0", "0000:35:00.0", "0000:36:00.0", "card2")
    gpus = amdgpu.find(root)
    # numbered in PCI order, whatever the card names; the slot link is the switch's upstream port
    assert [(g.index, g.addr, g.link) for g in gpus] == [
        ("0", "0000:36:00.0", "0000:34:00.0"),
        ("1", "0000:72:00.0", "0000:70:00.0"),
    ]
    assert gpus[0].vram_gib == 32.0
    row = amdgpu.sample(root, gpus[0])
    assert row["temp"] == 61.0 and row["temp_junction"] == 74.0 and row["temp_mem"] == 80.0
    assert row["power"] == 287.0 and row["util"] == 97.0 and row["sm_mhz"] == 2350.0

    monkeypatch.setattr(sm.proc, "have", lambda name: False)  # no nvidia-smi on this rig
    with sm.Sampler(tmp_path, name="t", interval=0.05, gpus=True, root=root) as s:
        s.phase("load")
        time.sleep(0.15)
    ts = s.result
    assert set(ts.values("gpu1.temp_junction")) == {74.0} and set(ts.values("gpu0.util")) == {97.0}
    assert set(ts.values("gpu0.pcie_gen")) == {5}
    assert ts.meta["pcie"]["0"]["addr"] == "0000:34:00.0"
    assert analysis.pcie_findings(ts) == []
    header = (tmp_path / "t.csv").read_text().splitlines()[0]
    assert "gpu0_temp_junction" in header and "gpu1_power" in header
    assert not (tmp_path / "t-gpu.csv").exists()  # no nvidia-smi output to keep


# ---------------------------------------------------------------- live stream


def test_samples_stream_to_live_jsonl_while_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import json
    import logging

    from hwb.metrics import live

    root = tmp_path / "root"
    _put(root, "proc/stat", "cpu  100 0 100 800 0 0 0 0\n")
    _amd_card(root, "0000:6f:01.0", "0000:70:00.0", "0000:71:00.0", "0000:72:00.0", "card1")
    monkeypatch.setattr(sm.proc, "have", lambda name: False)
    monkeypatch.setattr(live, "_every", 0.01)
    caplog.set_level(logging.INFO, logger="hwb")
    with sm.Sampler(tmp_path, name="t", interval=0.05, gpus=True, root=root) as s:
        s.phase("load")
        time.sleep(0.2)
        # readable before the sampler stops: that is the point
        lines = (tmp_path / "t-live.jsonl").read_text().splitlines()
    assert len(lines) >= 2
    rec = json.loads(lines[-1])
    assert rec["phase"] == "load" and rec["ts"].endswith("+00:00")
    g = rec["gpus"]["0"]
    assert g["temp_junction"] == 74.0 and g["power"] == 287.0 and g["pcie_gen"] == 5
    assert s.result.meta["live"] == "t-live.jsonl"
    status = [r.getMessage() for r in caplog.records if r.getMessage().startswith("live ")]
    assert status and "GPU0 61/74/80°C 287W 97% 2350MHz fan 3200rpm Gen5x16" in status[0]


def test_live_events_only_for_worse_links_on_busy_gpus() -> None:
    from hwb.metrics import live

    def rec(util: float, gen: int, width: int, errors: int) -> dict[str, object]:
        return {
            "gpus": {
                "0": {"util": util, "pcie_gen": gen, "pcie_width": width, "pcie_errors": errors}
            }
        }

    assert live.events(None, rec(100, 5, 16, 0)) == []
    assert live.events(rec(100, 5, 16, 0), rec(100, 5, 16, 0)) == []
    assert live.events(rec(100, 5, 16, 0), rec(5, 1, 16, 0)) == []  # idle: gen drop is normal
    assert live.events(rec(100, 5, 16, 0), rec(100, 4, 8, 2)) == [
        "GPU0 PCIe link generation dropped 5 -> 4 while busy",
        "GPU0 PCIe link width dropped 16 -> 8 while busy",
        "GPU0 PCIe correctable errors 0 -> 2",
    ]


def test_live_record_merges_nvidia_rows_and_status_line() -> None:
    from hwb.metrics import live

    row = {
        "t": 3723.4, "cpu_util": 45.2, "cpu_mhz": 3000.0, "cpu_power": None, "mem_used": 40.0,
        "load1": 2.0, "throttle": 0, "temps": {"Package id 0": 64.0, "x": None},
        "pcie": {"0": {"gen": 4, "width": 16, "errors": 0}}, "fans": {}, "gpu_fans": {},
        "amd": {},
    }  # fmt: skip
    nv = {"0": {"temp": 71.0, "util": 99.0, "power": 410.5, "sm_mhz": 2700.0, "mem_mib": 9.0,
                "reasons": 4}}  # fmt: skip
    rec = live.record(row, phase="c=4", wall=0.0, nvidia=nv)
    assert rec["gpus"]["0"]["throttle_reasons"] == "0x4" and rec["cpu"]["temp_max"] == 64.0
    assert live.status_line(rec) == (
        "live 1h02m03s [c=4] CPU 64°C 45% | GPU0 71°C 410W 99% 2700MHz Gen4x16"
    )
