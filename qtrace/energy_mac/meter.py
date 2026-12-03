"""Start/stop energy meter for Apple Silicon Macs (no sudo, nothing installed).

The pure helpers at the top have no macOS dependency so they test anywhere.
"""

import bisect
import itertools
import logging
import sys
import threading
import time
from dataclasses import dataclass
from typing import Self

UNIT_TO_J = {"mJ": 1e-3, "uJ": 1e-6, "\u00b5J": 1e-6, "nJ": 1e-9}
COMPONENTS = ("cpu", "gpu", "ane", "dram", "dcs", "package")
# AccumulatedSystemLoad looks 32-bit sized (about 1.8e9 here) but its width is
# not documented. A decrease is treated as a 32-bit wrap; garbage from a reset
# then shows up as an implausible average, not as a silent error.
SMC_ACCUM_WRAP = 2**32
MW_PER_W = 1000.0
# PSTR trails the SoC counters. Over 32 phase-randomized GPU and CPU load
# edges (M5 Pro, 2026-12-02) it crossed mid-step 1.37-2.44 s after the edge
# (mean 1.93 s; the spread is its 1 Hz refresh), while CLPC package energy
# crossed within 0.04 s. Re-measure on other machines.
SYSTEM_LAG_S = 1.9


def to_joules(value: int, unit: str) -> float | None:
    """Raw IOReport energy value to joules, None for a non-energy unit."""
    factor = UNIT_TO_J.get(unit.strip())
    return None if factor is None else value * factor


def counter_delta(prev: int, cur: int, wrap: int | None = None) -> int | None:
    """cur - prev for a monotonic counter, None when the step cannot be trusted.

    Energy counters are never negative, so a negative value is IOReport's
    invalid-value sentinel (INT64_MIN): both intervals touching it return None,
    otherwise the step back out of it would count 2**63 units. A decrease is a
    wrap when `wrap` is given and prev fits in it; otherwise it is a reset and
    returns None. IOReport energy counters are int64: nJ wraps after about 2.9
    years at 100 W, so no wrap is assumed for them.
    """
    if prev < 0 or cur < 0:
        return None
    d = cur - prev
    if d >= 0:
        return d
    if wrap is not None and 0 <= prev < wrap:
        return d + wrap
    return None


def component_of(channel: str) -> str | None:
    """Component of a CLPC or Energy Model channel, None for detail channels.

    "CPU Energy" is the sum of the cluster channels (here MCPU0 + MCPU1 + PCPU);
    Ultra chips name it DIE_n_CPU Energy. Energy Model also has GPU0 (mJ) next
    to "GPU Energy" (nJ); only the latter counts, so the GPU is not doubled.
    """
    if channel.endswith("CPU Energy"):
        return "cpu"
    if channel == "GPU Energy":
        return "gpu"
    if channel == "Package Energy":
        return "package"
    for prefix, comp in (("ANE", "ane"), ("DRAM", "dram"), ("DCS", "dcs")):
        if channel.startswith(prefix):
            return comp
    return None


def interval_joules(
    prev: dict[str, tuple[int, str]], cur: dict[str, tuple[int, str]]
) -> tuple[dict[str, float], list[str]]:
    """Per-channel joules between two raw samples, plus channels whose counter went backwards."""
    out, bad = {}, []
    for name, (value, unit) in cur.items():
        if name not in prev:
            continue
        d = counter_delta(prev[name][0], value)
        if d is None:
            bad.append(name)
        elif (j := to_joules(d, unit)) is not None:
            out[name] = j
    return out, bad


def by_component(channel_joules: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, j in channel_joules.items():
        if comp := component_of(name):
            out[comp] = out.get(comp, 0.0) + j
    return out


def accumulator_avg_w(a0: dict, a1: dict) -> float | None:
    """Average system load (W) between two PowerTelemetryData snapshots.

    AccumulatedSystemLoad adds SystemLoad (mW) once per tick and
    SystemLoadAccumulatorCount counts the ticks (about 1 per second), so the
    average is the accumulator delta over the count delta. None without a tick.
    """
    keys = ("AccumulatedSystemLoad", "SystemLoadAccumulatorCount")
    if any(a.get(k) is None for a in (a0, a1) for k in keys):
        return None
    ds = counter_delta(a0[keys[0]], a1[keys[0]], SMC_ACCUM_WRAP)
    dn = counter_delta(a0[keys[1]], a1[keys[1]], SMC_ACCUM_WRAP)
    if not dn or ds is None:
        return None
    return ds / dn / MW_PER_W


@dataclass(frozen=True)
class Sample:
    t: float  # time.monotonic()
    soc: dict[str, tuple[int, str]]  # raw counters of the per-tick subscription
    system_w: float | None  # SMC PSTR


def _value_at(ts: list[float], ws: list[float], x: float) -> float:
    """Linear interpolation through (ts, ws), held at the end values outside them."""
    i = bisect.bisect_right(ts, x)
    if i == 0:
        return ws[0]
    if i == len(ts):
        return ws[-1]
    return ws[i - 1] + (ws[i] - ws[i - 1]) * (x - ts[i - 1]) / (ts[i] - ts[i - 1])


def signal_joules(ts: list[float], ws: list[float], lo: float, hi: float) -> float:
    """Trapezoid integral over [lo, hi] of the power signal (W) through (ts, ws)."""
    xs = [lo, *ts[bisect.bisect_right(ts, lo) : bisect.bisect_left(ts, hi)], hi]
    return sum((_value_at(ts, ws, a) + _value_at(ts, ws, b)) / 2 * (b - a) for a, b in itertools.pairwise(xs))


def series_rows(samples: list[Sample], system_lag_s: float = 0.0, end: int | None = None) -> list[dict]:
    """One row per interval of samples[:end]: t0, t1, joules per component and system, bad channels.

    A PSTR value read at t describes the system about system_lag_s earlier, so
    it is placed at t - system_lag_s; samples past `end` only supply those late
    PSTR values. Where no later PSTR exists yet, the last value is held.
    """
    pstr = [(s.t - system_lag_s, s.system_w) for s in samples if s.system_w is not None]
    ts, ws = [p[0] for p in pstr], [p[1] for p in pstr]
    rows = []
    for a, b in itertools.pairwise(samples[:end]):
        j, bad = interval_joules(a.soc, b.soc)
        row = {"t0": a.t, "t1": b.t, **by_component(j)}
        if ts:
            row["system"] = signal_joules(ts, ws, a.t, b.t)
        if bad:
            row["invalid"] = bad
        rows.append(row)
    return rows


class MacEnergyMeter:
    """Joules per SoC component and for the whole system between start() and read()/stop().

    SoC components come from IOReport: the AppleCLPC energy counters when this
    chip's report ids are known (live; ~2 ms CPU per sample at 0.5 s), else
    the "Energy Model" group. System energy integrates SMC PSTR over the
    samples, so it needs the background sampler (sampler=True, the default) to
    be accurate. PSTR trails the SoC counters by system_lag_s, so its samples
    are shifted back by that much and stop() blocks that long to let PSTR catch
    up with the end of the window. The raw Energy Model channels are read only
    at start, read() and stop() (~15 ms CPU each).

    Every sample is kept and each read() re-sums all of them, so the cost of a
    read grows with the time since start(). It suits windows of minutes; for
    hours, use logger.py or a running sum of tick_sample() deltas.
    """

    def __init__(self, interval: float = 0.5, sampler: bool = True, system_lag_s: float = SYSTEM_LAG_S):
        if sys.platform != "darwin":
            raise RuntimeError("MacEnergyMeter needs macOS on Apple Silicon")
        if interval <= 0:
            raise ValueError("interval must be > 0")
        if system_lag_s < 0:
            raise ValueError("system_lag_s must be >= 0")
        from . import _native

        self._src = _native.sources()
        self.interval = interval
        self.sampler = sampler
        self.system_lag_s = system_lag_s
        self._samples: list[Sample] = []
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._thread: threading.Thread | None = None
        self._tick_cpu_s: list[float] = []
        self._em0: dict = {}
        self._acc0: dict | None = None
        self._final: dict | None = None
        self._end: int | None = None  # sample count at stop(); later samples only feed PSTR

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def start(self) -> None:
        if self._samples:
            raise RuntimeError("meter already started")
        self._em0 = self._src.em_sample()
        self._acc0 = self._src.telemetry()
        self._take()
        if self.sampler:
            self._thread = threading.Thread(target=self._run, name="energy_mac", daemon=True)
            self._thread.start()

    def read(self) -> dict:
        """Energy since start(); also records a sample, which marks a turn boundary.

        Before stop(), "system" for the last system_lag_s holds the latest PSTR
        value and is provisional; stop() and series() after stop() are final.
        """
        if self._final is not None:
            return self._final
        if not self._samples:
            raise RuntimeError("call start() first")
        c0 = time.thread_time()
        end = self._take()
        out = self._summary(self._src.em_sample(), self._src.telemetry(), end)
        out["read_cpu_ms"] = (time.thread_time() - c0) * 1e3
        return out

    def stop(self) -> dict:
        """Final reading up to the call; blocks system_lag_s while PSTR catches up."""
        if self._final is None:
            if not self._samples:
                raise RuntimeError("call start() first")
            c0 = time.thread_time()
            end = self._take()
            em, acc = self._src.em_sample(), self._src.telemetry()
            if self._src.smc:
                time.sleep(self.system_lag_s)
            if self._thread is not None:
                self._halt.set()
                self._thread.join()
                self._thread = None
            self._take()  # PSTR past the lag even when sampler=False
            self._end = end
            self._final = self._summary(em, acc, end)
            self._final["read_cpu_ms"] = (time.thread_time() - c0) * 1e3
        return self._final

    def series(self) -> list[dict]:
        """Per-interval joules for attributing energy to turns later."""
        with self._lock:
            samples = list(self._samples)
        return series_rows(samples, self.system_lag_s, self._end)

    def _take(self) -> int:
        """Record one sample; returns the sample count, which marks it as a boundary."""
        c0 = time.thread_time()
        with self._lock:
            soc, pstr = self._src.tick_sample()
            self._samples.append(Sample(time.monotonic(), soc, pstr))
            self._tick_cpu_s.append(time.thread_time() - c0)
            return len(self._samples)

    def _run(self) -> None:
        while not self._halt.wait(self.interval):
            try:
                self._take()
            except OSError:  # keep sampling; the gap shows up in the series
                logging.getLogger(__name__).exception("energy_mac sample failed")

    def _summary(self, em_now: dict, acc_now: dict | None, end: int) -> dict:
        with self._lock:
            samples = list(self._samples)
            tick_cpu = list(self._tick_cpu_s)
        rows = series_rows(samples, self.system_lag_s, end)
        joules: dict[str, float] = {}
        invalid = set()
        for r in rows:
            invalid.update(r.get("invalid", ()))
            for k in (*COMPONENTS, "system"):
                if k in r:
                    joules[k] = joules.get(k, 0.0) + r[k]
        em_j, em_bad = interval_joules(self._em0, em_now)
        invalid.update(f"Energy Model/{n}" for n in em_bad)
        acc = None
        if self._acc0 and acc_now:
            # Registry copy of the SMC accumulators, refreshed about once a minute:
            # avg_w is None until a refresh lands inside the window, and then it
            # covers the refresh times, not exactly start..now.
            acc = {
                "avg_w": accumulator_avg_w(self._acc0, acc_now),
                "update_times": (self._acc0["UpdateTime"], acc_now["UpdateTime"]),
                "system_load_mw_now": acc_now["SystemLoad"],
                "system_power_in_mw_now": acc_now["SystemPowerIn"],
            }
        return {
            "elapsed_s": samples[end - 1].t - samples[0].t,
            "joules": joules,
            "soc_source": self._src.tick_source,
            "system_source": "SMC PSTR" if self._src.smc else None,
            "samples": end,
            "energy_model_j": em_j,
            "invalid_channels": sorted(invalid),
            "smc_accumulator": acc,
            "tick_cpu_ms": 1e3 * sum(tick_cpu) / len(tick_cpu),
        }
