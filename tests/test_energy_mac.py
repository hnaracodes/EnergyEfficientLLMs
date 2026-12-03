import sys
import time

import pytest

from qtrace.energy_mac.meter import (
    Sample,
    accumulator_avg_w,
    by_component,
    component_of,
    counter_delta,
    interval_joules,
    series_rows,
    to_joules,
)


def test_to_joules_units():
    assert to_joules(1500, "mJ") == pytest.approx(1.5)
    assert to_joules(2_000_000, "uJ") == pytest.approx(2.0)
    assert to_joules(2_000_000, "\u00b5J") == pytest.approx(2.0)
    assert to_joules(3_000_000_000, "nJ ") == pytest.approx(3.0)
    assert to_joules(5, "ticks") is None


def test_counter_delta_plain_reset_and_wrap():
    assert counter_delta(100, 250) == 150
    assert counter_delta(250, 100) is None  # IOReport: reset or invalid sentinel
    assert counter_delta(2**32 - 5000, 7000, wrap=2**32) == 12000
    assert counter_delta(2**33, 7000, wrap=2**32) is None  # prev too wide to be a 32-bit wrap
    # IOReport's invalid value is INT64_MIN; the step back out of it must not count 2**63 nJ.
    assert counter_delta(500, -(2**63)) is None
    assert counter_delta(-(2**63), 500) is None


def test_component_mapping_avoids_double_counting():
    assert component_of("CPU Energy") == "cpu"
    assert component_of("DIE_1_CPU Energy") == "cpu"
    assert component_of("GPU Energy") == "gpu"
    assert component_of("GPU0") is None  # mJ twin of "GPU Energy"
    assert component_of("MCPU0") is None  # cluster, already inside "CPU Energy"
    assert component_of("DRAM0") == "dram"
    assert component_of("ANE") == "ane"
    assert component_of("DCS0") == "dcs"
    assert component_of("Package Energy") == "package"


def test_interval_joules_mixed_units_and_backwards_counter():
    prev = {"CPU Energy": (1_000, "mJ"), "GPU Energy": (5_000_000_000, "nJ"), "DRAM0": (900, "mJ")}
    cur = {"CPU Energy": (3_000, "mJ"), "GPU Energy": (6_500_000_000, "nJ"), "DRAM0": (800, "mJ"), "NEW": (1, "mJ")}
    j, bad = interval_joules(prev, cur)
    assert j == pytest.approx({"CPU Energy": 2.0, "GPU Energy": 1.5})
    assert bad == ["DRAM0"]
    assert by_component(j) == pytest.approx({"cpu": 2.0, "gpu": 1.5})


def test_accumulator_average_from_real_snapshots():
    # Two consecutive registry refreshes seen on this Mac, 57 s apart.
    a0 = {"AccumulatedSystemLoad": 1816269636, "SystemLoadAccumulatorCount": 333837}
    a1 = {"AccumulatedSystemLoad": 1817093307, "SystemLoadAccumulatorCount": 333894}
    assert accumulator_avg_w(a0, a1) == pytest.approx(823671 / 57 / 1000)
    assert accumulator_avg_w(a0, a0) is None  # no refresh inside the window
    assert accumulator_avg_w(a0, {"AccumulatedSystemLoad": None, "SystemLoadAccumulatorCount": 1}) is None


def test_accumulator_average_across_32bit_wrap():
    a0 = {"AccumulatedSystemLoad": 2**32 - 5000, "SystemLoadAccumulatorCount": 10}
    a1 = {"AccumulatedSystemLoad": 7000, "SystemLoadAccumulatorCount": 11}
    assert accumulator_avg_w(a0, a1) == pytest.approx(12.0)


def test_series_rows_trapezoid_and_components():
    s = [
        Sample(0.0, {"CPU Energy": (0, "nJ")}, 10.0),
        Sample(0.5, {"CPU Energy": (1_000_000_000, "nJ")}, 12.0),
        Sample(1.0, {"CPU Energy": (1_500_000_000, "nJ")}, None),
    ]
    rows = series_rows(s)
    assert rows[0] == pytest.approx({"t0": 0.0, "t1": 0.5, "cpu": 1.0, "system": 5.5})
    assert rows[1]["system"] == pytest.approx(6.0)  # no PSTR at the end: last value held
    assert rows[1]["cpu"] == pytest.approx(0.5)


def test_series_rows_shift_pstr_by_its_lag_and_stop_at_end():
    # PSTR steps 10 -> 30 W at t=2 when the SoC stepped at t=1: a 1 s lag.
    s = [Sample(float(t), {"GPU Energy": (t * 10**9, "nJ")}, w) for t, w in enumerate((10.0, 10.0, 30.0, 30.0))]
    rows = series_rows(s, system_lag_s=1.0, end=3)
    assert [(r["t0"], r["t1"]) for r in rows] == [(0.0, 1.0), (1.0, 2.0)]  # sample 3 only supplies PSTR
    assert [r["system"] for r in rows] == pytest.approx([20.0, 30.0])
    assert [r["gpu"] for r in rows] == pytest.approx([1.0, 1.0])


@pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS IOReport and AppleSMC")
def test_live_smoke():
    from qtrace.energy_mac import MacEnergyMeter

    m = MacEnergyMeter(interval=0.25)
    m.start()
    time.sleep(1.5)
    r = m.stop()
    assert 1.4 < r["elapsed_s"] < 3.0
    assert r["samples"] >= 5
    assert {"cpu", "gpu", "dram"} <= set(r["joules"])
    assert all(j >= 0 for j in r["joules"].values())
    if r["system_source"]:
        assert 0 < r["joules"]["system"] / r["elapsed_s"] < 300
    assert len(m.series()) == r["samples"] - 1
    assert m.read() is r  # stopped meters return the final reading
