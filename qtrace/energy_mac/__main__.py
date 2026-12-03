"""python -m qtrace.energy_mac --seconds N: average watts per component and system."""

import argparse
import time

from .meter import COMPONENTS, MacEnergyMeter


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m qtrace.energy_mac")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--raw", action="store_true", help="also print Energy Model channels (DTL detail skipped)")
    args = ap.parse_args()
    if args.seconds <= 0:
        ap.error("--seconds must be > 0")

    m = MacEnergyMeter(interval=args.interval)
    m.start()
    time.sleep(args.seconds)
    r = m.stop()
    dt = r["elapsed_s"]
    print(f"{dt:.2f} s, {r['samples']} samples, SoC: {r['soc_source']}, system: {r['system_source']}")
    print(f"{'component':<10} {'avg W':>8} {'J':>10}")
    for k in (*COMPONENTS, "system"):
        if k in r["joules"]:
            j = r["joules"][k]
            print(f"{k:<10} {j / dt:8.3f} {j:10.2f}")
    acc = r["smc_accumulator"]
    if acc:
        avg = "no refresh in window" if acc["avg_w"] is None else f"{acc['avg_w']:.3f} W"
        print(f"SMC accumulator avg: {avg}; SystemLoad now {acc['system_load_mw_now']} mW,"
              f" SystemPowerIn now {acc['system_power_in_mw_now']} mW")
    em = r["energy_model_j"]
    frozen = [k for k in ("CPU Energy", "DRAM0") if k in em and em[k] == 0]
    if frozen:
        print(f"Energy Model {', '.join(frozen)} did not move (macOS 27 freezes these between catch-ups)")
    if r["invalid_channels"]:
        print("counters that went backwards:", ", ".join(r["invalid_channels"]))
    print(f"overhead: {r['tick_cpu_ms']:.3f} ms CPU per sample, {r['read_cpu_ms']:.2f} ms per read()")
    if args.raw:
        for k, j in sorted(em.items()):
            if "DTL" not in k:
                print(f"  EM {k:<20} {j / dt:9.4f} W")


if __name__ == "__main__":
    main()
