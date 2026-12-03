"""Energy measurement on Apple Silicon Macs without sudo or installs.

    from qtrace.energy_mac import MacEnergyMeter
    with MacEnergyMeter() as m:   # background sampler at 0.5 s
        run_attempt()
    r = m.stop()                  # r["joules"]["gpu"], r["joules"]["system"], ...
    rows = m.series()             # per-interval joules for per-turn attribution

    python -m qtrace.energy_mac --seconds 10 [--interval 0.5] [--raw]

What the numbers are:
- SoC joules (cpu, gpu, ane, dram, dcs, package) are Apple's model-based CLPC
  estimates, not shunt measurements. Treat them as a relative metric on one
  machine, not as watts comparable across hardware.
- "gpu" is the GPU block only. The closest analogue of the NVML board-power
  counter used on EC2 is "package", or gpu + dram + dcs; say which one a table
  uses.
- "system" integrates SMC PSTR, the whole-machine load. It excludes battery
  charging and trails the SoC counters by about 1.9 s (see SYSTEM_LAG_S).
- Check soc_source == "CLPC Energy Counters" in every reading. Any other value
  means the fallback "Energy Model" group, whose CPU and DRAM channels freeze
  between catch-ups on macOS 27 and undercount.

Checked on an M5 Pro, macOS 27.2.1 (2026-12-02):
- IOReport "Energy Model" mJ channels (CPU Energy, DRAM0, GPU0, ...) are frozen
  between catch-ups about every 5 min; only "GPU Energy" (nJ) is live. The
  AppleCLPC counters are live and matched the Energy Model deltas between two
  catch-ups within 1.1% (CPU) and 0.3% (DRAM, DCS, ANE, GPU), so they are used.
- SMC PSTR (system load, excludes battery charging) refreshes at 1 Hz and
  trails the CLPC counters by 1.4-2.4 s (mean 1.9 s) at load edges. The meter
  shifts PSTR back by system_lag_s=1.9 and stop() blocks that long.
- CLPC counters are int64 nJ totals read as absolute values; deltas taken in
  Python equal IOReportCreateSamplesDelta on all channels.
- AppleSmartBattery PowerTelemetryData refreshes every 51-56 s; the
  accumulator count advances 1 per second, and delta AccumulatedSystemLoad /
  delta count matched the PSTR mean over the same window within 1.7%.
"""

from .meter import MacEnergyMeter

__all__ = ["MacEnergyMeter"]
