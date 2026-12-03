"""Cumulative energy counters for per-turn and per-attempt readings (docs/04, "Logged per attempt").

A counter is read before and after each generation and around each turn's tool calls; the harness logs the raw
readings with timestamps always, and turns them into joules only when the run is attributable (concurrency 1).

Backends, chosen by name:
- "nvml": the NVIDIA board counter, read with qtrace.energy's EnergyMeter (the reader the GSM8K pipeline uses).
- "mac": Apple Silicon GPU-block joules from the CLPC counters of qtrace.energy_mac (a separate PR), imported only
  when asked for.
- "none": no counter; every energy field is null.
"""

import threading
from typing import Protocol


class EnergyCounter(Protocol):
    def start(self) -> None: ...

    def read_joules(self) -> float:
        """Cumulative joules since an arbitrary origin; only differences are meaningful."""
        ...


class NvmlCounter:
    def __init__(self, gpu_index=0):
        self.gpu_index = gpu_index
        self._meter = None

    def start(self):
        import pynvml

        from qtrace.energy import EnergyMeter

        pynvml.nvmlInit()
        # llama-server is another process, so EnergyMeter's torch.cuda.synchronize() in __enter__ would wait on
        # nothing; only its counter read is used.
        self._meter = EnergyMeter(self.gpu_index)
        self._meter._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)

    def read_joules(self):
        return self._meter._read_millijoules() / 1000.0


class MacCounter:
    """GPU-block joules since start() from the AppleCLPC counters that qtrace.energy_mac reads (model-based).

    Each read takes one tick sample and adds its delta to a running sum, as qtrace.energy_mac.logger does: about
    1 ms and constant memory. MacEnergyMeter.read() re-sums every sample since start and keeps them all, which
    grows without bound over a multi-hour run read several times per turn. The CLPC counters are int64 totals,
    so a long interval between reads (a long generation) loses nothing.
    """

    def __init__(self, component="gpu"):
        self.component = component
        self._lock = threading.Lock()  # workers read from several threads

    def start(self):
        from qtrace.energy_mac import _native, meter

        self._meter, self._src = meter, _native.sources()
        self._prev, _ = self._src.tick_sample()
        self._joules = 0.0

    def read_joules(self):
        with self._lock:
            cur, _ = self._src.tick_sample()
            joules, bad = self._meter.interval_joules(self._prev, cur)
            lost = [n for n in bad if self._meter.component_of(n) == self.component]
            if lost:  # the interval's energy is unknown: a silent skip would undercount every later window
                raise RuntimeError(f"energy counter invalid or went backwards: {lost}")
            self._joules += self._meter.by_component(joules).get(self.component, 0.0)
            self._prev = cur
            return self._joules


BACKENDS = {"nvml": NvmlCounter, "mac": MacCounter}


def open_counter(name):
    """A started counter for backend `name`, or None for "none"."""
    if name == "none":
        return None
    if name not in BACKENDS:
        raise ValueError(f"unknown energy backend {name!r}; expected one of {['none', *BACKENDS]}")
    counter = BACKENDS[name]()
    counter.start()
    return counter
