"""ctypes bindings for the macOS energy sources. No sudo, nothing installed.

- IOReport (/usr/lib/libIOReport.dylib, private): the "Energy Model" group, and
  the AppleCLPC "Energy Counters" that macmon builds by hand on macOS 27
  (github.com/vladkens/macmon, src/sources.rs and src/clpc.rs).
- AppleSMC user client: key PSTR, total system power in W, refreshed about 1 Hz.
- AppleSmartBattery registry entry: the PowerTelemetryData accumulators that
  `ioreg -rw0 -c AppleSmartBattery` prints, refreshed about once a minute.

Everything is opened once per process (sources()) and never released.
"""

import ctypes as C
import functools
import platform
import struct
import threading

_vp = C.c_void_p
_u32, _u64, _i64 = C.c_uint32, C.c_uint64, C.c_int64
_UTF8 = 0x08000100  # kCFStringEncodingUTF8
_SINT64 = 4  # kCFNumberSInt64Type

_cf = C.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
_iok = C.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
_ior = C.CDLL("/usr/lib/libIOReport.dylib")
_libc = C.CDLL("/usr/lib/libSystem.B.dylib")

for _lib, _name, _res, _args in [
    (_cf, "CFStringCreateWithCString", _vp, [_vp, C.c_char_p, _u32]),
    (_cf, "CFStringGetCString", C.c_bool, [_vp, C.c_char_p, C.c_long, _u32]),
    (_cf, "CFDictionaryGetValue", _vp, [_vp, _vp]),
    (_cf, "CFDictionaryCreateMutable", _vp, [_vp, C.c_long, _vp, _vp]),
    (_cf, "CFDictionaryCreateMutableCopy", _vp, [_vp, C.c_long, _vp]),
    (_cf, "CFDictionarySetValue", None, [_vp, _vp, _vp]),
    (_cf, "CFArrayCreateMutable", _vp, [_vp, C.c_long, _vp]),
    (_cf, "CFArrayAppendValue", None, [_vp, _vp]),
    (_cf, "CFArrayGetCount", C.c_long, [_vp]),
    (_cf, "CFArrayGetValueAtIndex", _vp, [_vp, C.c_long]),
    (_cf, "CFNumberCreate", _vp, [_vp, C.c_long, _vp]),
    (_cf, "CFNumberGetValue", C.c_bool, [_vp, C.c_long, _vp]),
    (_cf, "CFNumberGetTypeID", C.c_ulong, []),
    (_cf, "CFStringGetTypeID", C.c_ulong, []),
    (_cf, "CFGetTypeID", C.c_ulong, [_vp]),
    (_cf, "CFRelease", None, [_vp]),
    (_iok, "IOServiceMatching", _vp, [C.c_char_p]),
    (_iok, "IOServiceGetMatchingService", _u32, [_u32, _vp]),
    (_iok, "IOServiceGetMatchingServices", C.c_int, [_u32, _vp, C.POINTER(_u32)]),
    (_iok, "IOIteratorNext", _u32, [_u32]),
    (_iok, "IORegistryEntryGetName", C.c_int, [_u32, C.c_char_p]),
    (_iok, "IORegistryEntryGetRegistryEntryID", C.c_int, [_u32, C.POINTER(_u64)]),
    (_iok, "IORegistryEntryCreateCFProperty", _vp, [_u32, _vp, _vp, _u32]),
    (_iok, "IOServiceOpen", C.c_int, [_u32, _u32, _u32, C.POINTER(_u32)]),
    (_iok, "IOConnectCallStructMethod", C.c_int, [_u32, _u32, _vp, C.c_size_t, _vp, C.POINTER(C.c_size_t)]),
    (_iok, "IOObjectRelease", C.c_int, [_u32]),
    (_ior, "IOReportCopyChannelsInGroup", _vp, [_vp, _vp, _u64, _u64, _u64]),
    (_ior, "IOReportCreateSubscription", _vp, [_vp, _vp, C.POINTER(_vp), _u64, _vp]),
    (_ior, "IOReportCreateSamples", _vp, [_vp, _vp, _vp]),
    (_ior, "IOReportChannelGetChannelName", _vp, [_vp]),
    (_ior, "IOReportChannelGetUnitLabel", _vp, [_vp]),
    (_ior, "IOReportSimpleGetIntegerValue", _i64, [_vp, C.c_int32]),
]:
    _fn = getattr(_lib, _name)
    _fn.restype, _fn.argtypes = _res, _args

_DICT_KEY_CB = C.addressof(C.c_byte.in_dll(_cf, "kCFTypeDictionaryKeyCallBacks"))
_DICT_VAL_CB = C.addressof(C.c_byte.in_dll(_cf, "kCFTypeDictionaryValueCallBacks"))
_ARRAY_CB = C.addressof(C.c_byte.in_dll(_cf, "kCFTypeArrayCallBacks"))
_TASK = C.c_uint32.in_dll(_libc, "mach_task_self_").value


def _cfstr(s: str) -> int:
    return _cf.CFStringCreateWithCString(None, s.encode(), _UTF8)


def _pystr(ref: int | None) -> str:
    if not ref or _cf.CFGetTypeID(ref) != _cf.CFStringGetTypeID():
        return ""
    buf = C.create_string_buffer(256)
    return buf.value.decode() if _cf.CFStringGetCString(ref, buf, 256, _UTF8) else ""


def _pyint(ref: int | None) -> int | None:
    if not ref or _cf.CFGetTypeID(ref) != _cf.CFNumberGetTypeID():
        return None
    out = _i64()
    _cf.CFNumberGetValue(ref, _SINT64, C.byref(out))
    return out.value


def _cfnum(v: int) -> int:
    x = _i64(v)
    return _cf.CFNumberCreate(None, _SINT64, C.byref(x))


def _cfdict(pairs: dict[str, int]) -> int:
    """Mutable CFDictionary from owned CF values (consumed here)."""
    d = _cf.CFDictionaryCreateMutable(None, 0, _DICT_KEY_CB, _DICT_VAL_CB)
    for k, v in pairs.items():
        key = _cfstr(k)
        _cf.CFDictionarySetValue(d, key, v)
        _cf.CFRelease(key)
        _cf.CFRelease(v)
    return d


def _cfarray(items: list[int]) -> int:
    """Mutable CFArray from owned CF values (consumed here)."""
    a = _cf.CFArrayCreateMutable(None, 0, _ARRAY_CB)
    for v in items:
        _cf.CFArrayAppendValue(a, v)
        _cf.CFRelease(v)
    return a


_K_CHANNELS = _cfstr("IOReportChannels")


def _registry_prop(entry: int, key: str) -> int | None:
    """Owned CF value of a registry property, or None."""
    k = _cfstr(key)
    try:
        return _iok.IORegistryEntryCreateCFProperty(entry, k, None, 0)
    finally:
        _cf.CFRelease(k)


class Subscription:
    """One IOReport subscription. sample() -> {channel: (raw integer, unit label)}."""

    def __init__(self, channels: int):
        subscribed = _vp()
        self._sub = _ior.IOReportCreateSubscription(None, channels, C.byref(subscribed), 0, None)
        if not self._sub or not subscribed.value:
            raise OSError("IOReportCreateSubscription failed")
        self._chan = subscribed.value

    def sample(self) -> dict[str, tuple[int, str]]:
        s = _ior.IOReportCreateSamples(self._sub, self._chan, None)
        if not s:
            raise OSError("IOReportCreateSamples failed")
        try:
            arr = _cf.CFDictionaryGetValue(s, _K_CHANNELS)
            out = {}
            # Names are read from every sample: IOReport may omit or reorder channels.
            for i in range(_cf.CFArrayGetCount(arr) if arr else 0):
                item = _cf.CFArrayGetValueAtIndex(arr, i)
                name = _pystr(_ior.IOReportChannelGetChannelName(item))
                unit = _pystr(_ior.IOReportChannelGetUnitLabel(item)).strip()
                key = name if name not in out else f"{name}#{i}"
                out[key] = (_ior.IOReportSimpleGetIntegerValue(item, 0), unit)
            return out
        finally:
            _cf.CFRelease(s)


def energy_model() -> Subscription:
    group = _cfstr("Energy Model")
    chans = _ior.IOReportCopyChannelsInGroup(group, None, 0, 0, 0)
    _cf.CFRelease(group)
    if not chans:
        raise OSError("no IOReport 'Energy Model' channels")
    mutable = _cf.CFDictionaryCreateMutableCopy(None, 0, chans)
    _cf.CFRelease(chans)
    return Subscription(mutable)


# AppleCLPC aggregate energy report keys for macOS 27, from macmon src/clpc.rs
# (generated there from macOS 27.2 26B123). Report id = index << 32 | key.
# Only this project's M5 Pro is listed; other chips' rows are in that file.
_CLPC_INDEX = {"CPU Energy": 16, "GPU Energy": 25, "ANE": 24, "DRAM": 26, "DCS": 27, "Package Energy": 9}
_CLPC_KEYS = {
    "com.apple.driver.AppleT6050CLPC": {
        "CPU Energy": 0xD3AB60BB,
        "GPU Energy": 0x27CD4CE5,
        "ANE": 0x8C0F1C59,
        "DRAM": 0xF3C81737,
        "DCS": 0x3D89AFFA,
        "Package Energy": 0x958CFDA5,
    },
}
# IOReportTypes.h encodings, as in macmon: simple integer channel, power
# category, one element; unit nJ.
_CLPC_CHANNEL_TYPE = 1 | (2 << 16) | (1 << 32)
_CLPC_UNIT_NJ = (3 << 56) | (118 << 32)


def _clpc_channel(driver: int, report_id: int, name: str) -> int:
    legend = _cfarray([_cfnum(report_id), _cfnum(_CLPC_CHANNEL_TYPE), _cfstr(name)])
    info = _cfdict({"IOReportChannelUnit": _cfnum(_CLPC_UNIT_NJ)})
    return _cfdict({
        "DriverID": _cfnum(driver),
        "DriverName": _cfstr("AppleCLPC"),
        "IOReportGroupName": _cfstr("CLPC"),
        "IOReportSubGroupName": _cfstr("Energy Counters"),
        "IOReportChannelInfo": info,
        "LegendChannel": legend,
    })


def clpc() -> Subscription | None:
    """CLPC energy counters, or None when this OS or chip has no known report ids."""
    if platform.mac_ver()[0].split(".")[0] != "27":
        return None
    entry = _iok.IOServiceGetMatchingService(0, _iok.IOServiceMatching(b"AppleCLPC"))
    if not entry:
        return None
    try:
        bundle = _registry_prop(entry, "CFBundleIdentifier")
        keys = _CLPC_KEYS.get(_pystr(bundle))
        if bundle:
            _cf.CFRelease(bundle)
        driver = _u64()
        if keys is None or _iok.IORegistryEntryGetRegistryEntryID(entry, C.byref(driver)) != 0:
            return None
    finally:
        _iok.IOObjectRelease(entry)
    chans = [_clpc_channel(driver.value, (_CLPC_INDEX[n] << 32) | k, n) for n, k in keys.items()]
    sub = Subscription(_cfdict({"IOReportChannels": _cfarray(chans)}))
    # IOReport drops channels it cannot resolve; a partial set would undercount.
    return sub if set(sub.sample()) == set(keys) else None


class _KeyInfo(C.Structure):
    _fields_ = [("data_size", _u32), ("data_type", _u32), ("data_attributes", C.c_uint8)]


class _KeyData(C.Structure):
    # SMCKeyData_t, 80 bytes; field order as in macmon and smc.h.
    _fields_ = [
        ("key", _u32),
        ("vers", C.c_uint8 * 6),
        ("p_limit", C.c_uint8 * 16),
        ("key_info", _KeyInfo),
        ("result", C.c_uint8),
        ("status", C.c_uint8),
        ("data8", C.c_uint8),
        ("data32", _u32),
        ("bytes", C.c_uint8 * 32),
    ]


_SMC_READ_INFO, _SMC_READ_BYTES = 9, 5
_FLT = int.from_bytes(b"flt ", "big")


class SMC:
    """Read-only AppleSMC client (the same user client macmon opens without sudo)."""

    def __init__(self):
        it, conn = _u32(), _u32()
        if _iok.IOServiceGetMatchingServices(0, _iok.IOServiceMatching(b"AppleSMC"), C.byref(it)) != 0:
            raise OSError("AppleSMC not found")
        while entry := _iok.IOIteratorNext(it.value):
            name = C.create_string_buffer(128)
            _iok.IORegistryEntryGetName(entry, name)
            if name.value == b"AppleSMCKeysEndpoint" and not conn.value:
                _iok.IOServiceOpen(entry, _TASK, 0, C.byref(conn))
            _iok.IOObjectRelease(entry)
        _iok.IOObjectRelease(it.value)
        if not conn.value:
            raise OSError("cannot open AppleSMCKeysEndpoint")
        self._conn = conn.value
        self._info: dict[str, _KeyInfo] = {}

    def _call(self, kd: _KeyData) -> _KeyData:
        out, size = _KeyData(), C.c_size_t(C.sizeof(_KeyData))
        rc = _iok.IOConnectCallStructMethod(self._conn, 2, C.byref(kd), C.sizeof(kd), C.byref(out), C.byref(size))
        if rc != 0 or out.result != 0:
            raise OSError(f"SMC call failed: kern {rc}, smc result {out.result}")
        return out

    def read_float(self, key: str) -> float:
        k = int.from_bytes(key.encode(), "big")
        info = self._info.get(key)
        if info is None:
            info = _KeyInfo.from_buffer_copy(self._call(_KeyData(key=k, data8=_SMC_READ_INFO)).key_info)
            if info.data_type != _FLT or info.data_size != 4:
                raise ValueError(f"SMC key {key} is not a 4-byte float")
            self._info[key] = info
        out = self._call(_KeyData(key=k, data8=_SMC_READ_BYTES, key_info=info))
        return struct.unpack("<f", bytes(out.bytes[:4]))[0]


TELEMETRY_KEYS = ("SystemLoad", "AccumulatedSystemLoad", "SystemLoadAccumulatorCount", "SystemPowerIn")
_K_TELEMETRY = {k: _cfstr(k) for k in TELEMETRY_KEYS}


class Battery:
    """AppleSmartBattery PowerTelemetryData, read through IOKit instead of forking ioreg."""

    def __init__(self):
        self._entry = _iok.IOServiceGetMatchingService(0, _iok.IOServiceMatching(b"AppleSmartBattery"))
        if not self._entry:
            raise OSError("AppleSmartBattery not found")

    def telemetry(self) -> dict[str, int | None]:
        upd = _registry_prop(self._entry, "UpdateTime")
        out = {"UpdateTime": _pyint(upd)}
        if upd:
            _cf.CFRelease(upd)
        ptd = _registry_prop(self._entry, "PowerTelemetryData")
        for k, cfk in _K_TELEMETRY.items():
            out[k] = _pyint(_cf.CFDictionaryGetValue(ptd, cfk)) if ptd else None
        if ptd:
            _cf.CFRelease(ptd)
        return out


class Sources:
    """Process-wide handles. One lock serializes all native calls across meters."""

    def __init__(self):
        self.lock = threading.Lock()
        self.energy_model = energy_model()
        clpc_sub = clpc()
        # Per-tick subscription. Measured at 0.5 s spacing: CLPC ~2 ms CPU per
        # sample, Energy Model (364 channels) ~15 ms.
        self.tick_source = "CLPC Energy Counters" if clpc_sub else "Energy Model"
        self.tick = clpc_sub or self.energy_model
        self.smc = _optional(SMC)
        self.battery = _optional(Battery)

    def tick_sample(self) -> tuple[dict[str, tuple[int, str]], float | None]:
        with self.lock:
            return self.tick.sample(), self.smc.read_float("PSTR") if self.smc else None

    def em_sample(self) -> dict[str, tuple[int, str]]:
        with self.lock:
            return self.energy_model.sample()

    def telemetry(self) -> dict[str, int | None] | None:
        with self.lock:
            return self.battery.telemetry() if self.battery else None


def _optional(cls):
    try:
        return cls()
    except OSError:
        return None


@functools.cache
def sources() -> Sources:
    return Sources()
