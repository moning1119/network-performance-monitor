"""Portable single-target ICMP probe and host-interface rate collection."""
from __future__ import annotations

import ipaddress
import math
import os
import platform
import re
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import psutil

RTT_RE = re.compile(r'(?:time|時間|时间)\s*([=<])\s*(\d+(?:[.,]\d+)?)\s*ms', re.IGNORECASE)
HOST_RE = re.compile(r'(?=.{1,253}\Z)(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)*[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.?\Z')

def validate_target(value: str) -> str:
    value = value.strip()
    try:
        ipaddress.ip_address(value)
        return value
    except ValueError:
        if HOST_RE.fullmatch(value):
            return value
        raise ValueError("請輸入單一 IP 位址或主機名稱，不含網址路徑、空格或參數。")

def parse_ping_rtt(output: str) -> float | None:
    for line in output.splitlines():
        m = RTT_RE.search(line)
        if m:
            n = float(m.group(2).replace(',', '.'))
            # Windows reports time<1ms; half the reporting threshold is a display estimate.
            return n / 2 if m.group(1) == '<' else n
    return None

def decode_output(raw: bytes) -> str:
    for enc in ('utf-8', 'cp950', 'cp936', 'cp437'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode('utf-8', errors='replace')

def ping_once(target: str, timeout_ms: int = 1000) -> tuple[float | None, str]:
    target = validate_target(target)
    if not 100 <= timeout_ms <= 5000:
        raise ValueError("timeout_ms must be 100-5000")
    win = platform.system() == 'Windows'
    cmd = ['ping', '-n', '1', '-w', str(timeout_ms), target] if win else [
        'ping', '-c', '1', '-W', str(max(1, math.ceil(timeout_ms / 1000))), target
    ]
    # A process timeout also bounds DNS resolution. Never use a shell.
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=timeout_ms/1000 + 2.5,
                                creationflags=subprocess.CREATE_NO_WINDOW if win else 0)
    except subprocess.TimeoutExpired:
        return None, 'process_timeout'
    except OSError:
        return None, 'ping_unavailable'
    rtt = parse_ping_rtt(decode_output(result.stdout + b"\n" + result.stderr))
    if rtt is not None and result.returncode == 0:
        return rtt, 'reply'
    return None, 'no_reply'

def interface_names() -> list[str]:
    return ['全部介面'] + sorted(psutil.net_io_counters(pernic=True).keys())

def read_counters(interface: str = '全部介面') -> tuple[int, int]:
    if interface == '全部介面':
        counters = psutil.net_io_counters()
    else:
        counters = psutil.net_io_counters(pernic=True).get(interface)
        if counters is None:
            raise ValueError(f"找不到網路介面：{interface}")
    return counters.bytes_recv, counters.bytes_sent

def rates_kbps(previous: tuple[int, int] | None, current: tuple[int, int],
               seconds: float | None) -> tuple[float | None, float | None]:
    if previous is None or seconds is None or seconds <= 0 or any(c < p for p,c in zip(previous,current)):
        return None, None
    # decimal kilobits per second; byte-counter difference is whole-host/interface throughput.
    return tuple(round((c-p)*8/(seconds*1000), 3) for p,c in zip(previous,current))

@dataclass
class ProbeSampler:
    target: str
    interface: str = '全部介面'
    timeout_ms: int = 1000
    loss_window_size: int = 20
    ping: Callable = ping_once
    counters: Callable = read_counters
    _previous_counters: tuple[int, int] | None = field(init=False, default=None)
    _previous_time: float | None = field(init=False, default=None)
    _outcomes: deque = field(init=False)

    def __post_init__(self):
        self.target = validate_target(self.target)
        self._outcomes = deque(maxlen=self.loss_window_size)

    def sample(self) -> dict:
        rtt, status = self.ping(self.target, self.timeout_ms)
        valid_probe = status != 'ping_unavailable'
        success = rtt is not None
        if valid_probe:
            self._outcomes.append(int(not success))
        now = time.monotonic()
        try:
            current = self.counters(self.interface)
            rx, tx = rates_kbps(self._previous_counters, current,
                                None if self._previous_time is None else now-self._previous_time)
            self._previous_counters, self._previous_time = current, now
        except (ValueError, OSError):
            rx = tx = None
            self._previous_counters = self._previous_time = None
        loss = (100*sum(self._outcomes)/len(self._outcomes)) if self._outcomes else None
        return {
            'timestamp': datetime.now().astimezone().isoformat(timespec='seconds'),
            'target': self.target, 'interface': self.interface,
            'rtt_ms': rtt, 'probe_status': status,
            'loss_pct': loss, 'loss_count': len(self._outcomes),
            'rx_kbps': rx, 'tx_kbps': tx,
        }
