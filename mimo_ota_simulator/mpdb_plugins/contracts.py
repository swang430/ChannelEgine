"""MPDB 批量决策协议。阶段目录列出方案位置，ENABLED 单独限定可交换数据的位置。"""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import Any

import numpy as np

PROTOCOL = "mpdb-stage/1"
STAGE_CONTRACTS = MappingProxyType(
    {s: s + "/1" for s in ("cluster", "track", "taps", "pfs_weights", "evolve")}
)
PROFILES = MappingProxyType(
    {
        "conducted_dynamic": ("cluster", "track", "taps", "evolve"),
        "ota_pfs": tuple(STAGE_CONTRACTS),
    }
)
ENABLED = frozenset(
    {
        ("conducted_dynamic", "cluster/1"),
        ("ota_pfs", "cluster/1"),
        ("conducted_dynamic", "track/1"),
        ("ota_pfs", "track/1"),
        ("conducted_dynamic", "taps/1"),
        ("ota_pfs", "taps/1"),
        ("conducted_dynamic", "evolve/1"),
        ("ota_pfs", "evolve/1"),
        ("ota_pfs", "pfs_weights/1"),
    }
)
ARRAY_TYPES = ("ring", "multi-ring", "custom")

MAX_CONTROL = 16 * 1024
MAX_BYTES = 16 * 1024**2
MAX_RECORDS = 65536
MAX_TOTAL = 1048576
MAX_TAPS = 24
MAX_PROBES = 256
EMPTY_STATE = sha256(b"").hexdigest()


@dataclass(frozen=True)
class Packet:
    """一条受限的 UTF-8 控制消息和若干独立数值区。传输层须在读取前限制长度。"""

    control: bytes
    buffers: Mapping[str, bytes]


@dataclass(frozen=True)
class Batch:
    """通过协议检查的头部和指向不可变字节串的只读数值视图。"""

    header: Mapping[str, Any]
    arrays: Mapping[str, np.ndarray]


# 每个元组依次固定小端类型、单位和各轴。重复轴符号在同一包中必须取相同的值。
_PORTS = ("<i8", "index", ("records", 3))
_ROWS = ("<i8", "index", ("records",))
_OFFSETS = ("<i8", "index", ("boundaries",))
_TAP_INPUT = {"port_keys": _PORTS, "tap_limit": ("<i8", "count", ("records",))}
for side in ("left", "right"):
    _TAP_INPUT.update(
        {
            side + "_offsets": _OFFSETS,
            side + "_group_id": ("<i8", "index", (side,)),
            side + "_delay_s": ("<f8", "s", (side,)),
            side + "_amplitude": ("<f8", "linear_amplitude", (side,)),
        }
    )

_SOURCE = ("<i8", "index", ("rays",))
_EVOLVE_COMMON = {
    "track_ids": ("<i8", "index", ("paths",)),
    "blend": ("<f8", "fraction", ("paths", 3)),
    "elapsed_s": ("<f8", "s", ("samples",)),
}
_FIELDS = {
    ("evolve/1", False): {
        **_EVOLVE_COMMON,
        "port_keys": ("<i8", "index", (1, 3)),
        "duration_s": ("<f8", "s", (1,)),
        "bandwidth_hz": ("<f8", "Hz", (1,)),
        "present": ("<i8", "flag", ("paths", 2)),
        "edge_delay_s": ("<f8", "s", ("paths", 2)),
        "edge_frequency_hz": ("<f8", "Hz", ("paths", 2)),
        "edge_re": ("<f8", "field", ("paths", 2, "components")),
        "edge_im": ("<f8", "field", ("paths", 2, "components")),
        "residual_rad": ("<f8", "rad", ("paths", "components")),
    },
    ("evolve/1", True): {
        **_EVOLVE_COMMON,
        "bound_hz": ("<f8", "Hz", (2,)),
        "delay_s": ("<f8", "s", ("samples", "paths")),
        "envelope": ("<f8", "amplitude", ("samples", "paths")),
        "re": ("<f8", "field", ("samples", "paths", "components")),
        "im": ("<f8", "field", ("samples", "paths", "components")),
        "doppler_hz": ("<f8", "Hz", ("samples", "paths", "components")),
    },
    ("cluster/1", False): {
        "port_keys": _PORTS,
        "row_offsets": _OFFSETS,
        "source_kind": ("<i8", "code", ("records",)),
        "group_limit": ("<i8", "count", ("records",)),
        "source_rows": _SOURCE,
        "channel_type": ("<i8", "code", ("rays",)),
        "source_group": _SOURCE,
        "delay_s": ("<f8", "s", ("rays",)),
        "arrival_deg": ("<f8", "deg", ("rays", 2)),
        "departure_deg": ("<f8", "deg", ("rays", 2)),
        "power": ("<f8", "linear_power", ("rays",)),
    },
    ("cluster/1", True): {"source_rows": _SOURCE, "local_group": _SOURCE},
    ("track/1", False): {
        "port_keys": _PORTS,
        "right_frame": _ROWS,
        "left_count": ("<i8", "count", ("records",)),
        "stationary": ("<i8", "flag", ("records",)),
        "duration_s": ("<f8", "s", ("records",)),
        "delay_limit_s": ("<f8", "s", ("records",)),
        "angle_limit_deg": ("<f8", "deg", ("records",)),
        "delay_origin_s": ("<f8", "s", ("records",)),
        "source_rows": _SOURCE,
        "component": _SOURCE,
        "previous_track": _SOURCE,
        "local_group": _SOURCE,
        "channel_type": ("<i8", "code", ("rays",)),
        "geometry": ("<f8", "scaled", ("rays", 7)),
        "delay_s": ("<f8", "s", ("rays",)),
        "doppler_hz": ("<f8", "Hz", ("rays",)),
        "power": ("<f8", "linear_power", ("rays",)),
        "suggested_peer": _SOURCE,
        "ambiguous": ("<i8", "flag", ("rays",)),
    },
    ("track/1", True): {
        "source_rows": _SOURCE,
        "peer_rows": _SOURCE,
        "status": ("<i8", "code", ("rays",)),
        "confidence": ("<f8", "fraction", ("rays",)),
    },
    ("taps/1", False): _TAP_INPUT,
    ("taps/1", True): {
        "pair_offsets": _OFFSETS,
        "pairs": ("<i8", "index", ("pairs", 2)),
    },
    ("pfs_weights/1", False): {
        "row_keys": _ROWS,
        "direction": ("<f8", "unit_vector", ("records", 3)),
        "probe_direction": ("<f8", "unit_vector", ("probes", 3)),
    },
    ("pfs_weights/1", True): {
        "row_keys": _ROWS,
        "power_share": ("<f8", "linear_power_fraction", ("records", "probes")),
    },
}


def fields(stage: str, *, response: bool = False) -> Mapping:
    """给算法作者的只读数组字典。未开放阶段没有可用格式。"""
    if (
        type(stage) is not str
        or type(response) is not bool
        or (stage, response) not in _FIELDS
    ):
        raise ValueError("未知或未开放的阶段契约")
    return MappingProxyType(_FIELDS[stage, response])
