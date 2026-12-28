"""只接受有限长度的控制 JSON 与原始数值数组，不调用任何算法或文件加载器。"""

import json
import re
from collections.abc import Iterable, Mapping
from hashlib import sha256
from math import prod
from types import MappingProxyType

import numpy as np

from .contracts import (
    ARRAY_TYPES,
    EMPTY_STATE,
    ENABLED,
    MAX_BYTES,
    MAX_CONTROL,
    MAX_PROBES,
    MAX_RECORDS,
    MAX_TAPS,
    MAX_TOTAL,
    PROTOCOL,
    Batch,
    Packet,
    fields,
)
from .validation import Arrays, record_keys, validate_decision

_COMMON = {
    "protocol",
    "stage",
    "profile",
    "task_id",
    "input_sha256",
    "array_type",
    "sequence",
    "start",
    "stop",
    "total",
    "state_in_sha256",
}
_REPLY = {"request_sha256", "state_out_sha256"}
_DESCRIPTOR = {"dtype", "shape", "unit", "nbytes", "sha256"}


def _digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def _hex(value, size=64):
    return (
        type(value) is str and len(value) == size and re.fullmatch("[0-9a-f]+", value)
    )


def _object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("控制消息存在重复字段")
    return obj


def _load(control: bytes) -> dict:
    if type(control) is not bytes or len(control) > MAX_CONTROL:
        raise ValueError("控制消息必须为不超过 16 KiB 的字节串")
    try:
        return json.loads(control.decode("utf-8"), object_pairs_hook=_object)
    except (RecursionError, ValueError) as exc:
        raise ValueError("控制消息不是有效的 UTF-8 JSON 对象") from exc


def _state(h, cursor):
    # 绝对时刻演进。唯一跨块状态是同一固定输入和时钟中下一行的下标。
    if h["stage"] != "evolve/1" or cursor == 0:
        return EMPTY_STATE
    return _digest(
        f"evolve/1/{h['task_id']}/{h['profile']}/{h['input_sha256']}/{h['total']}/{cursor}".encode()
    )


def _header(h: dict, expected: dict | None) -> None:
    if type(h) is not dict or h.keys() != (
        _COMMON | {"arrays"} | (_REPLY if expected is not None else set())
    ):
        raise ValueError("控制消息字段不完整或未获准")
    if (
        h["protocol"] != PROTOCOL
        or type(h["stage"]) is not str
        or type(h["profile"]) is not str
        or (h["profile"], h["stage"]) not in ENABLED
    ):
        raise ValueError("阶段、协议版本或模式未开放")
    if h["stage"] == "cluster/1" and (h["start"] != 0 or h["stop"] != h["total"]):
        raise ValueError("聚簇必须一次交换完整帧")
    if h["stage"] == "track/1" and h["total"] != 1:
        raise ValueError("逐径跟踪须一次交换完整相邻帧的一条链路")
    if h["stage"] == "pfs_weights/1":
        if type(h["array_type"]) is not str or h["array_type"] not in ARRAY_TYPES:
            raise ValueError("阵列类型错误")
    elif h["array_type"] is not None:
        raise ValueError("阵列类型错误")
    if not _hex(h["task_id"], 32) or not _hex(h["input_sha256"]):
        raise ValueError("任务标识或输入摘要错误")
    if any(type(h[k]) is not int for k in ("start", "stop", "sequence", "total")):
        raise ValueError("序号和范围必须为整数")
    start, stop, seq = h["start"], h["stop"], h["sequence"]
    if not (
        0 <= seq <= start < stop <= h["total"] <= MAX_TOTAL
        and stop - start <= MAX_RECORDS
        and start <= seq * MAX_RECORDS
    ):
        raise ValueError("序号、块范围或总数越界")
    if h["state_in_sha256"] != _state(h, start):
        raise ValueError("输入状态或下一行位置错误")
    if expected is not None and any(h[k] != v for k, v in expected.items()):
        raise ValueError("回包与请求身份或状态不一致")


def _descriptors(h: dict, original: Batch | None) -> None:
    spec = fields(h["stage"], response=original is not None)
    declarations = h["arrays"]
    if type(declarations) is not dict or declarations.keys() != spec.keys():
        raise ValueError("数组清单不完整或包含未知字段")
    records = h["stop"] - h["start"]
    dims = {"records": records, "boundaries": records + 1}
    if original is not None and "source_rows" in original.arrays:
        dims["rays"] = len(original.arrays["source_rows"])
    if original is not None and "probe_direction" in original.arrays:
        dims["probes"] = len(original.arrays["probe_direction"])
    if h["stage"] == "evolve/1":
        dims["components"] = 1 if h["profile"] == "conducted_dynamic" else 2
        if original is not None:
            dims.update(
                paths=len(original.arrays["track_ids"]),
                samples=len(original.arrays["elapsed_s"]),
            )
    size = 0
    for key, (dtype, unit, axes) in spec.items():
        d = declarations[key]
        if (
            type(d) is not dict
            or d.keys() != _DESCRIPTOR
            or d["dtype"] != dtype
            or d["unit"] != unit
            or not _hex(d["sha256"])
        ):
            raise ValueError(f"{key} 的类型、单位或摘要声明无效")
        shape = d["shape"]
        if type(shape) is not list or len(shape) != len(axes):
            raise ValueError(f"{key} 维数不符")
        for axis, n in zip(axes, shape, strict=True):
            if (
                type(n) is not int
                or n < 0
                or (axis in ("rays", "paths", "samples") and n > MAX_RECORDS)
                or (axis in ("left", "right", "pairs") and n > MAX_TAPS * records)
            ):
                raise ValueError(f"{key} 维度超过配额")
            if axis == "probes" and not 1 <= n <= MAX_PROBES:
                raise ValueError("探头数量超过配额")
            expected = axis if type(axis) is int else dims.setdefault(axis, n)
            if n != expected:
                raise ValueError(f"{key} 维度不一致")
        length = prod(shape) * np.dtype(dtype).itemsize
        size += length
        if type(d["nbytes"]) is not int or d["nbytes"] != length or size > MAX_BYTES:
            raise ValueError(f"{key} 字节数错误或整包超出配额")

    if h["stage"] == "evolve/1":
        count = dims["samples"]
        if (count == 0 and h["total"] != 1) or (count != 0 and count != records):
            raise ValueError("演进的实际时刻数量与块范围不一致")
        # 回包带轨迹号、三列曲线、两个上界、时刻及逐径复量、时延、包络和瞬时频移。
        from .evolve_checks import render_limit

        limit = render_limit(dims["paths"], dims["components"])
        if count > limit or h["start"] > h["sequence"] * limit:
            raise ValueError("演进结果将超过单块配额，请缩小块")

    # 权重数值区可能比输入大得多。请求必须为每个份额及返回的行键留足空间。
    if original is None and h["stage"] == "pfs_weights/1":
        reply_limit = MAX_BYTES // (8 * (dims["probes"] + 1))
        if records > reply_limit:
            raise ValueError("PFS 权重和回传行键将超过配额，请缩小块")
        if h["start"] > h["sequence"] * reply_limit:
            raise ValueError("按当前探头数与块序号，前序块无法覆盖指定起点")


def _encode(
    meta: dict, arrays: Arrays, original: Batch | None, expected: dict | None
) -> Packet:
    desc = {}
    header = {**meta, "arrays": desc}
    _header(header, expected)
    spec = fields(meta["stage"], response=original is not None)
    if not isinstance(arrays, Mapping) or arrays.keys() != spec.keys():
        raise ValueError("数组名称不符合该阶段字典")
    for k, (dtype, unit, _) in spec.items():
        a = arrays[k]
        if (
            type(a) is not np.ndarray
            or a.dtype.str != dtype
            or a.dtype.metadata is not None
            or not a.flags.c_contiguous
        ):
            raise ValueError(f"{k} 必须使用规定类型的 C 连续小端数组")
        desc[k] = {
            "dtype": dtype,
            "unit": unit,
            "shape": list(a.shape),
            "nbytes": a.nbytes,
            "sha256": EMPTY_STATE,
        }
    _descriptors(header, original)
    buffers = {k: a.tobytes() for k, a in arrays.items()}
    for k, data in buffers.items():
        desc[k]["sha256"] = _digest(data)
    packet = Packet(
        json.dumps(
            header, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode(),
        MappingProxyType(buffers),
    )
    _decode(packet, original, expected)
    return packet


def _decode(
    packet: Packet, original: Batch | None = None, expected: dict | None = None
) -> Batch:
    h = _load(packet.control)
    _header(h, expected)
    _descriptors(h, original)
    buffers = packet.buffers
    if not isinstance(buffers, Mapping) or buffers.keys() != h["arrays"].keys():
        raise ValueError("传输区与数组清单不一致")
    checked = {}
    for k, d in h["arrays"].items():
        data = buffers[k]
        if (
            type(data) is not bytes
            or len(data) != d["nbytes"]
            or _digest(data) != d["sha256"]
        ):
            raise ValueError(f"{k} 数据长度或摘要不符")
        checked[k] = data
    arrays = {}
    for k, data in checked.items():
        d = h["arrays"][k]
        a = np.frombuffer(data, dtype=d["dtype"]).reshape(d["shape"])
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise ValueError(f"{k} 出现非有限数")
        arrays[k] = a
    if original is None:
        validate_decision(arrays)
    else:
        validate_decision(original.arrays, arrays)
    return Batch(MappingProxyType(h), MappingProxyType(arrays))


def make_request(
    *,
    stage: str,
    profile: str,
    task_id: str,
    input_sha256: str,
    sequence: int,
    start: int,
    stop: int,
    total: int,
    arrays: Arrays,
    array_type: str | None = None,
) -> Packet:
    """宿主建立一个批次。"""
    meta = {
        "protocol": PROTOCOL,
        "stage": stage,
        "profile": profile,
        "task_id": task_id,
        "input_sha256": input_sha256,
        "sequence": sequence,
        "start": start,
        "stop": stop,
        "total": total,
        "array_type": array_type,
        "state_in_sha256": EMPTY_STATE,
    }
    if type(stage) is str and stage == "evolve/1" and type(start) is int:
        meta["state_in_sha256"] = _state(meta, start)
    return _encode(meta, arrays, None, None)


def read_request(request: Packet) -> Batch:
    return _decode(request)


def _reply_identity(request: Packet, original: Batch) -> dict:
    return {k: original.header[k] for k in _COMMON} | {
        "request_sha256": _digest(request.control),
        "state_out_sha256": _state(original.header, original.header["stop"]),
    }


def make_response(request: Packet, arrays: Arrays) -> Packet:
    original = read_request(request)
    meta = _reply_identity(request, original)
    return _encode(meta, arrays, original, meta)


def buffer_lengths(control: bytes, *, request: Packet | None = None) -> dict[str, int]:
    """只解析声明，供接收方在读取任何数值区之前核算长度。接收回包时必须传原请求。"""
    original = read_request(request) if request is not None else None
    expected = _reply_identity(request, original) if request is not None else None
    h = _load(control)
    _header(h, expected)
    _descriptors(h, original)
    return {key: d["nbytes"] for key, d in h["arrays"].items()}


def read_response(request: Packet, response: Packet) -> Batch:
    """宿主以保留的原请求复核回包。无需信任对方使用过本 SDK。"""
    original = read_request(request)
    return _read_reply(request, original, response)[0]


def _read_reply(request, original, response):
    batch = _decode(response, original, _reply_identity(request, original))
    if original.header["stage"] == "evolve/1":
        from .evolve_checks import verify_samples

        return batch, verify_samples(original.arrays, batch.arrays)
    return batch, None


def read_evolution(request: Packet, response: Packet):
    """同时保留实际回包与按已验证参数复算的宿主数值，避免末位差改变相消或排槽。"""
    original = read_request(request)
    if original.header["stage"] != "evolve/1":
        raise ValueError("需要逐径演进请求")
    return _read_reply(request, original, response)


def validate_sequence(exchanges: Iterable[tuple[Packet, Packet]]) -> int:
    """在采用任何结果之前，按提交顺序检查整批块及其对应回包。"""
    cursor = 0
    identity = None
    seen = set()
    last_time = None
    for sequence, (request, response) in enumerate(exchanges):
        batch = read_request(request)
        h = batch.header
        geometry = h["arrays"].get("probe_direction", {}).get("sha256")
        evolving = h["stage"] == "evolve/1"
        if evolving:
            geometry = tuple(
                sorted(
                    (key, d["sha256"])
                    for key, d in h["arrays"].items()
                    if key != "elapsed_s"
                )
            )
            t = batch.arrays["elapsed_s"]
            if len(t):
                if last_time is not None and t[0] <= last_time:
                    raise ValueError("跨块演进时刻重复或倒序")
                last_time = t[-1]
        current = (
            h["task_id"],
            h["input_sha256"],
            h["profile"],
            h["stage"],
            h["array_type"],
            geometry,
            h["total"],
        )
        if identity is None:
            identity = current
        if current != identity or h["sequence"] != sequence or h["start"] != cursor:
            raise ValueError("任务、几何或块顺序不一致")
        keys = [] if evolving else record_keys(batch.arrays)
        if not seen.isdisjoint(keys):
            raise ValueError("跨块记录键重复")
        seen.update(keys)
        _read_reply(request, batch, response)
        cursor = h["stop"]
    if identity is None or cursor != identity[-1]:
        raise ValueError("交换批次为空或未覆盖全部记录")
    return cursor
