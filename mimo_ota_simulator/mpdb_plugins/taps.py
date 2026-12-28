"""按用途指定组交接。策略只接触端点统计，输出仍由宿主逐口复核。"""

from hashlib import sha256
from itertools import pairwise
from secrets import token_hex
from struct import error as StructError
from struct import pack

import numpy as np

from .codec import (
    make_request,
    read_request,
    read_response,
    validate_sequence,
)
from .contracts import MAX_TOTAL, Packet


def iter_groups(request: Packet):
    """按原请求顺序提供左右组字典和该口预算，供独立决策实现使用。"""
    batch = read_request(request)
    if batch.header["stage"] != "taps/1":
        raise ValueError("只接受组交接请求")
    a = batch.arrays
    for i, limit in enumerate(a["tap_limit"]):
        ends = []
        for side in ("left", "right"):
            first, end = a[side + "_offsets"][i : i + 2]
            ends.append(
                {
                    int(a[side + "_group_id"][j]): (
                        a[side + "_amplitude"][j],
                        a[side + "_delay_s"][j],
                    )
                    for j in range(first, end)
                }
            )
        yield ends[0], ends[1], int(limit)


def _priority(pair):
    # 沿用原交接顺序。相邻段可延续的空位不足时，不能由策略的回包顺序选取预留时延。
    left, right = pair
    if left == right:
        return 0, left
    if left < 0:
        return 3, right
    return (2 if right < 0 else 1), left


def _identity(records, profile):
    # 按单条记录编码。边界由两侧组数确定，与传输分块无关。
    digest = sha256(f"{profile}/taps/1".encode())
    for key, limit, left, right in records:
        digest.update(pack("<6q", *key, limit, len(left), len(right)))
        for groups in (left, right):
            for group, (amp, delay) in groups.items():
                digest.update(pack("<qdd", group, amp, delay))
    return digest.hexdigest()


def _arrays(rows):
    a = {
        "port_keys": np.asarray([r[0] for r in rows], dtype="<i8"),
        "tap_limit": np.asarray([r[1] for r in rows], dtype="<i8"),
    }
    for i, side in enumerate(("left", "right"), start=2):
        offsets = [0]
        ids = []
        amps = []
        delays = []
        for row in rows:
            for group, (amp, delay) in row[i].items():
                ids.append(group)
                amps.append(amp)
                delays.append(delay)
            offsets.append(len(ids))
        a[side + "_offsets"] = np.asarray(offsets, dtype="<i8")
        a[side + "_group_id"] = np.asarray(ids, dtype="<i8")
        a[side + "_amplitude"] = np.asarray(amps, dtype="<f8")
        a[side + "_delay_s"] = np.asarray(delays, dtype="<f8")
    return a


def decide_taps(records, strategy, batch_size, *, profile="conducted_dynamic"):
    """对整个计划逐批交换，先核对完整序列再返回交接对。"""
    if type(profile) is not str or profile not in ("conducted_dynamic", "ota_pfs"):
        raise ValueError("组交接需要明确传导或统计 PFS 用途")
    if not callable(strategy) or not 1 <= len(records) <= MAX_TOTAL:
        raise ValueError("需要受信的组交接策略和有效记录数")
    # 两侧各 24 组时，每条最多 1200 字节，另加首偏移量。
    if type(batch_size) is not int or not 1 <= batch_size <= 8192:
        raise ValueError("组交接分块须为 1 至 8192 条")
    task = token_hex(16)
    try:
        source = _identity(records, profile)
    except StructError as exc:
        raise ValueError("段和端口编号超出 int64 范围") from exc
    decisions = []

    def exchanges():
        for seq, start in enumerate(range(0, len(records), batch_size)):
            rows = records[start : start + batch_size]
            packet = make_request(
                stage="taps/1",
                profile=profile,
                task_id=task,
                input_sha256=source,
                sequence=seq,
                start=start,
                stop=start + len(rows),
                total=len(records),
                arrays=_arrays(rows),
            )
            response = strategy(packet)
            if type(response) is not Packet:
                raise ValueError("交接策略未返回阶段数据包")
            yield packet, response
            a = read_response(packet, response).arrays
            decisions.extend(
                sorted(a["pairs"][lo:hi].tolist(), key=_priority)
                for lo, hi in pairwise(a["pair_offsets"])
            )

    validate_sequence(exchanges())
    return decisions
