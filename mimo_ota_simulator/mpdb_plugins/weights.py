"""仅交换统计 PFS 的几何和功率分配。独立策略不依赖任何仿真器类型。"""

from hashlib import sha256
from secrets import token_hex

import numpy as np

from .codec import (
    make_request,
    make_response,
    read_request,
    read_response,
    validate_sequence,
)
from .contracts import MAX_BYTES, MAX_PROBES, MAX_RECORDS, MAX_TOTAL, Packet


def weight_input(packet: Packet):
    """读取三维来波和探头方向，保持源行及物理探头的原有顺序。"""
    data = read_request(packet)
    if data.header["stage"] != "pfs_weights/1":
        raise ValueError("只接受探头功率份额请求")
    return data


def two_nearest(packet: Packet) -> Packet:
    """示范用球面夹角反比分配，两点重合时均分。无相位或额外散射。"""
    a = weight_input(packet).arrays
    ray = a["direction"][:, None, :]
    probe = a["probe_direction"]
    angle = np.arctan2(
        np.linalg.norm(np.cross(ray, probe), axis=-1), (ray * probe).sum(axis=-1)
    )
    shares = np.zeros_like(angle)
    if len(probe) == 1:
        shares[:] = 1.0
    else:
        # 同一方向跨周表示可相差几个舍入单位，不能因此把关联发射口拆到不同探头。
        angle[angle <= 1e-12] = 0.0
        limit = np.partition(angle, 1, axis=1)[:, 1:2]
        tied = np.abs(angle - limit) <= 1e-12
        closer = (angle < limit) & ~tied
        remaining = 2 - closer.sum(axis=1, keepdims=True)
        keep = closer | (tied & (tied.cumsum(axis=1) <= remaining))
        near = np.nonzero(keep)[1].reshape(-1, 2)
        pair = np.take_along_axis(angle, near, axis=1)
        total = pair.sum(axis=1, keepdims=True)
        values = np.divide(
            pair[:, ::-1], total, out=np.full_like(pair, 0.5), where=total > 0
        )
        np.put_along_axis(shares, near, values, axis=1)
    return make_response(packet, {"row_keys": a["row_keys"], "power_share": shares})


def decide_weights(frame_id, keys, direction, array_type, probes, strategy, batch_size):
    """每个源帧独立交换，先核对全部回包再进入跨帧处理。"""
    n, p = len(keys), len(probes)
    if not callable(strategy) or n > MAX_TOTAL or not 1 <= p <= MAX_PROBES:
        raise ValueError("需要受信的权重策略、有效源行及探头数量")
    limit = min(MAX_RECORDS, MAX_BYTES // (8 * (p + 1)))
    if type(batch_size) is not int or not 1 <= batch_size <= limit:
        raise ValueError(f"探头功率分块须为 1 至 {limit} 行")
    if n == 0:
        return np.empty((0, p))
    # 身份摘要与分块独立，只覆盖这一阶段可见的数组、形状和来源。
    digest = sha256(f"ota_pfs/pfs_weights/1/{frame_id}/{array_type}/{n}/{p}/".encode())
    for a in (keys, direction, probes):
        digest.update(np.ascontiguousarray(a))
    task_id = token_hex(16)
    rows = []

    def exchanges():
        for seq, start in enumerate(range(0, n, batch_size)):
            stop = min(start + batch_size, n)
            packet = make_request(
                stage="pfs_weights/1",
                profile="ota_pfs",
                array_type=array_type,
                task_id=task_id,
                input_sha256=digest.hexdigest(),
                sequence=seq,
                start=start,
                stop=stop,
                total=n,
                arrays={
                    "row_keys": keys[start:stop],
                    "direction": direction[start:stop],
                    "probe_direction": probes,
                },
            )
            response = strategy(packet)
            if type(response) is not Packet:
                raise ValueError("权重策略未返回阶段数据包")
            yield packet, response
            rows.append(read_response(packet, response).arrays["power_share"])

    validate_sequence(exchanges())
    return np.concatenate(rows)
