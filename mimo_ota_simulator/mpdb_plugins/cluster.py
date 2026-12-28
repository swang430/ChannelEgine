"""整帧聚簇。保留原件行序，簇号仅在本帧本收发链路内有效。"""

from hashlib import sha256
from itertools import pairwise
from secrets import token_hex

import numpy as np

from .codec import make_request, make_response, read_request, read_response
from .contracts import MAX_RECORDS, MAX_TAPS, Packet

SOURCES = ("source_rows", "reference_members", "supplied_members", "delay_bins")


def cluster_input(packet):
    batch = read_request(packet)
    if batch.header["stage"] != "cluster/1":
        raise ValueError("需要源帧聚簇请求")
    return batch


def retain_groups(packet):
    """原成员对照，仅排除当前参考面的静默行。"""
    a = cluster_input(packet).arrays
    if a["source_kind"][0] == 0:
        raise ValueError("没有已登记的原成员")
    result = np.where(a["power"] > 0, a["source_group"], -1).astype("<i8")
    for i, (start, end) in enumerate(pairwise(a["row_offsets"])):
        local = result[start:end]
        if not np.any(local >= MAX_TAPS):
            continue
        active = np.unique(local[local >= 0])
        if len(active) > a["group_limit"][i]:
            raise ValueError("原成员组数超过本链路上限")
        # 保留能直接使用的编号，按源号升序用本链路的空号替换大编号。
        free = sorted(set(range(MAX_TAPS)) - set(active))
        for new, old in zip(free, active[active >= MAX_TAPS]):
            local[local == old] = new
    return make_response(packet, dict(source_rows=a["source_rows"], local_group=result))


def delay_groups(packet):
    """示范策略。全帧共用等宽时延边界，零功率行不扩大范围。"""
    a = cluster_input(packet).arrays
    mask = a["power"] > 0
    delay = a["delay_s"][mask]
    result = np.full(len(mask), -1, dtype="<i8")
    if delay.size:
        edges = np.linspace(delay.min(), delay.max(), int(a["group_limit"][0]) + 1)[
            1:-1
        ]
        result[mask] = np.searchsorted(edges, delay)
    return make_response(packet, dict(source_rows=a["source_rows"], local_group=result))


def _arrays(frame, links, basis, source, limit):
    counts = [len(ray["row_ids"]) for ray in links.values()]
    if sum(counts) > MAX_RECORDS or len(links) > MAX_RECORDS:
        raise ValueError("聚簇须按帧完整交换，源行或链路超过单帧配额")
    if type(limit) is not int or not 1 <= limit <= MAX_TAPS:
        raise ValueError("聚簇上限须为 1 至 24")
    try:
        ports = np.array([(frame, *port) for port in links], dtype="<i8")
    except OverflowError as exc:
        raise ValueError("聚簇帧或端口号超出 int64 范围") from exc

    def join(key):
        return np.concatenate([ray[key] for ray in links.values()])

    def angles(az, zen):
        # 极小负角度取模可能舍入成 360。
        return np.column_stack(((join(az) % 360) % 360, join(zen))).astype("<f8")

    field = join(basis)
    active = field != 0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        power = np.abs(field) ** 2
        if basis == "incident":
            active = active.any(axis=1)
            power = power.sum(axis=1)
        if not np.isfinite(power.sum()) or np.any(active & (power == 0)):
            raise ValueError("射线功率超出可表示范围")
    types = np.concatenate(
        [
            r["channel_type"] if "channel_type" in r else np.full(n, -1, dtype="<i8")
            for r, n in zip(links.values(), counts, strict=True)
        ]
    )
    return dict(
        port_keys=ports,
        row_offsets=np.cumsum([0, *counts], dtype="<i8"),
        source_kind=np.full(len(ports), SOURCES.index(source), dtype="<i8"),
        group_limit=np.full(len(ports), limit, dtype="<i8"),
        source_rows=join("row_ids").astype("<i8"),
        source_group=join("labels").astype("<i8"),
        channel_type=types.astype("<i8"),
        delay_s=join("delay").astype("<f8"),
        arrival_deg=angles("aoa", "zoa"),
        departure_deg=angles("aod", "zod"),
        power=power.astype("<f8"),
    )


def decide_clusters(frame, links, basis, source, limit, strategy):
    """宿主在整帧通过后才向各链路提供新成员及其依据。"""
    a = _arrays(frame, links, basis, source, limit)
    profile = {"incident": "ota_pfs", "h": "conducted_dynamic"}[basis]
    identity = sha256(
        f"{profile}/cluster/1/{len(links)}/{len(a['source_rows'])}".encode()
    )
    for key in sorted(a):
        identity.update(a[key])
    packet = make_request(
        stage="cluster/1",
        profile=profile,
        task_id=token_hex(16),
        input_sha256=identity.hexdigest(),
        sequence=0,
        start=0,
        stop=len(links),
        total=len(links),
        arrays=a,
    )
    response = strategy(packet)
    if type(response) is not Packet:
        raise ValueError("聚簇策略未返回阶段数据包")
    labels = read_response(packet, response).arrays["local_group"]
    decision = sha256(identity.digest())
    decision.update(labels)
    output = {}
    for i, key in enumerate(links):
        lo, hi = a["row_offsets"][i : i + 2]
        selected = labels[lo:hi]
        rows = a["source_rows"][lo:hi]
        proof = dict(
            basis=basis,
            source_grouping=source,
            source_labels=a["source_group"][lo:hi].tolist(),
            active_rows=rows[selected >= 0].tolist(),
            silent_rows=rows[selected < 0].tolist(),
            reference_coverage="complete"
            if source in ("reference_members", "supplied_members")
            and np.any(selected >= 0)
            else "unverified",
            group_limit=limit,
            input_sha256=identity.hexdigest(),
            decision_sha256=decision.hexdigest(),
        )
        output[key] = (selected, proof)
    return output
