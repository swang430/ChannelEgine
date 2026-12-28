"""同源 MPDB 成员表的跨帧轨迹。只按本端口的传播数据推定连续性。"""

import math
from dataclasses import dataclass, field
from numbers import Integral, Real

import numpy as np

from .joint_cluster_response import associate_frames, reduce_link
from .mpdb_plugins.cluster import SOURCES, decide_clusters
from .port_evidence import _compare_active_members


@dataclass
class TrackedLink:
    rays: dict
    clusters: dict
    tracks: dict[int, int]  # 本帧成员表中的簇号 → 路线内唯一的轨迹号
    support: dict
    events: dict | None


@dataclass
class TrackedFrame:
    frame_id: int
    links: dict[tuple[int, int], TrackedLink]
    power_basis: str
    # 轨迹号在每次迭代时重新分配。同号且相邻的两帧仍须来自同一次跟踪。
    sequence: object = field(default_factory=object, repr=False, compare=False)


_GEOMETRY = ("delay", "aoa", "zoa", "aod", "zod", "doppler")


def _identifier(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def _read_rays(link, basis, *, raw=False):
    # 源行号对齐全表，-1 仅占据成员表未覆盖的行，不作为簇号参与计算。
    result = {}
    for key in ("row_ids", "labels", "h", *_GEOMETRY, "incident", "channel_type"):
        if key == "labels" and raw:
            if key in link:
                raise ValueError("已有成员不能声明为未分组源行")
            result[key] = np.full_like(result["row_ids"], -1)
            result[key].flags.writeable = False
            continue
        if key not in link:
            if key == "channel_type" or (key == "incident" and basis == "h"):
                continue
            raise ValueError(f"缺少射线列 {key}")
        values = link[key]
        if isinstance(values, (list, tuple)) and any(
            isinstance(v, (bool, np.bool_))
            for v in np.asarray(values, dtype=object).flat
        ):
            raise ValueError(f"{key} 不接受布尔值")
        col = np.asarray(values)
        if key == "row_ids":
            n = col.size
        if col.shape == (0,) and key == "incident":
            col = col.reshape(0, 2)
        if col.shape != ((n, 2) if key == "incident" else (n,)):
            raise ValueError(f"{key} 与射线行数不符")
        if key in ("row_ids", "labels", "channel_type"):
            minimum = -1 if key == "labels" else 0
            if (
                (n and col.dtype.kind not in "iu")
                or np.any(col < minimum)
                or np.any(col > np.iinfo(np.int64).max)
            ):
                raise ValueError(f"{key} 需要有效整数")
            col = col.astype(np.int64)
        else:
            is_field = key in ("h", "incident")
            if col.dtype.kind not in ("iufc" if is_field else "iuf"):
                raise ValueError(f"{key} 数值类型不符")
            col = col.astype(complex if is_field else float)
            if not np.isfinite(col).all():
                raise ValueError(f"{key} 存在非有限值")
        col.flags.writeable = False
        result[key] = col
    if np.any(result["delay"] < 0) or any(
        np.any((result[key] < 0) | (result[key] > 180)) for key in ("zoa", "zod")
    ):
        raise ValueError("时延或天顶角无效")
    return result


def _coherent_sum(column):
    # 强径相消后仍需保留弱径。停留和移动段共用同一复数锚点，不能依赖源行排列。
    return complex(math.fsum(column.real), math.fsum(column.imag))


def _clusters(rays, basis):
    # 用实际参考点的非相干功率作权重。入射场保留两分量，不经过接收天线。
    values = rays[basis]
    incident = basis == "incident"
    active = (values != 0).any(axis=1) if incident else values != 0
    if np.any(rays["labels"][active] < 0):
        raise ValueError("存在无成员依据的非零射线，需核对分组")
    selected = {k: v[active] for k, v in rays.items()}
    weights = np.linalg.norm(values[active], axis=1) if incident else values[active]
    with np.errstate(over="ignore"):
        power = np.abs(weights) ** 2
        total = power.sum()
    if not np.isfinite(total) or np.any(power == 0):
        raise ValueError("射线功率超出可表示范围")
    groups = reduce_link(
        selected["labels"],
        weights,
        selected["delay"],
        selected["aoa"],
        selected["doppler"],
        departure_azimuth_deg=selected["aod"],
        arrival_zenith_deg=selected["zoa"],
        departure_zenith_deg=selected["zod"],
    )
    for label, cluster in groups.items():
        mask = selected["labels"] == label
        cluster["row_ids"] = selected["row_ids"][mask].tolist()
        field = selected[basis][mask]
        cluster["coefficient"] = (
            np.asarray([_coherent_sum(c) for c in field.T])
            if incident
            else _coherent_sum(field)
        )
    return groups, selected


def _side(groups, matched, candidates):
    total = math.fsum(item["path_power"] for item in groups.values())
    lost = groups.keys() - matched
    uncertain = lost & candidates
    power = math.fsum(groups[k]["path_power"] for k in lost)
    retained = math.fsum(groups[k]["path_power"] for k in matched)
    ambiguous = math.fsum(groups[k]["path_power"] for k in uncertain)
    return {
        "unmatched": sorted(lost),
        "unmatched_power": power,
        "matched_fraction": retained / total if total else None,
        "unmatched_fraction": power / total if total else None,
        "ambiguous": sorted(uncertain),
        "ambiguous_fraction": ambiguous / total if total else None,
        "unknown_direction": sorted(
            k for k in lost if groups[k]["azimuth_deg"] is None
        ),
    }


def _needs_denser_input(floor):
    return floor is None or (
        floor < 0.9
        and not math.isclose(floor, 0.9, rel_tol=0, abs_tol=8 * math.ulp(0.9))
    )


def _events(previous, groups, tracks, matches, pairs):
    left = _side(previous.clusters, set(matches.values()), {a for a, _ in pairs})
    right = _side(groups, set(matches), {b for _, b in pairs})
    fractions = [side["matched_fraction"] for side in (left, right)]
    floor = min(fractions) if None not in fractions else None
    return {
        "previous": left,
        "current": right,
        "continued": sorted(tracks[b] for b in matches),
        "born": sorted(tracks[b] for b in right["unmatched"]),
        "ended": sorted(previous.tracks[a] for a in left["unmatched"]),
        "matched_floor": floor,
        "needs_denser_input": _needs_denser_input(floor),
    }


def _port_list(ports):
    keys = list(ports)
    if (
        not keys
        or any(
            not isinstance(p, tuple) or len(p) != 2 or not all(map(_identifier, p))
            for p in keys
        )
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("需要唯一的收发端口对")
    return sorted(keys)


def track_frames(
    frames,
    *,
    ports,
    grouping,
    delay_limit_s,
    angle_limit_deg,
    power_basis="h",
    cluster=None,
    cluster_limit=24,
):
    """接收按帧排序的 (帧号, {(发, 收): 射线列})。原件与成员表同源性由导入端核实。"""
    keys = _port_list(ports)

    if grouping not in SOURCES or (grouping == "source_rows" and cluster is None):
        raise ValueError("分组来源未知或原始行未指定聚簇策略")
    if (cluster is not None and not callable(cluster)) or (
        cluster is None and (type(cluster_limit) is not int or cluster_limit != 24)
    ):
        raise ValueError("需要明确指定受信聚簇策略")
    if power_basis not in ("h", "incident"):
        raise ValueError("功率依据需要接收复响应或双极化入射场")
    limits = {"delay_limit_s": delay_limit_s, "angle_limit_deg": angle_limit_deg}
    if not all(
        isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v) and v > 0
        for v in limits.values()
    ):
        raise ValueError("时延和角度容差须为有限正数")
    limits = {name: float(value) for name, value in limits.items()}
    seen = set()
    sequence = object()
    previous = None
    next_track = 0
    for index, links in frames:
        if not _identifier(index) or (previous and index != previous.frame_id + 1):
            raise ValueError("源帧编号无效、重复或不连续")
        if _port_list(links) != keys:
            raise ValueError(f"帧 {index} 端口不完整或有多余端口")
        prepared = {}
        for port in keys:
            rays = _read_rays(links[port], power_basis, raw=grouping == "source_rows")
            row_ids = rays["row_ids"].tolist()
            if len(set(row_ids)) != len(row_ids) or not seen.isdisjoint(row_ids):
                raise ValueError("源行号重复")
            seen.update(row_ids)
            prepared[port] = rays
        decisions = (
            decide_clusters(
                index, prepared, power_basis, grouping, cluster_limit, cluster
            )
            if cluster is not None
            else None
        )
        result = {}
        for port, rays in prepared.items():
            if decisions is not None:
                rays = dict(rays, labels=decisions[port][0])
            clusters, selected = _clusters(rays, power_basis)
            support = {
                "grouping": grouping,
                "reference_port": keys[0],
                "physical_identity": "unverified",
                "unassigned_incident": None,
            }
            if decisions is not None:
                support.update(grouping="cluster/1", membership=decisions[port][1])
            if "incident" in rays:
                missing = (rays["labels"] < 0) & (rays["incident"] != 0).any(axis=1)
                support["unassigned_incident"] = rays["row_ids"][missing].tolist()
            # 只有原成员或原来共用的时延区间可跨口查证。策略编号仅在本链路内使用。
            if decisions is not None and grouping != "source_rows":
                selected["labels"] = prepared[port]["labels"][rays["labels"] >= 0]
            if port == keys[0]:
                reference = selected
            elif grouping == "source_rows":
                support.update(
                    missing_reference=selected["row_ids"].tolist(),
                    outside_limits=[],
                    ambiguous=[],
                    consistent=[],
                    conflict=[],
                )
            else:
                support.update(_compare_active_members(selected, reference, **limits))
            tracks = {}
            events = None
            if previous:
                old = previous.links[port]
                association = associate_frames(
                    old.clusters, clusters, include_candidates=True, **limits
                )
                matches = association["previous_by_current"]
                tracks = {b: old.tracks[a] for b, a in matches.items()}
            for label in sorted(clusters.keys() - tracks.keys()):
                tracks[label] = next_track
                next_track += 1
            if previous:
                events = _events(
                    old, clusters, tracks, matches, association["candidate_pairs"]
                )
            result[port] = TrackedLink(rays, clusters, tracks, support, events)
        previous = TrackedFrame(int(index), result, power_basis, sequence)
        yield previous
    if previous is None:
        raise ValueError("至少需要一个源帧")
