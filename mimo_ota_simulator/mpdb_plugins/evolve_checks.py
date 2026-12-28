"""逐径数据边界。按端点和已登记曲线独立核对每块频移、时延和复响应。"""

import numpy as np

from .contracts import MAX_BYTES, MAX_RECORDS
from .evolution_law import _Edge, bounds, calculate


def render_limit(paths, components):
    # 轨迹号和三列参数，两个上界。每时刻含时间以及各径时延、包络、复量和频移。
    return min(
        MAX_RECORDS,
        (MAX_BYTES // 8 - 4 * paths - 2) // (1 + paths * (2 + 3 * components)),
    )


def edges(a):
    z = np.empty(a["edge_re"].shape, complex)
    z.real = a["edge_re"]
    z.imag = a["edge_im"]
    result = []
    for i in (0, 1):
        fd = a["edge_frequency_hz"][:, i]
        result.append(
            _Edge(
                z[:, i],
                a["edge_delay_s"][:, i],
                fd,
                abs(fd),
                a["present"][:, i].astype(bool),
            )
        )
    return result


def _fractions(mix):
    if np.any((mix < 0) | (mix > 1)):
        raise ValueError("演进平滑比例须在零至一之间")


def evolution_input(a):
    ids = a["track_ids"]
    dt = a["duration_s"][0]
    t = a["elapsed_s"]
    if (
        dt <= 0
        or a["bandwidth_hz"][0] <= 0
        or np.any(a["port_keys"] < 0)
        or np.any(ids < 0)
        or np.unique(ids).size != len(ids)
    ):
        raise ValueError("需要正时长、正带宽、有效端口和唯一轨迹号")
    if len(t) and (t[0] < 0 or t[-1] > dt or np.any(np.diff(t) <= 0)):
        raise ValueError("演进时刻必须位于本段内且严格递增")
    _fractions(a["blend"])
    if not len(t) and np.any(a["blend"]):
        raise ValueError("演进规划不能预设外部决策")
    measured = (a["edge_re"] != 0) | (a["edge_im"] != 0)
    if (
        np.any(a["edge_delay_s"] < 0)
        or not np.array_equal(measured.any(axis=2), a["present"])
        or not np.all(measured.any(axis=(1, 2)))
    ):
        raise ValueError("时延或端点存在标记与实际复量不符")
    residual = a["residual_rad"]
    if np.any(abs(residual) > np.pi + 1e-7) or np.any(
        residual[~measured.all(axis=1)] != 0
    ):
        raise ValueError("相位残差越界或单侧分量携带了双侧相位修正")


def frequency_bound(a, blend):
    left, right = edges(a)
    with np.errstate(over="ignore", invalid="ignore"):
        peak = bounds(
            left,
            right,
            a["duration_s"][0],
            a["residual_rad"],
            a["bandwidth_hz"][0],
            blend,
        )
    if not np.isfinite(peak).all():
        raise ValueError("没有可验证的演进频移上界")
    return np.array(peak, dtype="<f8")


def samples(a, blend):
    return calculate(
        *edges(a),
        a["duration_s"][0],
        a["residual_rad"],
        a["elapsed_s"],
        anchored=True,
        blend=blend,
    )


def evolution_output(a, b):
    t = a["elapsed_s"]
    if not np.array_equal(a["track_ids"], b["track_ids"]) or not np.array_equal(
        t, b["elapsed_s"]
    ):
        raise ValueError("演进回包改变了轨迹顺序或采样时钟")
    mix = b["blend"]
    _fractions(mix)
    if len(t) and not np.array_equal(mix, a["blend"]):
        raise ValueError("渲染时改变了已锁定的逐径参数")
    if not np.array_equal(b["bound_hz"], frequency_bound(a, mix)):
        raise ValueError("演进声明的频移或带内变化上界与端点和解析曲线不符")
    if not len(t):
        return
    for index, edge, time in ((0, 0, 0.0), (-1, 1, a["duration_s"][0])):
        if t[index] == time:
            for result, source in (
                ("re", "edge_re"),
                ("im", "edge_im"),
                ("delay_s", "edge_delay_s"),
            ):
                if not np.array_equal(b[result][index], a[source][:, edge]):
                    raise ValueError("演进端点偏离原件")
    if np.any(b["delay_s"] < 0) or np.any((b["envelope"] < 0) | (b["envelope"] > 1)):
        raise ValueError("时延或生灭包络越界")


def verify_samples(a, b):
    if not len(a["elapsed_s"]):
        return
    ref = samples(a, a["blend"])
    if not np.array_equal(b["re"], ref.coefficients.real) or not np.array_equal(
        b["im"], ref.coefficients.imag
    ):
        actual = b["re"] + 1j * b["im"]
        if not np.allclose(actual, ref.coefficients, rtol=2e-12, atol=0):
            raise ValueError("逐径复响应与演进计划不符，请检查载频相位和分块初相")
    for name, values in (
        ("delay_s", ref.delay_s),
        ("envelope", ref.envelope),
        ("doppler_hz", ref.doppler_hz),
    ):
        if not np.array_equal(b[name], values) and not np.allclose(
            b[name], values, rtol=2e-12, atol=0.0
        ):
            raise ValueError("返回的时延、包络或多普勒与演进计划不符")
    return ref
