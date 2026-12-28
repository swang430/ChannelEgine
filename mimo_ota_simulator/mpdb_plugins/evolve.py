"""演进策略。算法选取可核算上界的曲线并在宿主给出的时刻返回实际逐径数值。"""

import numpy as np

from .codec import make_response, read_request
from .evolve_checks import frequency_bound, samples


def evolve_input(packet):
    batch = read_request(packet)
    if batch.header["stage"] != "evolve/1":
        raise ValueError("需要逐径演进请求")
    return batch


def _reply(packet, a, blend):
    if (
        type(blend) is not np.ndarray
        or blend.shape != a["blend"].shape
        or blend.dtype.str != "<f8"
        or not np.isfinite(blend).all()
        or np.any((blend < 0) | (blend > 1))
    ):
        raise ValueError("需要每条轨迹的三个有限平滑比例")
    t = a["elapsed_s"]
    result = dict(
        track_ids=a["track_ids"],
        elapsed_s=t,
        blend=blend,
        bound_hz=frequency_bound(a, blend),
    )
    if len(t):
        y = samples(a, blend)
        result.update(
            delay_s=y.delay_s,
            envelope=y.envelope,
            re=np.ascontiguousarray(y.coefficients.real),
            im=np.ascontiguousarray(y.coefficients.imag),
            doppler_hz=y.doppler_hz,
        )
    else:
        empty = np.empty((0, len(blend)), dtype="<f8")
        field = np.empty((*empty.shape, a["edge_re"].shape[2]), dtype="<f8")
        result.update(
            delay_s=empty, envelope=empty, re=field, im=field, doppler_hz=field
        )
    return make_response(packet, result)


def respond(packet, blend):
    """三列依次调节生灭与幅度、相位残差、时延。渲染请求只能复用规划结果。"""
    return _reply(packet, evolve_input(packet).arrays, blend)


def original(packet):
    """原互补功率包络、三次相位修正及线性时延。"""
    a = evolve_input(packet).arrays
    return _reply(packet, a, np.zeros_like(a["blend"]))


def smooth(packet):
    """示范代入五次幅相平滑和三次时延插值，按新上界计算更新率。"""
    a = evolve_input(packet).arrays
    return _reply(packet, a, np.ones_like(a["blend"]))
