"""逐径演进数学和解析频率上界。仅依赖 NumPy，供引擎和独立算法复用。"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PathSamples:
    # 系数、瞬时频移按 (时刻, 轨迹, 分量) 排列。时延和生灭包络按 (时刻, 轨迹) 排列。
    coefficients: np.ndarray
    delay_s: np.ndarray
    doppler_hz: np.ndarray
    envelope: np.ndarray


@dataclass(frozen=True)
class SampleBlock:
    first_row: int
    segment_index: int
    times_s: np.ndarray
    paths: dict[tuple[int, int], PathSamples]


@dataclass(frozen=True)
class _Edge:
    coefficients: np.ndarray
    delay_s: np.ndarray
    doppler_hz: np.ndarray
    rms_hz: np.ndarray
    present: np.ndarray


def _unit(z):
    return np.divide(z, abs(z), out=np.zeros_like(z), where=z != 0)


def calculate(a, b, duration, residual, t, *, anchored, blend=None):
    u = t[:, None] / duration
    s = u * u * (3 - 2 * u)
    phase_mix = s
    phase_rate = 6 * u * (1 - u)
    delay_mix = u
    if blend is not None and blend.any():
        # 五次平滑函数减三次平滑函数为 3u²(1-u)²(2u-1)，导数绝对值不超过 3/8。
        x = u * (1 - u)
        delta = 3 * x * x * (2 * u - 1)
        delay_mix = np.clip(u + (s - u) * blend[:, 2], 0.0, 1.0)
        phase_mix = s + delta * blend[:, 1]
        phase_rate = phase_rate + 6 * x * (5 * x - 1) * blend[:, 1]
        s = np.clip(s + delta * blend[:, 0], 0.0, 1.0)
    # 互补的功率权重，两端斜率为零。分量缺失的一端幅度为零。
    fade_in = np.sin(np.pi / 2 * s)
    fade_out = np.cos(np.pi / 2 * s)
    fade_out[u[:, 0] == 1] = 0.0
    envelope = np.where(~a.present, fade_in, np.where(~b.present, fade_out, 1.0))
    magnitude = np.hypot(
        fade_out[:, :, None] * abs(a.coefficients),
        fade_in[:, :, None] * abs(b.coefficients),
    )

    # 线性频移积分一次。相位残差的平滑修正也贡献瞬时频移。
    f0, f1 = a.doppler_hz, b.doppler_hz
    fd = (1 - u) * f0 + u * f1
    forward = t[:, None] * (f0 * 0.5 + fd * 0.5)
    backward = (t[:, None] - duration) * (fd * 0.5 + f1 * 0.5)
    origin = np.where(a.coefficients != 0, a.coefficients, b.coefficients)
    cycles = np.where(a.coefficients != 0, forward[:, :, None], backward[:, :, None])
    rotation = 2 * np.pi * cycles
    correction = phase_mix[:, :, None] * residual
    if anchored:
        # 同频反相强径必须乘同一个旋转量。分别累加绝对角度会淹没相消后的弱径。
        signal = magnitude * _unit(origin) * np.exp(1j * (rotation + correction))
    else:
        # 旧轨迹预览与归档回读共用原有的绝对相角运算顺序。
        signal = magnitude * np.exp(1j * (np.angle(origin) + rotation + correction))
    frequency = fd[:, :, None] + phase_rate[:, :, None] * (
        residual / (2 * np.pi) / duration
    )
    delay = (1 - delay_mix) * a.delay_s + delay_mix * b.delay_s
    if t[0] == 0:
        signal[0] = a.coefficients
    if t[-1] == duration:
        signal[-1] = b.coefficients
    return PathSamples(signal, delay, frequency, envelope)


def bounds(a, b, duration, residual, bandwidth, blend=None):
    active = (a.coefficients != 0) | (b.coefficients != 0)
    f0, f1 = a.doppler_hz[:, None], b.doppler_hz[:, None]
    # z = 2u-1。瞬时频移 = 中值 + 半差*z + 修正峰值*(1-z²)。
    # 同时检查两端和段内驻点，不能用离散采样中碰巧出现的最大值估计更新率。
    half = f1 * 0.5 - f0 * 0.5
    correction = 1.5 * residual / (2 * np.pi) / duration
    z = np.zeros_like(correction)
    np.divide(half * 0.5, correction, out=z, where=abs(half * 0.5) < abs(correction))
    vertex = f0 * 0.5 + f1 * 0.5 + half * z + correction * (1 - z * z)
    peak = np.maximum(np.maximum(abs(f0), abs(f1)), abs(vertex))
    # 在 ±B/2 频偏，相位还包含 -2πΔf τ(t)，只在更新率估算中计入其导数。
    slope = abs(b.delay_s - a.delay_s) * (bandwidth * 0.5) / duration
    if blend is not None and blend.any():
        # 先独立算原三次残差的极值，再加五次差值导数的保守上界。
        # 平滑时延的导数为 6u(1-u)，峰值为 1.5。
        peak = (
            peak + (0.375 * abs(residual) / (2 * np.pi) / duration) * blend[:, 1, None]
        )
        slope = slope * (1.0 + 0.5 * blend[:, 2])
    return float(peak[active].max(initial=0)), float(
        (peak + slope[:, None])[active].max(initial=0)
    )
