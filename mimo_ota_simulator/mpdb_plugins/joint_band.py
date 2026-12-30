"""动态传导的跨端口联合选点。只估计位置，写出的系数仍由原始逐径样点求解。"""

from math import prod

import numpy as np

from .numeric import _coherent_sum

# 限制字典、卷积和正交基工作区。上界独立于样本的绝对时延和文件长度。
WORK_BYTES = 64 << 20
_MAX_WIDTH = 32768
_MAX_FFT_VALUES = WORK_BYTES // 128
# 给 3 个时刻保留逐径副本、排序和分数时延临时量，每口另计数组头。
_MAX_PATHS = WORK_BYTES // 1024
_STENCIL = range(-7, 9)
_DENOM = tuple(prod(i - j for j in _STENCIL if i != j) for i in _STENCIL)


def _paths(nodes, i):
    for sample in nodes:
        z = sample.coefficients[i, :, 0]
        active = np.flatnonzero(z)
        if not active.size:
            continue
        with np.errstate(over="ignore"):
            d = np.asarray(sample.delay_s[i, active], float) * 1e9
        if not np.isfinite(d).all() or d.max() > 2**52:
            raise ValueError("联合选点的时延超出可表示范围")
        h = np.asarray(z[active], complex)
        # 轨迹、缺席列和段内频移都可能在交界改变。仅按这一帧的物理列排序。
        order = np.lexsort((h.imag, h.real, d))
        d, h = d[order], h[order]
        # 同一口、同一时延先精确累加。强径完全抵消时，不能用抵消前的幅度归一弱径。
        edges = np.flatnonzero(np.r_[True, d[1:] != d[:-1], True])
        if len(edges) <= len(d):
            for j in np.flatnonzero(np.diff(edges) > 1):
                start, stop = edges[j : j + 2]
                h[start] = _coherent_sum(h[start:stop])
            d, h = d[edges[:-1]], h[edges[:-1]]
        scale = max(abs(h.real).max(), abs(h.imag).max())
        if scale:
            h = h.real / scale + 1j * (h.imag / scale)
        yield d, h


def _deposit(row, x, z):
    """用 16 点拉格朗日插值近似频带内积的分数平移，避免线性分格抵消窄径组。"""
    k = x.astype(np.int64)
    f = x - k
    mask = f != 0
    np.add.at(row, k[~mask], z[~mask])
    if not mask.any():
        return
    k, f, z = k[mask], f[mask], z[mask]
    # 逐列累积，避免生成射线数乘 16 的复数矩阵。
    product = np.ones_like(f)
    for offset in _STENCIL:
        product *= f - offset
    for offset, denominator in zip(_STENCIL, _DENOM, strict=True):
        w = product / ((f - offset) * denominator)
        np.add.at(row, k + offset, z * w)


def _dictionary(paths, kernel):
    first = min(d[0] for d, z, w in paths)
    last = max(d[-1] for d, z, w in paths)
    origin = int(first) - 8
    width = int(last) - origin + 10
    n = 1 << (2 * width - 1).bit_length()
    if width > _MAX_WIDTH or n * len(paths) > _MAX_FFT_VALUES:
        raise ValueError("联合选点工作区超限，请核对时延跨度和端口数")
    # 两侧补齐插值支撑。不同口、不同时刻绝不相干相加。
    h = np.zeros((len(paths), width), complex)
    weights = np.empty(len(paths))
    for row, (d, z, weight) in enumerate(paths):
        _deposit(h[row], d - origin, z)
        weights[row] = weight
    # 零填充至至少两倍宽度。偶对称的连续频带内积矩阵作用于各行，避免构造宽度平方的数组。
    grid = np.arange(n)
    spectrum = np.fft.fft(h, n=n)
    spectrum *= np.fft.fft(kernel(np.minimum(grid, n - grid)))
    corr = np.fft.ifft(spectrum)[:, :width].copy()
    # 每口按其带内能量归一，接近完全相消时不放大舍入噪声。
    energy = (h.conj() * corr).real.sum(1)
    norm = np.sqrt(np.maximum(energy, 1e-18) / weights)[:, None]
    return origin, h / norm, corr / norm


def _pursuit(paths, kernel, selected, ridge):
    origin, h, corr = _dictionary(paths, kernel)
    grid = np.arange(h.shape[1])
    # 不在两组真实传播路径之间的大段空白布置抽头。只考虑最近整数格的
    # 左右 5 ns（100 MHz 对应 10 ns 分辨单元的一半）。
    hits = np.zeros(grid.size)
    for d, _, _ in paths:
        hits[np.rint(d - origin).astype(np.int64)] = 1
    active = np.convolve(hits, np.ones(11), mode="same") > 0
    active[: max(0, -origin)] = False
    # 与系数投影使用同一个正则项。等价于给字典的每个原子追加独立正交分量。
    residual = np.full(grid.size, 1.0 + ridge)
    basis = np.empty((len(selected), grid.size))
    lower = np.zeros((len(selected), len(selected)))
    for i in range(len(selected)):
        # 正交化后一个位置可解释的总能量。跳过与已有基几乎线性相关的位置。
        gain = (abs(corr) ** 2).sum(0) / np.maximum(residual, 0.02)
        gain[(residual < 0.02) | ~active] = 0
        k = int(np.argmax(gain.round(12)))
        if gain[k] <= 1e-10:
            break
        y = float(k)
        if max(0, -origin) < k < grid.size - 1:
            a, b, c = gain[k - 1 : k + 2]
            if b >= max(a, c) and a - 2 * b + c < 0:
                # 以皮秒为步长细化局部极值，避免跨平台的尾数改变节点匹配。
                y += round(float(0.5 * (a - c) / (a - 2 * b + c)), 3)
        # 勾股定理给出剩余范数。新延时可能在格间，用已有 Cholesky 因子求正交分量。
        v = (
            np.linalg.solve(lower[:i, :i], kernel(selected[:i] - origin - y))
            if i
            else np.empty(0)
        )
        r = 1 + ridge - v @ v
        if r < 0.01:
            # 细化后过于靠近已有位置，保留已经过范数筛选的格点。
            y, v, r = float(k), basis[:i, k], residual[k]
        selected[i] = origin + y
        lower[i, :i] = v
        lower[i, i] = np.sqrt(r)
        q = (kernel(grid - y) - v @ basis[:i]) / lower[i, i]
        basis[i] = q
        corr -= np.outer(h @ q, q)
        residual -= q * q
    if not np.isfinite(selected[0]):
        raise ValueError("联合选点的离散场完全相消，无法分配共享位置")
    return np.sort(selected)


def check_paths(nodes):
    """在复制 9 个节点或收集相邻时刻的路径之前核对逐径上限。"""
    if sum(node.delay_s.shape[1] + 16 for node in nodes) > _MAX_PATHS:
        raise ValueError("联合选点工作区超限，请核对逐径列数和端口数")


def propose(nodes, i, slots, kernel, ridge):
    """每个端口独立归一后共同选点。端点只由本帧决定，段内兼顾相邻节点。"""
    check_paths(nodes)
    selected = np.full(slots, np.nan)
    # 以 1:2:1 的能量权重兼顾邻近时刻，在端口间保留各自的复系数。
    paths = [(d, z, 2.0) for d, z in _paths(nodes, i)]
    if not paths:
        return selected
    support = np.unique(np.concatenate([d for d, z, w in paths]))
    if len(support) <= slots:
        selected[: len(support)] = support
        return selected
    if 0 < i < len(nodes[0].delay_s) - 1:
        for j in (i - 1, i + 1):
            paths.extend((d, z, 1.0) for d, z in _paths(nodes, j))
    return _pursuit(paths, kernel, selected, ridge)
