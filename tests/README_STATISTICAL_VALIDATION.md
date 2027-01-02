# TR 38.901 Statistical Validation Tests

## Overview

This test suite validates that the channel model implementation conforms to the statistical distributions defined in 3GPP TR 38.901 specification.

## Test Tiers

### Quick Tests (50 samples, ~10 seconds)
```bash
pytest tests/test_lsp_statistics.py -m quick
```
- **Purpose**: Fast smoke test to catch gross errors
- **Tolerance**: Relaxed (mean ±0.5, std ±0.3)
- **Use case**: After code changes, before commit

### 标准验证（阴影衰落 4,000 次，其他参数 500 次）
```bash
pytest tests/test_lsp_statistics.py tests/test_lsp_correlation.py -m standard
```
- **Purpose**: Reasonable confidence validation
- 见下方的标准档误差限制。
- **Use case**: Before merging PR

### Comprehensive Tests (1000 samples, ~5 minutes)
```bash
pytest tests/test_lsp_statistics.py -m comprehensive
```
- **Purpose**: High confidence validation
- **Tolerance**: Strict (mean ±0.2, std ±0.15)
- **Use case**: Release validation, nightly CI

## What is Tested

### Large-Scale Parameters (LSPs)
- **DS** (Delay Spread): log10 domain mean and std
- **ASD** (Departure Azimuth Spread): log10 domain mean and std
- **ASA** (Arrival Azimuth Spread): log10 domain mean and std
- **ZSA** (Arrival Zenith Spread): log10 domain mean and std
- **SF** (Shadow Fading): dB domain mean and std
- **K** (K-factor): log10(K_linear) domain mean and std

### Statistical Tests
1. 比较样本均值与目标均值的绝对误差。
2. 比较样本标准差与目标标准差的绝对误差。
3. **Distribution shape**: Kolmogorov-Smirnov test for normality
4. 核对 UMa 联合采样维度的互相关矩阵，并从最终信道的接收功率验证实际相关性。

## Scenarios Tested

### Currently Implemented
- UMa LOS (Urban Macro, Line-of-Sight)
- UMa NLOS (Urban Macro, Non-Line-of-Sight)

### Planned
- UMi-StreetCanyon LOS/NLOS
- RMa LOS/NLOS (Rural Macro)
- InH-Office LOS/NLOS (Indoor Hotspot)
- SMa LOS/NLOS (Suburban Macro)
- InF LOS/NLOS (Indoor Factory)

## 抽样与标准档判据

从 `ChannelSimulator.run` 重新生成样本，按视距和非视距各固定种子 42。每组在本次测试中复用，不再读取或更新磁盘里的旧样本。换模型后，旧缓存会掩盖实际变化。

- 标准档普通参数仍取前 500 个样本，均值和标准差的绝对误差分别须小于 0.3 和 0.2。
- 阴影衰落的目标均值为 0 dB，视距和非视距的目标标准差分别为 4 dB、6 dB。均值误差须小于 0.4 dB，标准差误差分别须小于 0.4 dB、0.5 dB。
- 按独立样本估算，非视距 500 次抽样的均值标准误约 0.268 dB。使 4 个标准误不超过 0.4 dB 至少需要 3,600 次。按 500 的整批向上取整，标准档两种条件下的阴影衰落各使用固定的 4,000 次抽样，包含前 500 次。样本量是本项目的测试选择。
- 视距分布检验仍要求 p 值大于 0.01。阴影衰落沿用这批 4,000 个样本，时延扩展取前 500 个。视距汇总也逐项列出实际样本数，保留原有 0.3、0.2 的误差限和 80% 的通过率要求。各参数独立测试仍须通过。
- 快速档 50 次不检验阴影衰落。完整档保持 1,000 次及原有的严格门限。

## 大尺度参数与接收功率

依据仓库所用 [TR 38.901 V19.0.0](../doc/38901-j00.pdf) 表 7.4.1-1 和表 7.5-6 第 1 部分。按表 7.5-6 注 2，正的 SF 表示接收功率增大。UMa 将它转换为附加损耗 `shadow_fade_db = -SF`，保持原有输出约定。相关性测试从最终矩阵与归一化矩阵的幅度比扣除路径损耗影响，独立核对表中的接收功率增量。

P2-214 修正了 UMa 视距和非视距的相关系数。旧矩阵含负特征值，修正特征值时还会改变边缘方差。新矩阵可直接分解。同一种子下重新生成的随机结果会变化。历史结果需用其配套版本重现。视距种子 101 的 2×2 回归基准已按原配置更新，其他场景和单独生成的离开天顶角扩展不在这次校正范围。

## Implementation Details

### K-factor Conversion
TR 38.901 defines `mu_log10_K` in dB units:
- `mu_log10_K = 9.0` means K_dB = 9.0 dB
- K_linear = 10^(K_dB/10) = 10^0.9 ≈ 7.94
- log10(K_linear) = 0.9 (this is what we test)

### File Structure
```
tests/
├── statistical_utils.py       # Reusable statistical functions
├── test_lsp_statistics.py     # Main LSP validation tests
├── test_lsp_correlation.py    # 相关系数与实际接收功率检查
└── README_STATISTICAL_VALIDATION.md  # This file
```

## Adding New Scenarios

1. Add expected parameters to `statistical_utils.get_expected_lsp_params()`
2. Create pytest fixtures in `test_lsp_statistics.py`
3. Add parametrized tests for the new scenario

## References

- 3GPP TR 38.901 V19.0.0: "Study on channel model for frequencies from 0.5 to 100 GHz"
- Table 7.5-6: Large-scale parameters for various scenarios
