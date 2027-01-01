
# 3GPP TR 38.901 Channel Model

This repository contains a Python-based implementation of the 3GPP TR 38.901 channel model for 5G and beyond.

## Features

- Implements the 3GPP TR 38.901 V19.0.0 standard.
- Supports major scenarios: UMa, UMi, RMa, InH, etc.
- **Hybrid Model**: Combine large-scale parameters (e.g., from UMa) with deterministic small-scale models (e.g., CDL-A) for physically meaningful simulations.
- **Deterministic LSPs**: Option to use median values for large-scale parameters for repeatable testing.
- Flexible and easy-to-use API.
- Included GUI for quick simulations and visualization.

## Installation

1. Clone the repository:
   ```
   git clone <repository_url>
   ```
2. Create a virtual environment:
   ```
   python3 -m venv .venv
   ```
3. Activate the virtual environment:
   ```
   source .venv/bin/activate
   ```
4. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```
5. Install the packages in editable mode:
   ```
   pip install -e ./channel_model_38901
   pip install -e ./mimo_ota_simulator
   ```

## Usage

### GUI

To run a simulation, you can use the provided GUI:

```
python gui.py
```

### Scripting

You can use the `ChannelSimulator` class in your own scripts. Here are a few examples:

**Basic Simulation**

```python
from channel_model_38901.simulator import ChannelSimulator

# Create a simulator instance for UMa scenario
simulator = ChannelSimulator(scenario_name='UMa', center_frequency_hz=3.5e9)

# Run the simulation
results = simulator.run()

# Print the results
print(f"Channel Matrix:\n{results['channel_matrix']}")
print(f"Pathloss: {results['pathloss_db']:.2f} dB")
```

**Hybrid Model Simulation**

Combine the UMa large-scale environment with a deterministic CDL-A cluster model.

```python
from channel_model_38901.simulator import ChannelSimulator

simulator = ChannelSimulator(
    scenario_name='UMa', 
    cluster_model_name='CDL-A',
    center_frequency_hz=3.5e9
)

results = simulator.run()

print(f"Channel Matrix (UMa + CDL-A):\n{results['channel_matrix']}")
```

**Simulation with Median LSPs**

Run a simulation with deterministic large-scale parameters.

```python
from channel_model_38901.simulator import ChannelSimulator

simulator = ChannelSimulator(
    scenario_name='RMa', 
    center_frequency_hz=0.7e9,
    use_median_lsps=True
)

results = simulator.run()

print(f"Channel Matrix (RMa with median LSPs):\n{results['channel_matrix']}")
```

---

## MIMO OTA Synthesis — Method Selection

**坐标变更（P2-212）**　目标信道与暗室合成现已统一为局部列沿 +y、行沿 +z。旧版多列阵列即使朝向为零，重新合成也可能改变结果。需要复现已有工程时请保留原引擎版本和制品。详见[阵列坐标与历史结果](docs/api/mimo_ota_simulator.md#阵列坐标与历史结果)。

`MIMO_OTA_Simulator.run(synthesis_method=...)` supports four methods. Pick using this decision tree:

```
Want strict per-realization PFS (E[A_i·A_j*]=0 without averaging)?
        │
        ├── YES → use 'strict_pfs'  (recommended; avoids output phase calibration)
        │
        └── NO  → mostly running statistical multi-drop validation?
                  │
                  ├── YES → use 'ray' (default)
                  │           ├── add probe_phase_jitter=True for ensemble decorrelation
                  │           └── jitter ↔ phase calibration are mutually exclusive
                  │                 (warning + UI guard in app.py)
                  │
                  └── NO  → consider whether single-snapshot deterministic suffices;
                            'cluster' / 'pinv' are deprecated, not recommended
```

| Method | Status | Use case |
|---|---|---|
| `'strict_pfs'` | ✅ Recommended (Phase 1) | Avoid output phase cal; first-call / low-Doppler precision; works with `phase calibration vector` (superposition, not mutex) |
| `'ray'` | ✅ Default | Statistical multi-drop validation; supports `probe_phase_jitter` for ensemble decorrelation |
| `'cluster'` | ⚠️ Deprecated | rank-1 outer product, structurally cannot represent strict PFS |
| `'pinv'` | ⚠️ Deprecated, F64 broken | Does not produce wideband impulse response |

See `docs/api/mimo_ota_simulator.md` for the full public API and field semantics.

### External CDL Input (Phase 5+)

For external callers (e.g., a ray-tracing pipeline producing custom CDL parameters), use the Pydantic-validated `CustomCDLProfile`:

```python
from mimo_ota_simulator.cdl_schema import CustomCDLProfile
from mimo_ota_simulator.data_models import (
    AntennaArrayConfig, ChamberConfig, TargetChannelConfig,
)
from mimo_ota_simulator.simulator import MIMO_OTA_Simulator

profile = CustomCDLProfile.from_dict({
    'center_frequency_hz': 2.6e9, 'pathloss_db': 88.5,
    'ue_velocity_mps': [4.17, 0.0, 0.0],
    'is_los': True, 'k_factor_db': 10.0,
    'clusters': [
        {'delay_s': 0.0, 'power_linear': 1.0,
         'aoa_deg': 0.0, 'aod_deg': 0.0,
         'as_aoa_deg': 1.0, 'as_aod_deg': 0.5,
         'xpr_db': 7.0,
         'initial_phases_rad': [0, 0.785, 1.57, 3.14]},
    ],
})

config = TargetChannelConfig(input_mode='custom', custom_profile=profile, ...)
result = MIMO_OTA_Simulator().run(chamber, config, synthesis_method='strict_pfs')
```

Full schema + service-side integration contract: see [`doc/MIMO_First_Integration_Spec.md`](doc/MIMO_First_Integration_Spec.md).

### Dual-Polarization (Phase 6+)

Enable `ChamberConfig.dual_polarized=True` and set `AntennaArrayConfig.polarization` to `'V'` or `'H'` for each Tx/Rx antenna. The synthesizer applies TR 38.901 §7.3.2 per-cluster 2×2 polarization mixing using the cluster's `xpr_db` and `initial_phases_rad`. Slant ±45° / arbitrary polarization is Phase 7 (deferred). See `docs/api/mimo_ota_simulator.md` §8 for the behavior matrix.


### MPDB 动态统计 PFS 的随机状态（MPDB-020）

对同一次 `track_frames` 生成的下行双极化入射帧，调用
`mimo_ota_simulator.mpdb_pfs_route.plan_pfs(frames, chamber, transmitters=..., receiver=..., tx_delay_limit_s=..., tx_angle_limit_deg=..., delay_limit_s=..., angle_limit_deg=..., **clock)`。
时间、环境和速度约束与 `plan_timeline` 相同。传入接收参考位置及完整的升序发射口清单。
带 `tx_` 的容差用于同帧跨发射口比较，另一组用于相邻帧的同口匹配。两者均为几何推定，物理身份未验证。

- 相邻帧要求双向唯一近邻，且共同发射口的关联一致。冲突或拆并时保留独立的生灭，单侧新增发射口可沿用其他口确认的轨迹。
  静态停留且频移为零时允许相同的入射射线多重集换序。人为重定时的静态停留要求方向和探头功率分配一致，有原始时间时保留原运动数据。
  每段每口均记录匹配功率、冲突、出现和消失。
- `route.realize(seed)` 按首次出现的帧及分量最小源行分配轨迹号，生成全程唯一的轨迹 × 物理探头初相表。
  复用源帧相位、频移积分、端点残差修正及生灭包络。探头间只平滑转移功率份额，不附加频移。
  端点残差可能使实际频移高于静态几何上限，时钟按包含修正和带边时延变化的峰值估算，并单列限制。
- `playback.blocks(max_rows)` 逐块给出时间、轨迹和未压缩源场。
  `block.coefficients((tx, rx), probe)` 返回该物理探头的逐时刻、逐射线、θ/φ 复系数，时延见
  `block.sample.paths[tx, rx].delay_s`。可按 `block.mappings[tx, rx]` 核对两端源行和簇号，缺侧为 −1。
  `playback.sample(segment_index, port, probe, elapsed_s)` 可直接核对两段交界。加密用 `route.dense().realize(seed)`。
  核对交界不能证明稀疏源帧之间的传播细节。此处只提供数字域参考，不写设备文件。

### MPDB 真实射线的统计 PFS 单帧（MPDB-019）

给下节的 `IncidentTarget` 和双极化 `ChamberConfig`，调用
`mimo_ota_simulator.mpdb_pfs.synthesize_frame(target, chamber, seed=1200)`。
返回的 `method` 为 `mpdb_strict_pfs/1`。此入口只核对单个源帧，不能逐帧播种拼接动态路线。

- 复用标准模型的三维角度权重和独立初相步骤。逐行保留真实来波，不再按标准簇展开 20 条子径。
  水平环或显式探头位置均按方位和仰角联合距离取最多四个候选。两个方向的宽度均取 2° 和平均间距的 2/3 中较大值。
  候选边界等距时按物理探头序号取舍。极点方位无定义，同距离的边界探头一起分摊。对入射场平移指数再归一，避免远离环面的功率消失。
  保留功率不能证明高仰角覆盖。标准模型、标注子径的确定性相位和原有随机流保持原约定。
- 以独立的 PCG64 按分量首次出现次序及物理探头顺序抽取 [0, 2π) 初相。
  同一分量在同一探头下各发射口和两极化共用相位因子。行系数为源场乘功率份额平方根，再乘初相因子；
  不引入接收方向图、实测探头固定相位、校准向量或额外多普勒。
- `coefficients` 按有效源行、物理探头、θ/φ 排列。
  `feed_power` 按发射口、物理探头、θ/φ 汇总各行功率，单次同频复数相加后的瞬时功率另算。
  接线、路径功率补偿、阵列覆盖及现场验收均需独立核对。

### MPDB 接收天线前的统计目标（MPDB-018）

给 `mimo_ota_simulator.mpdb_incident.incident_target` 传入同一次 `track_frames(..., power_basis="incident")` 的一个源帧。调用端先核对下行原件、收发端口和坐标，确认各发射口所选的接收阵元在同一参考位置。每个接收位置分别计算。入射场为 `FADE_L × PHASE × POLAR @ JONES_T`，按全局 θ、φ 排列，已经包含发射方向图与载频传播相位，不使用接收方向图或 H。分组须覆盖非零入射场，包括接收投影为零的射线。

```python
from mimo_ota_simulator.mpdb_incident import incident_target

target = incident_target(frame, transmitters=[0, 1, 2, 3], receiver=0,
                         delay_limit_s=0.30e-9, angle_limit_deg=1.0)
power = target.angular_power
tx_matrix = target.tx_covariance([-50e6, 0, 50e6])
polarization = target.polarization_covariance()
```

- `row_ids` 按有效射线的原始行号升序排列。`tx_index` 为发射口列表中的位置。`direction` 为从接收点指向来波的三维单位向量，`angular_power` 为每行两极化的线性功率。分量、时延和方向各自保留。簇内相消不会删除角功率。`silent_rows` 列出零入射行。
- 如有同源对应依据，可传入 `component_by_row={源行号: 分量号}`，两者均为非负整数，须完整覆盖所选接收位置的全部非零行。每个分量每个发射口至多一行。无表时按每对发射口的时延、到达和出发方向做双向唯一近邻推定。三个归一化距离的平方和不大于 1，角度用单位球弦长，上例的容差仅供此组开发数据。存在类型码时只匹配等码。只合并组内任意两口都有直接对应且没有组外冲突的行。其余单列为 `singletons`。同簇、同序号均不能证明是同一物理射线。
- `component` 按分量最早源行从零编号，仅在本帧内有效。`association` 记录声明或几何推定，`physical_identity` 保留未验证。各口在频偏 f 处分别乘 exp(−j2πfτ)，对同分量的发射向量做复外积，跨分量和极化求和，得到每个频偏的发射协方差。另按发射口累加入射 Jones 向量的复外积，保留极化交叉项。两者均未归一化。跨口关系缺依据时仅代表所选假设下的数字目标。

### MPDB 动态传导分配对照（MPDB-016）

对下文的 `plan_conducted` 结果使用同一个至少覆盖 100 MHz 的时间轴。调用方先核实下行原件、成员、时钟、源帧和端口。以下实验仅用端口 H，不使用探头或外部 ASC 调参。四个输出各自贯穿整条路线，禁止按段或带宽选取最有利结果。产品默认入口保持不变。

|候选编号|每行 24 槽的处理|
|---|---|
|`fixed_members`|MPDB-014 固定成员的跨帧分配。唯一主基线。|
|`split_12_12`|两端各至多 12 组。按各口归一化功率联合聚合临近时延，按端口自己的功率重心与频移延伸组时延。已匹配射线的复值平滑转交，生灭只施加一次。|
|`shared_a`|每段 8 个小区间，共享时延位置，各口独立拟合复系数。等式约束保留载频复数和。连续矩形频带 20 和 100 MHz 分别占 35% 和 65%，正则项 0.001。|
|`guarded_d`|只读取 A 的位置和系数。相邻行中占比约 1% 以上的强径在 3 ns 内换序时，保留强径，并将让位的弱槽合入最近保留槽。每口每行累计让位功率不超过原抽头功率的 0.5%。不改动横跨源帧边界的两行。|

```python
from mimo_ota_simulator.mpdb_candidates import iter_trials
from mimo_ota_simulator.mpdb_trial_metrics import compare_trial

previous = None
for part in iter_trials(model, block_rows=32):
    # write_and_read 是调用方的文件适配器。输出 17 位有效数字，读回原始列顺序。
    actual = write_and_read(part.first_row, part.ports, part.rows)
    report = compare_trial(part, actual, previous=previous)
    print(part.index, report["candidates"]["shared_a"]["bands"][100_000_000])
    previous = part
```

- `mpdb-conducted-trials/1` 按源区段返回 `rows[候选编号]`，各轴为端口、输出行、设备槽及三列（时延 ns、实部、虚部）。`times_s` 是全局时间，`first_row` 和区段从零计。两端锚点 `anchors` 仅用于同一时刻的连续性核对。每次只需保留前后两段。D 需要在整段内处理冲突，单段四张输出表和参考数组合计超过 256 MiB 时拒绝，时延提议网格跨度最多 1,000,000 ns。分块参数控制逐射线计算，不改变采样率。
- `reference` 保存未压缩端口频响。两个带宽各取含端点的 41 点，顺序为 20、100 MHz。指定 `dense=True, spectrum_only=True` 可按双倍更新率重新分配并仅计算 −50、0、+50 MHz 三个频偏的参考，供后续谱检查使用。三频点不能代替双带宽评价。
- `compare_trial` 核对本次写出值与回读数组逐值相同。文件头、文件摘要和真实端口顺序须由调用方独立读取与核实。各口每段用整带误差能量除以参考能量，目标 ≤−20 dB。参考非零且误差为零时线性值 0，分贝值留空。逐点按本行平均参考能量归一，线性差在 ±10⁻¹² 内算持平。分别给出相对固定和 12+12 的改善、持平、退化、无参考点数。D 另列与 A 的差异。端口相位最近秩 P95 目标 ≤5°，低于当点最强口 30 dB 的参考口排除。交界同一时刻相对差目标 ≤10⁻⁸。
- 零功率参考不能计算比值。整行静默时，额外输出单列并标记超差。无适用参考时返回 `unverified`。抽头按实际非零复数计，零幅单列。相邻行同序时延移动超过 10 ns 的槽位，其两端功率合计超过全部两端功率的 10% 时记为风险，按右端行号去重，包含跨段间隔。此项和重复时延零幅交接都需要设备复核。指标仅作研发分析，不授予正式测试资格。

### MPDB 动态传导的槽位预算（MPDB-014）

用下节的逐射线参考 `model` 调用 `mimo_ota_simulator.tap_budget.plan_slot_budgets(model, budgets=(24,))`。返回以预算为键的计划。动态传导的离线研发预算为 1 至 24 个槽位。单帧研究入口 `compare_tap_budgets` 保留原有拆分策略和预算范围。

- 写文件前先检查每段、每个端口对和两侧的源组数。任一侧超过预算就报出帧号、端口和所需组数，整批停止。零复系数的簇也可能含非零射线，不能在规划时提前丢弃。
- 优先保留同一簇轨迹。剩余位置足够时让生灭分量各占一个位置。仅当两端并集超过预算时，按需要的最少对数共用位置。选择使新增加权时延平方误差之和最小的配对。每对代价为两侧组功率乘积除以功率和，再乘两侧功率重心时延差的平方。保留复系数相干和。这个目标仅用于安排交接，带内误差和实际强径换槽仍要独立比较。
- `plan.blocks(64)` 逐块返回 `source` 和按端口对索引的 `taps`。每个端口的 `usage` 区分固定列宽 `device_slots`、逐行非零数 `used_taps` 与逐行零幅数 `zero_slots`。后两项之和等于列宽。空端口、相消和预留位置计入零幅。需要比较其他输出时可用 `mpdb_slots.slot_usage` 按实际系数核对。
- 行内按时延升序排列，等时延按轨迹编号消除歧义。`left_groups` 和 `right_groups` 分别给出槽位对应的两侧簇轨迹号，−1 表示该侧没有贡献。相同槽位不代表相同物理射线。`columns_ns()` 每槽返回时延（ns）、实部和虚部三列。通过 `plan.sample(k, port, elapsed_s)` 核对端点，`plan.dense()` 复用相同配对加倍采样。设备如何处理换槽和重复时延仍需现场复核。

### MPDB 动态传导的未压缩参考和固定分组（MPDB-013）

先核对原件、成员表摘要、端口和逐链路行序。输入取接收端复系数 H，或用 `conducted_ray_patterns.project_rays` 从同源极化矩阵、传播幅相和两端天线重新投影一次。投影后新增的非零射线也必须有成员。按下文调用 `track_frames(..., power_basis="h")`。

```python
from mimo_ota_simulator.mpdb_conducted import plan_conducted, fixed_groups, responses

model = plan_conducted(frames, delay_limit_s=20e-9, angle_limit_deg=10, **clock)
for block in model.timeline.blocks(64):
    k = block.segment_index
    t = block.times_s - model.timeline.segments[k].start_s
    for port, paths in block.paths.items():
        reference = responses(paths.coefficients[..., 0], paths.delay_s, offsets_hz)
        groups = fixed_groups(paths, model.members[k][port], t)
        baseline = responses(groups.coefficients, groups.delay_s, offsets_hz)
```

- `clock` 用下节的时间和运动参数。逐射线重算时钟。不会因同簇射线的频移或复系数相消而低估更新率。两端匹配沿用下文的几何判据，未匹配射线各自生灭。静态停留允许完全相同的重复射线换序。轨迹号取首次出现的源行号，仅用于计算追踪。每段每口的 `members` 保存两端源行号和簇轨迹号，缺侧记为 −1。没有推断跨口物理身份。
- 基线沿用同一批动态射线。组内相干求和，时延取当时的功率重心。匹配射线换组时以三次平滑权重在原组与新组间分别划分复系数和功率。单侧分量只施加一次生灭包络。这个中间结果保留所有组，未套用设备预算，不可直接当作设备文件。
- 将各端口的频响按同一次序堆在首轴，调用 `mpdb_conducted.port_phase_errors(reference, candidate)`。按端口对字典序返回每个时频点的绝对相对相位误差（度）。参考功率为零或比该点最强口低 30 dB 以上的口不参与，含它的对记 NaN 并单列排除数。恰好低 30 dB 仍参与，有效参考对应的候选为零计 180°。这是传导端口关系，未涉及实物探头相位。

### MPDB 共用采样时钟（MPDB-010）

`mimo_ota_simulator.mpdb_clock.plan_timeline` 接收下节的跟踪结果。调用方负责核实原件、帧号、物理时钟来源及坐标适用性。传入同一顺序的 `frame_ids` 和从零开始的 `times_s`，另外指定载频与分析带宽（Hz）。可传各源帧同一个参考接收阵元的三维全局位置 `positions_m`（米）。

| clock | 散射及运动依据 | 频移处理 |
|---|---|---|
| `source` | 已核对源秒值和源频移 | 保留源频移。停车时仍可能有移动散射，不允许指定速度覆盖 |
| `operator_constant_speed` | 明确选择 `environment="static"`，发射端和环境静止、接收阵列平移。每段位移非零且与时间和 `speed_m_s` 相符 | 每段两端沿本段速度，按载频除以光速、乘速度与逐射线来波单位向量的点积，再按原成员和功率依据归并 |
| `operator_segment_durations` | 明确静态环境且有位置 | 按各段位移和时长重算。停留段投影为零，若两端轨迹、时延或复响应不一致，提示核查静态假设 |
| `operator_segment_durations` | 缺少位置、散射未知 `unknown` 或存在移动散射 `moving_scatterers` | 只作预览，保留源频移，不从指定时长推断多普勒缩放 |

每段保存端口、起止帧、速度、频移依据及峰值。频移峰值含相位残差平滑产生的修正，按二次函数的两端和段内极值计算。另给出静态单径的速度上限对应频移，簇相位变化超过它时列入 `limitations`，不裁剪信号。再计入带边时延变化的影响。研发采样下限取带边峰值的四倍、最短段时长的四倍倒数和可选 `minimum_rate_hz` 的最大值。行数向上取整，实际更新率为行数除以总时长。

取整后复核实际更新率，并按写出的秒值核对每段至少四行，必要时补行。`timeline.row_ranges()` 逐段给出段号、首行和不含的末行，可预先核算文件大小。`timeline.blocks(max_rows)` 用相同行号返回半开时间区间 [0, T) 的均匀采样。每块最多覆盖一个源帧区段，端口内各列的轨迹号取该段的 `links[port].tracks`。通过 `timeline.dense()` 在相同区间以两倍更新率复算带外能量。上述行数、频移和更新率属于离线计算，未代表设备容量、输出谱或实景保真度已经验证。

### MPDB 两帧交接和全程复核（MPDB-009）

将下节同一次 `track_frames` 调用的相邻两帧传给 `mpdb_evolution.connect_frames(left, right, duration_s=...)`，或用 `mpdb_evolution.iter_evolution(frames, times_s)` 顺序取出全程各段。两个入口均在 `mimo_ota_simulator` 包内。应消费到末尾以核对帧数。对每段每端口调用 `segment.links[tx, rx].sample(elapsed_s)`，传严格升序的段内秒数，可包含两端。数组列由本段 `tracks` 标识，源帧簇号、轨迹号和设备抽头槽号分别使用。

- 以源帧的 H 或接收天线前的 θ、φ 分量为复数锚点。已含载频相位，时变时延只对频偏再施加相位。先积分线性频移，再用三次函数平滑分配终点的最短相角残差，正好半周时取正。输出 `doppler_hz` 包含修正对相位导数的贡献。保留 `residual_rad`，仅 `phase_observed` 为真时两端相角可比较。整周数仍依赖输入频移和时间假设。
- 轨迹持续时在两端间线性改变时延。单侧出现时暂用该侧的时延和频移。新生分量从终点反推，消失分量从起点正推。以归一化时间 u 的平滑函数 s = 3u² − 2u³ 构造 cos²(πs/2)、sin²(πs/2) 两个功率权重。系数已含生灭包络，不能再乘一次。各端口独立保持源复系数，全程不需要实物探头相位。
- `compare_ray_tracks` 只在两端都有功率且簇匹配不足时计算。按时延差、三维到达和出发方向的弦长差分别除以给定尺度，取联合欧氏距离不超过 1 的互为唯一最近邻。两端都有类型列时仅同码配对，不对类型 10 去重或猜测成因。输出源行对和匹配功率升降，不据此改写轨迹或波形。匹配功率与数值连续性都不能证明快照间实际传播已验证。

### 已有簇成员表的多端口离线对照（P1-83）

对每个有成员依据的阵元对调用 `mimo_ota_simulator.joint_cluster_response.reduce_link`，按相同的成员编号归并，同时保留本链路的复系数、时延和角度统计。输入时延为秒、多普勒为 Hz、方位角和天顶角为度。对无成员依据的帧或端口保留缺失。阵元对使用自身接收复系数的功率作权重；OTA 入射场需另外计算。

对已有逐帧簇表可运行下列命令。两个容差由调用方选择，用于推定几何关联。输出包含输入校验值、各帧轨迹编号、消失的轨迹和未匹配功率占比；它不能证明物理射线身份。

```sh
python -m mimo_ota_simulator.joint_trajectory clusters_joint_tx0rx0.csv --delay-limit-ns 20 --angle-limit-deg 10
```

**逐端口跟踪 MPDB 成员（MPDB-008）**　CSV 命令和输出格式保持兼容。边界比较已修正浮点舍入导致的误判。调用方先核对下行原件、成员表摘要、端口清单和各帧源行顺序，再按帧传入同一批数据。

```python
from mimo_ota_simulator.mpdb_tracks import track_frames

for frame in track_frames(
    frames, ports=ports, grouping="reference_members",
    delay_limit_s=20e-9, angle_limit_deg=10, power_basis="h",
):
    for port, link in frame.links.items():
        if link.events is not None:
            print(frame.frame_id, port, link.events["matched_floor"])
```

- `ports` 枚举预期的 (发射口, 接收口) 对。`frames` 依次给出 (连续源帧号, 端口对到射线列的映射)。每链路提供全表唯一的 `row_ids`、本帧 `labels`、接收复系数 `h`、`delay` 秒、`doppler` Hz 和全局角度 `aoa, zoa, aod, zod`（度）。可附 `channel_type` 和接收天线前 `incident` 两列复数（θ、φ）。已知空链路传空列。
- 旧成员表只给非零 H 编号。按原行序还原，未覆盖的位置填 −1。以 `h` 或 `incident` 为功率依据，各簇用逐射线功率和统计，另存复数和。选定依据下有功率却缺成员则拒绝。H 路径的 `support.unassigned_incident` 列出需另分组的入射行，缺入射场时为 None。
- `grouping` 区分同源参考表 `reference_members`、指定表 `supplied_members` 和仅共享时延边界的 `delay_bins`。对照编号最小的端口对，按时延、三维到达夹角和出发夹角分别查最近参考簇。超限、缺参考、并列或各维不一致和明确冲突分开列。即使三维均支持该编号，物理身份仍未核验。
- `tracks` 按端口独立分配，只继承互为唯一最近邻的轨迹。时延与接收方位角容差沿用上例，属于分析假设。首帧没有事件。此后 `events` 列持续、新生、消失的轨迹号。两端各列未匹配的簇号与功率，有候选却未配对的歧义是其中的子集。任一端无功率则比例未定义，双侧匹配比例的较小值低于 90% 或缺失时提示加密。

RT-IMT-2030 的成员表示例仅覆盖第 0 帧的 TX0～3 至 RX0。以八路传导基线的相同 101 个频点（±50 MHz）逐链路对比 MPDB，四条链路各 24 簇，宽带归一化均方误差分别为 −24.19、−24.26、−23.44、−24.09 dB。38 帧参考阵元簇表可单独用于跟踪，以示例容差得到 291 次关联。其余帧的逐射线成员关系、RX1 的成员关系以及真机播放均未由本样本验证。

### RT-IMT-2030 四发下行源帧探头 ASC（P1-84）

```sh
python -m mimo_ota_simulator.imt_probe_bundle RT聚簇样本_2_MPDB.zip examples/imt_16probe_geometry.json 新输出目录 --source-rate-hz 1
```

针对这批 2.565 GHz、四发的单频数据，以 RX0 所在位置为参考，取发射 +45° 的 Jones 向量和传播极化矩阵计算接收天线之前的电场。示例为理想水平圆环，16 探头各有 theta、phi 两个馈电口；四个发射端口分别输出 32 个文件。以指定源帧更新率每帧写一行，无帧间多普勒重采样；请保留源帧时间依据。通过按入射功率对按时延排序的路径分组压缩至最多 24 个时延抽头。此法独立于上游簇成员，不声明跨帧簇身份。

坐标以米计，相对测试区中心。各探头的方位角和天顶角以度计，双极化使用球坐标基。所有链路共用相位参考；探头按理想平面波建模，未施加实测校准。程序在拟合点求解复权重，在独立位置读取最终 ASC 重建三分量电场，对中心频率和 ±50 MHz 给出逐帧误差。场误差为各验证位置的误差能量除以目标场能量，功率比为重建场能量除以目标场能量。没有设定合格阈值。仿真区域是示例的水平面，工程构建、设备许可、垂直方向空间覆盖和真机验收另行核验。
