# MPDB 阶段数据接口 v1

算法作者可在离线环境中生成和校验批量决策。入口是 `mimo_ota_simulator.mpdb_plugins`，使用 Python 3.10 及以上和 NumPy。安装本项目的 wheel 或从仓库根目录导入即可。接口不加载工作台、设备驱动或算法包。当前产品的内置算法、默认选择与现场权限均保持原状。

| 阶段 | 动态传导 `conducted_dynamic` | 统计 PFS `ota_pfs` |
|---|---|---|
| `cluster/1` 聚簇 | 预留 | 预留 |
| `track/1` 跟踪 | 预留 | 预留 |
| `taps/1` 组交接 | 受信策略与批量决策 | 预留 |
| `pfs_weights/1` 权重 | 不适用 | 受信策略与批量决策 |
| `evolve/1` 逐径演进 | 预留 | 预留 |

`STAGE_CONTRACTS` 给出阶段版本，`PROFILES` 给出方案位置，`ENABLED` 仅列出可交换数据的两种组合。预留位置继续由宿主管理。未知版本、越界模式、额外字段、复数或对象数组均拒绝。协议及数组字典见 [contracts.py](../mimo_ota_simulator/mpdb_plugins/contracts.py)，可调用 `fields("taps/1", response=True)` 查看指定方向的名称、类型、单位和形状。

## 最小例子

只演示数据往返。示例任务号和摘要仅为占位，宿主实际应生成独立的随机任务号，登记输入摘要，按已确认的来源和原始行序生成请求。两种小例与异常注入见[接口测试](../tests/test_mpdb_plugin_contracts.py)。

```python
import numpy as np
from mimo_ota_simulator.mpdb_plugins import (
    make_request, make_response, read_request, read_response, validate_sequence,
)

request = make_request(
    profile="ota_pfs", stage="pfs_weights/1", array_type="custom",
    task_id="01"*16, input_sha256="ab"*32,
    sequence=0, start=0, stop=1, total=1,
    arrays={
        "row_keys": np.array([42], dtype="<i8"),
        "direction": np.array([[1, 0, 0]], dtype="<f8"),
        "probe_direction": np.array([[1, 0, 0], [0, 1, 0]], dtype="<f8"),
    },
)
a = read_request(request).arrays
reply = make_response(request, {
    "row_keys": a["row_keys"],
    "power_share": np.array([[1, 0]], dtype="<f8"),
})
assert validate_sequence([(request, reply)]) == 1
assert read_response(request, reply).arrays["power_share"][0, 0] == 1
```

## 传导组交接

按段和发射、接收端口提交 B 条记录。每条记录中的非负组号局限于当前交接，宿主保留它与源行、跟踪和设备槽号的关系。每侧的下标区间为 `[offsets[i], offsets[i+1])`，偏移从 0 到该侧总行数，允许连续相等。所有偏移、标识及计数均使用小端 int64，其余数值均为小端 float64。输入的 `array_type` 为 null。

| 数组 | 形状与含义 |
|---|---|
| `port_keys`, `tap_limit` | [B,3] 的段号、发射口、接收口组合全程唯一。[B] 的预算 K 在 1 至 24 之间 |
| `left_offsets`, `right_offsets` | 各 [B+1]。每侧组数不得超过本条 K |
| `left_group_id`, `left_amplitude`, `left_delay_s` | 左侧等长一维数组，依次为组号、非负线性幅度、非负秒数。右侧使用 `right_` 前缀 |
| 返回 `pair_offsets`, `pairs` | [B+1] 与 [N,2]。左右组号按原端口记录分区，每条记录交接数 ≤K |

两端都在的组按原号配对。其余每个输入组在所属一侧恰好出现一次，可用 −1 表示缺一侧。双缺侧非法。零幅组仍有身份。两侧都为空的静默记录返回空区间。预留、空槽补齐、相同时延排序与切换仍由宿主完成。

### 传导的受信调用

本节的预算规划、内置策略和渲染需要完整的 ChannelEgine 源码环境。单独安装 wheel 可使用阶段协议、`mpdb_plugins.taps.iter_groups` 和批量交换，无需宿主或设备。

在已有的动态传导模型 `model` 上，调用方可显式传入[受信交接策略](../mimo_ota_simulator/mpdb_slots.py)。该接口只接收已由宿主选定的可调用对象，不加载用户代码或路径。已有调用不传策略时继续直接使用原加权决策。

```python
from mimo_ota_simulator.tap_budget import plan_slot_budgets
from mimo_ota_simulator.mpdb_slots import weighted, delay_only

plans = plan_slot_budgets(model, budgets=(24,), taps=weighted, tap_batch_size=128)
first = next(plans[24].blocks(128))
```

- `weighted` 经阶段数据接口复用原有幅度加权时延代价。`delay_only` 仅用于鉴别，在决策时取等幅，宿主仍按真实传播量合成。两槽示例见[端到端测试](../tests/test_mpdb_plugin_taps.py)。两种方案不改变参考射线、时间、跟踪、成员、设备槽号排序或写出规则。
- 每档预算独立请求，按最小预算先检查，结果按调用方指定的预算顺序返回。每条记录以从零开始的段序号、原发射和接收端口编号定位。批次大小为 1 至 8192 条，默认 1024。每次任务重新分配请求编号。输入摘要覆盖按序的记录键、预算、两侧组数和各组编号、实际幅度、时延，与分块方式无关。
- 受信策略接受 `Packet` 并返回同一请求对应的 `Packet`。[宿主适配器](../mimo_ota_simulator/mpdb_plugins/taps.py)逐块校验后按共同组、交接组、左单侧、右单侧归序，同类按有效组号升序。改变回包行序不会改变预留时延。复用别的任务或端口的回包、漏组、重复、拆散共同组、超预算或缺少回包均停止规划，不切回其他算法。设备上限、实际非零数和零幅数可由 `first.taps[port].usage` 核对。预留的时延另见各段对应端口的 `reserved`。

## 统计 PFS 功率份额

`array_type` 沿用 ring、multi-ring、custom。宿主为有效入射场行生成全任务唯一的非负 int64 行键 `row_keys[R]`，同时保留源帧、链路和原始行的对应关系。输入 `direction[R,3]`、`probe_direction[P,3]` 为全局直角坐标下的来波及物理探头方向，向量长度与 1 的绝对偏差不超过 1e-12。探头按登记顺序排列。

返回原行键及实数线性功率份额 `power_share[R,P]`。不得换序、出现负值或非有限数。每行和与 1 的绝对偏差不得超过 1e-12，不自动重归一。静默行恢复、帧间插值、开方、数字随机初相、极化关联及路径功率补偿由宿主处理。协议无实物探头相位字段。

在完整引擎的 `synthesize_frame` 或 `plan_pfs` 上用 `weights=` 传入受信的 `Packet → Packet` 策略。默认仍用旧版高斯映射。每个有有效行的源帧对应一个独立任务，`weight_batch_size` 默认为 2048 行。源行号由宿主提供，不能自行重排。按帧校验全部回包后才进入路线。静默帧不发请求。

```python
from mimo_ota_simulator.mpdb_pfs import gaussian, synthesize_frame
from mimo_ota_simulator.mpdb_plugins.weights import two_nearest

original = synthesize_frame(target, chamber, seed=1200, weights=gaussian(chamber))
example = synthesize_frame(target, chamber, seed=1200, weights=two_nearest)
```

`gaussian(chamber)` 只绑定原始探头角度和布局，逐块核对几何，沿用四候选和极点并列规则。独立 SDK 的 `weight_input` 只读方向和行键，`two_nearest` 用球面夹角反比分配。夹角不超过 1e-12 弧度视为重合，第二近边界在该容差内并列时按物理探头登记顺序取满两点。水平 16 探头、8° 单径应见探头 0、1 分得约 64.44% 和 35.56%。此例只检验策略生效。两者均由宿主保留入射场、数字初相与传播关系。算法版本需由上层另记，`mpdb_strict_pfs/1` 仅表示统计 PFS 方法，不能单独证明选了哪个策略。

## 接收与复核

1. 每条 `Packet` 包含 UTF-8 控制 JSON 字节串和以数组名称索引的原始字节串。先限制控制区不超过 16 KiB，调用 `buffer_lengths(control)` 核算请求或 `buffer_lengths(control, request=原请求)` 核算回包。只按返回的名称和长度读取，拒绝缺件、多件或尾随数据。每条消息的数值区合计不超过 16 MiB。每块 1 至 65,536 条，总数不超过 1,048,576，探头 1 至 256 个。这些是 v1 数据交换配额。PFS 提交时会预查回包字节数 `8 × R × (P + 1)`，包含全部份额及原行键。超出单块配额可拆小再提交。
2. 控制区包括 `protocol=mpdb-stage/1`、阶段、模式、阵列类型、32 位小写十六进制任务号、64 位小写十六进制输入摘要、从零开始的序号、半开区间、总数和空状态摘要。每个数组声明 dtype、shape、unit、nbytes、sha256。连续小端 C 序原始字节参与摘要。回包原样关联请求，附请求控制区原文的 SHA-256 和输出状态。两处决策均无私有状态，输入及输出状态均取空字节串的 SHA-256。
3. 宿主保留原请求。用 `read_response` 独立复核每个回包，并在采用结果前对按序的请求和回包调用 `validate_sequence`。检查完整覆盖、无重叠、同一来源摘要、同一几何和全局键唯一。错误抛出 ValueError。数组视图只读。缩小块不能改变结果，宿主仍须比对原始输入与不同分块的算法决策。
4. 校验范围限于协议和数值约束。它不签发执行权限，也不能据此认定算法质量、来源可信、真实接线或现场结果合格。
