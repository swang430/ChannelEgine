# MPDB 阶段数据接口 v1

算法作者可在离线环境中生成和校验批量决策。入口是 `mimo_ota_simulator.mpdb_plugins`，使用 Python 3.10 及以上和 NumPy。安装本项目的 wheel 或从仓库根目录导入即可。接口不加载工作台、设备驱动或算法包。当前产品的内置算法、默认选择与现场权限均保持原状。

| 阶段 | 动态传导 `conducted_dynamic` | 统计 PFS `ota_pfs` |
|---|---|---|
| `cluster/1` 聚簇 | 端口复响应 H | 双极化入射场 E |
| `track/1` 跟踪 | 逐端口 H 轨迹 | 逐端口 E 提议，跨发射口联合复核 |
| `taps/1` 组交接 | 受信策略与批量决策 | 预留 |
| `pfs_weights/1` 权重 | 不适用 | 受信策略与批量决策 |
| `evolve/1` 逐径演进 | 预留 | 预留 |

`STAGE_CONTRACTS` 给出阶段版本，`PROFILES` 给出方案位置，`ENABLED` 只列出引擎已开放的数据交换组合。平台的方案批准与可运行范围单独核验。预留位置继续由宿主管理。未知版本、越界模式、额外字段、复数或对象数组均拒绝。协议及数组字典见 [contracts.py](../mimo_ota_simulator/mpdb_plugins/contracts.py)，可调用 `fields("taps/1", response=True)` 查看指定方向的名称、类型、单位和形状。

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

## 逐帧聚簇

`cluster/1` 的输入是一帧的全部链路，一次请求不能跨帧或拆帧。算法只指定局部成员。原始行号、几何、复系数、跨帧身份、参考与分组来源均由宿主保管。宿主负责先核对原件和成员表同源。传导用天线后的 H，统计 PFS 用接收天线前的 E。只传非相干线性功率。两个极化有任一非零即为有效入射行，与 H 是否为零无关。

| 数组 | 形状及约束 |
|---|---|
| `port_keys`、`row_offsets` | [B,3] 按帧、发、收端口定位链路。[B+1] 为源行边界，空链路也有记录。B 和全帧原行数 R 分别不超过 65,536 |
| `source_kind`、`group_limit` | 各 [B]，一帧一致。来源 0、1、2、3 依次为未分组源行、同源参考、同源外部成员和明确选择的时延分组。上限是每链路非空组数，取 1 到 24 |
| `source_rows`、`channel_type`、`source_group` | 各 [R]，原件全表中唯一的行号、原类型和原簇号。类型列缺失记 −1，保留类型 10 及其他未知码。原簇号 −1 表示原来未分组 |
| `delay_s`、`arrival_deg`、`departure_deg`、`power` | [R] 秒、[R,2] 入射与出射全局方向（方位角 0 至小于 360°、天顶角 0 至 180°）、[R] 非负线性功率。数组不含暗室信息 |
| 返回 `source_rows`、`local_group` | 各 [R]，源行顺序逐一相同。有效行分配 0 至 23 的本地簇号，允许不连续。且仅静默行取 −1。相同号码跨链路或跨帧不代表同一物理分量 |

宿主调用示例使用已有的 `frames`、`ports` 和同源成员。省略 `cluster` 时原处理路径保持不变。开发者包中的 [cluster.py](../mimo_ota_simulator/mpdb_plugins/cluster.py) 可独立读取请求及构造决策。

```python
from mimo_ota_simulator.mpdb_tracks import track_frames
from mimo_ota_simulator.mpdb_plugins.cluster import retain_groups

output = track_frames(frames, ports=ports, grouping="reference_members",
                      power_basis="h", delay_limit_s=20e-9, angle_limit_deg=10,
                      cluster=retain_groups, cluster_limit=24)
```

- `retain_groups` 保留每条链路原有的有效成员分区。0 至 23 以内的有效原号不变，更大的原号按升序依次使用该链路空闲的小号，组数超限时拒绝。缺少有效行的原成员时拒绝，不隐式换算法。未分组数据使用 `grouping="source_rows"`，不传 `labels`，显式选定算法，例如 `delay_groups`。该策略用全帧有效时延的等宽区间，切换组数会改变分组。
- 每条链路的 `rays` 保留源行号和新标签，`support["membership"]` 保存原标签、有效和静默行、功率依据、上限、输入和决策摘要。`reference_coverage` 只表示该链路的有效行是否都有同源表成员。无表、按时延分组或整条链路静默均记未验证。跨口几何证据只核对原成员表或原先共用的时延区间。未分组时，仅将非参考端口的有效行列为缺少跨口分组参考，策略返回的本地簇号不参与这项比较。同号簇和几何相符都不能确认物理身份。

## 相邻帧的射线跟踪

`plan_conducted` 和 `plan_pfs` 的可选参数 `track` 接受 [track.py](../mimo_ota_simulator/mpdb_plugins/track.py) 的策略。未指定时保持原行为。每次 `track/1` 请求是一个区段内的一条完整链路，含两帧共 R 条有效行，R 可为零，最多 65,536。阶段先于逐行采样，不因渲染分块重启。每次使用独立请求号，长期状态由宿主通过数值列显式传递。

| 输入数组 | 含义 |
|---|---|
| `port_keys` | [1,3] 为左帧号、发射口和接收口 |
| `right_frame`、`left_count`、`duration_s`、`stationary` | 各 [1]。右帧号为左侧加一。前 N 条属于左帧，其余属于右帧。区段时长为正秒数。1 表示静态环境且两端位置相同，0 表示其他情况 |
| `source_rows`、`local_group`、`channel_type` | 各 [R]，按各端原件有效行顺序。簇号仅限该帧该链路。只有两侧都有类型列时才按原码核对，否则统一为 −1 |
| `component`、`previous_track` | 各 [R]。传导分量键使用原行号，PFS 为本帧内独立核对的跨发射口分量号。左侧携带已有长期号，首次由宿主初始化。右侧长期号尚未分配，用 −1 |
| `power`、`delay_s`、`doppler_hz` | 各 [R]。按 H 或双极化 E 得到的非相干线性功率、时延和该段时钟下的频移。不给探头初相或接线 |
| `geometry`、`delay_origin_s`、`delay_limit_s`、`angle_limit_deg` | [R,7] 和三个 [1]。首列为减去共同起点后除以时延容差的时延。后两组三维列依次为来向和去向单位向量除以角度容差对应的单位球弦长 |
| `suggested_peer`、`ambiguous` | 各 [R]。原双向唯一近邻或静止多重集核对的建议对端源行，缺侧为 −1。有容差内候选但未获唯一互配的行记 1，其他为 0 |

输出的 `source_rows` 必须原序返回。`peer_rows`、`status`、`confidence` 各 [R]。匹配时两侧互填对端原行号，不得同侧、重复、跨类型或超过联合几何距离 1（数值余量 1e−12）。双方置信度相同且大于零、不超过一。静止段保留宿主的对应关系。未匹配行对端为 −1，置信度为零。示例按 1/(1+距离) 描述接近程度，不能当作物理身份概率。

```python
from mimo_ota_simulator.mpdb_plugins.track import track_input, propose

def choose(packet):
    a = track_input(packet).arrays
    peers = a["suggested_peer"]
    return propose(packet, peers, (peers >= 0).astype("<f8"))
```

- 可直接使用 `mutual` 验证旧关联，或用 `narrow` 将移动段的接受半径减半做切换鉴别。也可在容差内提交其他一一对应的行对。
- 状态 1 为配对、2 为出生、3 为消失、4 为仍有歧义。跨口核对后，宿主可将未被采纳的配对改记为 5。PFS 的同一分量在两端共有的所有发射口上必须给出一致关系。新增端口沿用存续分量的长期号。跨口分量、跨帧射线轨迹、簇交接和设备槽彼此分开。
- `timeline.segments[i].links[port].tracking` 保留原行、原歧义、提议对端、提议置信度、最终状态及输入和提议摘要。实际端点行见传导 `members` 或 PFS `mappings`，对应长期号见 `tracks`。未配对及被撤下的行按生灭演进。`events` 按两端各自的实际匹配功率取较低占比，不用算法自评。低于 90% 或无功率可比时保留该段并提示加密源帧。跨口或几何相符仍不能证明物理身份。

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

1. 每条 `Packet` 包含 UTF-8 控制 JSON 字节串和以数组名称索引的原始字节串。先限制控制区不超过 16 KiB，调用 `buffer_lengths(control)` 核算请求或 `buffer_lengths(control, request=原请求)` 核算回包。只按返回的名称和长度读取，拒绝缺件、多件或尾随数据。每条消息的数值区合计不超过 16 MiB。每块 1 至 65,536 条，总数不超过 1,048,576，探头 1 至 256 个。这些是 v1 数据交换配额。PFS 提交时会预查回包字节数 `8 × R × (P + 1)`，包含全部份额及原行键。组交接和 PFS 权重超出单块配额可拆小再提交。聚簇须一次提交完整源帧，跟踪须提交同一链路完整的两端有效行。超限拒绝，不得分片重试。
2. 控制区包括 `protocol=mpdb-stage/1`、阶段、模式、阵列类型、32 位小写十六进制任务号、64 位小写十六进制输入摘要、从零开始的序号、半开区间、总数和空状态摘要。每个数组声明 dtype、shape、unit、nbytes、sha256。连续小端 C 序原始字节参与摘要。回包原样关联请求，附请求控制区原文的 SHA-256 和输出状态。已开放阶段均无私有状态，输入及输出状态均取空字节串的 SHA-256。
3. 宿主保留原请求。用 `read_response` 独立复核每个回包，并在采用结果前对按序的请求和回包调用 `validate_sequence`。检查完整覆盖、无重叠、同一来源摘要、同一几何和全局键唯一。错误抛出 ValueError。数组视图只读。可分块阶段缩小块不能改变结果，宿主仍须比对原始输入与不同分块的算法决策。
4. 校验范围限于协议和数值约束。它不签发执行权限，也不能据此认定算法质量、来源可信、真实接线或现场结果合格。
