# 实验工程

[2026-12-11 阶段总结](reports/阶段总结_2026-12-11.md)汇总三章进度、实验基线与下一轮对照。

第 5 章零反送电对照用 `python heldout_control.py --burst <BurstGPT_1.csv>`，
绘图用 `python plot_heldout_control.py <运行目录>`。输入可使用历史 PPO0509
目录现有副本，运行协议记录其 SHA-256。对照设置及结果见
[第 5 章零反送电对照](reports/第5章零反送电对照.md)。

第 5 章公开轨迹闭环开发验证使用 `python queue_control_pilot.py`，
绘图使用 `python plot_queue_control.py <运行目录>`。运行包含两个按到达密度选取的
开发片段、30 分钟响应、240 分钟恢复和 30 分钟收尾。四种方法共享原始到达、
训练段时长估计和物理模型。联合能力检查用 EDF 构造非抢占任务日历，再对
预计逐站 IT 轨迹求解热与储能约束。任何时刻的候选决策都只读取已观察状态与
条件时长估计。各工况输出 `tasks.csv`、`obligations.csv`、`control.csv`、
`candidates.csv` 和 `planning.csv`，运行根目录保存输入哈希、配对表及汇总。
验证入口为 `python -m unittest discover -v` 和
`python verify_queue_control.py <运行目录>`。
结果和证据边界见[第 5 章队列闭环验证](reports/第5章队列闭环验证.md)。

离散闭环验证用 `python closed_loop_pilot.py`，绘图用
`python plot_closed_loop.py <运行目录>`，测试用
`python -m unittest test_discrete_control`。MILP 枚举整数分钟的非抢占启动时刻，
滚动模式每分钟重求解并只执行第一步。该版本是两个合成任务的机制验证，
响应和恢复窗口固定，模型失配用环境温度偏差注入。真实任务接口联调和能力反馈仍待完成。

第三点有限窗口能力反例用 `python capability_pilot.py` 运行，
验收用 `python -m unittest test_capability`。该版本使用单站可分工作量 LP，
联合期限、热状态、SOC、响应功率和终端恢复条件。参数经过反例探索后固定，
结果属于机制验证。后续需要离散任务检查和滚动执行。

期限接纳检查使用 `python congestion_pilot.py --admission-study --data-root <数据目录>`。
检查器以训练段第 90 百分位时长估计，构造包含已运行任务、待启动义务及候选任务的
EDF 非抢占日历。返回成功说明该估计场景有构造调度，失败说明该构造未找到调度。
未来未接纳请求不进入确定义务。实际运行时间仍可能超过估计，因此该检查需要在闭环
中更新，并接受独立风险验证。

固定推理容量预留对照使用 `python congestion_pilot.py --reserve-study --data-root <数据目录>`。
按每站 0、1、2 个槽位预留，记录批任务被预留阻挡的事件数和最终到期状态。
绘图入口仍为 `plot_congestion.py`。预留只约束启动，批任务进入队列即视为接纳，
因此到期未启动会作为已接纳义务违约计量。

拥塞验证入口为 `python congestion_pilot.py --data-root <含 data 的实验工程目录>`，
结果绘图用 `python plot_congestion.py <运行目录>`。容量扫描采用已有验证日 14–17，
保持任务数量与秒级到达不变，仅改变每站 GPU 槽位数。归档结果位于
`reports/figures/congestion-validation`。

## 图表与真实到达先导

### 第 4 章柔性机制实验

```powershell
$py = 'D:\anaconda\envs\DC-env\python.exe'
& $py -m unittest test_flexibility
$run = & $py run.py dispatch --profile flexibility-pilot --seed 11
& $py plot_results.py $run
& $py verify_flexibility.py $run
```

先用下文的数据来源准备 `data/raw/gentd.csv` 和阿里 GPU 2020 压缩表，再运行 `prepare_ali_join.py`。该配置是确定性回放。种子随运行存档。诊断窗口用相对日 18–22，末尾附 1 小时用于观察收尾。每个工况目录有三张表：

- `tasks.csv` 按任务记录提交、接纳、启动、完成、截止与状态。任务能耗和成本是增量口径，按到达日归属。
- `site_power.csv` 用相同的相对时钟记录每站每分钟平均 IT 功率、IT 电量及其空闲、GPU 增量和任务辅助功率成分。分钟时间戳是区间左端，功率单位 kW，电量单位 kWh。
- `obligations.csv` 在每 15 分钟边界处理完当时事件后记录待启动与运行任务。运行任务已绑定中心，等待任务的中心为空，由 `eligible_site_mask` 指定候选中心，位 0–2 对应站 0–2。剩余服务时间是当时可获得的估计，乘以 GPU 槽位得到估计 GPU·s。某一快照没有任务时可用固定 900 秒时间网格补齐空状态。

输出的 IT 轨迹可用于控制回放。闭环接受新的调度动作时应重新积分 IT 轨迹，再由控制模型计算冷却、储能与接入功率。结果见[三章结果分析提纲](reports/结果分析提纲.md)。

已归档的柔性实验摘要、配置、消融图、敏感性图和控制输入图位于 [flexibility-pilot](reports/figures/flexibility-pilot)。完整逐任务和逐分钟数据保存在运行目录。校验入口检查 24 个工况的任务配对、电量守恒和任务义务字段。该先导使用已分析过的诊断日，正式结论还需独立留出验证。

使用 Python 3.9、Matplotlib 3.9.4、Pandas 2.3.3、NumPy 2.0.2、PyTorch 2.8 CPU 和 SciPy。输入数据存放于 `data/raw`。GenTD26 请求表可通过 [固定 Git blob](https://api.github.com/repos/alibaba/clusterdata/git/blobs/db8d3cfaea62e7086aff40e98ab6446619d9e5ce) 获取，将 JSON 的 `content` 作 Base64 解码后保存为 `data/raw/gentd.csv`。阿里 GPU 2020 的任务、作业和标签压缩表从[官方说明](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020)下载到同一目录，保留官方文件名。MIT GPU 文件由 `prepare_mit.py` 下载。TimeXer 来自 [固定提交](https://github.com/thuml/Time-Series-Library/tree/4e938a1767106324dd753b2a44832bf870a0252e)，解包至 `upstream/Time-Series-Library`。

```powershell
$py = 'D:\anaconda\envs\DC-env\python.exe'
& $py prepare_ali_join.py
$run = & $py run.py dispatch --profile arrival-pilot --seed 11
& $py plot_results.py $run
```

`plot_results.py` 支持完整运行和单模块运行，输出到对应运行的 `figures` 目录。论文结果分析及复现实验见 [结果分析提纲](reports/结果分析提纲.md)。

当前验收为三个模块的冒烟运行。结果位于 runs/20261210-180127-075975，包含模型权重、原始 CSV、各模块运行耗时和汇总表。

在本目录运行以下 PowerShell 命令。DC-env 已含 PyTorch、NumPy、Pandas、SciPy。补充依赖安装在项目内。

```powershell
$py = 'D:\anaconda\envs\DC-env\python.exe'
& $py -m pip install --target .deps --no-deps -r requirements-smoke.txt
& $py prepare.py
& $py prepare_ali.py
& $py prepare_mit.py
$run = & $py run.py all
& $py summarize.py $run
```

可单独调用 run.py forecast、run.py dispatch、run.py control。control 单独运行时使用固定需求，all 模式从调度结果构造需求水平。失败尝试保留在 runs 中。

## 当前证据

- 预测采用固定提交的 Time-Series-Library TimeXer、分位数头和滚动校准。已下载 24 个 MIT 独立作业，按作业划分数据，每个作业选取一张 GPU，时间分辨率 1 秒，预测 1–4 秒。该结果仅用于校验代码和因果切分。
- 调度采用 GenTD26 与阿里 GPU 2020 任务表，含并行候选、即时资源掩码、贪心和无拆分基线。旧冒烟记录用任务启动时间近似到达。新的导入脚本已将 5,000 条任务记录关联至原始作业提交时间，待接入调度器。负载混合比例、功耗和时限仍采用原型参数。
- 控制采用线性热模型与电池轨迹。正常、低 SOC 和高温初态下，在相同终端恢复义务下，加入恢复期峰值目标后，样例峰值由 6.9 kW 降至 5.4 kW。当前控制为开环优化，下一步实现逐分钟滚动、期限库存和向 PPO 反馈。

## 后续验收

1. 扩展 MIT 独立作业，核对 Zenodo 的 M100 机架文件及可获取性。校验有效作业覆盖和泛化表现后再冻结预测协议。
2. 接入 [阿里任务与作业联接样本](data/derived/ali_join_pilot_5000.csv)，完成秒级推理队列、批任务延期和可复核的并行成本模型，并冻结 28 天英国公共外生数据。联接用 `prepare_ali_join.py` 复跑，审计见 [联接报告](reports/ali_join_pilot_5000.json)。原始业务标签仅在 548 条任务记录上有值，记录中的模型类型不能单独用于判定训练或推理。
3. 完成站内可行性反馈、滚动控制和同等恢复义务对照，跑期限反例与超时回退检查。
4. 用五种子和独立场景块运行正式对照、消融及压力测试，再生成论文图表和结果初稿。

当前需要的公开数据小样本已到位。M100 未能解析域名，尚未确认可单独下载的机架文件名。正式训练资源等单种子先导测速后决定。

G0 基线的复现命令、输入版本及验收记录见 [G0 基线复现](reports/figures/g0-baseline/README.md)。

G1 的数据获取、划分、正式事件和校验命令见 [G1 数据与实验协议](reports/figures/g1-data-protocol/README.md)。
