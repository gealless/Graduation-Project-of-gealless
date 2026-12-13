# G1 数据与实验协议

本阶段冻结 80 个 MIT 作业、16 个正式业务事件、10 个开发事件和 28 天英国外生数据。正式事件用于 G3。G1 只使用开发事件检查调度器接口。

| 到达强度档 | 选中事件数 | 前 30 分钟混合到达数 | 单事件全窗口到达数 |
|---|---:|---|---:|
| 1 | 4 | 10、17、27、29 | 186–242 |
| 2 | 4 | 31、44、48、72 | 192–1,137 |
| 3 | 4 | 81、82、106、134 | 269–1,476 |
| 4 | 4 | 160、239、517、1,625 | 1,049–4,668 |

每档等权汇总。最高强度档包含明显超过六卡原型的负载，保留其失败与拒绝结果。该分层设计用于比较负载条件，无法据此估计日常运营中各档的出现概率。窗口排名、采样前后计数、业务筛除和覆盖见 [审计清单](audit.json)。候选共 30 对，按冻结规则选 16 对。每个来源在每组内每个源日只进入一个事件。开发集的阿里任务也用于第 4 章的数据准备。第 5 章正式事件与第 4 章及开发事件按来源和任务 ID 隔离。

## 数据可用性

| 来源及访问 | 用途与计量口径 |
|---|---|
| [MIT Supercloud](https://doi.org/10.1109/HPEC49654.2021.9622850)，逐文件对象链接见 [MIT 来源清单](mit-candidates.json) | 单 GPU 实测功率与利用率。96 个候选均达到连续有效 160 秒要求，冻结 40/8/12/20 个训练、验证、校准、测试作业。沿用作者的公开访问方式，本库保存下载地址、校验值及 [划分](mit-split.json)。原 24 个先导作业只进入训练。 |
| [GenTD26](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2026-GenAI) 与 [阿里 GPU 2020](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020) | 按官方字段取请求时刻和作业提交时刻。GenTD26 用正执行时长的成功请求，排除首尾不完整日期，逐状态计数。阿里用原始作业提交和任务启动/结束字段，单任务代表对应批作业，资源申请向上取整。原始记录按发布方的公开访问路径获取。仓库保存引用与派生摘要。 |
| [BurstGPT 固定提交](https://github.com/HPMLL/BurstGPT/tree/8345c824bf744e21692186af2835521ba75e5f6d)，[CC BY 4.0](https://github.com/HPMLL/BurstGPT/blob/8345c824bf744e21692186af2835521ba75e5f6d/LICENSE) | 实际请求相对时刻、输入及输出 token 数。回放时长由 `2 + 输入 tokens / 500 + 输出 tokens / 25` 秒生成。G1 使用官方完整文件，并排除先导所用的相对日。 |
| [NESO GB 日前价格](https://www.neso.energy/data-portal/day-ahead-power-exchange-prices-nordpool)、[NESO Open Data Licence](https://www.neso.energy/data-portal/ngeso-open-licence)、[Carbon Intensity API](https://api.carbonintensity.org.uk/)、[Open-Meteo 历史天气](https://open-meteo.com/en/docs/historical-weather-api)及[使用条款](https://open-meteo.com/en/terms) | 2024 年 1 月 1 日至 29 日左闭右开。三地各 672 小时天气和 1,344 个半小时碳强度，三地同用 672 小时日前电价。碳强度采用 `intensity.forecast` 模型估计，天气为历史再分析。外生数据供离线账目，主实验物理模型沿用 G0。 |
| [M100 ExaData](https://doi.org/10.1038/s41597-023-02174-3) | 本轮 Zenodo 接口 DNS 未解析。设施热、电池和站点功率限值作为仿真参数。 |

下载的原始轨迹、本地派生业务 CSV 与外生接口快照存于 D 盘。公开归档保存来源清单、冻结配置、事件抽样和验收摘要。对可能更新的外生接口，完整复现以冻结的本地快照及 SHA-256 为准。第三方原始文件按原发布渠道和权利条款取用。正式跑出的图表在后续阶段绑定运行编号与源数据版本。[全部输入地址及哈希](source-lock.json)

## 复现

在实验工程目录运行下列命令。数据目录可先使用本地缓存，或由下载入口补齐。每次构建指定一个新输出目录。

```powershell
python -m pip install -r requirements-g0.txt
python -B prepare_g1.py --data-dir D:/thesis-data/g1 --output D:/thesis-data/g1-build
python -B verify_g1.py D:/thesis-data/g1-build --full --data-dir D:/thesis-data/g1 --reference reports/figures/g1-data-protocol --smoke-development
python -B verify_g1.py
```

`manifest.json` 记录正式和开发事件、分档、数据划分及实验规则。`cases.json` 展开 16 个基准、240 个主组合、240 个消融组合和 24 个压力组合。工作负载 CSV 采用下表。正式事件以源窗口起点为零，调度三段分别以分段首日为零。时长真值或代理只由回放环境消费，G2 策略从训练/开发数据拟合估计。

| 字段 | 含义 |
|---|---|
| `task_id, source_day` | 来源命名空间内的稳定任务 ID 与源日编号 |
| `arrival_s, deadline_s` | 当前文件时钟下的到达和截止时刻，秒 |
| `workload_class, images` | 推理或批计算，及来源可用时的请求图片数 |
| `requested_gpu, gpu_slots` | 源或设定申请量，以及向上取整后的 GPU 槽位数 |
| `runtime_s, runtime_provenance` | 回放服务时长及来源。阿里用代表任务记录，GenTD26 用数据表执行时长，BurstGPT 用 token 代理 |

`uk-hourly.csv` 记录站点、UTC 时标、原单位电价、两个原单位半小时碳值、换算后的电价和小时平均碳强度，以及温湿度。响应判定使用逐站分钟平均网侧功率和截点恢复记录。压力工况沿用各档首个事件，详见 [协议与场景参数](manifest.json)。
