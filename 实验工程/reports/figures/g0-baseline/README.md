# G0 基线复现

实验基线为 `8cc1413190b5c733ba21ee16a0c917a60484087f`。在独立 Windows 检出中使用 Python 3.9.23 和 CPU 版 PyTorch。旧日志校验与最新实验重跑分别记录。通过这一阶段后，可从 GitHub 标签 `thesis-g0-baseline` 重新检出。

## 准备

在实验工程目录安装本阶段依赖。已有本地数据可按清单复用。数据来源、字节数、哈希和实际软件版本见 [输入清单](inputs.json)。

```powershell
python -m pip install -r requirements-g0.txt
python -B -m unittest discover -v
```

GenTD26、阿里和 MIT 数据按[实验 README](../../../README.md)准备。时长对照将历史 PPO0509 副本中的 BurstGPT 子样本放在 `upstream/PPO0509/` 下。原始公开 BurstGPT 完整文件与该子样本的哈希不同，严格重跑时以清单中的子样本哈希为准。Time-Series-Library 记录在清单中，用于预测，不参与本阶段三组控制重跑。旧实验逐任务日志由原运行目录提供，公开库保存校验摘要。

## 运行与比对

Windows 基线复现的 Git 检出使用 CRLF。依次执行下列命令，将各命令打印的运行目录代入对应校验。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -B verify_flexibility.py runs/20261211-180256-226660
python -B verify_queue_control.py runs/20261211-191535-082370-queue-control
python -B deferred_control_pilot.py --duration-study
python -B deferred_control_pilot.py --duration-study --headroom-study
python -B deferred_control_pilot.py --duration-study --tracking-study
python -B verify_g0.py reports/figures/duration-pairs <时长运行目录>
python -B verify_g0.py reports/figures/duration-headroom <预留运行目录>
python -B verify_g0.py reports/figures/duration-tracking <跟踪运行目录>
```

每个场景按窗口和方法对齐。任务计数、判定和非计时的状态计数精确比较，物理和能碳数值使用绝对容差 `1e-7`。求解时延受机器负载影响，单列回放测值。早期两组协议缺省后来新增的选项，按关闭解释。早期两组与最终归档使用不同的中间脚本版本，比较记录保留归档及回放的源码哈希；最终储能跟踪协议的源码哈希可直接核验。

## 验收记录

13 项单元测试通过。历史日志复核通过，覆盖 24 个柔性工况和 26 个队列闭环工况。三组实验在冻结提交上重跑，42 个工况的结果与原归档在上述比较口径下一致。

| 组别 | 工况数 | 运行 ID | 比较记录 |
|---|---:|---|---|
| 响应时长 | 18 | 20261213-183946-167522-deferred-control | [校验](duration-pairs-check.json) |
| 固定功率预留 | 6 | 20261213-184258-886004-deferred-control | [校验](duration-headroom-check.json) |
| 储能跟踪 | 18 | 20261213-184231-042559-deferred-control | [校验](duration-tracking-check.json) |

G1 已验证历史 BurstGPT 子样本可以从官方固定版本重建。取前 151,862 行（含表头），统一成 CRLF 行尾并保留末尾换行，所得 SHA-256 为 3e77428f07b25f11604c4f90b3cbed53c1803d9f347ebbd257d2ab2145e43d53。官方版本见 G1 来源清单。
