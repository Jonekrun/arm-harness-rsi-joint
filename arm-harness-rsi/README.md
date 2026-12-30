# 基于失败反馈的机械臂避障智能体递归自我改进研究

Qwen2.5-1.5B-Instruct 根据起止姿态和障碍物坐标输出两个中间姿态的肩、肘角偏移量。仿真控制器以 30 Hz 跟踪关节指令。运行框架根据执行记录生成修正动作，通过失败案例、数值扰动和跨场景验证更新六个修正矩阵。模型参数固定。

[迭代记录](joint_control/results/history.json) · [逐场结果](joint_control/results/trials.csv) · [四段仿真视频](report/motion-videos)

![关节指令生成与跨轮更新流程](report/figures/fig1.png)

## 快速复现

在仓库根目录运行。实测环境为 Python 3.12.14 和 NumPy 2.3.5。离线复现直接读取模型的原始请求和回答，在 CPU 上重新生成场景、仿真动作、比较规则并计算成绩。

```shell
python -m pip install -r joint_control/requirements.txt
python joint_control/experiment.py
python joint_control/stability.py
python joint_control/diagnostics.py --data runs/joint --out runs/joint/diagnostics.json
python joint_control/verify_motion.py --data runs/joint --out runs/joint/audit.json
python joint_control/feedback_check.py
```

结果写入 `runs/joint/`。前两条实验命令自动对比存档，出现差异时以异常退出。若要用本地模型重新推理，参见[推理服务与实时运行](inference/README.md)。

## 主要结果

每个场景使用一条原始指令和六条修正指令。仿真记录的 121 帧必须全程无接触，并且最终末端距目标小于 3 厘米。下表给出搜索种子 42 的通过数，每列 200 场。原始指令一行只执行单条轨迹。

| 版本 | 单障碍 | 双障碍 | 三障碍 | 四障碍 | 四障碍复测 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 模型原始指令 | 86 | 58 | 30 | 17 | 20 |
| 第 0 轮 | 96 | 82 | 58 | 35 | 32 |
| 第 3 轮 | 188 | 185 | 168 | 132 | 129 |
| 第 6 轮 | 195 | 192 | 182 | 155 | 155 |
| 最终版帧间加密复查 | 195 | 192 | 182 | 154 | 154 |

![关节指令与修正规则逐轮结果](report/figures/fig3.png)

完整反馈组在五个搜索种子上的平均四障碍测试成功率为 81.0%，仅告知失败组为 77.9%，随机改写组为 73.6%，纯数值搜索为 84.1%。主实验中模型改写失败指令共 48 次，其中 36 次重复原指令，直接修复 0 次。保留的矩阵还经过跨场景评价，原始改写的表现和整套框架的表现有明显差异。

![四种条件的逐轮均值与末轮标准差](report/figures/fig6.png)

## 实验过程与数据

- [场景生成](joint_control/scenes.py)使用诊断种子 12000–12127、验证种子 12200–12279、测试种子 11000–11199 和复测种子 13000–13199。诊断与验证采用四障碍布局。测试在同一组起止姿态上逐个增加圆盘，独立复测使用另外 200 个四障碍布局。场景生成时的可行性网格只用于筛查布局。
- [指令接口](joint_control/actions.py)将起止姿态与圆盘变换到统一坐标系。模型按时间顺序给出两组肩、肘角偏移，例如 `-10-15-10-15`。肩角偏移上限为 59°，肘角为 79°。[主实验日志](joint_control/results/commands.jsonl)保存 1249 个不同请求，重复实验新增请求单独保存在[补充日志](joint_control/results/extra_commands.jsonl)。
- [关节跟踪](joint_control/control.py)按第 32、64、96 帧分段插值，最后保持 24 帧。六条规则分别对原始指令做线性修正。程序选择按固定顺序第一条通过的轨迹。全部失败时记录最小间隙最大的一条并计为失败。
- [跨轮更新](joint_control/experiment.py)每轮抽取 8 个失败案例，生成 48 条候选规则，逐一尝试替换 6 个位置。诊断集成绩最高的方案进入验证，严格提高才采纳。`history.json` 的 `proposal` 从 0 编号，除以 6 的余数为 0、2、4 时来自模型改写分支，1、3、5 时来自直接扰动分支。`slot` 从 1 编号，表示拟替换的矩阵。
- [重复实验](joint_control/stability.py)在相同场景上对四个条件各运行五次，搜索种子为 42 至 46。`feedback` 提供完整诊断，`failure_only` 只向模型说明指令失败，`random_edit` 用随机角度代替模型改写，`no_model` 还将初始指令设为零。随机改写会额外抽取随机数，同一种子下各轮的抽样可能不同。[逐轮数据](joint_control/results/stability.json)
- [失败分析](joint_control/diagnostics.py)检查新旧版本的逐场变化和未加扰动的模型答复。[独立轨迹复核](joint_control/verify_motion.py)在原始坐标系中用标量控制器回放 2000 条轨迹，对最终动作的相邻两帧再做 32 等分插值。[反馈替换实验](joint_control/feedback_check.py)用诊断均值替换最终版的帧号或间隙，复现表 7。

## 复查一个具体场景

在 `trials.csv` 中筛选 `split=test`、`count=4`、`seed=11062`。`draft` 是模型原始动作，`action` 是保留的动作，`slot=0` 表示使用原始指令。通过 `request_id` 可在推理日志中查到原始提示和回答。第 4 轮首次成功，所用角度偏移为 (8, 7, −22, 49)°，最小间隙 99.8 毫米。

![同一四障碍场景下的关节修正效果](report/figures/fig4.png)

## 重绘图表与仿真视频

安装绘图依赖后，在仓库根目录运行以下命令。

```shell
python -m pip install -r joint_control/requirements-plot.txt
python joint_control/plot_framework.py --font C:/Windows/Fonts/msyh.ttc
python joint_control/plot_angles.py --font C:/Windows/Fonts/msyh.ttc
python joint_control/plot_results.py --font C:/Windows/Fonts/msyh.ttc
python joint_control/plot_motion.py --font C:/Windows/Fonts/msyh.ttc
python joint_control/motion_grid.py --font C:/Windows/Fonts/msyh.ttc
python joint_control/plot_stability.py --font C:/Windows/Fonts/msyh.ttc
```

默认读取 `joint_control/results`。图 1 至 4 和图 6 写入 `runs/joint/figures`，图 5 与视频写入 `runs/joint/grid`。四行分别为种子 11141、11126、11044、11062。蓝色空心圆表示末端起点，黑星表示目标。

![一至四障碍的四组仿真截帧](report/figures/fig5.png)
