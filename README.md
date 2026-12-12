# 重装轮腿机器人｜坐姿起身训练与仿真交接包

归档日期为 2026-12-12。当前选定模型为 [Focus2 第 10 分钟](models/Focus2_best_10min.pt)。建议先看 [仿真复核](reports/仿真复核.md)、[两批选模结果](reports/verified_selection.json) 和 [包内校验输出](reports/check.txt)。

本目录是实验快照。日常运行区在 `C:\Users\xuyue\zhongzhuang-local\hero_joint_training_1210`。保留这份快照可以在训练区继续变化后复查成绩。只涉及仿真，未验证真机完整起身。

## 1. 从哪里读代码

下文的 B 指 [hero_joint_training_1210/supermimic_1210](hero_joint_training_1210/supermimic_1210)，R 指 [该目录下的 recovery12](hero_joint_training_1210/supermimic_1210/whole_seated_prefix_audit_cuda/standing_campaign/recovery12)。代码尽量维持原有相对路径，方便追踪训练时的加载关系。

| 想查什么 | 入口与作用 |
|---|---|
| 如何启动和选模 | B 下 [run_rise.sh](hero_joint_training_1210/supermimic_1210/run_rise.sh) 启动 WSL Python，见 [workflow.py](hero_joint_training_1210/supermimic_1210/rise/workflow.py) 与 [job.py](hero_joint_training_1210/supermimic_1210/rise/job.py)。先查冻结版本和父模型，再调度独立进程。 |
| 如何搭建完整策略 | B 下 run_repeatability.sh → run_whole_seated.sh → train_whole_seated.py → recovery12.py。依次装入 #103、起身参考、状态估计器和动作头。 |
| 实际动作如何生成 | [robust12_policy.py](hero_joint_training_1210/supermimic_1210/robust12_policy.py) 中的 Rising 叠加响应补偿和俯仰纠正。robust12_id.py 负责从历史观测推断响应。recovery12_bundle.py 实现共享推理。[rise/policy.py](hero_joint_training_1210/supermimic_1210/rise/policy.py) 区分当前 v1 和后续候选 v2。 |
| 如何训练 | [training.py](hero_joint_training_1210/supermimic_1210/rise/training.py) 负责采样和保存，curriculum.py 定义扰动分布，resume.py 重建优化器，fitness.py 对比候选与父策略。[robust12_reward.py](hero_joint_training_1210/supermimic_1210/robust12_reward.py) 定义轨迹奖励。 |
| 仿真如何前进 | [runtime.py](hero_joint_training_1210/supermimic_1210/rise/runtime.py) 负责环境生命周期，[rollout.py](hero_joint_training_1210/supermimic_1210/rise/rollout.py) 在训练和复评中共用。robust12_trials.py 设置初态，robust12_eval.py 设置扰动，recovery12_substep.py 处理阻尼刷新。 |
| 如何判断成功 | B 下 standing_baseline.py 定义原判定。rise/spec.py 定义时长及随机分布，rise/assessment.py 从原始轨迹独立重算，robust12_compare.py 配对选模，rise/acceptance.py 负责最终盲测。 |

## 2. 模型与输入输出

| 文件 | 用途 |
|---|---|
| [Focus2_best_10min.pt](models/Focus2_best_10min.pt) | 当前首选，与 R/confirmRobustTrainFocus2/minute_10.pt 逐字节相同。包含策略记录、回归器、18 个反馈参数及版本信息。 |
| [rise206.pt](models/rise206.pt) | 专项训练前的完整参考策略，包含早期俯仰修正。旧名义环境为 206/324。 |
| [base_103.pt](models/base_103.pt) | 底层基础网络，原始目录还保留 best.pt 供脚本按路径加载。 |
| [identification.pt](models/identification.pt) | 执行器响应估计回归器，训练时用于初始化。 |

五帧、每帧 32 维的板载观测送入策略，生成左右髋、膝、轮共六路归一化动作。先构建观察器和动作头，再调用 B/rise/policy.py 的 build(observer, head, env, ck)，每次推进调用 step(env.history)。单独 torch.load 得到的是检查点字典，无法直接执行 forward。训练和计分使用物理真值，策略推理只接收观测与内部历史。每次重置须同步重置策略记忆和驱动延迟队列。

## 3. 仿真环境和实测标定

- [seated_v2_review](seated_v2_review) 包含板载观测环境 board_field_env.py、全车适配 full_env.py、执行器 hero_fold_plant.py、动作映射 coordination_target_control.py 和 train_hero_fold_1207.py。轮接口保留当前实现的轮角反馈，阅读旧注释时留意这一点。
- [冻结参数](seated_v2_review/results/hero_fold_1207/motor_envelope_1208/candidate_frozen) 包含 wheel_plant.json、starts.json、sim_motor_limits.json 和标定清单。[实测前段](seated_v2_review/results/hero_fold_1207/calibration) 保留 measured_prefix 等记录。data 下保存 full_env.py 使用的接触后端与几何文件。runtime 下保存 WSL 的辅助源码、fifty_mujoco 资源与依赖锁。
- 物理积分 0.5 ms，末段阻尼刷新 1 ms，电机更新 2 ms，策略每 10 ms 输出一次。实测主要约束坐姿收腿最初 400 ms。13 组历史初态用于姿态和接触检查。后半程接重与站立仍缺真机轨迹。
- [冻结清单](reports/frozen_simulation_chunked.json) 记录文件摘要与范围。地面和轮胎分别取标称的 85%～115%，关节摩擦 90%～110%，输出增益 95%～105%，附加延迟为 0 或 2 ms。结合三类坐姿、实测姿态插值及 IMU 扰动。这些是工程测试范围。

## 4. 当前结果怎样解读

Focus2 使用物理仿真与交叉熵方法（CEM）搜索局部反馈参数，固定高位平衡主体。每轮 108 个初态 × 18 组候选，共 1944 路。所有分支从第一帧开始，按失败和成功轨迹加权并加动作模仿约束。短筛 420 拍，每三轮用 820 拍。约 901 秒完成 11 轮更新。当前没有启用 WM 梯度优化或全网络联合微调。目录名 supermimic_1210 沿用了早期工程命名。

每批 486 个初态，同一初态分别运行四个版本，每条 15 秒。表中为无保护触发且连续严格站稳 5 秒的次数。

| 版本 | 开发批 1 | 开发批 2 | 合计 / 972 |
|---|---:|---:|---:|
| 起始策略 | 152 | 163 | 315 |
| 5 分钟 | 204 | 208 | 412 |
| **10 分钟** | **219** | **216** | **435** |
| 15 分钟 | 211 | 207 | 418 |

两批合并，名义环境从 197/324 提升到 **229/324（70.7%）**，混合扰动从 118/648 提升到 **206/648（31.8%）**。当前这批混合扰动下站稳 1、3、5、10 秒均为 206 次。主要瓶颈在进入站立前。第二批曾在合并轨迹时中断，使用完整分段和末帧标志恢复。该批缺少结束时摩擦读回确认，初始参数与轨迹成绩可复核。两批均用于选模，不能充当最终盲测。

最终目标为两批全新随机条件各达到 432/540。完整坐姿自主运行，连续 500 拍满足严格站立，保留严重失载、非轮支撑、轮载、8 mm 轮隙、姿态、角速度、30 cm 漂移和保护限制。当前尚未达到这个目标。

## 5. 如何复核这份包

在本机 PowerShell 中运行下面的命令。使用现有 Ubuntu-22.04 环境，只加载模型、初始化仿真工厂、执行测试和重算存档。临时生成文件放在临时目录，不启动训练。

```powershell
Set-Location -LiteralPath 'D:\robomaster_material\electric_contol\zhongzhuang\ref_document\temp\hero_rise_1212'
wsl.exe -d Ubuntu-22.04 --exec /home/xuyue/zhongzhuang-wsl-gpu/ref_document/fifty_mujoco/.venv/bin/python -B verify.py
```

成功会输出 `PASS | offline checks only`。13 项测试、三批历史基线共 4104 条轨迹和两批开发复评共 3888 条轨迹已通过。可用下列命令在 WSL 中复核文件摘要。

```bash
sha256sum -c SHA256SUMS --quiet
```

[运行环境版本](reports/runtime_versions.txt) 记录 Python 3.12.14、PyTorch 2.11.0+cu128、MuJoCo 3.16.0、mujoco-warp 3.8.1、warp-lang 1.12.0 等。未打包虚拟环境、CUDA 驱动、全部历史训练缓存和原始实车视频。迁机时需准备对应运行环境。verify.py 会优先使用本包源码并映射冻结清单里的旧路径。原项目脚本保留历史绝对路径，跨机器续训要另行配置。

## 6. 如何继续训练

以下是在本机 WSL **本地运行区** 使用的命令。仅最后一行会启动新训练，应在确认没有同名任务且准备好训练后单独执行。归档区请保持只读。

```bash
cd /mnt/c/Users/xuyue/zhongzhuang-local/hero_joint_training_1210/supermimic_1210
bash run_rise.sh check
bash run_rise.sh audit Focus2
# 下行启动 15 分钟轻扰动训练，之后还会自动复评
bash run_rise.sh train Light1 --parent Focus2
```

下一阶段设计为 70% 名义环境、30% 轻扰动，摩擦约 ±5% 并对坐姿小幅插值。检查点在第 5、10、15 分钟保存。R 下 confirmRobustTrain阶段名/done.json 只代表训练结束。完成两批复评后查看 verified_selection.json 决定是否采用新模型。禁止仅按局部奖励或最后一个检查点选模。
