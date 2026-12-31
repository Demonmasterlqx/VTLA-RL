# 2026-12-29 TacImage Vitasoy/Coca-Cola/Tube PiRL

本实验是一个三任务、两阶段的 TacImage PiRL 配置，训练任务为：

1. 夹取维他奶并放入篮子；
2. 夹取可乐并放入篮子；
3. 夹取带盖试管，并将试管直立插入试管座从左数第二个孔。

## 1. 模型和输入

- 基模 Hugging Face 仓库：`Demomasterlqx/VTLA-RL-sft-lora-task927-firm-mixed-tacimg-nostate-force005-60k`。
- 本地训练入口模型：`models/task927-firm-mixed-tacimg-sft-force005-60k/step_60000`。
- 选择 `step_60000` 作为本实验的起始 EMA 导出；它是该 SFT 运行的最终更新，不表示已经验证为最优 checkpoint。
- OpenPI 配置名：`pi05_lora_tacimg_realworld_replayed_task820_force`。
- 归一化统计资产：`pi05_horizon50_tacimg_task927_firm_mixed_4x4`，文件为 `assets/pi05_horizon50_tacimg_task927_firm_mixed_4x4/norm_stats.json`。
- 模型类型：`openpi`；精度：冻结参数 `bf16`，可训练参数 `fp32`，计算使用 `bf16` AMP。
- LoRA：启用；`lora_rank=32`，`action_expert_lora_rank=32`，目标为 `action_expert`，冻结非 LoRA 参数，不加载额外 LoRA adapter。
- 状态输入：`discrete_state_input=false`，即不使用离散 state token；`use_proprio=true` 仍保留末端执行器/夹爪状态用于动作坐标转换，不能把它解释为完全不使用运行时 state。
- RGB 输入：主视角、腕部视角和 TacImage 触觉图像，共 `num_images_in_input=3`。
- 触觉输入：`tactile_type=expert_his_c_fut`，`tactile_dim=6`，触觉图像历史长度 `8`，使用 4×4 触觉历史拼图；
- 触觉损失权重：`tactile_loss_weight=0.05`。
- 动作：`action_horizon=50`，每次执行 `10` 个动作，`action_chunk=10`，`num_steps=10`，`action_env_dim=13`，`effective_action_dim=13`，`noise_method=flow_sde`，`noise_level=0.5`。
- 夹爪坐标使用 XArm 的 positive-open 约定；动作转换仍依赖运行时末端状态。

## 2. 训练阶段

两个阶段均为 200 个 PiRL step：

| 阶段 | 全局 step | 起始模型/恢复点 | 环境配置 |
| --- | --- | --- | --- |
| Stage 1 | `0 -> 200` | `step_60000` SFT 导出 | `...adaptive_stage_1_3_+-1cm/stage1` |
| Stage 2 | `200 -> 400` | Stage 1 的 `checkpoints/global_step_200` | `...adaptive_stage_1_3_+-1cm/stage2` |

训练配置文件：

- `RLinf/examples/embodiment/config/2026-12-29-tacimg-vitasoy-cola-tube-pirl/stage1.yaml`
- `RLinf/examples/embodiment/config/2026-12-29-tacimg-vitasoy-cola-tube-pirl/stage2.yaml`

公共训练参数如下：

- 任务类型：`embodied`。
- 环境类型：`isaaclab`，适配器 ID：`Isaac-RealWorld-GentleGrasp-XarmUmi-Hybrid-Tactile-v0`。
- 训练环境数：`192`；评估环境数：`96`。
- 每个 episode：`300` step；每个 rollout epoch：`1`；`max_steps_per_rollout_epoch=300`。
- `auto_reset=false`，`ignore_terminations=false`，chunk 边界：`terminal_safe_v1`。
- 随机种子：`42`；action filter 关闭；camera 原始尺寸 `480×640`，拉伸到 `224×224`，插值 `INTER_AREA`。
- 8 GPU 单节点：`env=0-7`、`rollout=0-7`、`actor=0-7`；FSDP 后端，offload 开启。
- actor batch：`micro_batch_size=48`，`global_batch_size=384`；学习率 `1e-6`，value 学习率 `1e-4`，Adam `beta1=0.9`、`beta2=0.95`、`eps=1e-8`，`clip_grad=1.0`，`weight_decay=0.01`。
- actor 不做 SFT co-train；每一步同步权重，使用 patch weight sync、CPU snapshot、delta encoding、无压缩。
- 保存频率：每 `10` step；不启用额外 validation interval；训练视频关闭，评估视频开启。
- Rollout backend：`huggingface`，`pipeline_stage_num=1`；这是同步多任务 EmbodiedRunner 配置，不是 async 配置。
- 日志：本地 TensorBoard + SwanLab online；日志目录为 `${ROOT}/results/2026-12-29-tacimg-vitasoy-cola-tube-pirl/train`，实验名为 `2026-12-29-tacimg-vitasoy-cola-tube-pirl`。

PiRL/多任务参数：

- 多任务调权启用：`ema_decay=0.9`，权重范围 `[0.5, 2.0]`，`sigmoid_scale=10.0`。
- `reward_coef=1.0`，`reward_type=chunk_level`，`logprob_type=chunk_level`，`entropy_type=token_level`。
- `normalize_advantages=false`，`adv_type=gae`，`gamma=0.99`，`gae_lambda=0.95`，`update_epoch=1`。
- actor-critic loss，`loss_agg_func=token-mean`；`kl_penalty=kl`，`kl_beta=0.05`，`entropy_bonus=0`。
- PPO clipping：`clip_ratio_low=0.2`，`clip_ratio_high=0.2`，`clip_ratio_c=3.0`，`value_clip=0.2`，`huber_delta=10.0`；不做 reward filtering。

启动前需要把 `ROOT` 设置为仓库根目录，并按项目要求确认 host/container、模型的 no-state/state 约定以及使用的实际环境。该 README 不表示已经完成启动、训练、checkpoint 审计或评估。

## 3. 三个训练任务

RLinf 多任务列表只有以下三个任务，顺序在 train/eval 中保持一致：

| 名称 | `task_suite` | `task_id` | `target_object` | prompt |
| --- | --- | --- | --- | --- |
| `vitasoy` | `gentle_grasp` | `6` | `target_object_1` | `pick up the Vitasoy and put it into the basket` |
| `coca_cola` | `gentle_grasp` | `6` | `target_object_2` | `Pick up the Coca-Cola and put it into the basket` |
| `tube` | `real_plus` | `3` | `tube` | `Pick up the capped tube and insert it upright into the second hole from the left.` |

三个任务共用 `realworld_config_dir`，但通过 `task_suite` 和 `task_id` 选择各自的 JSON 合同。试管不能使用 `gentle_grasp.json`，必须从同一目录加载 `real_plus.json` 的 Task 3。

## 4. Gentle Grasp 环境和奖励

Stage 1、Stage 2 的 gentle-grasp 配置目录分别为：

- `Tabero_X/benchmarks/datasets/realworld/config/gentle_grasp_0.5_griper_pos_random_delta_adaptive_stage_1_3_+-1cm/stage1/`
- `Tabero_X/benchmarks/datasets/realworld/config/gentle_grasp_0.5_griper_pos_random_delta_adaptive_stage_1_3_+-1cm/stage2/`

两个目录都包含 `gentle_grasp.json` 和试管任务使用的 `real_plus.json`。Gentle Grasp Task 6 的基础物理质量为：维他奶 `0.1 kg`、可乐 `0.2 kg`、cookie `0.3 kg`、篮子 `0.2–0.5 kg`；所有本实验使用的夹爪配置均固定静态摩擦 `0.5`、动态摩擦 `0.5`，`num_buckets=1`，不再使用夹爪摩擦随机化。

Task 6 的初始 curriculum 为 `xy_1cm`，因此本实验使用的实际位置范围为：

- 维他奶：`x=[-0.063,-0.043] m`，`y=[0.158,0.178] m`；
- 可乐：`x=[0.0035,0.0235] m`，`y=[-0.09,-0.07] m`；
- cookie 虽然保留在 JSON 合同中，但不加入本实验的 RLinf 训练任务列表。

Stage 1：

- 维他奶和可乐的成功终止奖励为 `1.0`，连续成功判定步数为 `8`。
- 兼容字段 `force_bonus` 完整设置为 `enabled=false`、`coefficient=10.0`、`epsilon=1.0`、`max_bonus=1.0`、`min_valid_samples=4`、`contact_epsilon=1.0`，因此旧式直接力 bonus 不参与计算。
- `normalize_effort_reward.enabled=false`；保留公共字段 `coefficient=10.0`、`min_effort=0.0`、`max_effort=100.0`、`min_reward=0.0`、`max_reward=1.0`、`min_valid_samples=4`、`contact_epsilon=1.0`，但不产生归一化力奖励。
- 三个任务的禁用归一化范围覆盖为：维他奶 `[2.0,36.0]`、可乐 `[4.0,12.0]`、试管 `[0.0,100.0]`；三者均使用 `coefficient=10.0`、输出范围 `[0.0,1.0]`、`min_valid_samples=4`、`contact_epsilon=1.0`。

Stage 2：

- 维他奶：归一化力奖励开启，`coefficient=10.0`，力范围 `min_effort=2.0`、`max_effort=36.0`，输出范围 `[0.0,1.0]`，至少 `4` 个有效样本，`contact_epsilon=1.0`。
- 可乐：归一化力奖励开启，`coefficient=10.0`，力范围 `min_effort=4.0`、`max_effort=12.0`，输出范围 `[0.0,1.0]`，至少 `4` 个有效样本，`contact_epsilon=1.0`。
- 试管：归一化力奖励开启，`coefficient=10.0`，力范围 `min_effort=0.8`、`max_effort=5.0`，输出范围 `[0.0,1.0]`，至少 `4` 个有效样本，`contact_epsilon=1.0`。
- 试管归一化力 bonus 的实际计算为 `10.0 * clamp((5.0 - mean_force) / (5.0 - 0.8), 0.0, 1.0)`，并要求有效样本数不少于 `4`。
- 当前 RLinf 消费者将旧式 `force_bonus` 与 `normalize_effort_reward` 设为互斥；Stage 2 的实际力奖励因此由 `normalize_effort_reward.enabled=true` 统一启用，旧式 `force_bonus.enabled=false`。旧式字段仍显式保留为 `coefficient=10.0`、`epsilon=1.0`、`max_bonus=1.0`、`min_valid_samples=4`、`contact_epsilon=1.0`，但不参与计算；归一化模式本身没有 `epsilon` 参数。
- 三个任务的成功终止奖励仍为 `1.0`，连续成功判定步数仍为 `8`。

## 5. 试管训练环境

试管均为 `real_plus` Task 3，任务合同文件为各阶段目录中的 `real_plus.json`。固定任务几何和仿真参数为：

- rack 初始位置：`[-0.027,0.11,0.709] m`，yaw `pi/2`；
- tube 基础初始位置：`[-0.047,-0.058,0.7092] m`；
- `tube_height=0.11 m`，`tube_diameter=0.0325 m`，`cap_diameter=0.0395 m`，`cap_height=0.018 m`，`hole_diameter=0.037 m`；
- `rack_height=0.054 m`，`pitch=0.046 m`，`plate_thickness=0.003 m`，`physics_hz=180`；
- arm stiffness/damping：`680/90`；gripper stiffness/damping：`415/62`，`velocity_limit_sim=0.15`；
- `rack_friction=0.065`，`floor_friction=0.085`，`angular_damping=2.5`，`contact_offset=0.0004`，`friction_combine=average`，`floor_combine=min`；
- tube `initial_level=xy_1cm`，tube 的实际位置范围为 `x=[-0.057,-0.037] m`、`y=[-0.068,-0.048] m`，即基础位置的 X/Y 各 ±`0.01 m`；
- 四个试管 `real_plus.json` 都显式设置完整的 `slip_detection`，但总开关为 `enabled=false`；其余参数保留为 `pred_squeeze_threshold_n=1.0`、`actual_threshold_m=0.005`、`excess_threshold_m=0.003`、`required_frames=3`、`start_frame=0`；`grasp_detection.force_threshold_n=1.0`、`grasp_detection.required_frames=8`；`release_detection.enabled=false`、`release_detection.position_drop_m=0.002`、`release_detection.required_frames=1`。因此试管滑动检测整体关闭。
- 目标为 rack 从左数第二个孔，位置容差 `0.0009 m`，方向容差 `0.009 rad`，孔 clearance `0.00225 m`。

Stage 1 的 tube 物理参数：

- 质量固定 `0.02 kg`；
- 静态摩擦固定 `0.5`，动态摩擦固定 `0.5`；
- `physics_randomization.enabled=true`，但 tube 的质量和摩擦区间都是单点，`num_buckets=1`；
- gripper 摩擦固定为静态 `0.5`、动态 `0.5`，`num_buckets=1`；
- tube 归一化力奖励关闭，成功终止奖励 `1.0`，连续成功判定步数 `8`。

Stage 2 的 tube 物理参数：

- 质量随机区间 `[0.01,0.03] kg`；
- 静态摩擦随机区间 `[0.25,1.0]`；
- 动态摩擦随机区间 `[0.25,1.0]`；
- 质量和 tube 摩擦随机桶数分别为 `1` 和 `64`；gripper 摩擦固定为静态 `0.5`、动态 `0.5`，`num_buckets=1`；
- tube 归一化力奖励开启：`coefficient=10.0`，力范围 `[0.8,5.0]`，输出范围 `[0.0,1.0]`，`min_valid_samples=4`，`contact_epsilon=1.0`；
- tube 的 `epsilon` 不参与归一化计算；历史旧式 `force_bonus` 参数仍按 `coefficient=10.0`、`epsilon=1.0`、`max_bonus=1.0`、`min_valid_samples=4`、`contact_epsilon=1.0` 记录，但实际配置不启用旧式分支。

## 6. 质量测试配置

质量测试目录为：

`Tabero_X/benchmarks/datasets/realworld/config/gentle_grasp_0.5_griper_pos_random_delta_adaptive_mass_test_+-1cm/`

Baseline 文件为：

`baseline/gentle_grasp.json`

Baseline 与 Stage 1 的 `gentle_grasp.json` 保持一致：Task 6 使用 `xy_1cm`，维他奶/可乐/cookie 的质量分别为 `0.1/0.2/0.3 kg`，篮子为 `0.2–0.5 kg`，夹爪静态/动态摩擦固定为 `0.5`，`num_buckets=1`。Baseline 不包含试管任务；试管测试使用下面两个单独的 `real_plus.json`。

低摩擦试管测试：

`tube_low_friction/real_plus.json`

- task：`real_plus` Task 3，prompt 与训练完全一致；
- tube 质量固定 `0.02 kg`；
- tube 静态摩擦 `0.25`，动态摩擦 `0.25`；
- rack、tube 几何、目标孔、容差、`xy_1cm` 位置范围不变；gripper 静态/动态摩擦均为 `0.5`，`num_buckets=1`；
- `slip_detection` 完整保留但关闭：总开关 `enabled=false`，释放检测 `enabled=false`；其余阈值保留为预测夹持力 `1.0 N`、实际位移 `0.005 m`、超额位移 `0.003 m`、连续滑动 `3` 帧、夹持确认 `1.0 N/8` 帧、位置下降 `0.002 m/1` 帧，整体不启用。

高摩擦试管测试：

`tube_high_friction/real_plus.json`

- task：`real_plus` Task 3，prompt 与训练完全一致；
- tube 质量固定 `0.02 kg`；
- tube 静态摩擦 `1.0`，动态摩擦 `1.0`；
- rack、tube 几何、目标孔、容差、`xy_1cm` 位置范围不变；gripper 静态/动态摩擦均为 `0.5`，`num_buckets=1`；
- `slip_detection` 完整保留但关闭，参数与低摩擦试管测试完全一致：总配置 `enabled=false`，释放检测 `enabled=false`，预测夹持力阈值 `1.0 N`，实际位移阈值 `0.005 m`，超额位移阈值 `0.003 m`，连续滑动帧数 `3`，夹持确认 `1.0 N/8` 帧，位置下降 `0.002 m/1` 帧，`start_frame=0`。

目录名已明确改为 `tube_low_friction` 和 `tube_high_friction`，不再使用 `tube_stage2`/`tube_stage3`。

## 7. Docker 和日志

- 运行环境：Docker。
- 镜像策略：以 `0.12.0` 为不可变基础版本，增量构建到 `0.12.1`；不在本实验中重新定义基础依赖或修改 IsaacLab。
- Dockerfile：`experiments/2026-12-29-tacimg-vitasoy-cola-tube-pirl/Dockerfile`；构建使用 source-overlay，只复制本实验的 RLinf YAML、Tabero_X JSON、实验脚本和 README，不把 `.env`、`models/`、`datasets/`、`results/` 或 `Record/` 写入镜像。
- 主脚本：`experiments/2026-12-29-tacimg-vitasoy-cola-tube-pirl/run_stage12.sh`；`--build` 构建 `ccr.ccs.tencentyun.com/vtla/vtla:0.12.1`，`--push` 推送并记录 registry digest，`--run` 在 host tmux 中启动 Docker 内的两阶段续训。
- 镜像构建命令：`bash experiments/2026-12-29-tacimg-vitasoy-cola-tube-pirl/run_stage12.sh --build`；构建固定使用 `--pull=false --network=none`，并验证基础镜像标签为 `0.12.0`、实验镜像标签为 `0.12.1`。
- 镜像推送命令：`bash experiments/2026-12-29-tacimg-vitasoy-cola-tube-pirl/run_stage12.sh --push`；推送后用 `docker buildx imagetools inspect` 获取远端 digest，结果写入 `results/2026-12-29-tacimg-vitasoy-cola-tube-pirl/image/push-validation.json`。
- TensorBoard：本地目录 `${ROOT}/results/2026-12-29-tacimg-vitasoy-cola-tube-pirl/train`。
- SwanLab：`logger_backends` 中启用 `swanlab`，模式为 `online`。
- `--run` 会从仓库根目录 `.env` 只读取 `HF_TOKEN`、SwanLab 凭据和代理变量；token 只通过容器环境变量传递，不写入命令、日志、Dockerfile、镜像层或 Git。

## 8. Checkpoint、导出和 Hugging Face

- `tools/maintain.py` 只接受带有完整 `multi_task_state.json`、完整 DCP、`trainable_weights.pt`、无损 shard 和有限值 adapter 权重的 checkpoint；不完整或校验失败的保存点不会导出或上传。
- 每个整百全局 step（`100/200/300/400`）先调用 `export_openpi_lora_for_t2vla`，确认导出成功并确认 `action_expert_lora_adapter/adapter_config.json` 与 `adapter_model.safetensors` 都存在后，才创建完成标记。
- Hugging Face 只上传 `action_expert_lora_adapter/`，远端路径为 `adapters/global_step_N/action_expert_lora_adapter/`；不会上传 `global_step_N/`、DCP、优化器、随机数状态、`trainable_weights.pt`、merged model 或未完成导出目录。
- 启动时通过 `HF_TOKEN` 的 `whoami()` 得到 owner，并创建 `<owner>/2026-12-29-tacimg-vitasoy-cola-tube-pirl`；使用 `private=False`，若同名仓库已存在且为 private 则停止，不自动改变可见性。
- 本地滚动保留所有完整整百 step 保存点，以及最新的两个完整保存点；未完成或无法审计的目录不删除，训练可从最新完整 checkpoint 继续。
- 自动续训逻辑先寻找最新完整全局 step：`0–<200` 运行 Stage 1，达到 `global_step_200` 后自动运行 Stage 2 至 `global_step_400`；中断后再次执行 `--run` 会从该保存点恢复，而不是从头开始。
- 预检查：`bash experiments/2026-12-29-tacimg-vitasoy-cola-tube-pirl/run_stage12.sh --check`；只做 shell/Python/YAML/JSON 静态检查，不启动 Docker、训练或 Hugging Face 上传。

## 9. 配置启动方式

所有启动、续训、镜像内训练和阶段切换都通过 `run_stage12.sh` 完成，不再直接调用 `train_embodied_agent.py`。先在工作区根目录准备模型和镜像：

```bash
export ROOT=/path/to/VTLA-RL
cd "$ROOT"

# 只从 .env 读取 HF_TOKEN，不把 token 写入命令或仓库
source <(sed -n -E '/^[[:space:]]*(export[[:space:]]+)?HF_TOKEN=/p' "$ROOT/.env")
: "${HF_TOKEN:?请在 $ROOT/.env 中设置 HF_TOKEN}"
HF_TOKEN="$HF_TOKEN" hf download \
  Demomasterlqx/VTLA-RL-sft-lora-task927-firm-mixed-tacimg-nostate-force005-60k \
  --include 'step_60000/*' \
  --local-dir "$ROOT/models/task927-firm-mixed-tacimg-sft-force005-60k"

# 拉取已构建并发布的实验镜像；也可以改用下面的 --build 本地重建
docker pull ccr.ccs.tencentyun.com/vtla/vtla:0.12.1
docker image inspect ccr.ccs.tencentyun.com/vtla/vtla:0.12.1 \
  --format '{{index .Config.Labels "org.vtla.version"}}'
```

执行预检查并启动两阶段续训：

```bash
bash experiments/2026-12-29-tacimg-vitasoy-cola-tube-pirl/run_stage12.sh --check

tmux new-session -A -s 2026-12-29-tacimg-vitasoy-cola-tube-pirl
# 在该 tmux 会话内执行：
bash experiments/2026-12-29-tacimg-vitasoy-cola-tube-pirl/run_stage12.sh --run
```

如需从当前源码重建并推送镜像，使用同一个脚本：

```bash
bash experiments/2026-12-29-tacimg-vitasoy-cola-tube-pirl/run_stage12.sh --build
bash experiments/2026-12-29-tacimg-vitasoy-cola-tube-pirl/run_stage12.sh --push
```

`--run` 会自动执行 Stage 1 `0 -> 200`，完成后从最近审计通过的完整 checkpoint 续训 Stage 2 `200 -> 400`；中断后重复同一命令即可继续。脚本会自动准备 public Hugging Face 仓库、只上传已完成导出的 adapter，并保留所有完整整百 step 保存点及最近两个完整保存点。实际恢复路径由脚本根据审计结果覆盖 `runner.resume_dir`，不需要手动填写 Stage 2 的 checkpoint 路径。
