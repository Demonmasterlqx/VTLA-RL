# 2026-12-6-taimg-pirl-force-reduce

使用 TacImage、no-state、无副词的 PiRL/PPO，联合训练 Vitasoy 和 Coca-Cola。每任务保留 64 个环境，共 128 个环境；Stage1 训练 200 轮，Stage2 追加 2,000 轮，累计到 `global_step_2200`。这里的 step 指 rollout 轮次，不是优化器更新次数。

原训练已由训练者报告完成 step2200；下文新增累计续训至 step6200 的入口。0.11.2 的构建与校验结果以 `results/2026-12-6-taimg-pirl-force-reduce/image/release-validation.json` 为准；续训尚未启动。静态检查和镜像验证不代表多卡恢复或策略效果已经验证。

## 基模与 Hugging Face 下载

基模目录为 `models/task820_firm_mixed_pi05_tacimg_nostate_force005_sft_2a800_30k_20261017-221823`，训练配置的 `actor.model.model_path` 应指向其 **`step_30000` 子目录**。

- HF 仓库：[Demomasterlqx/task820_firm_mixed_pi05_tacimg_nostate_force005_sft_2a800_30k_20261017-221823](https://huggingface.co/Demomasterlqx/task820_firm_mixed_pi05_tacimg_nostate_force005_sft_2a800_30k_20261017-221823)。
- 固定 revision：`4f03949602ea7115970a5c58fa1c73363eb1fe35`。
- 权重：`step_30000/model.safetensors`，SFT step30000 的 EMA merged-LoRA 导出。
- 归一化资产：`step_30000/assets/pi05_horizon50_tacimg_task820_firm_mixed/norm_stats.json`。

**如果本地基模不存在或文件不完整，必须先从 HF 下载该固定版本，再启动训练。** 在工作区根目录执行以下命令；先加载 `.env`，由 HF CLI 读取其中导出的 `HF_TOKEN`。下载整个 `step_30000`，保留配套配置、归一化和导出元数据。

```bash
set -a
source .env
set +a

hf download \
  Demomasterlqx/task820_firm_mixed_pi05_tacimg_nostate_force005_sft_2a800_30k_20261017-221823 \
  --revision 4f03949602ea7115970a5c58fa1c73363eb1fe35 \
  --include 'step_30000/*' \
  --local-dir models/task820_firm_mixed_pi05_tacimg_nostate_force005_sft_2a800_30k_20261017-221823
```

## 训练约定

本实验训练 action-expert LoRA 和 value head，不启用 SFT co-training、TacCoRL marker encoder 或 cross-attention。

| 项目 | 配置 |
|---|---|
| 环境 | `Isaac-RealWorld-GentleGrasp-XarmUmi-Hybrid-Tactile-v0`，gentle_grasp Task6 |
| GPU | 单节点 8 卡；actor、rollout、env 均分配 `0-7` |
| 环境规模 | Vitasoy 64 + Coca-Cola 64；8 个 env worker，每 worker 16 环境 |
| Batch | micro 48 × actor world 8 × 梯度累积 1 = global 384 |
| 观测 | 主相机、腕相机、左右各 8 帧触觉历史拼图，共 3 路图像；`tactile_streams: []` |
| no-state | `discrete_state_input: false`；EEF/gripper 状态仍用于动作坐标转换 |
| 动作 | horizon 50，执行 chunk 10，去噪 10 步，13 维动作 |
| 每轮长度 | 300 环境控制步，rollout_epoch=1 |
| 训练模块 | action-expert LoRA rank 32 + value head；其余基模参数冻结 |
| 优化器 | AdamW；LoRA LR 1e-6，value LR 1e-4；betas 0.9/0.95，eps 1e-8，weight decay 0.01，grad clip 1 |
| 调度 / 精度 | constant、无 warmup、seed 42；冻结 BF16、可训练 FP32、BF16 autocast |
| 分布式 / 显存 | FSDP full_shard；actor/rollout offload；gradient checkpointing **enabled**，non-reentrant |
| 周期评估 | 关闭：`env.eval: null`，`val_check_interval: -1` |
| 日志 | SwanLab cloud + 本地 TensorBoard；project `VTLA-RL`，name `2026-12-6-taimg-pirl-force-reduce` |


| 阶段 | 累计 rollout 轮次 | Vitasoy 质量 | Coca-Cola 质量 | 奖励 |
|---|---:|---:|---:|---|
| Stage1 | 0→200 | 0.10 kg | 0.20 kg | 成功奖励 1，关闭力奖励 |
| Stage2 | 200→2200 | 0.10–0.60 kg | 0.15–0.25 kg | 成功奖励 1 + 归一化力奖励 × 10 |

Stage2 从 Stage1 的完整 `global_step_200` 恢复，累计上限设为 2200。两个阶段均使用 XY ±1 cm 随机化。Stage2 的归一化力项截断到 **`[0,1]`**（`min_reward: 0.0`、`max_reward: 1.0`），乘系数后为 `[0,10]`；Vitasoy 的 min/max_effort 为 2/36 N，Coca-Cola 为 4/12 N。力使用 `abs(Lz)+abs(Rz)`，保留双指接触有效性判定、`min_valid_samples: 4` 和 `contact_epsilon: 1.0`。

## 自动保存、导出与上传

每 10 轮保存一次；完整续训点包含恢复所需的模型、优化器、调度器、随机数与多任务状态。滚动策略为：

| 续训点类别 | 本地保留内容 |
|---|---|
| 最近两个非整百点 | 完整续训状态 |
| 最近两个整百点 | 完整续训状态 |
| 更早的整百点 | 仅保留导出所需内容，移除优化器、DCP 等完整恢复数据 |
| 更早的非整百点 | 删除 |

例如完成 step430 后，300、400、420、430 保留完整状态，100、200 仅保留导出所需内容。Stage1 终点 200 不永久保留完整状态。

导出所需内容包括 `actor/model_state_dict/trainable_weights.pt`、该 checkpoint 的已解析训练配置与元数据、固定基模和配套 norm/provenance；共享依赖只需保留一份，须保持可定位和哈希一致。精简后的整百点只能用于导出，不能用于完整续训。

每 100 轮及最终 step2200 调用现有 `export_openpi_lora_for_t2vla.py`，生成 T2-VLA bundle；中间点使用 `--allow_non_final`。**自动上传仅上传已导出且通过加载与哈希校验的 bundle**，不上传完整续训点或原始 trainable sidecar。bundle 的基模为外部固定依赖，消费端仍须准备上述基模。

保存完成标记是 runner 在全部 actor 保存结束后原子写入的 `multi_task_state.json`。维护进程仅处理带该标记的点；导出或上传未完成的整百点暂缓精简，失败保留本地产物。上传最多重试 3 次；持续失败或导出校验失败会终止本次训练尝试，修复后恢复同一个 run。HF 上传使用 `.env` 中的 `HF_TOKEN`，目标仓库通过 `HF_REPO_ID` 指定，仓库须提前创建并授予写权限。

完整点通过 DCP 元数据、分片长度和 trainable sidecar 校验后记录 `checkpoint.json`；每个点保存自己的 `train_config.yaml`，避免 Stage2 覆盖 TensorBoard 配置后失去 Stage1 的导出参数。精简前写入 `export_only.json`，中断后继续完成精简。临时 merged 权重在 bundle 加载成功后删除；bundle 和上传 revision/远端哈希回执保留。

## 构建、预检与启动

配置：[stage1.yaml](../../RLinf/examples/embodiment/config/2026-12-6-taimg-pirl-force-reduce/stage1.yaml)、[stage2.yaml](../../RLinf/examples/embodiment/config/2026-12-6-taimg-pirl-force-reduce/stage2.yaml)。启动、维护、镜像构建工具及测试全部在本实验目录，运行产物在同名 `results/` 下。

在工作区根目录构建；工具使用 `0.11.0` 版本标签的本地基底增量构建 `0.11.2`，无网络安装，保留基底的 SwanLab 0.10.6，重新应用 RLinf/T2-VLA transformers 补丁，不修改 IsaacLab：

```bash
python3 experiments/2026-12-6-taimg-pirl-force-reduce/tools/prepare_image.py --build
bash experiments/2026-12-6-taimg-pirl-force-reduce/run_stage12.sh --dry-run
```

镜像按 `0.11.2` 版本号判断，续训版本记录在 `_launcher/run_image_version`。启动不比较镜像 ID、digest 或本地/镜像源码哈希；源码清单仅作构建记录。容器使用镜像内的脚本和配置，修改训练代码后须重新构建该版本。

启动脚本使用 Docker。确认模型、环境和训练约定后，在目标机器准备 `.env` 中的 `HF_TOKEN`、`SWANLAB_API_KEY`，并设置：

```bash
export HF_REPO_ID='XiangXiao128/2026-12-6-taimg-pirl-force-reduce'
export SWANLAB_WORKSPACE='VTLA-RL'
bash experiments/2026-12-6-taimg-pirl-force-reduce/run_stage12.sh --check
tmux new-session -s tacimg-pirl-force-reduce
# 在该 tmux 会话内执行：
bash experiments/2026-12-6-taimg-pirl-force-reduce/run_stage12.sh --run
```

`--check` 核对镜像版本、解析配置、基模/norm 哈希及恰好 8 张可见 GPU，不启动环境 worker。`--run` 从最新完整且通过校验的续训点恢复，自动切换 Stage1/2；精简点不会被当作续训点。GPU UUID 只决定容器可见的物理设备，RLinf 的分配始终由 YAML placement 控制。

维护或上传失败后，可先修复凭据、网络或空间，再单独执行以下命令补齐导出/上传及滚动清理；不启动训练、不分配 GPU：

```bash
bash experiments/2026-12-6-taimg-pirl-force-reduce/run_stage12.sh --maintain
```

`--run` 每 15 秒检查训练进程、有限 loss、TensorBoard step 和维护进程；监督、阶段完成与云端验收统一使用纯 PPO 的 `train/actor/total_loss`，一小时无新训练指标则停止该次尝试。SwanLab run ID 保存在 `_launcher/identity.json`，跨阶段及恢复复用。最终 step2200 要通过完整点检查、bundle 加载、HF 远端文件及哈希核对、SwanLab/TensorBoard 的 2200 轮日志对照，才写入 `validation/completed.json`。容器退出时释放本次运行的 worker；不操作其他容器。

启动时自动建立 `Record/experiments/` 报告，记录参数文件、命令、每次尝试日志、SwanLab 链接和完成总时长。

## 从 step2200 续训到 step6200

新增 [stage2_6200.yaml](../../RLinf/examples/embodiment/config/2026-12-6-taimg-pirl-force-reduce/stage2_6200.yaml)，继承原 Stage2，仅将累计 `max_steps/max_epochs` 改为 **6200**，默认从 `global_step_2200` 恢复，日志从 step2200 继续，即追加 **4000 轮**。8 卡共置、每任务 64 环境、global batch 384、基模、优化器和学习率、力奖励 `[0,1] × 10`、gradient checkpointing **enabled** 均沿用原配置。

在原训练机器、原工作区运行，保留同名 `results/2026-12-6-taimg-pirl-force-reduce/` 目录。所需内容为完整的 `global_step_2200`（模型、优化器、调度器、RNG、多任务状态）、`_launcher/identity.json`、`config/`、`env/`、历史 `train/tensorboard/` 和上传回执。只有 HF 导出的 bundle 或精简后的整百点不能完整续训；换机器时须迁移这些运行产物和基模，容器内路径保持一致。

沿用原 `HF_REPO_ID` 和 `SWANLAB_WORKSPACE`，不修改或删除 `_launcher/identity.json`。脚本读取其中原 `run_id`，检查原云端实验存在，并设置 `SWANLAB_RESUME=must`；project、实验名、日志目录均保持不变，不会因为续训生成新 ID。原训练进程结束后再启动，避免两个进程同时写同一实验。

先更新脚本、配置并重新构建本地 `0.11.2`；镜像仍按版本号判断，旧版同名镜像不包含续训入口。在工作区根目录执行：

```bash
python3 experiments/2026-12-6-taimg-pirl-force-reduce/tools/prepare_image.py --build
bash experiments/2026-12-6-taimg-pirl-force-reduce/run_stage12.sh --dry-run --extend-to-6200
bash experiments/2026-12-6-taimg-pirl-force-reduce/run_stage12.sh --check --extend-to-6200
tmux new-session -A -s tacimg-pirl-force-reduce
# 在该 tmux 会话内执行：
bash experiments/2026-12-6-taimg-pirl-force-reduce/run_stage12.sh --run --extend-to-6200
```

首次从完整 step2200 恢复；续训中断后仍用同一命令，从最新完整点继续。缺少原身份文件、没有 step2200 或更晚的完整点、上传仓库或 SwanLab workspace 改变时拒绝启动。预检单独保存 `config/stage2_6200.yaml`，保留原 `stage1.yaml`、`stage2.yaml`；新增 checkpoint 记录续训配置，旧 checkpoint 的配置与导出记录不改写。不加 `--extend-to-6200` 的原入口仍以 2200 为终点。

继续每 10 轮保存、每 100 轮导出并上传 bundle，保留最近两个非整百完整点和最近两个整百完整点；更早整百点按原规则精简。step2200 不永久保留完整状态。终验等待 step6200 完整点及其 bundle 上传回执，对照同一 SwanLab run 和 TensorBoard 的 step0–6199。原 `completed.json`、`cloud.json` 在续训启动时分别归档为 `completed-2200.json`、`cloud-2200.json`（若存在），新 `completed.json` 仅在 step6200 终验通过后生成；Record 继续追加到原报告。

| 产物 | `results/2026-12-6-taimg-pirl-force-reduce/` 下的路径 |
|---|---|
| 固定解析配置、场景副本 | `config/`、`env/` |
| 启动与维护日志 | `_launcher/launcher.log`、`_launcher/maintenance.log` |
| 每次训练尝试日志 | `train/attempts/` |
| 本地指标与云端同步日志 | `train/tensorboard/`、`train/swanlab/` |
| 续训点 | `train/2026-12-6-taimg-pirl-force-reduce/checkpoints/` |
| 可加载的推理 bundle | `bundles/global_step_<N>/` |
| 导出加载校验、完成状态 | `validation/` |
| HF revision、文件哈希回执 | `uploads/<N>.json` |

维护与日志回归检查使用临时文件，不依赖配置、模型或数据集。在镜像中使用 RLinf 环境运行（包含 TensorBoard 和 SwanLab）：

```bash
RLinf/.venv/bin/python -m unittest discover -s experiments/2026-12-6-taimg-pirl-force-reduce/tests -v
bash -n experiments/2026-12-6-taimg-pirl-force-reduce/run_stage12.sh
```
