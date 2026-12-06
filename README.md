# NAV2 · 视觉 LoRA 与视觉关键帧 Memory v2

在原生 NAV2 上从 Qwen3.5-4B 基础权重开始训练。输入是单目 RGB、指令、最近 16 个已执行动作和同一路径的历史视觉记忆。模型预测热图及候选格上的三步动作。训练和闭环评测入口为 `memory_vit/run.py`。

| 模块 | 更新方式 | 峰值 LR |
|---|---|---:|
| Qwen 语言注意力 | 沿用 40 个投影上的 LoRA，rank 8、α 16 | 6e-5 |
| Qwen ViT | 每个视觉 Transformer block 的 attn.qkv、attn.proj、mlp.linear_fc1、mlp.linear_fc2，LoRA rank 16、α 16、dropout 0。原 ViT 权重、patch embedding 和 merger 冻结 | 2e-5 |
| 输入投影、NAV2 网格解码器、双头、v2 Memory 压缩器和读取器 | 联合训练 | 6e-5 |

三个参数组均用 30 个优化器更新步线性升到峰值，再按整个数据预算做余弦衰减至峰值的 10%。AdamW β=(0.9,0.999)，weight decay 0.01，全局梯度裁剪 1，全局 batch 32。视觉 LR 和 rank 是本次待验证的实验设置。

## 数据如何连到 Memory

HF 的全量快照含 30,752 个训练 episode 和 9,076,146 条索引状态。准备程序遍历全部 12 份训练索引，以三步动作块的起点（step % 3 == 0）组成决策池，按池大小换算本次总步数。每 40 次均衡抽样中，纯 FFF、其他前进、左、右、STOP 分别占 3、9、12、12、4 个位置。池中各状态按固定种子抽取，允许重复。准确池大小和实际总步数写在 release-index.json。

祖先键由源 archive、scene、episode、指令和当前动作前缀组成。只读当前分支的严格祖先，缺失的祖先跳过；分叉后的兄弟节点不进入历史。每两次决策写一帧，当前步预测后才写入；历史保留近期 16 帧和远期 16 帧。每帧经当前 ViT、2×2 池化和指令调制的压缩器生成 4 个 1024 维 token，由第二层网格解码器门控读取。训练沿用 20% 整段记忆丢弃，否则逐帧以 10% 概率丢弃。

**原训练数据可直接复用。** 本地生成的 SQLite 保存祖先位置。训练时从 HF 快照的 TAR 读取历史 JPEG，每次用当前视觉 LoRA 重新编码，并对历史侧回传梯度。只有冻结的原始 Qwen 纯文本指令向量离线预计算。闭环评测按实际执行的轨迹建立记忆。

## 1. 已有 HF 全量数据，从这里开始

以下命令在 Linux 的 Bash 中执行。训练从公开的 Qwen3.5-4B 基础权重初始化，所需的 Memory 索引和文本缓存由第 2 节从本地数据生成。先克隆本实验仓库：

```bash
git clone https://github.com/WaltzZ105/nav2-vit-lora-memory.git
cd nav2-vit-lora-memory
```

把下面四个绝对路径换成接手机器上的位置。`DATA` 指向已下载快照中**直接含有 dataset_release.json 的那一层**。保留 TAR 和原有目录结构。如果数据通过 HF 的缓存机制下载，填具体的快照目录。

```bash
export DATA=/data/nav2-aligned              # 已有 HF 全量数据，训练只读
export MODEL=/data/models/Qwen3.5-4B        # Qwen 基础权重和 processor 所在目录
export WORK=/data/nav2-memory-index        # 可写，本机一次性生成的索引和文本缓存
export RUN=/data/runs/nav2-vit-lora-memory  # 可写，正式训练日志、断点及评测结果
ls -ld "$DATA"/{dataset_release.json,UPLOAD_COMPLETE.json,CHECKSUMS.jsonl.gz,indexes,shards}
```

使用已发布快照 `b4272d6b3bf188533d452aa044747376ee8dc425`。已有快照直接进入下面的环境准备，整个流程使用本地训练数据。[HF 数据集说明](https://huggingface.co/datasets/WaltzZ105/nav2-r2r-rxr-aligned-20261128)

**训练环境。** 准备 Python 3.12 与适配 GPU 和驱动的 CUDA 版 PyTorch。下面的安装命令使用双 5090 短测时的 Torch 版本。使用已有兼容环境的接手方可以直接核对依赖。

```bash
conda create -y -n nav2-memory python=3.12
conda activate nav2-memory
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c 'import torch,transformers; print(torch.__version__, transformers.__version__, torch.cuda.device_count(), torch.cuda.is_bf16_supported())'
python memory_vit/test_memory_vit.py
```

A800 上若使用 cu124，可将上面的 PyTorch 安装行换为 `python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124`。两套构建任选与硬件兼容的一套。[PyTorch 官方安装版本表](https://pytorch.org/get-started/previous-versions/)

**基础模型。** 已有完整的 Qwen3.5-4B 模型目录时直接设好 `MODEL`。仅当本机缺模型时执行 `hf download Qwen/Qwen3.5-4B --local-dir "$MODEL"`。短测与正式训练均从该基础模型启动，正式训练使用独立的输出目录。

## 2. 准备一次

```bash
python memory_vit/verify_snapshot.py --root "$DATA"
python memory_vit/prepare_release.py --root "$DATA" --out "$WORK"
CUDA_VISIBLE_DEVICES=0 python memory_vit/text_cache.py --work "$WORK" --model "$MODEL"
```

第一条命令逐文件核对 SHA-256。第二条为整个训练集建索引；如已有该版本生成的 release-index.json，直接执行第三条。索引中记录 DATA 的绝对路径。第三条只需一张 GPU，重复执行会校验文本缓存。保持同一个 WORK 和 MODEL 续训。

## 3. 准备闭环评测并先短测

**评测还需三样资源。** HF 训练快照里的分片用于读取观测和标签；Habitat 闭环要根据模型选择的动作重新渲染画面。启动前准备：

| 变量 | 接手方填写的本机路径 |
|---|---|
| `SIM_PY` | 已安装 Habitat-Lab 0.2.4 和 Habitat-Sim 0.2.4 的独立 Python 可执行文件。服务器需能用 EGL 渲染 |
| `EPISODES` | R2R_VLNCE_v1-3_preprocessed 的 `val_unseen/val_unseen.json.gz`。[VLN-CE 官方数据](https://jacobkrantz.github.io/vlnce/data) |
| `SCENES` | 包含 `mp3d/` 的父目录。其下按 `mp3d/<scene>/<scene>.glb` 和对应 `.navmesh` 摆放已授权的 Habitat 场景。[Matterport3D](https://niessner.github.io/Matterport/) |

已有模拟器环境可直接设置下面的路径。新建环境可使用 Python 3.9、Habitat-Sim 0.2.4 headless 构建和 Habitat-Lab v0.2.4；分别按上游对应版本安装。完成模拟器安装后，回到训练环境运行后续命令。短测入口会分别用当前训练 Python 加载 Qwen、用 `SIM_PY` 启动 Habitat。[Habitat-Sim 安装](https://github.com/facebookresearch/habitat-sim/tree/v0.2.4) · [Habitat-Lab 安装](https://github.com/facebookresearch/habitat-lab/tree/v0.2.4)

```bash
export SIM_PY=/path/to/nav2-sim/bin/python
export EPISODES=/data/datasets/R2R_VLNCE_v1-3_preprocessed/val_unseen/val_unseen.json.gz
export SCENES=/data/scene_datasets
"$SIM_PY" -c 'import habitat, habitat_sim; print("Habitat imports OK")'
test -r "$EPISODES" && test -d "$SCENES/mp3d" && echo "Evaluation paths OK"
```

以下示例使用 `nvidia-smi` 中的四张已分配空卡 0–3；如果分配到两张卡，例如 0、1，将后续命令中的 `--gpus 0 1 2 3` 换为 `--gpus 0 1`。两卡、四卡都保持全局 batch 32。

```bash
common=(--model "$MODEL" --work "$WORK" --sim-python "$SIM_PY" --episodes "$EPISODES" \
        --scenes "$SCENES" --gpus 0 1 2 3 --micro 1)
python memory_vit/run.py "${common[@]}" --out "${RUN}-smoke" --every 3 --limit 4 --until-step 3
```

上面的短测会执行三个真实更新、写入断点、释放训练 GPU，再用同一断点进行四条固定 episode 的 Habitat 闭环。每卡 micro=1，四卡累计八次后更新，全局 batch 32。检查 smoke 目录中 train/train.jsonl 的 vision、language 梯度、history_frames 和 gate，以及 eval-000003/summary.json 中的 trace_verified。初始化时记忆门控为零，第一步压缩器梯度可以为零。四条 episode 只检查链路，无法用来判断策略效果。

## 在线查看训练指标

[打开实时结果页](https://github.com/WaltzZ105/nav2-vit-lora-memory/tree/results)。每次完成闭环，原启动命令都会自动更新本轮实验的表格。打开 `val128-…md` 看正式训练；`val4-…md` 等是短测。每行显示步数、成功条数、SR 和 SPL，页首显示 last 和 best。同一输出目录续训沿用同一张表；首次上传成功后，日志中的 `METRICS_PUBLISHED` 和 `$RUN/github-metrics.json` 提供该表的直达链接。

训练机上的 Git 需要使用**接手方自己的 GitHub 账号**并对本仓库有写权限。仓库所有者先给该账号协作者权限，对方接受邀请。按本文的 HTTPS 克隆方式，可在训练机上运行一次 `gh auth login`（选择 GitHub.com 和 HTTPS）和 `gh auth setup-git`；已经配置好 Git HTTPS 写权限或用已授权 SSH 地址克隆的机器可直接开跑。只有汇总数字和随机生成的实验编号会发布到公开的 results 分支。

上传失败时日志会显示 `METRICS_PENDING`，训练继续，下次闭环会补传全部已完成的结果。如果最后一次上传失败，恢复网络或授权后运行 `python memory_vit/publish_metrics.py --out "$RUN"` 即可补传。已启动的旧版控制器会在下次重启后使用新逻辑；也可以在另一终端用新版补传命令同步现有结果。

## 4. 正式训练、恢复与 last / best

在训练环境执行。上面的 shell 数组 common 和环境变量需在同一终端定义。

```bash
python memory_vit/run.py "${common[@]}" --out "$RUN" --every 3000 --limit 128
```

默认每 3,000 个优化器更新和最后一步保存完整可恢复断点，随后跑固定的 128 条 R2R-CE val_unseen。每次选择最多 3 个动作再观察，遇 STOP 终止，最多 220 个原子动作。SR、SPL 以 0–1 表示。评测范围取自版本化的 panel640.json。128 条为过程中选权重的小面板；最终可另跑 640 条，其中包含这 128 条。

- train/train.jsonl 保留逐步损失、各组 LR、梯度裁剪前范数、历史帧数及门控。前 3 步、每 20 步和存档步另存各组裁剪后梯度。
- train/step-XXXXXX/model.pt 包含视觉和语言 LoRA、Memory、双头和投影；配套 rank-*.pt 包含优化器分片及随机状态。使用原基础模型加载。
- eval-XXXXXX/summary.json 保存 SR、SPL 等指标；同目录保存逐 episode 结果和逐决策动作、记忆帧龄。
- `$RUN/last.pt` 指向最近一次完成闭环的权重，`$RUN/best.pt` 指向同一固定面板上 SR 最高的权重；同分保留较早一步。二者都是可直接加载的权重软链接，对应的 `last.json` 和 `best.json` 记录步数、SR、SPL 和原始断点路径。首次完整评测后生成，评测中断时保留上一次完成的选择。
- 旧的 5,000 步间隔实验可在原输出目录切换到 3,000 步间隔。控制器先补完已有断点的待完成评测，之后从最新断点继续到下一个 3,000 的整数倍。
- 中断后在相同资源布局（卡数和 micro）、相同数据、同一 RUN 下重复正式命令。控制器自动恢复最后完整断点；若训练已存档而评测中断，会先补该次评测。未达存档点的更新从上一个存档重做。

单独用 best 跑完整 640 条：

```bash
BEST="$RUN/best.pt"
python memory_vit/evaluate.py --model "$MODEL" --joint "$BEST" --model-python "$(command -v python)" \
  --sim-python "$SIM_PY" --episodes "$EPISODES" --scenes "$SCENES" --gpus 0 1 2 3 \
  --limit 640 --hours 12 --out "$RUN/best-640"
```

## 已验证的运行环境和范围

2026-12-06，在两张 RTX 5090（32 GB）、PyTorch 2.8.0+cu128、Transformers 5.20.2 上，用本仓库收录的同一套训练、恢复及评测代码（[原始验收提交](https://github.com/WaltzZ105/nav2-aligned-ddp/commit/2692520536ac)）运行了实际 Qwen3.5-4B 训练和 Habitat 闭环。第 1 节列出了与这次 5090 短测对应的 PyTorch 构建。本次使用机器已有的模型和模拟器环境。

- 从 HF 已发布的 part-04 提取 4,096 条真实训练状态，R2R 和 RxR 各半，使用独立短测索引和原始 TAR 里的图像及标签。每步全局 batch 32。这个短测覆盖分片读取和祖先检索，全量 12 份索引的构建与长训仍待在目标机执行。
- 完成 3 步训练，保存语言与视觉 LoRA、Memory、双头、输入投影及两个 rank 的优化器分片。重启训练进程，从第 3 步恢复至第 4 步。第 2 步视觉 LoRA 和 Memory 压缩器的裁剪后梯度范数分别为 0.04875 和 3.39e-7。
- 第 3、4 步的权重分别完成相同 2 条 R2R val_unseen 闭环。两次的记忆写入、帧龄、三步动作执行轨迹均通过校验。两次均为 0/2 成功，best.json 按相同 SR 保留第 3 步。该样本量和训练长度仅用于验收执行链路。
- CPU 回归测试另覆盖分支祖先检索、视觉适配器梯度及恢复、训练和在线写入特征一致性、best-SR 选择。
