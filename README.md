# Strategy-Rule-Optimization (SRO)

两阶段反思式自进化 Prompt 优化框架。Task LM + Reflection LM 双模型，
训练期反思产出短期规律 + 长期策略并迭代，测试期按相似度匹配规律、
未命中时触发动态学习。

```
┌──────────────── 阶段一：训练与反思迭代 ────────────────┐
│  TaskLM(训练集) ──► 轨迹+结果 ──► ReflectionLM 反思   │
│                                          │            │
│            ┌─────────────┴─────────────┐  │            │
│            ▼                          ▼  │            │
│   短期规律(可检索)            长期策略   │            │
│            │                          │  │            │
│            └─────────► 用长期策略迭代 TaskLM prompt ◄──┘
│                        (候选→打分→筛选)  闭环
└──────────────────────────────────────────────────────┘
┌──────────────── 阶段二：测试与推理 ───────────────────┐
│  测试题 ──向量检索──► 短期规律池                        │
│     │                                                  │
│     ├─ 命中 ─► 例子 + 长期策略 ─► TaskLM ─► 回答       │
│     └─ 未命中 ─► 动态学习(待考虑)                       │
│                  临时归纳规律 → 临时入库 → 第二轮测试    │
│                  ─► TaskLM ─► 回答                      │
└──────────────────────────────────────────────────────────┘
```

## 安装

```bash
pip install -e .
```

当前为纯 Python 框架，无第三方硬依赖。

## 使用

```bash
# 占位演示（验证两阶段数据流与分支逻辑）
python main.py --demo
```

## 结构

| 文件 | 内容 |
|------|------|
| `sro/llm.py` | `TaskLM` / `ReflectionLM` / `Embedder` + 数据结构（`Trace`/`Result`/`Example`/`Strategy`） |
| `sro/knowledge.py` | `KnowledgeBase`：短期规律检索 + 长期策略存储 + 临时入库机制 |
| `sro/engine.py` | `SROEngine`：`train_and_reflect()`（阶段一闭环）+ `inference()`（阶段二匹配/不匹配） |
| `main.py` | 演示入口 |

## 接入真实模型

替换 `sro/llm.py` 中各 `_call_llm()` 占位（已用注释标明接入点），
`Embedder.embed()` 替换为真实 embedding（OpenAI / sentence-transformers），
`KnowledgeBase.retrieve()` 可换 FAISS/Chroma。

## 带 RL 模式（可选）

安装分两种情况，按 NVIDIA 驱动版本选。都要 Python >= 3.11 的环境；
`RL_MODE=off`（默认）时完全不需要这些依赖。TRL 低于 0.26 时 RL 模式会在训练
开始前报错并说明原因。

- **驱动 580 及以上**：`pip install -r requirements.txt -r requirements-rl.txt`。
  装的是 TRL 1.19.0、peft >= 0.18、vLLM 0.34.0。
- **驱动低于 580（例如 550）**：`pip install -r requirements.txt -r requirements-rl-cu129.txt`。
  装的是 vLLM 0.32.0+cu129 和 CUDA 12.9 构建的 torch 2.13.0、torchcodec 0.16.0+cu129。

vLLM 的默认构建是 CUDA 13，CUDA 13 的程序要驱动 580 及以上，所以老驱动上不能
直接 `pip install vllm`，只能用标了 `+cu129` 的变体；最新的变体是 0.32.0+cu129。
torch、torchvision、torchaudio、torchcodec 必须来自同一个源，并且与 vLLM 的 CUDA
构建一致。混着装会在导入时报 `operator torchvision::nms does not exist`，或者
`Could not load this library: .../torchcodec/libtorchcodec_image.so`。torchcodec 尤其
容易装错：vLLM 对它的要求没有上限，pip 会越过 cu129 源里较低的 0.16.0+cu129，
选 PyPI 上更高的 0.17.0（CUDA 13 构建）。已经这样装了的机器上只换它一个：

```bash
pip install --no-deps --index-url https://download.pytorch.org/whl/cu129 "torchcodec==0.16.0+cu129"
```

最短命令：

```bash
python main.py --dataset gsm8k --gepa-split --evo-mode gepa --rl-mode rl_only --rl-model-path /path/to/Qwen3-1.7B
```

注意事项：

- RL 模式下评测端点（`vllm serve`）由程序自己起停，运行期间不要在
  同一张 GPU 上另起其他 vLLM。评测服务默认最多占 90% 显存，起服务之前
  会按当时的空闲显存自动收缩（日志里 `[RL] GPU memory before evaluation: ...`
  一行），所以同一张卡上还有别的进程占着显存也能起来；
  `--rl-eval-gpu-mem-util` 设的是上限。
- 评测端点只经 `127.0.0.1` 访问，不读环境变量里的 HTTP 代理
  （`http_proxy` / `all_proxy`）。`.env` 里其他端点走不走代理仍由环境变量
  决定，和以前一样。
- 评测服务默认带 `VLLM_USE_FLASHINFER_SAMPLER=0`，用 vLLM 自带的采样。vLLM 默认
  用 FlashInfer 采样，第一次用到时要用 nvcc 现场编译一段 CUDA 代码，机器上的
  系统 nvcc 太旧或没有时服务在预热阶段就退出。确实要用它，就在运行前
  `export VLLM_USE_FLASHINFER_SAMPLER=1`。
- 评测服务起不来时，报错信息里除了日志末尾，还有日志里像是根因的行。
- `TASK_MODEL` 在 RL 模式下不生效：任务模型就是 `RL_MODEL_PATH` 指定的
  本地模型（反思模型仍走平时的端点）。
- `rl` 块里的 `gpu_seconds` 只计训练调用；RL 模式下的标准评测仍走平时
  的流程，开着 patterns 和动态学习时每道未命中规律的测试题都会触发一次
  反思模型调用（RL 模式下规律库是空的，也就是每道题一次），不计入 RL 采样数。
- RL 模式下所有评测一律关思考，不受 `TASK_ENABLE_THINKING` 影响。
- `RL_GRPO_OVERRIDES` 可透传额外的 `GRPOConfig` 字段；决定采样预算和
  思考开关的键会被拒绝（`max_steps`、`generation_batch_size`、
  `steps_per_generation`、`num_generations`、`per_device_train_batch_size`、
  `gradient_accumulation_steps`、`vllm_max_model_length`、`output_dir`、
  `seed`、`chat_template_kwargs`）。

真机自检分三步。先跑环境自检，它逐项报告 Python、各个库的版本、PyTorch 能否
看到显卡、torch 与 torchvision / torchaudio / torchcodec 是否配套、vLLM 的构建是否适配本机
驱动、模型路径和端口，并指出问题出在哪，最后一行是 ENV OK
才往下跑：

```bash
python scripts/rl_env_check.py --model-path /path/to/Qwen3-1.7B --port 8765
```

然后用 `scripts/check_prompt_parity.py` 核对 RL 训练侧与评测侧的提示渲染 /
判分是否一致；跑完实验用 `scripts/collect_results.py` 把多个 run 的
summary.json 汇成一张对比表。
