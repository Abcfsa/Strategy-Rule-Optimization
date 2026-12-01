# -*- coding: utf-8 -*-
"""RL 模式（--rl-mode rl_only）的流水线测试。

按任务顺序追加段落：当前只含任务 3 的配置段落。后续任务在文件末尾
继续追加；这些名字由全局约束预留给后续段落：fresh()（任务 5）、
train_cases / eng / lm / tmp（任务 4）、phase_result()（任务 7）、
FakeEndpoint（任务 8）。
"""
from __future__ import annotations

import io
import os
import sys
import json
import tempfile
import dataclasses

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")

from types import SimpleNamespace

from request_probe import (CASES, CASE_BY_NAME, FakeEmbedder,
                           RecordingClient, build_engine, pin_env)
from sro import Strategy, TaskLM, TrainSample
from sro.config import Config

# ---------------------------------------------------------------------------
# 任务 3：RL_* 配置与校验
# ---------------------------------------------------------------------------

pin_env()
cfg = Config.load()
assert (cfg.rl_mode, cfg.rl_steps, cfg.rl_group_size, cfg.rl_prompts_per_step) == ("off", 20, 8, 8)
assert (cfg.rl_learning_rate, cfg.rl_lora_rank, cfg.rl_max_completion_tokens) == (2e-5, 16, 512)
assert (cfg.rl_temperature, cfg.rl_beta, cfg.rl_loss_type, cfg.rl_use_vllm) == (1.0, 0.0, "dapo", True)
assert (cfg.rl_vllm_gpu_mem_util, cfg.rl_port, cfg.rl_grpo_overrides) == (0.25, 8000, {})
cfg.rl_model_path = "/m/Qwen3-1.7B"
cfg.validate_rl()                      # 默认值加上模型路径就合法
cfg.rl_model_path = "/m/Qwen3-1.7B/"
cfg.validate_rl()                      # 带尾部斜杠的目录
# HuggingFace 缓存目录的最后一段是提交哈希，只看最后一段会误判（真机上踩到过）
cfg.rl_model_path = ("/home/user/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/"
                     "snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/")
cfg.validate_rl()
cfg.rl_model_path = "Qwen/Qwen3-1.7B"  # HF id 也可以
cfg.validate_rl()

os.environ["RL_GRPO_OVERRIDES"] = '{"epsilon_high": 0.28, "scale_rewards": "batch"}'
assert Config.load().rl_grpo_overrides == {"epsilon_high": 0.28, "scale_rewards": "batch"}
os.environ["RL_GRPO_OVERRIDES"] = "{not json"
try:
    Config.load(); bad = ""
except ValueError as e:
    bad = str(e)
assert "RL_GRPO_OVERRIDES" in bad
del os.environ["RL_GRPO_OVERRIDES"]

def rl_error(**over):
    c = Config.load()
    c.rl_model_path = "/m/Qwen3-1.7B"     # 其余字段保持默认且合法，只让被测的那一项不合法
    for k, v in over.items():
        setattr(c, k, v)
    try:
        c.validate_rl()
    except ValueError as e:
        return str(e)
    raise AssertionError(f"validate_rl() accepted {over}")

assert "RL_MODEL_PATH" in rl_error(rl_model_path="")
assert "qwen" in rl_error(rl_model_path="/models/llama-3b")   # 整条路径里都没有 qwen
assert "RL_GROUP_SIZE" in rl_error(rl_group_size=1)
assert "RL_STEPS" in rl_error(rl_steps=0)
assert "RL_PROMPTS_PER_STEP" in rl_error(rl_prompts_per_step=0)
assert "RL_LEARNING_RATE" in rl_error(rl_learning_rate=0)
assert "RL_PORT" in rl_error(rl_port=80)
assert "RL_MODE" in rl_error(rl_mode="rlonly")   # 拼错的模式值不能静默走 RL 路径
assert cfg.rl_eval_gpu_mem_util == 0.9           # 评测端点的显存占比默认 0.9
assert "RL_EVAL_GPU_MEM_UTIL" in rl_error(rl_eval_gpu_mem_util=1.5)
print("rl config: OK")

# ---------------------------------------------------------------------------
# 任务 4：数据行和奖励函数
# ---------------------------------------------------------------------------

from sro.rl.data import render_train_rows
from sro.rl.reward import completion_text, make_correctness_reward

# 只用 gsm8k / math500 的用例：引擎绑定的是这两个数据集的混合，格式和判分器都按样本标签分派
train_cases = [c for c in CASES if c["name"] != "mutate" and c["sample"].dataset in ("gsm8k", "math500")]
assert len(train_cases) == 9                         # 含一条答错的 gsm8k_wrong
eng = build_engine("gsm8k+math500", strategy="Check the algebra.")
lm = eng.task_lm
tmp = tempfile.mkdtemp()

rows = render_train_rows([c["sample"] for c in train_cases], lm)
assert list(rows[0]) == ["prompt", "gold", "answer_type", "dataset"]
assert len(rows) == 9
for row, c in zip(rows, train_cases):
    assert row["prompt"] == lm.render_messages(c["sample"].problem, None, c["sample"].dataset)
    assert (row["gold"], row["answer_type"], row["dataset"]) == \
        (c["sample"].answer, c["sample"].answer_type, c["sample"].dataset)
assert {r["dataset"] for r in rows} == {"gsm8k", "math500"}

# 奖励 == TaskLM.run 的判定
rec = RecordingClient()
lm.client = rec
comps = [[{"role": "assistant", "content": c["raw"]}] for c in train_cases]
cols = {k: [r[k] for r in rows] for k in ("gold", "answer_type", "dataset")}
reward = make_correctness_reward(lm.judge_output, log_path=os.path.join(tmp, "rollouts.jsonl"))
rewards = reward(prompts=[r["prompt"] for r in rows], completions=comps,
                 completion_ids=None, **cols)
expected = []
for c in train_cases:
    rec.raw = c["raw"]
    expected.append(1.0 if lm.run(c["sample"].problem, gold_answer=c["sample"].answer,
                                  sample_dataset=c["sample"].dataset).result.correct else 0.0)
assert rewards == expected and 0.0 in rewards and 1.0 in rewards
# 输入逆序，奖励跟着逆序：gold 和 completion 不能错位
rev_cols = {k: v[::-1] for k, v in cols.items()}
rev = reward(prompts=[r["prompt"] for r in rows][::-1], completions=comps[::-1],
             completion_ids=None, **rev_cols)
assert rev == rewards[::-1]

lines = [json.loads(x) for x in open(os.path.join(tmp, "rollouts.jsonl"), encoding="utf-8")]
assert len(lines) == 2 * len(rows)   # 每判一条追加一行；上面调了两次
assert set(lines[0]) == {"step", "system", "user", "completion", "gold", "answer", "correct", "reward"}

assert completion_text("plain") == "plain"
assert completion_text([{"role": "assistant", "content": "ab"}]) == "ab"
assert completion_text([{"role": "assistant", "content": [
    {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]) == "ab"
print("rl data + reward: OK")

# ---------------------------------------------------------------------------
# 任务 5：TRL 的参数和调用
# ---------------------------------------------------------------------------

from types import SimpleNamespace
from sro.rl.trainer import ALGORITHM_KEYS, PROTECTED_KEYS, algorithm_record, build_grpo_kwargs

def fresh(**over):
    """Config.load() 每次都新建对象，不碰 get_config() 的单例，所以各段测试互不污染。"""
    c = Config.load()
    for k, v in over.items():
        setattr(c, k, v)
    return c

kw = build_grpo_kwargs(fresh(), seed=7, output_dir="out", max_model_len=1024)
assert kw["max_steps"] == 20 and kw["num_generations"] == 8 and kw["seed"] == 7
assert kw["per_device_train_batch_size"] == 8 and kw["gradient_accumulation_steps"] == 8
assert kw["per_device_train_batch_size"] * kw["gradient_accumulation_steps"] == 8 * 8   # 每步 64 次采样
assert kw["chat_template_kwargs"] == {"enable_thinking": False}
assert (kw["loss_type"], kw["beta"], kw["num_iterations"]) == ("dapo", 0.0, 1)
assert (kw["learning_rate"], kw["temperature"], kw["max_completion_length"]) == (2e-5, 1.0, 512)
assert kw["lr_scheduler_type"] == "constant" and kw["warmup_steps"] == 0
assert kw["use_vllm"] is True and kw["vllm_mode"] == "colocate"
assert kw["vllm_max_model_length"] == 1024 and kw["vllm_gpu_memory_utilization"] == 0.25
assert kw["report_to"] == [] and kw["save_strategy"] == "no" and kw["output_dir"] == "out"
assert "max_prompt_length" not in kw          # TRL 1.19 没有这个字段

kw = build_grpo_kwargs(fresh(rl_use_vllm=False), seed=7, output_dir="out", max_model_len=None)
assert kw["use_vllm"] is False and "vllm_max_model_length" not in kw

kw = build_grpo_kwargs(fresh(rl_grpo_overrides={"epsilon_high": 0.28, "scale_rewards": "batch"}),
                       seed=7, output_dir="out", max_model_len=1024)
assert kw["epsilon_high"] == 0.28 and kw["scale_rewards"] == "batch"

for key in sorted(PROTECTED_KEYS):
    try:
        build_grpo_kwargs(fresh(rl_grpo_overrides={key: 1}), seed=7, output_dir="out", max_model_len=1024)
        rejected = ""
    except ValueError as e:
        rejected = str(e)
    assert "RL_GRPO_OVERRIDES" in rejected and key in rejected, key

try:
    build_grpo_kwargs(fresh(rl_grpo_overrides=[1, 2]), seed=7, output_dir="out", max_model_len=1024)
    rejected = ""
except ValueError as e:
    rejected = str(e)
assert "RL_GRPO_OVERRIDES" in rejected        # 不是 JSON 对象的透传，加载阶段没拦，在这里拦

ns = SimpleNamespace(**{k: i for i, k in enumerate(ALGORITHM_KEYS)}, other="x")
assert algorithm_record(ns) == {k: i for i, k in enumerate(ALGORITHM_KEYS)}
print("rl trainer kwargs: OK")

# ---------------------------------------------------------------------------
# 任务 6：评测端点的起停
# ---------------------------------------------------------------------------

import contextlib, dataclasses, sys
from sro.rl.serving import (EndpointStartupError, ServeSpec, VllmEndpoint, build_serve_command,
                            wait_until_ready)

spec = ServeSpec(model_path="/m/Qwen3-1.7B", port=8123, adapter_dir="/r/adapter", lora_rank=16)
assert build_serve_command(spec, program=["vllm"]) == [
    "vllm", "serve", "/m/Qwen3-1.7B", "--port", "8123",
    "--gpu-memory-utilization", "0.9",
    "--served-model-name", "qwen3-rl-base",
    "--enable-lora", "--lora-modules", "qwen3-rl-lora=/r/adapter", "--max-lora-rank", "16"]
plain = build_serve_command(dataclasses.replace(spec, adapter_dir=None), program=["vllm"])
assert "--enable-lora" not in plain and not any("qwen3-rl-lora=" in a for a in plain)
# --gpu-memory-utilization 紧跟 --port 对之后（base-only 与 LoRA 两个变体都是）
assert plain[plain.index("--port") + 2:plain.index("--port") + 4] == ["--gpu-memory-utilization", "0.9"]
custom = build_serve_command(dataclasses.replace(spec, gpu_memory_utilization=0.6), program=["vllm"])
assert custom[custom.index("--port") + 2:custom.index("--port") + 4] == ["--gpu-memory-utilization", "0.6"]
assert build_serve_command(spec)[:4] == [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"]

clock, sleeps = [0.0], []
def fake_sleep(s):
    clock[0] += s
    sleeps.append(s)
polls = []
wait_until_ready(lambda: polls.append(1) or len(polls) >= 3, lambda: True,
                 timeout=60, poll_interval=2, sleep=fake_sleep, clock=lambda: clock[0])
assert clock[0] == 4 and len(polls) == 3
clock[0] = 0.0
try:
    wait_until_ready(lambda: False, lambda: True, timeout=10, poll_interval=2,
                     sleep=fake_sleep, clock=lambda: clock[0])
    timed_out = ""
except EndpointStartupError as e:
    timed_out = str(e)
assert "10" in timed_out and clock[0] >= 10
try:
    wait_until_ready(lambda: False, lambda: False, timeout=60, poll_interval=2,
                     sleep=fake_sleep, clock=lambda: clock[0])
    died = False
except EndpointStartupError:
    died = True
assert died                                   # 进程提前退出：立刻报错，不等超时

# 进程提前退出时，报错里除了日志末尾，还要带上日志里像是根因的行。真机上根因在很长的
# 进度条之前，末尾 2000 字节里只剩外层的 "Engine core initialization failed"。
died_log = os.path.join(tmp, "died.log")
with open(died_log, "w", encoding="utf-8") as f:
    f.write("INFO starting\n"
            "(EngineCore pid=1) ERROR [core.py:1510] Traceback (most recent call last):\n"
            "(EngineCore pid=1) ERROR [core.py:1510] RuntimeError: Ninja build failed. Ninja output:\n"
            "(EngineCore pid=1) ERROR [core.py:1510] FAILED: [code=1] " + "x" * 600 + "\n"
            "(EngineCore pid=1) ERROR [core.py:1510] nvcc fatal   : Unknown option '--compress-mode=size'\n"
            "Capturing CUDA graphs: 100%|" + "#" * 2500 + "| 102/102\n"
            "INFO shutting down\n")
try:
    wait_until_ready(lambda: False, lambda: False, timeout=60, poll_interval=2, log_path=died_log)
    died_msg = ""
except EndpointStartupError as e:
    died_msg = str(e)
assert "Unknown option '--compress-mode=size'" in died_msg, died_msg     # 根因那一行
assert "Ninja build failed" in died_msg and "INFO starting" not in died_msg, died_msg
assert "INFO shutting down" in died_msg, died_msg                        # 末尾仍然带着
assert died_msg.index("Ninja build failed") < died_msg.index("INFO shutting down"), died_msg
key_part = [line for line in died_msg.splitlines() if line.startswith("  | ")]
assert 3 <= len(key_part) <= 10 and max(len(line) for line in key_part) <= 305, died_msg   # 超长的编译命令被截断

class FakeProc:
    def __init__(self):
        self.terminated = False
    def poll(self):
        return None                        # 进程还活着
    def terminate(self):
        self.terminated = True
    def wait(self, timeout=None):
        return 0
    def kill(self):
        pass

proc = FakeProc()
# 有状态 http 假件：第一次调用（起服前的端口探测）答 None=端口无人占，
# 之后的调用（/health 轮询）答 200
class SeqHttp:
    def __init__(self):
        self.calls = []
    def __call__(self, url):
        self.calls.append(url)
        return None if len(self.calls) == 1 else 200

MODELS_OK = {"data": [{"id": "qwen3-rl-base"}, {"id": "qwen3-rl-lora"}]}

popen_envs = []
ep = VllmEndpoint(spec, log_path=os.path.join(tmp, "serve.log"), startup_timeout=60,
                  popen=lambda cmd, stdout, stderr, **kw: popen_envs.append(kw.get("env")) or proc,
                  http_get=SeqHttp(),
                  http_get_json=lambda url: MODELS_OK)
try:
    with ep:
        assert ep.base_url == "http://127.0.0.1:8123"
        raise RuntimeError("boom")
except RuntimeError:
    pass
assert proc.terminated                      # with 块里抛异常也要停掉子进程
assert ep.make_client().backend == "vllm"

# (4) 评测服务子进程的环境：继承当前环境，并默认关掉 FlashInfer 采样
#     （VLLM_USE_FLASHINFER_SAMPLER=0）。vLLM 默认用它采样，第一次用到时要现编译
#     CUDA 代码；机器上的系统 nvcc 太旧就编不过，服务在预热阶段直接退出（真机上的
#     第七个报错：nvcc fatal : Unknown option '--compress-mode=size'）。
#     训练侧不受影响：TRL 要 processed logprobs，vLLM 在这种情况下本来就走自带的采样。
assert popen_envs and popen_envs[0].get("VLLM_USE_FLASHINFER_SAMPLER") == "0", popen_envs
assert popen_envs[0].get("PATH") == os.environ.get("PATH")
from sro.rl.serving import serve_environment
assert serve_environment({"PATH": "/bin"}) == {"PATH": "/bin", "VLLM_USE_FLASHINFER_SAMPLER": "0"}
assert serve_environment({"PATH": "/bin", "VLLM_USE_FLASHINFER_SAMPLER": "1"}) == {
    "PATH": "/bin", "VLLM_USE_FLASHINFER_SAMPLER": "1"}          # 用户显式设了的以用户为准

# (1) 端口上已有服务器在答 /health：不拉子进程，报错点名端口
occupied_proc, launched = FakeProc(), []
try:
    VllmEndpoint(spec, log_path=os.path.join(tmp, "occupied.log"),
                 popen=lambda cmd, stdout, stderr, **kw: launched.append(cmd) or occupied_proc,
                 http_get=lambda url: 200,
                 http_get_json=lambda url: MODELS_OK).start()
    occupied = ""
except EndpointStartupError as e:
    occupied = str(e)
assert not launched and "8123" in occupied and "already" in occupied \
    and "HTTP 200" in occupied, occupied            # 点名端口，也带上收到的应答

# (1b) 环境变量里设了 HTTP 代理（真机上的第六个报错）。起服前的端口探测、就绪轮询和
#      评测客户端访问的都是 127.0.0.1，不能走代理：代理对连不上的端口会自己回一个 5xx，
#      被当成"端口上已有服务器"，训练全部跑完之后才报。下面起一个本地的假代理：对
#      代理形式的请求（绝对 URI）一律回 503，对直连的请求按普通 HTTP 服务应答。
import http.server, socket, threading

class _FakeProxyHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _reply(self, code, payload=None):
        body = json.dumps(payload).encode("utf-8") if payload is not None else b""
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("http://"):
            return self._reply(503)
        self._reply(200, {})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path.startswith("http://"):
            return self._reply(503)
        self._reply(200, {"id": "chatcmpl-1", "object": "chat.completion", "created": 0,
                          "model": "m", "choices": [{"index": 0, "finish_reason": "stop",
                                                     "message": {"role": "assistant",
                                                                 "content": "Answer: 42"}}]})

fake_proxy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FakeProxyHandler)
threading.Thread(target=fake_proxy.serve_forever, daemon=True).start()
_PROXY_URL = f"http://127.0.0.1:{fake_proxy.server_address[1]}"
_PROXY_VARS = ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy")

@contextlib.contextmanager
def env_proxy(url):
    """把环境变量里的代理设成 url（并清掉 no_proxy），退出时恢复原值。"""
    saved = {k: os.environ.pop(k, None) for k in _PROXY_VARS}
    for k in _PROXY_VARS[:4]:
        os.environ[k] = url
    try:
        yield
    finally:
        for k in _PROXY_VARS:
            os.environ.pop(k, None)
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v

_probe = socket.socket()
_probe.bind(("127.0.0.1", 0))
closed_port = _probe.getsockname()[1]       # 刚释放的端口：直连一定被拒绝
_probe.close()
try:
    with env_proxy(_PROXY_URL):
        # 端口没人监听：探测必须是 None。走了代理的话，假代理会替这个端口回 503
        assert VllmEndpoint._default_http_get(f"http://127.0.0.1:{closed_port}/health") is None
        # 端口上有服务器：拿到的是它的真实应答（200），不是代理的 503
        assert VllmEndpoint._default_http_get(_PROXY_URL + "/health") == 200
        assert VllmEndpoint._default_http_get_json(_PROXY_URL + "/v1/models") == {}
        # 评测客户端：直连本机端点，拿到的是模型的回答，不是代理的 503
        local = VllmEndpoint(
            ServeSpec(model_path="/m/Qwen3-1.7B", port=fake_proxy.server_address[1],
                      adapter_dir="/r/adapter"),
            log_path=os.path.join(tmp, "proxy_client.log")).make_client()
        assert local.is_real
        reply = local._client.chat.completions.create(
            model="qwen3-rl-base", messages=[{"role": "user", "content": "hi"}])
        assert reply.choices[0].message.content == "Answer: 42"
finally:
    fake_proxy.shutdown()
    fake_proxy.server_close()

# (1c) 评测服务的显存占比要按启动时的空闲显存收缩。vLLM 启动时就检查"空闲 >= 占比 × 总量"，
#      不够直接退出（0.32.0 的 request_memory）；GPU 上还有别的进程、或训练进程自己没放干净时，
#      默认的 0.9 会要得比空闲的还多（真机：70.89 GiB 空闲 / 79.14 GiB，0.9 × 79.14 = 71.23）。
from sro.rl.serving import fit_gpu_memory_utilization
GiB = 1 << 30
assert fit_gpu_memory_utilization(0.9, int(70.89 * GiB), int(79.14 * GiB)) == 0.86    # 真机的读数
assert fit_gpu_memory_utilization(0.9, 78 * GiB, 80 * GiB) == 0.9       # 空闲够用：不动配置值
assert fit_gpu_memory_utilization(0.5, 70 * GiB, 80 * GiB) == 0.5       # 配置值本来就小于空闲
assert fit_gpu_memory_utilization(0.9, None, None) == 0.9               # 读不到显存信息：用配置值
assert fit_gpu_memory_utilization(0.9, 0, 80 * GiB) == 0.01             # 几乎没剩：不报负数或 0

# (2) 服务器起了但 /v1/models 缺 LoRA 名：报错点名缺的模型，子进程被终止
missing_proc = FakeProc()
try:
    VllmEndpoint(spec, log_path=os.path.join(tmp, "missing.log"),
                 popen=lambda cmd, stdout, stderr, **kw: missing_proc, http_get=SeqHttp(),
                 http_get_json=lambda url: {"data": [{"id": "qwen3-rl-base"}]}).start()
    missing = ""
except EndpointStartupError as e:
    missing = str(e)
assert "qwen3-rl-lora" in missing and missing_proc.terminated

# (2b) /v1/models 前两次瞬时取不到（None）：按 poll_interval 重试，
#      第三次拿到完整列表 → start() 成常（健康服务器不能被误杀）
retry_proc, models_seen = FakeProc(), []
def flaky_models(url):
    models_seen.append(url)
    return None if len(models_seen) <= 2 else MODELS_OK
with VllmEndpoint(spec, log_path=os.path.join(tmp, "flaky.log"), poll_interval=0.05,
                  popen=lambda cmd, stdout, stderr, **kw: retry_proc,
                  http_get=SeqHttp(), http_get_json=flaky_models):
    pass
assert len(models_seen) == 3                 # None×2 → 重试 → 第三次成功

# (3) with 体抛异常时 stop() 自己也炸：原始异常照传，stop 的错误只告警
boom_proc = FakeProc()
def _bad_terminate():
    raise RuntimeError("stop boom")
boom_proc.terminate = _bad_terminate
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    try:
        with VllmEndpoint(spec, log_path=os.path.join(tmp, "boom.log"),
                          popen=lambda cmd, stdout, stderr, **kw: boom_proc, http_get=SeqHttp(),
                          http_get_json=lambda url: MODELS_OK):
            raise ValueError("body boom")
        body_exc = ""
    except ValueError as e:
        body_exc = str(e)
    except RuntimeError as e:               # stop 的错误若顶掉了会落到这里
        body_exc = f"REPLACED by RuntimeError: {e}"
assert body_exc == "body boom" and "stop boom" in buf.getvalue()
print("rl serving: OK")

# ---------------------------------------------------------------------------
# 任务 7：一个 RL 阶段
# ---------------------------------------------------------------------------

from sro.rl.phase import RLPhaseResult, run_rl_phase
from sro.rl.trainer import TrainOutcome

seen = {}

def fake_train(model_path, rows, reward_func, cfg, *, seed, run_dir):
    """和 trainer.train 同签名、同返回类型，并顺手调一次奖励函数。"""
    seen.update(model_path=model_path, n_rows=len(rows), seed=seed, run_dir=run_dir)
    reward_func(prompts=[r["prompt"] for r in rows],
                completions=[[{"role": "assistant", "content": "whatever"}]] * len(rows),
                completion_ids=None, **{k: [r[k] for r in rows] for k in ("gold", "answer_type", "dataset")},
                trainer_state=SimpleNamespace(global_step=1))
    os.makedirs(os.path.join(run_dir, "adapter"))
    return TrainOutcome(adapter_dir=os.path.join(run_dir, "adapter"), steps=cfg.rl_steps,
                        rollouts=cfg.rl_steps * cfg.rl_prompts_per_step * cfg.rl_group_size,
                        final_reward=0.5, seconds=1.0, algorithm={"loss_type": "dapo"},
                        log_history=[{"step": 1, "reward": 0.5}], max_prompt_tokens=7)

def phase_result(run_dir, **over):
    """构造 RLPhaseResult；任务 8、9 的测试段落也用。"""
    fields = dict(adapter_dir="/r/adapter", steps=20, rollouts=1280, final_reward=0.5,
                  seconds=1.0, algorithm={"loss_type": "dapo"}, log_history=[], run_dir=run_dir)
    fields.update(over)
    return RLPhaseResult(**fields)

run_dir = os.path.join(tmp, "phase")
res = run_rl_phase(eng, [c["sample"] for c in train_cases], fresh(rl_model_path="/m/Qwen3-1.7B"),
                   dataset="gsm8k", seed=7, run_dir=run_dir, train_fn=fake_train)
assert seen == {"model_path": "/m/Qwen3-1.7B", "n_rows": 9, "seed": 7, "run_dir": run_dir}
assert res.rollouts == 20 * 8 * 8 and res.steps == 20 and os.path.isdir(res.adapter_dir)
assert res.run_dir == run_dir
for name in ("rollouts.jsonl", "prompts.jsonl", "rl_phase.json", "trl_log_history.json"):
    assert os.path.isfile(os.path.join(run_dir, name)), name
saved = json.load(open(os.path.join(run_dir, "rl_phase.json"), encoding="utf-8"))
assert saved["rollouts"] == res.rollouts and saved["algorithm"] == {"loss_type": "dapo"}
assert saved["max_prompt_tokens"] == 7
print("rl phase: OK")

# ---------------------------------------------------------------------------
# 任务 8：rl_only 的编排
# ---------------------------------------------------------------------------

from sro import Strategy
from sro.engine import _default_prompt
from sro.rl.pipeline import rl_summary_block, run_eval_with_empty_strategy, run_rl_only, starting_strategy_text

import sro.rl.pipeline as P
_real_gpu_free = P.gpu_free_memory
P.gpu_free_memory = lambda: (78 * GiB, 80 * GiB)    # 测试里显存读数固定，结果不随本机显卡变化
events, clients_seen, utils_seen = [], [], []
class FakeEndpoint:
    def __init__(self, spec, log_path):
        self.spec = spec
        utils_seen.append(spec.gpu_memory_utilization)
    def __enter__(self):
        events.append(("serve", self.spec.model_path, self.spec.adapter_dir, self.spec.port))
        return self
    def __exit__(self, *exc):
        events.append(("stop",))
    def make_client(self):
        return RecordingClient()               # 回复 "Answer: 42"

def fake_phase(engine, train, cfg, *, dataset, seed, run_dir):
    events.append(("phase", engine.task_lm.strategy.text, len(train)))
    return phase_result(run_dir)

def run_once(engine, eval_set):                # 每题真发一次请求，n_calls 才数得出来
    model, text = engine.task_lm.model, engine.task_lm.strategy.text
    out = [{"correct": engine.task_lm.run(s.problem, gold_answer=s.answer,
                                          sample_dataset=s.dataset).result.correct} for s in eval_set]
    events.append(("eval", model, text, tuple(r["correct"] for r in out)))
    return out

def fake_phase2(engine, eval_set, dataset, eval_name):
    clients_seen.append(engine.task_lm.client)
    out = run_once(engine, eval_set)
    return out, sum(r["correct"] for r in out)

eval_set = [TrainSample(f"q{i}", a, "numeric", "gsm8k") for i, a in enumerate(("42", "42", "41"))]
train = [c["sample"] for c in train_cases]
eng.run_initial_baseline = lambda eval_set: run_once(eng, eval_set)     # 实例属性不是绑定方法，要自己传 eng
eng.run_eval_no_patterns = lambda eval_set, label="Phase 2b": events.append(("single",)) or run_once(eng, eval_set)
eng.evo_mode = "gepa"                       # 没有显式 initial_prompt → 起始策略是 _default_prompt()，非空
D = _default_prompt()
orig_client, orig_model = eng.task_lm.client, eng.task_lm.model
cfg = fresh(rl_model_path="/m/Qwen3-1.7B", rl_port=8123)

res = run_rl_only(eng, train, eval_set, dataset="gsm8k", eval_name="test", cfg=cfg, seed=7,
                  run_dir=os.path.join(tmp, "run"), skip_initial_baseline=False,
                  run_phase2=fake_phase2, phase_fn=fake_phase, endpoint_factory=FakeEndpoint)
TTF = (True, True, False)
assert events == [
    ("phase", D, 9),
    ("serve", "/m/Qwen3-1.7B", "/r/adapter", 8123),
    ("eval", "qwen3-rl-base", D, TTF),       # Phase 0 用原始权重
    ("eval", "qwen3-rl-lora", D, TTF),       # Phase 2 标准流程，用更新后的权重
    ("single",), ("eval", "qwen3-rl-lora", D, TTF),     # 单遍、带策略
    ("single",), ("eval", "qwen3-rl-lora", "", TTF),    # 单遍、空策略
    ("stop",),
]
assert res.initial_baseline == [{"correct": True}, {"correct": True}, {"correct": False}]
assert res.strategy_only == res.empty_strategy == res.initial_baseline
assert res.samples == {"sro": 0, "initial_baseline": 3, "standard": 3, "strategy_only": 3, "empty_strategy": 3}
assert res.served_names == {"base": "qwen3-rl-base", "rl": "qwen3-rl-lora"}
assert clients_seen[0] is not orig_client and type(clients_seen[0]) is RecordingClient
assert eng.task_lm.client is orig_client and eng.task_lm.model == orig_model   # 跑完恢复

block = rl_summary_block(res, cfg)
assert list(block) == ["mode", "model_path", "served_names", "algorithm", "budget", "samples", "adapter_dir", "final_reward", "gpu_seconds", "accuracy"]
assert block["mode"] == "rl_only" and block["model_path"] == "/m/Qwen3-1.7B"
assert block["accuracy"] == {"initial": 2 / 3, "standard": 2 / 3, "strategy_only": 2 / 3, "empty_strategy": 2 / 3}
assert block["budget"] == {"steps": 20, "prompts_per_step": 8, "group_size": 8, "rollouts": 1280,
                          "train_pool": 9}
assert block["samples"] == res.samples and block["algorithm"] == {"loss_type": "dapo"}
assert block["adapter_dir"] == "/r/adapter" and block["final_reward"] == 0.5 and block["gpu_seconds"] == 1.0

events.clear()
res = run_rl_only(eng, train, eval_set, dataset="gsm8k", eval_name="test", cfg=cfg, seed=7,
                  run_dir=os.path.join(tmp, "run2"), skip_initial_baseline=True,
                  run_phase2=fake_phase2, phase_fn=fake_phase, endpoint_factory=FakeEndpoint)
assert res.initial_baseline is None and res.samples["initial_baseline"] == 0
assert not any(e[0] == "eval" and e[1] == "qwen3-rl-base" for e in events)
assert rl_summary_block(res, cfg)["accuracy"]["initial"] is None
assert utils_seen == [0.9, 0.9], utils_seen            # 空闲充足：用配置值

# 评测服务的显存占比按启动时的空闲显存收缩：训练结束后 GPU 上只剩 70/80 空闲时，
# 0.9 起不来（vLLM 启动时检查"空闲 >= 占比 × 总量"），改要 70/80 − 3% 余量
utils_seen.clear()
P.gpu_free_memory = lambda: (70 * GiB, 80 * GiB)
mem_out = io.StringIO()
with contextlib.redirect_stdout(mem_out):
    run_rl_only(eng, train, eval_set, dataset="gsm8k", eval_name="test", cfg=cfg, seed=7,
                run_dir=os.path.join(tmp, "run_mem"), skip_initial_baseline=True,
                run_phase2=fake_phase2, phase_fn=fake_phase, endpoint_factory=FakeEndpoint)
P.gpu_free_memory = lambda: (78 * GiB, 80 * GiB)
assert utils_seen == [0.84], utils_seen                # 0.875 − 0.03 = 0.845 → 0.84
assert "instead of 0.9" in mem_out.getvalue() and "vllm serve" in mem_out.getvalue(), mem_out.getvalue()

# 评测中途抛异常：端点被停掉，client 和 model 恢复原值，异常原样上抛
events.clear()
def raising_phase2(engine, eval_set, dataset, eval_name):
    raise RuntimeError("eval boom")
try:
    run_rl_only(eng, train, eval_set, dataset="gsm8k", eval_name="test", cfg=cfg, seed=7,
                run_dir=os.path.join(tmp, "run3"), skip_initial_baseline=False,
                run_phase2=raising_phase2, phase_fn=fake_phase, endpoint_factory=FakeEndpoint)
    raised = ""
except RuntimeError as e:
    raised = str(e)
assert raised == "eval boom" and events[-1] == ("stop",)
assert any(e[:2] == ("eval", "qwen3-rl-base") for e in events)
assert eng.task_lm.client is orig_client and eng.task_lm.model == orig_model

# 起始提示规则
def engine_with(prompt, mode):
    e = build_engine("gsm8k", strategy=prompt or "")
    e.initial_prompt, e.evo_mode = prompt, mode
    return e
assert starting_strategy_text(engine_with(None, "gepa"), "gepa") == _default_prompt()
assert starting_strategy_text(engine_with(None, "npo"), "npo") == _default_prompt()
assert starting_strategy_text(engine_with(None, "classic"), "classic") == ""
assert starting_strategy_text(engine_with("Custom.", "gepa"), "gepa") == "Custom."

# 空策略对照：抛异常也恢复策略
eng.task_lm.strategy = Strategy(text="keep", version=3)
eng.run_eval_no_patterns = lambda eval_set, label="Phase 2b": (_ for _ in ()).throw(RuntimeError("x"))
try:
    run_eval_with_empty_strategy(eng, eval_set); raised = False
except RuntimeError:
    raised = True
assert raised and eng.task_lm.strategy.text == "keep"
print("rl pipeline: OK")

# ---------------------------------------------------------------------------
# 任务 9：接进 main.py
# ---------------------------------------------------------------------------

import main as m
import sro.datasets as D
import sro.engine as E
import sro.llm as L
from sro.config import get_config

E.Embedder = FakeEmbedder                          # run_dataset 里建的引擎不要加载 embedding 模型
L._get_task_client = lambda: RecordingClient()     # 任务模型回复 "Answer: 42"；反思模型走占位实现
tiny = [TrainSample(f"q{i}", "42", "numeric", "gsm8k") for i in range(4)]
saved_load = D.load
D.load = lambda dataset, **kw: (list(tiny), list(tiny), list(tiny))
run = lambda out: m.run_dataset("gsm8k", 4, 4, 4, 1, 42, False, out, "classic", False, False)
summary = lambda out: json.load(open(os.path.join(out, "summary.json"), encoding="utf-8"))

# off：原路径，summary 没有新键
out_off = os.path.join(tmp, "off")
run(out_off)
s = summary(out_off)
assert "rl" not in s and "empty_strategy" not in s and len(s["iterations"]) == 1

# rl_only：真的走 run_rl_only 和 run_phase2，只把训练器和端点换成假的
import sro.rl.pipeline as P
def fake_phase_mod(engine, train, cfg, *, dataset, seed, run_dir):
    os.makedirs(os.path.join(run_dir, "adapter"))
    return phase_result(run_dir, adapter_dir=os.path.join(run_dir, "adapter"), steps=cfg.rl_steps,
                        rollouts=cfg.rl_steps * cfg.rl_prompts_per_step * cfg.rl_group_size,
                        algorithm={})
class FakeEndpoint2(FakeEndpoint):
    pass                # make_client 返回的 RecordingClient 回复 "Answer: 42"，全部判对
def load_must_not_run(dataset, **kw):
    raise AssertionError("dataset was loaded before RL config validation")

saved = (P.run_rl_phase, P.VllmEndpoint)
single = get_config()                              # run_dataset 读的是这个单例
saved_single = (single.rl_mode, single.rl_model_path)
P.run_rl_phase, P.VllmEndpoint = fake_phase_mod, FakeEndpoint2
single.rl_mode, single.rl_model_path = "rl_only", "/m/Qwen3-1.7B"
try:
    out_rl = os.path.join(tmp, "rl")
    run(out_rl)
    s = summary(out_rl)
    out_bad = os.path.join(tmp, "bad")
    single.rl_model_path = ""                      # rl_only 但没给模型路径
    D.load = load_must_not_run
    try:
        run(out_bad); rejected = ""
    except ValueError as e:
        rejected = str(e)
finally:
    P.run_rl_phase, P.VllmEndpoint = saved
    single.rl_mode, single.rl_model_path = saved_single
    D.load = lambda dataset, **kw: (list(tiny), list(tiny), list(tiny))

assert "RL_MODEL_PATH" in rejected and not os.path.exists(out_bad)
assert s["rl"]["mode"] == "rl_only" and s["iterations"] == [] and s["final_strategy_version"] == 0
assert s["initial_prompt"]["accuracy"] == 1.0 and s["val_accuracy"] == 1.0
assert s["no_pattern_rerun"]["total"] == 4 and s["empty_strategy"]["total"] == 4
assert s["rl"]["samples"] == {"sro": 0, "initial_baseline": 4, "standard": 4,
                              "strategy_only": 4, "empty_strategy": 4}
# run_params 记的是实际传入的参数：summary 没有 test_no_pattern_rerun / gepa_split
# 这两个键（它们随 run_params 进 config.json），所以这四项从 config.json 查
c_rl = json.load(open(os.path.join(out_rl, "config.json"), encoding="utf-8"))
assert (c_rl["n_iters"], c_rl["n_test"], c_rl["test_no_pattern_rerun"], c_rl["gepa_split"]) == (1, 4, True, False)
assert os.path.isdir(os.path.join(out_rl, "rl", "adapter"))
assert os.path.isfile(os.path.join(out_rl, "empty_strategy.json"))

# CLI
args = m.build_parser(fresh()).parse_args(
    ["--dataset", "gsm8k", "--rl-mode", "rl_only", "--rl-steps", "3", "--rl-no-vllm"])
assert args.rl_mode == "rl_only" and args.rl_steps == 3 and args.rl_use_vllm is False
assert args.rl_group_size is None and args.rl_model_path is None
c = fresh()
m._apply_rl_overrides(c, args)
assert (c.rl_mode, c.rl_steps, c.rl_use_vllm) == ("rl_only", 3, False) and c.rl_group_size == 8
D.load = saved_load

# --rl-vllm 是 --rl-no-vllm 的正向开关；--rl-eval-gpu-mem-util 能到达配置
args = m.build_parser(fresh()).parse_args(
    ["--dataset", "gsm8k", "--rl-mode", "rl_only", "--rl-vllm",
     "--rl-eval-gpu-mem-util", "0.6"])
assert args.rl_use_vllm is True and args.rl_eval_gpu_mem_util == 0.6
c = fresh()
c.rl_use_vllm, c.rl_eval_gpu_mem_util = False, 0.9    # 模拟 .env 里的值
m._apply_rl_overrides(c, args)
assert c.rl_use_vllm is True and c.rl_eval_gpu_mem_util == 0.6
print("main rl mode: OK")

# ---------------------------------------------------------------------------
# 终审修复：RL 评测强制关思考（I2）/ phase 与 trainer 的空池守卫（b、c）/
# 显存释放（C1：拆成 shutdown_generation_engine + flush_gpu_memory，
# 顺序 shutdown → 断引用 → collect → CUDA flush）
# ---------------------------------------------------------------------------

import sro.rl.trainer as T
from sro.rl.trainer import flush_gpu_memory, shutdown_generation_engine

# (i) RL 模式评测期间强制关思考，run_rl_only 返回与抛异常后都恢复。
# 用全新引擎（build_engine 新建）：前面的 eng 挂着各段的假件，残留状态。
eng2 = build_engine("gsm8k+math500", strategy="Be careful.")
eng2.task_lm.enable_thinking, eng2.task_lm.thinking_budget = True, 512
think_seen = []

def spy_run(eval_set, label="Phase 2b"):
    think_seen.append((eng2.task_lm.enable_thinking, eng2.task_lm.thinking_budget))
    return [{"correct": True} for _ in eval_set]

def spy_phase2(engine, eval_set, dataset, eval_name):
    think_seen.append((engine.task_lm.enable_thinking, engine.task_lm.thinking_budget))
    return [{"correct": True} for _ in eval_set], len(eval_set)

eng2.run_initial_baseline = spy_run
eng2.run_eval_no_patterns = spy_run
cfg2 = fresh(rl_model_path="/m/Qwen3-1.7B", rl_port=8123)
res2 = run_rl_only(eng2, train, eval_set, dataset="gsm8k", eval_name="test", cfg=cfg2,
                   seed=7, run_dir=os.path.join(tmp, "fix"), skip_initial_baseline=False,
                   run_phase2=spy_phase2, phase_fn=fake_phase, endpoint_factory=FakeEndpoint)
assert len(think_seen) == 4 and all(t == (False, 0) for t in think_seen)   # 四轮评测全关
assert res2.n_train_pool == 9
assert (eng2.task_lm.enable_thinking, eng2.task_lm.thinking_budget) == (True, 512)

think_seen.clear()
def raising_spy(engine, eval_set, dataset, eval_name):
    think_seen.append((engine.task_lm.enable_thinking, engine.task_lm.thinking_budget))
    raise RuntimeError("think boom")
try:
    run_rl_only(eng2, train, eval_set, dataset="gsm8k", eval_name="test", cfg=cfg2, seed=7,
                run_dir=os.path.join(tmp, "fix2"), skip_initial_baseline=False,
                run_phase2=raising_spy, phase_fn=fake_phase, endpoint_factory=FakeEndpoint)
    raised = ""
except RuntimeError as e:
    raised = str(e)
assert raised == "think boom" and think_seen == [(False, 0), (False, 0)]
assert (eng2.task_lm.enable_thinking, eng2.task_lm.thinking_budget) == (True, 512)

# (ii) run_rl_phase：空训练池抛 ValueError；池小于每步题数打 [WARN]
try:
    run_rl_phase(eng2, [], cfg2, dataset="gsm8k", seed=7,
                 run_dir=os.path.join(tmp, "fix_empty"), train_fn=fake_train)
    empty_msg = ""
except ValueError as e:
    empty_msg = str(e)
assert "train" in empty_msg
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    run_rl_phase(eng2, [train_cases[0]["sample"]], cfg2, dataset="gsm8k", seed=7,
                 run_dir=os.path.join(tmp, "fix_small"), train_fn=fake_train)
assert "[WARN]" in buf.getvalue() and "more than once" in buf.getvalue()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    run_rl_phase(eng2, train, cfg2, dataset="gsm8k", seed=7,
                 run_dir=os.path.join(tmp, "fix_full"), train_fn=fake_train)
assert "[WARN]" not in buf.getvalue()        # 池子够大时不告警

# (iii) trainer.train 空 rows 守卫在任何重依赖导入之前就抛 ValueError
heavy = ("trl", "peft", "vllm", "datasets", "transformers", "torch", "httpx")
before = {name for name in heavy if name in sys.modules}
try:
    T.train("/m/Qwen3-1.7B", [], lambda **kw: [], cfg2, seed=7,
            run_dir=os.path.join(tmp, "fix_rows"))
    rows_msg = ""
except ValueError as e:
    rows_msg = str(e)
assert "rows" in rows_msg
assert not ({name for name in heavy if name in sys.modules} - before)

# (iv) 拆分后的两个释放函数各自的行为：shutdown_generation_engine 只停
# 引擎（裸 trainer 无引擎链时正常返回，有链时 engine_core.shutdown 被调）
class BareTrainer:
    vllm_generation = None
shutdown_generation_engine(BareTrainer())
shutdown_calls = []
core = SimpleNamespace(shutdown=lambda: shutdown_calls.append(1))
chained = SimpleNamespace(
    vllm_generation=SimpleNamespace(
        llm=SimpleNamespace(llm_engine=SimpleNamespace(engine_core=core))))
shutdown_generation_engine(chained)
assert shutdown_calls == [1]

# (v) 释放顺序：shutdown → 引用断掉（CPython 引用计数使 __del__ 即刻
# 触发）→ collect → CUDA flush。train() 的 finally 就是这三句（trl 本机
# 没有，finally 本身只能靠读代码钉）；这里逐句复放 finally 的序列，
# 钉死每一步的效果：shutdown 只停引擎、断引用即刻触发 __del__、
# flush_gpu_memory 内部先 gc.collect 再碰 CUDA。gc 在 trainer 模块是
# 模块级名字，测试换入间谍（用完恢复）；torch.cuda 的两个入口同理
order = []
class DelTrainer:
    vllm_generation = None
    def __del__(self):
        order.append("dropped")
dt = DelTrainer()
dt.vllm_generation = SimpleNamespace(
    llm=SimpleNamespace(llm_engine=SimpleNamespace(
        engine_core=SimpleNamespace(shutdown=lambda: order.append("shutdown")))))
import torch
has_cuda = torch.cuda.is_available()
saved_gc, T.gc = T.gc, SimpleNamespace(collect=lambda: order.append("collect"))
saved_empty = torch.cuda.empty_cache
saved_mem = torch.cuda.mem_get_info
if has_cuda:                                 # 无 CUDA 的机器上 flush 碰不到 CUDA
    torch.cuda.empty_cache = lambda: order.append("flush")
    torch.cuda.mem_get_info = lambda: (0, 0)
try:
    shutdown_generation_engine(dt)           # train() finally 第 1 句
    dt = None                                # 第 2 句：断掉唯一强引用
    flush_gpu_memory()                       # 第 3 句
finally:
    T.gc = saved_gc
    torch.cuda.empty_cache, torch.cuda.mem_get_info = saved_empty, saved_mem
assert order == (["shutdown", "dropped", "collect", "flush"] if has_cuda
                 else ["shutdown", "dropped", "collect"]), order

# (vi) 实证（本机可见 CUDA 设备时执行）：256 MiB 真张量挂在假 trainer 上，
# 走 train() finally 的三句释放，memory_reserved 应回到分配前水平；
# 反例（旧顺序：先 flush 后断引用）则 256 MiB 仍预留
if has_cuda:
    MiB = 1024 * 1024
    T.flush_gpu_memory()                     # 清场
    base = torch.cuda.memory_reserved()
    class BlobTrainer:
        vllm_generation = None
    blob = BlobTrainer()
    blob.tensor = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device="cuda")
    assert torch.cuda.memory_reserved() >= base + 200 * MiB    # 256 MiB 已预留
    shutdown_generation_engine(blob)         # 新顺序（train() finally 三句）
    blob = None
    flush_gpu_memory()
    after = torch.cuda.memory_reserved()
    blob2 = BlobTrainer()                    # 反例：旧顺序（先 flush 后断引用）
    blob2.tensor = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device="cuda")
    flush_gpu_memory()                       # 引用还活着：empty_cache 释放不了
    blob2 = None                             # 断引用但不再 flush：预留不归还
    stale = torch.cuda.memory_reserved()
    flush_gpu_memory()                       # 清场，不影响后续
    assert after <= base + 32 * MiB, (base, after)              # 回到分配前水平
    assert stale >= base + 200 * MiB, (base, stale)             # 旧顺序：仍被占
    print(f"gpu release order: base={base / MiB:.1f} MiB, "
          f"new-order after={after / MiB:.1f} MiB, old-order stale={stale / MiB:.1f} MiB")
print("final fix wave: OK")

# ---------------------------------------------------------------------------
# TRL 版本检查（真机上的第二个报错：机器上装着 TRL 0.23.1，报出来的是一条
# 看不出原因的 TypeError）。check_trl_version 不依赖 trl，用带 __version__
# 的假模块测。
# ---------------------------------------------------------------------------
import contextlib
from sro.rl.trainer import (TRL_MIN_VERSION, TRL_TESTED_VERSION, check_trl_version,
                            library_versions, version_tuple)

assert version_tuple("0.23.1") == (0, 23, 1) and version_tuple("1.19.0") == (1, 19, 0)
assert version_tuple("1.19.0.dev4") == (1, 19, 0) and version_tuple("") == ()

for bad in ("0.23.1", "0.25.0", "", None):       # 缺必需参数的版本、未知版本都要拦
    try:
        check_trl_version(SimpleNamespace(__version__=bad)); rejected = ""
    except RuntimeError as e:
        rejected = str(e)
    assert rejected, bad
    assert (f"trl >= {TRL_MIN_VERSION}" in rejected
            and "requirements-rl.txt" in rejected), rejected

buf = io.StringIO()                                # 对照过的版本：不告警
with contextlib.redirect_stdout(buf):
    assert (check_trl_version(SimpleNamespace(__version__=TRL_TESTED_VERSION))
            == TRL_TESTED_VERSION)
assert buf.getvalue() == "", buf.getvalue()

buf = io.StringIO()                                # 字段齐全但没对照核过的版本：告警后放行
with contextlib.redirect_stdout(buf):
    assert check_trl_version(SimpleNamespace(__version__="0.26.0")) == "0.26.0"
    assert check_trl_version(SimpleNamespace(__version__="9.9.9")) == "9.9.9"
assert "[WARN]" in buf.getvalue() and TRL_TESTED_VERSION in buf.getvalue()

assert algorithm_record(SimpleNamespace(loss_type="dapo", beta=0.0)) == \
    {"loss_type": "dapo", "beta": 0.0}             # 已安装的 TRL 缺字段时跳过，不抛错

versions = library_versions()                      # 五个包名都在，没装的记 None
assert list(versions) == ["trl", "vllm", "peft", "torch", "transformers"]
assert all(v is None or isinstance(v, str) for v in versions.values())
print("trl version guard: OK")
