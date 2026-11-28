# -*- coding: utf-8 -*-
"""评测端点（vllm serve 子进程）的起停管理。

RL 训练结束后起一个 vLLM 服务，同一份基座权重以两个名字对外服务：
基座名 qwen3-rl-base，加 LoRA 适配器后为 qwen3-rl-lora。模型名必须含
"qwen"——_OpenAIClient.build_api_kwargs 按模型名决定是否注入
enable_thinking 开关（全局约束：评测关思考）。

子进程（popen）与 HTTP（http_get）边界均可注入，测试用假对象驱动，
本机不装 vLLM 也能验证起停逻辑。模块级导入只有标准库；sro.llm 的
_OpenAIClient 仅在 TYPE_CHECKING 与 make_client 函数体内导入。
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:  # 仅注解用，运行时不导入
    from sro.llm import _OpenAIClient

# 服务端模型名：必须含 "qwen"（思考开关按模型名注入，见模块 docstring）。
BASE_MODEL_NAME = "qwen3-rl-base"
LORA_MODEL_NAME = "qwen3-rl-lora"

# vLLM 0.34 的命令行入口：python -m vllm.entrypoints.cli.main serve <model> ...
_DEFAULT_PROGRAM = [sys.executable, "-m", "vllm.entrypoints.cli.main"]

# /v1/models 在 /health 刚转绿时可能瞬时取不到（http_get_json 返回
# None），按 poll_interval 重试这么多次再下结论；拿到了 dict 但缺
# 模型名是立即错误，不重试
_MODELS_CHECK_ATTEMPTS = 5


@dataclass
class ServeSpec:
    """一次 vllm serve 的参数。adapter_dir 为 None 时不加载 LoRA。"""

    model_path: str
    port: int
    # vLLM 自管的显存占比（vLLM 默认 0.9）。vLLM 启动时就要求空闲显存不少于
    # "占比 × 总显存"，所以 pipeline 在起服务前按当时的空闲显存收缩这个值
    # （fit_gpu_memory_utilization）；RL_EVAL_GPU_MEM_UTIL 设的是上限
    gpu_memory_utilization: float = 0.9
    adapter_dir: Optional[str] = None
    lora_rank: int = 16


class EndpointStartupError(RuntimeError):
    """vLLM 服务启动失败（进程提前退出、健康检查超时或端点身份不对）。"""


# 评测服务启动前给本进程和同一张卡上别的进程留的余量（占总显存的比例）
EVAL_MEM_HEADROOM = 0.03


def gpu_free_memory() -> tuple:
    """当前设备的 (空闲字节数, 总字节数)；没有 torch 或 CUDA 时返回 (None, None)。"""
    try:
        import torch  # 函数体内导入：本模块不硬依赖 torch
        return torch.cuda.mem_get_info()
    except Exception:
        return None, None


def fit_gpu_memory_utilization(requested: float, free: Optional[int],
                               total: Optional[int]) -> float:
    """评测服务实际向 vLLM 要的显存占比：min(配置值, 空闲占比 - 余量)。纯函数。

    vLLM 在启动一开始就检查"空闲显存 >= 占比 × 总显存"，不够直接退出
    （0.32.0 的 request_memory）。同一张卡上还有别的进程、或训练进程自己
    没放干净时，默认的 0.9 会要得比空闲的还多：真机上是 70.89 GiB 空闲 /
    79.14 GiB，0.9 要 71.23 GiB。结果向下取到两位小数；读不到显存信息时
    用配置值。
    """
    if free is None or not total or total <= 0:
        return requested
    fitted = min(requested, free / total - EVAL_MEM_HEADROOM)
    return max(math.floor(fitted * 100) / 100, 0.01)


# 评测服务子进程的环境变量默认值（用户在环境里显式设了的以用户为准）。
# vLLM 默认用 FlashInfer 做 top-k / top-p 采样，第一次用到时要用 nvcc 现编译
# 一段 CUDA 代码；系统上的 nvcc 太旧（或没有）时编不过，服务在预热阶段就
# 退出（真机：nvcc fatal : Unknown option '--compress-mode=size'）。评测不
# 需要它：训练侧的采样（TRL，processed logprobs）本来就走 vLLM 自带的实现。
SERVE_ENV_DEFAULTS = {"VLLM_USE_FLASHINFER_SAMPLER": "0"}


def serve_environment(base: Optional[dict] = None) -> dict:
    """评测服务子进程的环境变量：当前环境加上默认值。纯函数。"""
    env = dict(os.environ if base is None else base)
    for key, value in SERVE_ENV_DEFAULTS.items():
        env.setdefault(key, value)
    return env


def build_serve_command(spec: ServeSpec,
                        program: Optional[list[str]] = None) -> list[str]:
    """拼 vllm serve 的完整命令行。

    program 默认 [sys.executable, "-m", "vllm.entrypoints.cli.main"]。
    --gpu-memory-utilization 总是显式传（vLLM 默认 0.9，但以 spec 为准，
    不随 vLLM 版本漂移）；仅当 spec.adapter_dir 非空时追加 LoRA 的三个
    参数；--max-lora-rank 同理（vLLM 默认 16，但以 spec 为准）。
    """
    cmd = list(program) if program is not None else list(_DEFAULT_PROGRAM)
    cmd += ["serve", spec.model_path, "--port", str(spec.port),
            "--gpu-memory-utilization", f"{spec.gpu_memory_utilization:g}",
            "--served-model-name", BASE_MODEL_NAME]
    if spec.adapter_dir:
        cmd += ["--enable-lora", "--lora-modules",
                f"{LORA_MODEL_NAME}={spec.adapter_dir}",
                "--max-lora-rank", str(spec.lora_rank)]
    return cmd


def _read_log_tail(log_path: Optional[str], limit: int = 2000) -> str:
    """读日志末尾 limit 个字节（启动失败时放进报错信息帮人定位）。

    只 seek 到文件尾部读末段：启动失败的日志可能有几百 MB，整读既慢
    又占内存。路径未给或文件暂不可读时返回占位说明，不掩盖真正的
    启动错误。
    """
    if not log_path:
        return "<no log path given>"
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - limit))
            return f.read().decode("utf-8", errors="replace")
    except OSError as e:
        return f"<log unreadable: {e}>"


# 日志里像是根因的行：各种 ...Error、fatal、失败的编译步骤、traceback 的开头，
# 以及 vLLM 显存不够时的那句 "is less than"
_KEY_LINE = re.compile(r"\b\w*Error\b|\bfatal\b|FAILED|Traceback|No available memory|is less than")
_KEY_LINE_LIMIT = 40
_KEY_LINE_WIDTH = 300


def _read_log_key_lines(log_path: Optional[str]) -> list:
    """日志里像是根因的行：最多 _KEY_LINE_LIMIT 条，每条截到 _KEY_LINE_WIDTH 个字符。

    启动失败的日志里，根因常常在很长的进度条之前，末尾 2000 字节里只剩外层的
    "Engine core initialization failed"（真机上因此多来回了三次）。流式读整个
    文件，内存不随日志大小增长；读不到就当没有。
    """
    out = []
    if not log_path:
        return out
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if _KEY_LINE.search(line):
                    out.append(line.rstrip()[:_KEY_LINE_WIDTH])
                    if len(out) >= _KEY_LINE_LIMIT:
                        break
    except OSError:
        pass
    return out


def wait_until_ready(is_ready: Callable[[], bool],
                     process_alive: Callable[[], bool],
                     *,
                     timeout: float,
                     poll_interval: float,
                     sleep: Callable[[float], None] = time.sleep,
                     clock: Callable[[], float] = time.monotonic,
                     log_path: Optional[str] = None) -> None:
    """轮询直到 is_ready() 为真；进程提前退出或超时则抛 EndpointStartupError。

    每轮顺序固定：先查进程存活（提前退出立刻报错，不等超时：附日志里像是
    根因的行和日志末尾），再查就绪，然后查超时（报错附超时秒数、日志路径
    与日志末尾），最后 sleep。is_ready / process_alive / sleep / clock 均可
    注入，测试用假时钟驱动，不真等。
    """
    start = clock()
    while True:
        if not process_alive():
            key_lines = _read_log_key_lines(log_path)
            raise EndpointStartupError(
                "vllm serve exited before becoming ready; log: "
                f"{log_path or '<not captured>'}\n"
                + ("".join(f"  | {line}\n" for line in key_lines)
                   if key_lines else "")
                + _read_log_tail(log_path))
        if is_ready():
            return
        elapsed = clock() - start
        if elapsed >= timeout:
            raise EndpointStartupError(
                f"vllm serve not ready after {timeout} s (waited "
                f"{elapsed} s); log: {log_path or '<not captured>'}\n"
                f"{_read_log_tail(log_path)}")
        sleep(poll_interval)


class VllmEndpoint:
    """一个 vllm serve 子进程的生命周期（上下文管理器）。

    start：先探端口（已有服务器在答就直接拒绝，见下）→ 打开日志文件 →
    popen 拉起子进程（stdout/stderr 都进日志，环境见 serve_environment）→
    轮询 /health 直到 200 →
    核对 /v1/models 里确实有本端点的模型名。vLLM 只在启动末尾才绑定
    HTTP 端口：若端口上已有一个健康服务器（默认 8000 正是用户平时用
    的端口），第一轮 /health 轮询会打到旧服务器上，评测跟着打到 404
    或残留的旧 LoRA 权重上——所以起服前探一次、起服后核一次身份。
    启动失败时先清理（子进程还活着就终止、关日志句柄）再把
    EndpointStartupError 原样抛出，不留孤儿进程和游离句柄。
    stop：terminate → wait(60) → 超时 kill → wait，然后关日志；可安全
    地重复调用。__exit__ 不吞 with 体里已有的异常（stop 自身失败时
    只告警，让原始异常继续传）。
    """

    def __init__(self, spec: ServeSpec, log_path: str, *,
                 startup_timeout: float = 1800.0,
                 poll_interval: float = 2.0,
                 popen: Optional[Callable[..., Any]] = None,
                 http_get: Optional[Callable[[str], Optional[int]]] = None,
                 http_get_json: Optional[Callable[[str], Optional[dict]]] = None
                 ) -> None:
        self.spec = spec
        self.log_path = log_path
        self.startup_timeout = startup_timeout
        self.poll_interval = poll_interval
        self._popen = popen if popen is not None else subprocess.Popen
        self._http_get = http_get if http_get is not None else self._default_http_get
        self._http_get_json = (http_get_json if http_get_json is not None
                               else self._default_http_get_json)
        self.base_url = f"http://127.0.0.1:{spec.port}"
        self._proc: Optional[subprocess.Popen] = None
        self._log_file = None

    @staticmethod
    def _loopback_get(url: str, timeout: float):
        """GET 一个回环地址（127.0.0.1），不读环境变量里的 HTTP 代理。

        httpx 默认读 HTTP_PROXY / ALL_PROXY。代理对连不上的端口会自己回一个
        5xx，起服前的端口探测就把它当成"端口上已有服务器"了——训练全部跑完
        之后才报错。抛出的异常由调用方处理。
        """
        import httpx  # 函数体内导入：本模块不硬依赖 httpx
        with httpx.Client(trust_env=False, timeout=timeout) as client:
            return client.get(url)

    @classmethod
    def _default_http_get(cls, url: str) -> Optional[int]:
        """GET 一个 URL 返回状态码；连接失败（含未装 httpx）返回 None。

        健康轮询把任何异常都视作"还没就绪"，下一轮再试。
        """
        try:
            return cls._loopback_get(url, 5.0).status_code
        except Exception:
            return None

    @classmethod
    def _default_http_get_json(cls, url: str) -> Optional[dict]:
        """GET 一个 URL 返回解析后的 JSON；任何失败返回 None。"""
        try:
            return cls._loopback_get(url, 10.0).json()
        except Exception:
            return None

    def start(self) -> None:
        """拉起 vllm serve，等到 /health 返回 200 并核对模型名。"""
        # 起服前先探端口：已有任何东西在答 /health 就拒绝启动（vLLM 绑定
        # 端口在启动末尾，健康轮询分不清新服务器和残留的旧服务器）
        status = self._http_get(self.base_url + "/health")
        if status is not None:
            raise EndpointStartupError(
                f"port {self.spec.port} already has a server answering HTTP "
                f"requests (GET /health returned HTTP {status}); stop it or "
                "choose another port via RL_PORT / --rl-port before starting "
                f"the evaluation endpoint. To find it: ss -ltnp | grep "
                f"':{self.spec.port} '")
        cmd = build_serve_command(self.spec)
        self._log_file = open(self.log_path, "w", encoding="utf-8")
        try:
            self._proc = self._popen(cmd, stdout=self._log_file,
                                     stderr=subprocess.STDOUT,
                                     env=serve_environment())
            wait_until_ready(
                is_ready=lambda: self._http_get(self.base_url + "/health") == 200,
                process_alive=lambda: self._proc.poll() is None,
                timeout=self.startup_timeout,
                poll_interval=self.poll_interval,
                log_path=self.log_path,
            )
            self._verify_served_models()
        except BaseException:
            self._cleanup()
            raise

    def _verify_served_models(self) -> None:
        """核对 /v1/models 里确实有本端点该有的模型名。

        /health 为 200 只说明"这个端口有个服务器"，可能是没停干净的
        旧进程（抢在新服务器绑定端口之前答了轮询）。基座名必须在；
        配置了 adapter 时 LoRA 名也必须在。/v1/models 在 /health 刚转
        绿时可能瞬时取不到（http_get_json 返回 None），按 poll_interval
        重试几轮再下结论，不能把刚起好的健康服务器当成"全缺"杀掉；
        拿到了 dict 但缺模型名则立即报错、不重试。缺谁就抛
        EndpointStartupError 点名（start 的 except 会先停掉子进程再抛）。
        """
        payload = None
        for attempt in range(_MODELS_CHECK_ATTEMPTS):
            payload = self._http_get_json(self.base_url + "/v1/models")
            if payload is not None:
                break
            if attempt + 1 < _MODELS_CHECK_ATTEMPTS:
                time.sleep(self.poll_interval)
        served = set()
        if isinstance(payload, dict) and isinstance(payload.get("data"), list):
            for item in payload["data"]:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    served.add(item["id"])
        required = [BASE_MODEL_NAME]
        if self.spec.adapter_dir:
            required.append(LORA_MODEL_NAME)
        missing = [name for name in required if name not in served]
        if missing:
            raise EndpointStartupError(
                f"vllm serve on port {self.spec.port} is up but does not "
                f"serve {', '.join(missing)} (served: "
                f"{', '.join(sorted(served)) or 'none'}); probably not the "
                "server this run started; log: "
                f"{self.log_path or '<not captured>'}\n"
                f"{_read_log_tail(self.log_path)}")

    def stop(self) -> None:
        """终止子进程并关日志句柄；重复调用安全。"""
        if self._proc is not None:
            self._terminate()
            self._proc = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def _terminate(self) -> None:
        """terminate → wait(60)，超时则 kill → wait。"""
        self._proc.terminate()
        try:
            self._proc.wait(60)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()

    def _cleanup(self) -> None:
        """start 失败后的清理：子进程还活着才 terminate，关日志句柄。
        清理自身的失败不掩盖原始启动错误。"""
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._terminate()
            except Exception:
                pass
            self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def make_client(self) -> "_OpenAIClient":
        """指向本端点的 SRO OpenAI 兼容客户端（base 与 LoRA 两个模型名
        都经它访问）。本端点在 127.0.0.1 上，不读环境变量里的 HTTP 代理
        （与端口探测、就绪轮询一致）。"""
        from sro.llm import _OpenAIClient  # 函数体内导入，见模块 docstring
        return _OpenAIClient(base_url=self.base_url + "/v1", api_key="EMPTY",
                             backend="vllm", trust_env=False)

    def __enter__(self) -> "VllmEndpoint":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """停服；stop 失败时看 with 体里有没有异常正在传。

        with 体已有异常（exc_type 非 None）：stop 的失败只打一行告警，
        不顶掉原始异常；没有异常在传：stop 的失败原样抛出。
        """
        try:
            self.stop()
        except Exception as e:
            if exc_type is not None:
                print(f"[WARN] failed to stop vllm serve cleanly: {e}")
                return None
            raise
        return None
