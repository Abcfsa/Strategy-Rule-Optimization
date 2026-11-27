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


@dataclass
class ServeSpec:
    """一次 vllm serve 的参数。adapter_dir 为 None 时不加载 LoRA。"""

    model_path: str
    port: int
    adapter_dir: Optional[str] = None
    lora_rank: int = 16


class EndpointStartupError(RuntimeError):
    """vLLM 服务启动失败（进程提前退出或健康检查超时）。"""


def build_serve_command(spec: ServeSpec,
                        program: Optional[list[str]] = None) -> list[str]:
    """拼 vllm serve 的完整命令行。

    program 默认 [sys.executable, "-m", "vllm.entrypoints.cli.main"]。
    仅当 spec.adapter_dir 非空时追加 LoRA 的三个参数；--max-lora-rank
    总是显式传（vLLM 默认 16，但以 spec 为准，不随 vLLM 版本漂移）。
    """
    cmd = list(program) if program is not None else list(_DEFAULT_PROGRAM)
    cmd += ["serve", spec.model_path, "--port", str(spec.port),
            "--served-model-name", BASE_MODEL_NAME]
    if spec.adapter_dir:
        cmd += ["--enable-lora", "--lora-modules",
                f"{LORA_MODEL_NAME}={spec.adapter_dir}",
                "--max-lora-rank", str(spec.lora_rank)]
    return cmd


def _read_log_tail(log_path: Optional[str], limit: int = 2000) -> str:
    """读日志末尾 limit 个字符（启动失败时放进报错信息帮人定位）。

    路径未给或文件暂不可读时返回占位说明，不掩盖真正的启动错误。
    """
    if not log_path:
        return "<no log path given>"
    try:
        with open(log_path, "rb") as f:
            data = f.read()
        return data.decode("utf-8", errors="replace")[-limit:]
    except OSError as e:
        return f"<log unreadable: {e}>"


def wait_until_ready(is_ready: Callable[[], bool],
                     process_alive: Callable[[], bool],
                     *,
                     timeout: float,
                     poll_interval: float,
                     sleep: Callable[[float], None] = time.sleep,
                     clock: Callable[[], float] = time.monotonic,
                     log_path: Optional[str] = None) -> None:
    """轮询直到 is_ready() 为真；进程提前退出或超时则抛 EndpointStartupError。

    每轮顺序固定：先查进程存活（提前退出立刻报错并附日志末尾，不等
    超时），再查就绪，然后查超时（报错附超时秒数与日志路径），最后
    sleep。is_ready / process_alive / sleep / clock 均可注入，测试用假
    时钟驱动，不真等。
    """
    start = clock()
    while True:
        if not process_alive():
            raise EndpointStartupError(
                "vllm serve exited before becoming ready; log: "
                f"{log_path or '<not captured>'}\n{_read_log_tail(log_path)}")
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

    start：打开日志文件 → popen 拉起子进程（stdout/stderr 都进日志）→
    轮询 /health 直到 200。启动失败时先清理（子进程还活着就终止、关
    日志句柄）再把 EndpointStartupError 原样抛出，不留孤儿进程和游离
    句柄。stop：terminate → wait(60) → 超时 kill → wait，然后关日志；
    可安全地重复调用。__exit__ 不吞异常。
    """

    def __init__(self, spec: ServeSpec, log_path: str, *,
                 startup_timeout: float = 1800.0,
                 poll_interval: float = 2.0,
                 popen: Optional[Callable[..., Any]] = None,
                 http_get: Optional[Callable[[str], Optional[int]]] = None) -> None:
        self.spec = spec
        self.log_path = log_path
        self.startup_timeout = startup_timeout
        self.poll_interval = poll_interval
        self._popen = popen if popen is not None else subprocess.Popen
        self._http_get = http_get if http_get is not None else self._default_http_get
        self.base_url = f"http://127.0.0.1:{spec.port}"
        self._proc: Optional[subprocess.Popen] = None
        self._log_file = None

    @staticmethod
    def _default_http_get(url: str) -> Optional[int]:
        """GET 一个 URL 返回状态码；连接失败（含未装 httpx）返回 None。

        健康轮询把任何异常都视作"还没就绪"，下一轮再试。
        """
        try:
            import httpx  # 函数体内导入：本模块不硬依赖 httpx
            return httpx.get(url, timeout=5.0).status_code
        except Exception:
            return None

    def start(self) -> None:
        """拉起 vllm serve 并等到 /health 返回 200。"""
        cmd = build_serve_command(self.spec)
        self._log_file = open(self.log_path, "w", encoding="utf-8")
        try:
            self._proc = self._popen(cmd, stdout=self._log_file,
                                     stderr=subprocess.STDOUT)
            wait_until_ready(
                is_ready=lambda: self._http_get(self.base_url + "/health") == 200,
                process_alive=lambda: self._proc.poll() is None,
                timeout=self.startup_timeout,
                poll_interval=self.poll_interval,
                log_path=self.log_path,
            )
        except BaseException:
            self._cleanup()
            raise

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
        都经它访问）。"""
        from sro.llm import _OpenAIClient  # 函数体内导入，见模块 docstring
        return _OpenAIClient(base_url=self.base_url + "/v1", api_key="EMPTY",
                             backend="vllm")

    def __enter__(self) -> "VllmEndpoint":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
        return None
