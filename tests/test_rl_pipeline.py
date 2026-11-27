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
assert "qwen" in rl_error(rl_model_path="/models/llama-3b")   # 思考开关按模型名判断
assert "RL_GROUP_SIZE" in rl_error(rl_group_size=1)
assert "RL_STEPS" in rl_error(rl_steps=0)
assert "RL_PROMPTS_PER_STEP" in rl_error(rl_prompts_per_step=0)
assert "RL_LEARNING_RATE" in rl_error(rl_learning_rate=0)
assert "RL_PORT" in rl_error(rl_port=80)
print("rl config: OK")
