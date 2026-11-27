"""RL 模式（RL_MODE=rl_only）的子包。

子模块由调用方按需惰性导入：RL_MODE=off 的进程不导入本包下的任何
模块，也不间接导入 trl / peft / vllm / datasets 等重依赖。
"""
