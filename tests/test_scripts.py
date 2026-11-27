# -*- coding: utf-8 -*-
"""scripts/ 下独立小工具的本地测试。

任务 10 Step 1：collect_results.py 的汇总测试。构造 off 与 rl_only
两个伪 run 目录，验证 collect_rows 的行结构、off 行的顶层字段回填、
rl 行的 rl 块解析（允许残缺），以及 render_markdown 的表格输出。

任务 11 Step 1：check_prompt_parity.py 只本地测纯 Python 的 compare
（两个真机模式需要 GPU / vLLM / transformers，只能读代码确认）。
在仓库根目录运行。
"""
import importlib.util, sys, os, json, tempfile
sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join("scripts", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

tmp = tempfile.mkdtemp()
def write_run(name, summary):
    os.makedirs(os.path.join(tmp, name))
    with open(os.path.join(tmp, name, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f)

write_run("sro_only", {"dataset": "gsm8k", "evo_mode": "gepa", "val_accuracy": 0.70,
                       "initial_prompt": {"accuracy": 0.60},
                       "no_pattern_rerun": {"accuracy": 0.69}})
write_run("rl_only", {"dataset": "gsm8k", "evo_mode": "gepa", "val_accuracy": 0.73,
                      "initial_prompt": {"accuracy": 0.60},
                      "rl": {"mode": "rl_only", "samples": {"sro": 0}, "budget": {"rollouts": 1280},
                             "accuracy": {"initial": 0.60, "standard": 0.73,
                                          "strategy_only": 0.72, "empty_strategy": 0.68}}})
cr = load("collect_results")
rows = cr.collect_rows([os.path.join(tmp, "sro_only"), os.path.join(tmp, "rl_only")])
assert rows[0]["rl_mode"] == "off" and rows[0]["sro_samples"] is None and rows[0]["rl_samples"] is None
assert rows[0]["accuracy"] == {"initial": 0.60, "standard": 0.70, "strategy_only": 0.69, "empty_strategy": None}
assert rows[1]["rl_mode"] == "rl_only" and rows[1]["rl_samples"] == 1280
assert rows[1]["accuracy"]["empty_strategy"] == 0.68
table = cr.render_markdown(rows)
assert "| sro_only |" in table and "| rl_only |" in table and "0.73" in table and "—" in table
print("collect_results: OK")

# ---- 任务 11 Step 1：check_prompt_parity.compare（纯 Python，本地可测）----
cp = load("check_prompt_parity")
assert cp.compare([[1, 2], [3, 4], [5]], [[1, 2], [3, 5], [5]]) == [1]
assert cp.compare([], []) == []
assert cp.compare([[1]], []) == [0]
assert cp.compare([[1, 2]], [[1]]) == [0]
print("check_prompt_parity: OK")
