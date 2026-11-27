# -*- coding: utf-8 -*-
"""采集 TaskLM 请求基准文件（任务 1 Step 3）。

必须在未改动的代码上运行：把全部基准用例发出的完整请求与返回结果写入
tests/fixtures/tasklm_requests.json 并入库。之后对 TaskLM 的每一处改动
都由 test_tasklm_requests.py 拿它逐条比对。
"""
from __future__ import annotations

import io, json, os, sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, ".")
sys.path.insert(0, "tests")

import request_probe

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "fixtures", "tasklm_requests.json")


def main() -> None:
    request_probe.pin_env()
    data = request_probe.capture()
    os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
    with open(FIXTURE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=1)
    print(f"captured {len(data)} cases -> {FIXTURE}")


if __name__ == "__main__":
    main()
