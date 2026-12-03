#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""一键跑全部测试：python run_tests.py"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENV = r"C:/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe"


def pick_python():
    """优先用装了 numpy/Pillow 的解释器"""
    for cand in (sys.executable, VENV):
        try:
            r = subprocess.run([cand, "-c", "import numpy,PIL"], capture_output=True)
            if r.returncode == 0:
                return cand
        except Exception:
            pass
    return sys.executable


PY = pick_python()
CASES = [
    ("利润公式（26.11.17 版黄金值）", [PY, os.path.join(HERE, "tests", "test_profit.py")]),
    ("去重服务（SKU + 底图指纹）", [PY, os.path.join(HERE, "tests", "test_server.py")]),
    ("落表格式（按 26.11.17 模板既有列）", [PY, os.path.join(HERE, "tests", "test_build_sheet.py")]),
    ("前端解析函数", ["node", os.path.join(HERE, "tests", "test_lib.mjs")]),
]

bad = 0
for name, cmd in CASES:
    print("=" * 60)
    print("▶", name)
    rc = subprocess.call(cmd, cwd=HERE)
    if rc != 0:
        bad += 1
print("=" * 60)
print("总计 %d 组，失败 %d 组" % (len(CASES), bad))
sys.exit(1 if bad else 0)
