# -*- coding: utf-8 -*-
"""改进实验组一键流水线（第 8 节）：
训练(close_mosaic=10) -> 同条件验证 -> 全量推理 -> 定位误差评估。
每一步实时输出；任一步失败即终止。运行期间阻止系统睡眠。

在 digitRecognition 目录下：
    python -u run_improve_pipeline.py
日志由启动脚本 Tee 到 D:\\ai-digit-practice\\improve_full.log。
"""
import ctypes
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

try:
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    print("[launcher] 已设置阻止系统睡眠（仅本进程运行期间有效）", flush=True)
except Exception as e:
    print(f"[launcher] 设置防睡眠失败（忽略）: {e}", flush=True)

PY = sys.executable
STEPS = [
    ("1/4 训练改进组 close_mosaic=10 (100 epochs)", "train_improve_cm10.py"),
    ("2/4 在同一 test 集上验证改进组", "val_improve_cm10.py"),
    ("3/4 对 test 全量推理并导出预测标签", "detect_improve_cm10.py"),
    ("4/4 计算改进组定位误差", [
        "evaluate_localization.py",
        "--pred-dir", "runs/detect/detect_cm10",
        "--out-dir", "runs/eval_cm10",
    ]),
]

for title, cmd in STEPS:
    print("\n" + "=" * 25 + f" {title} " + "=" * 25, flush=True)
    args = cmd if isinstance(cmd, list) else [cmd]
    t0 = time.time()
    rc = subprocess.run([PY, "-u", *args], cwd=str(ROOT)).returncode
    dt = (time.time() - t0) / 60
    print(f"[launcher] {title} 结束，返回码 {rc}，用时 {dt:.1f} 分钟", flush=True)
    if rc != 0:
        print("[launcher] 步骤失败，流水线终止。请查看上方报错。", flush=True)
        sys.exit(rc)

print("\n[launcher] 改进组全部步骤完成。", flush=True)
