# -*- coding: utf-8 -*-
"""lite 环境端到端模拟：python -S 裸解释器 + 仅 numpy/sherpa 的搜索路径。

验证轻量构建的关键链路：whisper/torch 缺失 → ensure_whisper_runtime 从
models/whisper_runtime.tar.bz2 提取 → 注入 sys.path → Whisper 引擎端到端转写。

用法（项目根目录）: python -S lite_sim_test.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
# 模拟 lite exe：剔除 site-packages（torch/whisper 全在里面），
# 换上只有 numpy/sherpa 的 lite_site，保留标准库路径
sys.path = [str(ROOT), str(ROOT / "lite_site")] + [
    p for p in sys.path if "site-packages" not in p.lower()]

import asr_engine  # noqa: E402

# 前置断言：确实处于"lite 缺失"状态
assert not asr_engine.whisper_backend_available(), "lite 模拟失败：推理栈本来就可导入"
assert sys.path.count(str(ROOT / "lite_site")) == 1

t0 = time.time()
m = asr_engine.load("whisper", "tiny", device="cpu")
print(f"load 完成（含运行库提取，{time.time() - t0:.0f}s）")
print("runtime 目录就位:", asr_engine._runtime_ready())

t0 = time.time()
r = m.transcribe(str(ROOT / "samples" / "jfk.flac"), language="en")
print(f"转写 {time.time() - t0:.2f}s:", r["text"][:70])
assert "fellow" in r["text"].lower() or "americ" in r["text"].lower(), "转写内容异常"

# sherpa 引擎在同一进程内不受污染（sys.path 注入后）
m2 = asr_engine.load("sensevoice", "2024-07-17", device="cpu")
r2 = m2.transcribe(str(ROOT / "samples" / "zh_tts.wav"), language="zh")
print("sherpa 引擎复测:", r2["text"][:40])
print("\nlite 端到端模拟全部通过")
