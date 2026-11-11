"""制作 Whisper 运行库独立压缩包（供轻量版按需下载）。

从当前 .venv 里把 whisper 推理的完整依赖闭包（torch/whisper/numba/tiktoken
及其运行期依赖，按 pip 元数据精确枚举文件）打包成 tar.bz2。轻量版程序首次
切到 Whisper 引擎时会下载这个包、解压到 exe 旁 runtime\\ 并注入 sys.path。

注意：
- 包内不含 numpy（宿主程序自带，避免版本冲突）；
- CPU 版和 CUDA 版 torch 分开制作（在对应 venv 里各跑一次本脚本）；
- 产物上传到项目 GitHub Releases（tag: runtime-v1.0），文件名需与
  asr_engine.WHISPER_RUNTIME_URLS 里的常量一致；离线用户也可手动把包
  放到 models\\whisper_runtime.tar.bz2。

用法:
  .venv\\Scripts\\python build_runtime_pack.py            # 输出到 dist_packs\\
"""
import bz2
import hashlib
import sys
import sysconfig
import tarfile
from importlib.metadata import distribution
from pathlib import Path

ROOT = Path(__file__).parent

# whisper 推理的依赖闭包（发行包名）。numpy 故意排除（宿主自带，避免双版本）；
# onnxruntime 亦排除（仅 vad_filter 用，本项目不启用）。
PACKAGES = [
    "faster-whisper", "ctranslate2", "tokenizers", "av",
    "huggingface_hub", "coloredlogs", "humanfriendly", "tqdm",
]
EXCLUDE_DIRS = {"numpy", "onnxruntime"}  # 顶层包名排除


def _site_packages() -> Path:
    # venv 的纯 site-packages（本脚本用 .venv 的解释器运行）
    return Path(sysconfig.get_paths()["purelib"])


def collect_files() -> list[Path]:
    sp = _site_packages()
    files: list[Path] = []
    seen = set()
    for dist_name in PACKAGES:
        dist = distribution(dist_name)
        base = dist.locate_file("")  # 通常就是 site-packages
        for f in dist.files or []:
            p = (Path(base) / f)
            try:
                rp = p.resolve()
                rel = rp.relative_to(sp)
            except (OSError, ValueError):
                continue  # site-packages 之外的入口脚本（Scripts/*.exe 等）跳过
            if not rp.is_file():
                continue
            # 排除 numpy 与 __pycache__
            if rel.parts[0] in EXCLUDE_DIRS or "__pycache__" in rel.parts:
                continue
            if rp in seen:
                continue
            seen.add(rp)
            files.append(rp)
    return files


def main():
    sp = _site_packages()
    files = collect_files()
    total = sum(f.stat().st_size for f in files)
    print(f"收集 {len(files)} 个文件（{total / (1 << 20):.0f}MB），来自 {sp}")

    import asr_engine
    import ctranslate2
    # 输出文件名与 asr_engine.WHISPER_RUNTIME_PACK_NAME 保持一致（跨后端
    # 版本稳定，程序侧常量不用改）；版本记录在 SHA256 旁的说明里
    out = ROOT / "dist_packs" / asr_engine.WHISPER_RUNTIME_PACK_NAME
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"写入 {out}（bz2 压缩较慢，耐心等待）...")
    with tarfile.open(out, "w:bz2") as tf:
        for i, f in enumerate(files, 1):
            tf.add(f, arcname=str(f.relative_to(sp)))
            if i % 500 == 0:
                print(f"  {i}/{len(files)}")
    size = out.stat().st_size
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"\n完成: {out}")
    print(f"ctranslate2: {ctranslate2.__version__} | 大小: {size / (1 << 20):.0f}MB "
          f"(原始 {total / (1 << 20):.0f}MB)")
    print(f"SHA256: {sha}")
    print("\n发布步骤：")
    print("  1. 上传到项目 GitHub Releases（tag: runtime-v1.0），文件名保持不变")
    print("  2. 若换 ctranslate2 大版本，重新制作并用新 tag，同步 WHISPER_RUNTIME_URLS")


def asr_pack_name() -> str:
    import asr_engine
    return asr_engine.WHISPER_RUNTIME_PACK_NAME


if __name__ == "__main__":
    main()
