"""把 sherpa-onnx 官方 CUDA 运行库叠加到 .venv 或打包发布目录（GPU 加速开关）。

默认 PyPI 安装 / 打包产物里的 onnxruntime.dll 是 CPU-only 版；把官方发布的
CUDA 运行库（GitHub Releases 上的 sherpa-onnx-v<版本>-cuda-12.x-cudnn-9.x-
onnxruntime*-win-x64-cuda.tar.bz2，约 600MB）里的 DLL 覆盖到 sherpa_onnx 包目录
后，引擎请求 provider="cuda" 才会真正生效。程序本身有回退逻辑：运行库没叠加
时自动走 CPU，不影响使用。

用法:
  python apply_gpu_runtime.py <cuda运行库.tar.bz2>            # 叠加到 .venv（源码/后续打包用）
  python apply_gpu_runtime.py <cuda运行库.tar.bz2> --dist     # 叠加到 dist\\WhisperSuite（已打好的 exe）
  python apply_gpu_runtime.py --revert [--dist]               # 撤销叠加，恢复 CPU 版运行库

叠加会让发布目录增大约 0.6-1GB（CUDA 版 onnxruntime + cuDNN DLL），
按需选择是否随包分发。
"""
import argparse
import shutil
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).parent

# CUDA 包里哪些文件属于运行库本体（覆盖进 sherpa_onnx 包目录）
RUNTIME_FILES = {
    "onnxruntime.dll", "sherpa-onnx-c-api.dll", "sherpa-onnx-cxx-api.dll",
    "sherpa-onnx-c-api.lib", "sherpa-onnx-cxx-api.lib",
}


def _pyd_name(lib_dir: Path) -> str:
    """现有 _sherpa_onnx 扩展模块的文件名（按目录内容 glob，避免 import
    sherpa_onnx——import 会把 onnxruntime.dll 加载进本进程，导致无法覆盖）。"""
    hits = list(lib_dir.glob("_sherpa_onnx*.pyd"))
    if not hits:
        raise SystemExit(f"目标目录里没有 _sherpa_onnx*.pyd: {lib_dir}")
    return hits[0].name


def _venv_lib_dir() -> Path:
    return ROOT / ".venv" / "Lib" / "site-packages" / "sherpa_onnx" / "lib"


def _dist_lib_dir() -> Path:
    return ROOT / "dist" / "WhisperSuite" / "_internal" / "sherpa_onnx" / "lib"


def _backup_name(p: Path) -> Path:
    return p.with_suffix(p.suffix + ".cpu_backup")


def _nvidia_bin_dirs() -> list:
    """pip 安装的 nvidia-cublas/cudnn/cuda-runtime 等 wheel 的 DLL 目录
    （CUDA provider 的运行时依赖：cublasLt64_12.dll / cudnn64_9.dll / cudart64_12.dll）。"""
    sp = ROOT / ".venv" / "Lib" / "site-packages" / "nvidia"
    if not sp.is_dir():
        return []
    return sorted(d / "bin" for d in sp.glob("*") if (d / "bin").is_dir())


def apply(tar_path: Path, lib_dir: Path):
    if not lib_dir.is_dir():
        raise SystemExit(f"目标目录不存在: {lib_dir}（--dist 需先完成打包）")
    pyd = _pyd_name(lib_dir)
    # 备份现有 CPU 版 DLL（撤销用）
    for name in RUNTIME_FILES | {pyd}:
        cur = lib_dir / name
        if cur.exists() and not _backup_name(cur).exists():
            shutil.copy2(cur, _backup_name(cur))
            print(f"已备份 {name} -> {_backup_name(cur).name}")
    applied = 0
    with tarfile.open(tar_path, "r:bz2") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            base = Path(m.name).name
            if base in RUNTIME_FILES | {pyd}:
                with tf.extractfile(m) as src, open(lib_dir / base, "wb") as out:
                    shutil.copyfileobj(src, out)
                applied += 1
                print(f"覆盖 {base}")
    # CUDA provider 的运行时依赖（cuDNN/cuBLAS/cudart 等）一并放入同目录，
    # 否则 onnxruntime_providers_cuda.dll 加载失败，CUDA 静默回退 CPU
    extra = 0
    with tarfile.open(tar_path, "r:bz2") as tf:
        for m in tf.getmembers():
            if m.isfile() and Path(m.name).suffix.lower() == ".dll" \
                    and Path(m.name).name not in RUNTIME_FILES:
                base = Path(m.name).name
                with tf.extractfile(m) as src, open(lib_dir / base, "wb") as out:
                    shutil.copyfileobj(src, out)
                extra += 1
                print(f"附带 {base}")
    for bin_dir in _nvidia_bin_dirs():
        for dll in bin_dir.glob("*.dll"):
            target = lib_dir / dll.name
            if not target.exists():
                shutil.copy2(dll, target)
                extra += 1
                print(f"nvidia依赖 {dll.name}")
            elif dll.stat().st_mtime > target.stat().st_mtime:
                shutil.copy2(dll, target)
                print(f"nvidia依赖(更新) {dll.name}")
    print(f"\n完成：运行库 {applied} 个 + 依赖 DLL {extra} 个 -> {lib_dir}")
    print("重启程序后生效；引擎状态会显示 cuda（回退 CPU 说明叠加的版本不匹配）。")


def revert(lib_dir: Path):
    if not lib_dir.is_dir():
        raise SystemExit(f"目标目录不存在: {lib_dir}")
    restored = 0
    for p in list(lib_dir.glob("*.cpu_backup")):
        target = p.with_name(p.name.replace(".cpu_backup", ""))
        shutil.copy2(p, target)
        p.unlink()
        restored += 1
        print(f"恢复 {target.name}")
    # 删除叠加引入的文件：ORT CUDA providers + nvidia wheel 拷来的依赖 DLL
    # （CPU 版包里本来没有这些文件）
    removed = 0
    cuda_added = list(lib_dir.glob("onnxruntime_providers_*.dll"))
    for bin_dir in _nvidia_bin_dirs():
        for dll in bin_dir.glob("*.dll"):
            cuda_added.append(lib_dir / dll.name)
    for p in cuda_added:
        if p.exists():
            p.unlink()
            removed += 1
    print(f"移除叠加文件 {removed} 个")
    print(f"\n完成：恢复 {restored} 个 CPU 版文件，撤销叠加。")


def main():
    parser = argparse.ArgumentParser(description="sherpa-onnx CUDA 运行库叠加工具")
    parser.add_argument("tarball", nargs="?", help="官方 CUDA 运行库 tar.bz2 路径")
    parser.add_argument("--dist", action="store_true", help="目标是打包发布目录而非 .venv")
    parser.add_argument("--revert", action="store_true", help="撤销叠加，恢复 CPU 版")
    args = parser.parse_args()
    lib_dir = _dist_lib_dir() if args.dist else _venv_lib_dir()
    if args.revert:
        revert(lib_dir)
        return
    if not args.tarball:
        parser.error("需要提供 CUDA 运行库 tar.bz2 路径（或用 --revert 撤销）")
    apply(Path(args.tarball), lib_dir)


if __name__ == "__main__":
    main()
