"""从 imageio-ffmpeg 包中提取静态 ffmpeg.exe 到项目 ffmpeg\bin 目录。"""
import shutil
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).parent
dst_dir = ROOT / "ffmpeg" / "bin"
dst_dir.mkdir(parents=True, exist_ok=True)
src = Path(imageio_ffmpeg.get_ffmpeg_exe())
shutil.copy2(src, dst_dir / "ffmpeg.exe")
print(f"ffmpeg -> {dst_dir / 'ffmpeg.exe'} (from {src.name})")
