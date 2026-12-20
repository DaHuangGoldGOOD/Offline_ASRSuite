"""只读检查本机生成的待发布目录。清单来自单独审过的干净构建，不从目标反推。

清单为 JSON 对象，键为以 / 分隔的包内相对文件名，值为 SHA-256。
不运行 EXE，不输出任何未知文件名、个人目录或文件内容。
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import stat


EXES = ("ASRWrite.exe", "VoiceInput.exe")
ROOT_FILES = (*EXES, "README.md", "LICENSE", "THIRD_PARTY_NOTICES.txt")
FORBIDDEN = {
    "gui_settings.json", "voice_input_settings.json", "voice_recordings",
    "转写记录", "outputs", "samples", "whisper-cuda",
    "claude.md", "agents.md", "rec_keep", "更新日用包.cmd", "回滚日用包.cmd",
    "听课转写-单文件.cmd", "早间验收.md", "交接提示词.md", ".git", ".venv",
}
SENSITIVE_EXTS = {".wav", ".flac", ".m4a", ".mp3", ".mp4", ".srt", ".vtt",
                  ".tsv", ".bak", ".old", ".log", ".spec", ".cmd", ".part",
                  ".safetensors", ".pt", ".pth", ".gguf"}


def archive_names(exe):
    from PyInstaller.archive.readers import CArchiveReader
    archive = CArchiveReader(str(exe))
    names = set(archive.toc)
    pyz = [key for key in names if key.lower().endswith(".pyz")]
    if not pyz:
        raise ValueError("缺少 PYZ")
    for name in pyz:
        # 模块名与文件路径分开判断，避免把 asyncio.log、requests.models
        # 或 numba.core.runtime 当成日志、权重或本机装配目录。
        if any("rec_keep" in key.casefold().split(".")
               for key in archive.open_embedded_archive(name).toc):
            names.add("rec_keep")
    return names


def sensitive(name):
    parts = name.replace("\\", "/").casefold().split("/")
    # 部分标准依赖包含名为 models、runtime 或 cudnn 的 Python 子包。
    # 仅对包根的模型与用户运行库目录，以及真正的 CUDA 二进制单独拦截。
    return (parts[0] in {"models", "runtime"} or
            any(p in FORBIDDEN or p.startswith(("before-", "backup-", "rec_keep."))
                for p in parts)
            or Path(parts[-1]).suffix in SENSITIVE_EXTS
            or parts[-1] == "model.bin"
            or (parts[-1].startswith(("cublas", "cudnn")) and parts[-1].endswith(".dll")))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _redirected(path):
    return (path.is_symlink() or
            getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def audit(folder: Path, approved: dict):
    """默认检查不含模型与 CUDA 的最小程序包，附加依赖须另行审查。"""
    errors = Counter()
    if not isinstance(approved, dict) or not approved:
        return Counter({"审核清单无效": 1})
    seen = set()
    if _redirected(folder) or not folder.is_dir():
        return Counter({"目录无效或重定向": 1})
    pending = [folder]
    while pending:
        for path in pending.pop().iterdir():
            name = path.relative_to(folder).as_posix()
            if _redirected(path):
                errors["链接或重解析点"] += 1
                continue
            if sensitive(name):
                errors["私有文件或需另审的组件"] += 1
                continue
            if path.is_dir():
                if name == "_internal" or name.startswith("_internal/"):
                    pending.append(path)
                else:
                    errors["清单外目录"] += 1
                continue
            if not path.is_file() or (name not in ROOT_FILES and not name.startswith("_internal/")):
                errors["不属于基础包"] += 1
                continue
            seen.add(name)
            if name not in approved:
                errors["清单外文件"] += 1
                continue
            if digest(path) != str(approved[name]).lower():
                errors["内容与审核版本不符"] += 1
                continue
            if name in EXES:
                try:
                    modules = archive_names(path)
                except Exception:
                    errors["无法读取冻结模块清单"] += 1
                else:
                    if any(sensitive(module) for module in modules):
                        errors["冻结包内含私有模块或需另审的资源"] += 1
    missing = (set(approved) | set(EXES) | {"LICENSE"}) - seen
    if missing:
        errors["缺少清单文件或必要文件"] = len(missing)
    if not any(k.startswith("_internal/") for k in seen):
        errors["缺少共享运行库"] += 1
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        errors = audit(args.folder, json.loads(args.manifest.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError):
        parser.exit(2, "无法读取待查目录或独立清单。\n")
    for category, count in sorted(errors.items()):
        print(f"{category} × {count}")
    if errors:
        parser.exit(1, "未通过基础包检查。\n")
    print("基础包与清单匹配。仍须人工确认素材来源、依赖授权及功能。")


if __name__ == "__main__":
    main()
