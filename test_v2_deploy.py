"""本机更新脚本回归。使用临时 EXE/DLL 替身，不执行日用程序。"""
import hashlib
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture()
def package(tmp_path, monkeypatch):
    launcher = Path(__file__).with_name("更新日用包.cmd")
    if not launcher.exists():
        pytest.skip("本机维护脚本不随公共版本交付")
    m = ModuleType("daily_update")
    m.__file__ = str(launcher)
    code = launcher.read_text(encoding="utf-8-sig").split("\n", 1)[1]
    exec(compile(code, str(launcher), "exec"), m.__dict__)
    m.STAGE = tmp_path / "stage"
    m.DAILY = tmp_path / "daily"
    m.VERSIONS = {
        key: tuple(hashlib.sha256((key + tag).encode()).hexdigest() for tag in ("old", "new"))
        for key in m.VERSIONS}
    m.CUDA = {key: hashlib.sha256(key.encode()).hexdigest() for key in m.CUDA}
    for directory, tag in [(m.DAILY, "old"), (m.STAGE, "new")]:
        (directory / "whisper-cuda").mkdir(parents=True)
        for name in m.VERSIONS:
            (directory / name).write_bytes((name + tag).encode())
        for name in m.CUDA:
            (directory / "whisper-cuda" / name).write_bytes(name.encode())
    for f in ("voice_recordings/a.wav", "gui_settings.json", "voice_input_settings.json",
              "models/model.bin", "outputs/doc.txt", "gui.log", "runtime/z", "_internal/tcl"):
        dest = m.DAILY / f
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(b"original")
    monkeypatch.setattr("builtins.input", lambda *a: "")
    yield m
    for p in m.DAILY.rglob("*"):
        if p.name in ("a.wav", "gui_settings.json", "voice_input_settings.json", "model.bin",
                      "doc.txt", "gui.log", "z", "tcl"):
            assert p.read_bytes() == b"original"


def assert_pair(m, index):
    for name, hashes in m.VERSIONS.items():
        assert m.digest(m.DAILY / name) == hashes[index]


@pytest.mark.parametrize("add", [True, False])
def test_install_check_repeat_rollback(package, add):
    m = package
    cuda = m.DAILY / "whisper-cuda"
    if add:
        for name in m.CUDA:
            (cuda / name).unlink()
        cuda.rmdir()
    m.update(m.STAGE, m.DAILY, m.VERSIONS, check=True)
    assert_pair(m, 0)
    assert not list(m.DAILY.glob("before-*"))
    backup = m.update(m.STAGE, m.DAILY, m.VERSIONS)
    assert_pair(m, 1)
    assert m.update(m.STAGE, m.DAILY, m.VERSIONS) is None
    assert list(m.DAILY.glob("before-*")) == [backup]
    m.verify_cuda(cuda)
    m.rollback(m.DAILY, m.VERSIONS)
    assert_pair(m, 0)
    assert cuda.exists() != add
    assert m.update(m.STAGE, m.DAILY, m.VERSIONS) != backup
    assert_pair(m, 1)


@pytest.mark.parametrize("file", ["ASRWrite.exe", "whisper-cuda/cublas64_12.dll",
                                  "whisper-cuda/extra.dll"])
@pytest.mark.parametrize("which", ["DAILY", "STAGE"])
def test_unexpected_content(package, file, which):
    m = package
    p = getattr(m, which) / file
    p.write_bytes(b"other")
    with pytest.raises(RuntimeError):
        m.update(m.STAGE, m.DAILY, m.VERSIONS)
    assert p.read_bytes() == b"other"
    assert not list(m.DAILY.glob("before-*"))


def test_changed_after_confirmation(package, monkeypatch):
    m = package
    path = m.DAILY / "VoiceInput.exe"
    monkeypatch.setattr("builtins.input", lambda *a: path.write_bytes(b"newer"))
    with pytest.raises(RuntimeError):
        m.update(m.STAGE, m.DAILY, m.VERSIONS)
    assert path.read_bytes() == b"newer"
    assert m.digest(m.DAILY / "ASRWrite.exe") == m.VERSIONS["ASRWrite.exe"][0]


@pytest.mark.parametrize("check", [True, False])
def test_mixed_versions_refused_before_backup(package, check):
    m = package
    name = "VoiceInput.exe"
    (m.DAILY / name).write_bytes((m.STAGE / name).read_bytes())
    with pytest.raises(RuntimeError, match="不配套"):
        m.update(m.STAGE, m.DAILY, m.VERSIONS, check=check)
    assert m.digest(m.DAILY / "ASRWrite.exe") == m.VERSIONS["ASRWrite.exe"][0]
    assert m.digest(m.DAILY / name) == m.VERSIONS[name][-1]
    assert not list(m.DAILY.glob("before-*"))


def test_locked_second_file(package, monkeypatch):
    m = package
    original = Path.replace

    def replace(source, dest):
        if dest == m.DAILY / "VoiceInput.exe":
            raise PermissionError("occupied")
        return original(source, dest)

    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(PermissionError):
        m.update(m.STAGE, m.DAILY, m.VERSIONS)
    assert_pair(m, 0)
    assert not list(m.DAILY.glob("before-*/complete.json"))


def test_smoke_failure(package):
    m = package

    def failed(daily):
        assert_pair(m, 1)
        raise RuntimeError("GPU smoke")

    with pytest.raises(RuntimeError, match="GPU smoke"):
        m.update(m.STAGE, m.DAILY, m.VERSIONS, verify=failed)
    assert_pair(m, 0)


def test_bad_backup(package):
    m = package
    folder = m.update(m.STAGE, m.DAILY, m.VERSIONS)
    (folder / "VoiceInput.exe").write_bytes(b"invalid")
    with pytest.raises(RuntimeError):
        m.rollback(m.DAILY, m.VERSIONS)
    assert_pair(m, 1)

