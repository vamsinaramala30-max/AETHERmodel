import hashlib
import importlib.metadata
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def test_llama_import_is_separate_from_native_backend_initialization():
    import llama_cpp

    assert llama_cpp.__file__
    assert importlib.metadata.version("llama-cpp-python") == "0.3.38"


def test_installed_native_dlls_are_amd64_and_present():
    package_dir = Path(importlib.metadata.distribution("llama-cpp-python").locate_file(""))
    lib_dir = package_dir / "llama_cpp" / "lib"
    required = ("llama.dll", "ggml-cpu.dll", "ggml-base.dll", "ggml.dll")

    for name in required:
        dll = lib_dir / name
        assert dll.is_file(), f"Missing native library: {dll}"
        assert dll.stat().st_size > 0

        payload = dll.read_bytes()[:64]
        assert payload[:2] == b"MZ"

        pe_offset = int.from_bytes(payload[0x3C:0x40], "little")
        pe = dll.read_bytes()[pe_offset:pe_offset + 6]
        assert pe[:4] == b"PE\x00\x00"
        machine = int.from_bytes(pe[4:6], "little")
        assert machine == 0x8664


def test_gguf_checkpoint_integrity_is_not_native_load_evidence():
    gguf = ROOT / "checkpoints" / "model.gguf"
    assert gguf.is_file()
    assert gguf.stat().st_size == 1117320736
    assert hashlib.sha256(gguf.read_bytes()).hexdigest() == (
        "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
    )
