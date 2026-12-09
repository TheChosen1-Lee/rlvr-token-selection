import importlib.metadata
import platform
import shutil
import subprocess
import sys


def inspect_environment():
    names = ("torch", "transformers", "peft", "accelerate", "datasets", "huggingface-hub")
    packages = {}
    for name in names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {
        "python": platform.python_version(),
        "interpreter": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "missing": [name for name, version in packages.items() if version is None],
    }
    if shutil.which("nvidia-smi"):
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
            capture_output=True, text=True, timeout=20, check=False,
        )
        result["nvidia_smi"] = (completed.stdout or completed.stderr).strip()
    try:
        import torch

        result["torch_cuda_runtime"] = torch.version.cuda
        result["visible_cuda_devices"] = torch.cuda.device_count()
        result["native_bf16"] = False
        result["fp16_matmul_ok"] = False
        if torch.cuda.is_available():
            result["native_bf16"] = torch.cuda.is_bf16_supported(including_emulation=False)
            if result["native_bf16"]:
                matrix = torch.ones((16, 16), device="cuda:0", dtype=torch.bfloat16)
                result["bf16_matmul_ok"] = (matrix @ matrix)[0, 0].item() == 16.0
            matrix = torch.ones((16, 16), device="cuda:0", dtype=torch.float16)
            result["fp16_matmul_ok"] = (matrix @ matrix)[0, 0].item() == 16.0
    except (ImportError, OSError, RuntimeError, TypeError) as exc:
        result["torch_error"] = f"{type(exc).__name__}: {exc}"
    result["ready_for_server_smoke"] = bool(
        not result["missing"] and result.get("visible_cuda_devices") == 1
        and (result.get("bf16_matmul_ok") or result.get("fp16_matmul_ok"))
    )
    return result
