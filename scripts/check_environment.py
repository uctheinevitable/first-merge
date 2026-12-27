"""Inspect the existing Anaconda installation without changing it."""

import platform
import sys


def main() -> None:
    print("Python:", platform.python_version(), sys.executable)
    import torch

    print("PyTorch:", torch.__version__)
    print("PyTorch CUDA build:", torch.version.cuda)
    available = torch.cuda.is_available()
    print("CUDA available:", available)
    if not available:
        raise SystemExit("CUDA is unavailable. Check the driver and PyTorch build.")

    gpu = torch.cuda.get_device_properties(0)
    print("GPU:", gpu.name)
    print(f"VRAM: {gpu.total_memory / 2**30:.2f} GiB")
    values = torch.tensor([2.0, 3.0], device="cuda:0")
    if values.square().sum().item() != 13.0:
        raise SystemExit("CUDA tensor calculation returned the wrong result.")
    print("CUDA tensor check passed")


if __name__ == "__main__":
    main()
