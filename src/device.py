"""Utilitário de detecção de dispositivo (CUDA/CPU) e determinismo global."""

from __future__ import annotations

import os
import random

import numpy as np
import torch

RANDOM_SEED: int = 42
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Configura sementes determinísticas globais para Python, NumPy e PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device_name() -> str:
    """Retorna o nome descritivo da GPU ativa ou CPU."""
    if DEVICE == "cuda":
        return torch.cuda.get_device_name(0)
    return "CPU"


def get_n_jobs(is_gpu_estimator: bool = False) -> int:
    """Retorna o paralelismo seguro (anti-OOM em 6 GB VRAM)."""
    if is_gpu_estimator and DEVICE == "cuda":
        return 1
    return -2


def print_device_info() -> None:
    """Imprime informações do dispositivo ativo e da configuração determinística."""
    if DEVICE == "cuda":
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        print(
            f"[Device] CUDA ativo: {props.name} "
            f"({vram_gb:.2f} GB VRAM, CUDA {torch.version.cuda}) | "
            f"RANDOM_SEED={RANDOM_SEED}"
        )
    else:
        print(f"[Device] CUDA indisponível — fallback para CPU | RANDOM_SEED={RANDOM_SEED}")


set_global_seed(RANDOM_SEED)


if __name__ == "__main__":
    print_device_info()
    print(f"DEVICE={DEVICE}")
