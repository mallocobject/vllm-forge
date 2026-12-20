import concurrent.futures
import glob
import os
from collections.abc import Iterable

import torch
from safetensors.torch import load_file
from torch import nn
from tqdm import tqdm


def materialize_parameters(
    model: nn.Module, device: torch.device, dtype: torch.dtype
) -> None:
    """Allocate meta parameters once, including shared embedding/head weights."""
    allocated = {}
    for name, meta in list(model.named_parameters(remove_duplicate=False)):
        if meta not in allocated:
            allocated[meta] = nn.Parameter(
                torch.empty(meta.shape, dtype=dtype, device=device), requires_grad=False
            )
        path, _, field = name.rpartition(".")
        model.get_submodule(path).register_parameter(field, allocated[meta])


@torch.no_grad()
def default_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    if param.shape != loaded_weight.shape:
        raise ValueError(
            f"weight shape {loaded_weight.shape} does not match {param.shape}"
        )
    param.copy_(loaded_weight, non_blocking=param.is_cuda)


def _load_shard_cpu(path: str) -> list[tuple[str, torch.Tensor]]:
    return list(load_file(path, device="cpu").items())


def safetensors_weights_iterator(hf_folder: str) -> Iterable[tuple[str, torch.Tensor]]:
    files = sorted(glob.glob(os.path.join(hf_folder, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No safetensors files found in {hf_folder}")

    if len(files) == 1:
        for st_file in tqdm(files, desc="Loading weights"):
            yield from _load_shard_cpu(st_file)
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_load_shard_cpu, files[0])
        for i, _st_file in enumerate(tqdm(files, desc="Loading weights")):
            items = fut.result()
            del fut
            if i + 1 < len(files):
                fut = pool.submit(_load_shard_cpu, files[i + 1])
            yield from items
            del items


def load_model(model: nn.Module, hf_folder: str) -> nn.Module:
    model.load_weights(safetensors_weights_iterator(hf_folder))
    return model
