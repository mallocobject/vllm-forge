from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    max_tokens: int = 128
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if self.max_tokens < 0:
            raise ValueError(f"max_tokens must be >= 0, got {self.max_tokens}")
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.top_p is not None and not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.top_k is not None and self.top_k == 0:
            raise ValueError("top_k=0 is invalid; use None to disable")
        if self.min_p is not None and not (0.0 <= self.min_p <= 1.0):
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}")


class Sampler:
    def __call__(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor | None = None,
        min_ps: torch.Tensor | None = None,
        top_ps: torch.Tensor | None = None,
        top_ks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            temperatures is None
            and min_ps is None
            and top_ps is None
            and top_ks is None
        ):
            return torch.argmax(logits, dim=-1)

        sampling_logits = logits.float()
        if temperatures is not None:
            sample_rows = temperatures > 0
            scale = torch.where(sample_rows, temperatures, 1.0)
            sampling_logits = sampling_logits / scale.unsqueeze(1)
        else:
            sample_rows = torch.zeros_like(logits[:, 0], dtype=torch.bool)
            if top_ps is not None:
                sample_rows |= top_ps > 0
            if top_ks is not None:
                sample_rows |= top_ks > 0

        sampling_logits = _top_k_top_p(sampling_logits, top_ps, top_ks)
        sampling_logits = _min_p(sampling_logits, min_ps)
        probs = torch.softmax(sampling_logits, dim=-1)
        sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
        return torch.where(sample_rows, sampled, logits.argmax(dim=-1))


def _top_k_top_p(
    logits: torch.Tensor,
    top_p: torch.Tensor | None = None,
    top_k: torch.Tensor | None = None,
):
    if top_k is None and top_p is None:
        return logits

    vocab_size = logits.size(-1)

    sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)

    if top_k is not None:
        sorted_logits = _apply_top_k(sorted_logits, top_k, vocab_size)

    if top_p is not None:
        sorted_logits = _apply_top_p(sorted_logits, top_p)

    return torch.empty_like(sorted_logits).scatter_(1, sorted_idx, sorted_logits)


def _apply_top_k(sorted_logits: torch.Tensor, top_k: torch.Tensor, vocab_size: int):
    k = torch.where(top_k <= 0, vocab_size, top_k)
    k = torch.clamp(k, max=vocab_size).to(torch.long)

    cutoff = sorted_logits.gather(1, (k - 1).unsqueeze(1))
    min_val = torch.finfo(sorted_logits.dtype).min

    return sorted_logits.masked_fill(sorted_logits < cutoff, min_val)


def _apply_top_p(sorted_logits: torch.Tensor, top_p: torch.Tensor):
    p = torch.where((top_p > 0) & (top_p < 1), top_p, torch.inf)
    probs = sorted_logits.softmax(dim=-1)
    mask = torch.zeros_like(probs, dtype=torch.bool)

    # 保留第一个使累计概率达到或超过 P 的 Token
    mask[:, 1:] = probs.cumsum(dim=-1)[:, :-1] >= p.unsqueeze(1)
    min_val = torch.finfo(sorted_logits.dtype).min

    return sorted_logits.masked_fill(mask, min_val)


def _min_p(logits: torch.Tensor, min_p: torch.Tensor | None) -> torch.Tensor:
    if min_p is None:
        return logits
    probs = torch.softmax(logits, dim=-1)
    top, _ = probs.max(dim=-1, keepdim=True)
    return logits.masked_fill(probs < min_p.unsqueeze(1) * top, -float("inf"))
