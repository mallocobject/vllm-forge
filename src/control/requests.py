"""Request preparation shared by local inference and the DP dispatcher."""

from __future__ import annotations

from collections.abc import Iterator

from ..data import SamplingParams, Sequence

Prompt = str | list[int]


def make_request(
    tokenizer,
    prompt: Prompt,
    sampling: SamplingParams | None,
    *,
    block_size: int,
    context_len: int,
    max_model_len: int,
) -> Sequence:
    if sampling is not None and not isinstance(sampling, SamplingParams):
        raise TypeError("expected SamplingParams")
    ids = tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
    limit = min(context_len, max_model_len)
    if len(ids) > limit:
        ids = ids[-limit:]
    seq = Sequence.from_prompt(ids, block_size=block_size, sampling=sampling)
    # The last valid position can still sample a token without a further KV write.
    seq.max_tokens = min(seq.max_tokens, max_model_len - seq.num_prompt_tokens + 1)
    return seq


def batch_requests(
    prompts: list[Prompt],
    sampling: SamplingParams | list[SamplingParams] | None,
) -> Iterator[tuple[Prompt, SamplingParams | None]]:
    if isinstance(sampling, (list, tuple)):
        if len(sampling) != len(prompts):
            raise ValueError("sampling_params length must match prompts")
        yield from zip(prompts, sampling, strict=True)
    else:
        for prompt in prompts:
            yield prompt, sampling
