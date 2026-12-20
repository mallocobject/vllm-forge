from __future__ import annotations

import torch

from ..data.batch import SamplingGroup, SamplingPlan


def _plan_from_tensors(temperatures, top_ks, top_ps, min_ps) -> SamplingPlan:
    """Support standalone tensor calls. ModelRunner supplies a prebuilt CPU plan."""
    plan = SamplingPlan()
    n = temperatures.size(0)
    ks = top_ks.tolist() if top_ks is not None else [0] * n
    ps = top_ps.tolist() if top_ps is not None else [1.0] * n
    mins = min_ps.tolist() if min_ps is not None else [0.0] * n
    for row, args in enumerate(zip(temperatures.tolist(), ks, ps, mins, strict=True)):
        plan.add(row, *args)
    if len(plan.groups) > 1:
        plan.order = torch.tensor(plan.row_order(), device=temperatures.device)
    return plan


def _sample_group(
    scores: torch.Tensor,
    group: SamplingGroup,
    top_ks: torch.Tensor | None,
    top_ps: torch.Tensor | None,
    min_ps: torch.Tensor | None,
    generator: torch.Generator | None,
) -> torch.Tensor:
    indices = None
    if group.max_k:
        width = min(group.max_k, scores.size(1))
        scores, indices = torch.topk(scores, width, dim=-1)
        if group.variable_k:
            # Keep at least one candidate for greedy rows until the final override.
            ranks = torch.arange(width, device=scores.device)
            scores.masked_fill_(ranks >= top_ks.clamp_min(1)[:, None], -torch.inf)
    elif group.use_top_p:
        scores, indices = torch.sort(scores, descending=True, dim=-1)
    elif not group.use_min_p:
        # Gumbel-Max: argmax(logits - log(Exp(1))) needs no softmax.
        noise = torch.empty_like(scores).exponential_(generator=generator)
        return scores.sub_(noise.log_()).argmax(dim=-1)

    probs = scores.softmax(dim=-1)
    if group.use_top_p:
        # Keep the first token reaching p. A threshold of 1 disables top-p.
        cutoff = torch.where((top_ps > 0) & (top_ps < 1), top_ps, torch.inf)
        remove = probs.cumsum(dim=-1)[:, :-1] >= cutoff[:, None]
        probs[:, 1:].masked_fill_(remove, 0)
    if group.use_min_p:
        peak = probs[:, :1] if indices is not None else probs.amax(dim=-1, keepdim=True)
        probs.masked_fill_(probs < min_ps[:, None] * peak, 0)
    # multinomial accepts unnormalized weights. Map only the selected rank.
    pos = torch.multinomial(probs, 1, generator=generator)
    if indices is not None:
        pos = indices.gather(1, pos)
    return pos.squeeze(1)


class Sampler:
    def __call__(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor | None = None,
        min_ps: torch.Tensor | None = None,
        top_ps: torch.Tensor | None = None,
        top_ks: torch.Tensor | None = None,
        *,
        plan: SamplingPlan | None = None,
        generator: torch.Generator | None = None,
        greedy_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if temperatures is None:
            if top_ks is None and top_ps is None:
                return logits.argmax(dim=-1)
            # Legacy callers can request unit-temperature sampling by filter.
            active = torch.zeros_like(logits[:, 0], dtype=torch.bool)
            if top_ps is not None:
                active |= top_ps > 0
            if top_ks is not None:
                active |= top_ks > 0
            temperatures = active.float()
        if plan is None:
            plan = _plan_from_tensors(temperatures, top_ks, top_ps, min_ps)
        if not plan.groups:
            return logits.argmax(dim=-1)

        if plan.any_greedy:
            greedy = temperatures <= 0
            temperatures = torch.where(greedy, 1.0, temperatures)
        scores = logits.float() / temperatures.float()[:, None]
        if len(plan.groups) == 1:
            group = next(iter(plan.groups.values()))
            tokens = _sample_group(scores, group, top_ks, top_ps, min_ps, generator)
        else:
            # At most four algorithms, independent of batch size. Unbounded rows
            # must not turn another group's small top-k into a full vocabulary sort.
            tokens = torch.zeros(logits.size(0), device=logits.device, dtype=torch.long)
            start = 0
            for group in plan.groups.values():
                end = start + len(group.rows)
                rows = plan.order[start:end]
                sampled = _sample_group(
                    scores.index_select(0, rows),
                    group,
                    top_ks.index_select(0, rows) if group.variable_k else None,
                    top_ps.index_select(0, rows) if group.use_top_p else None,
                    min_ps.index_select(0, rows) if group.use_min_p else None,
                    generator,
                )
                tokens[rows] = sampled
                start = end

        if plan.any_greedy:
            if greedy_tokens is None:
                greedy_tokens = logits.argmax(dim=-1)
            tokens = torch.where(greedy, greedy_tokens, tokens)
        return tokens
