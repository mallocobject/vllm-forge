from collections.abc import Iterable

import torch
from torch import nn

from ..layers import Attention, RMSNorm, RotaryEmbedding, SwiGLU
from .loader import default_weight_loader


class Qwen3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.gate_up_proj = nn.Linear(
            config.hidden_size, 2 * config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

        self.act_fn = SwiGLU()

    def forward(self, x: torch.Tensor):
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class Qwen3Attention(nn.Module):
    def __init__(self, config, layer_id: int):
        super().__init__()

        self.head_dim = (
            getattr(config, "head_dim", None)
            or config.hidden_size // config.num_attention_heads
        )
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_key_value_heads * self.head_dim

        self.qkv_proj = nn.Linear(
            config.hidden_size,
            self.q_size + 2 * self.kv_size,
            bias=getattr(config, "attention_bias", False),
        )

        self.o_proj = nn.Linear(self.q_size, config.hidden_size, bias=False)

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.head_dim ** (-0.5),
            self.num_key_value_heads,
            layer_id,
        )
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states, rotary_emb):
        q, k, v = self.qkv_proj(hidden_states).split(
            [self.q_size, self.kv_size, self.kv_size], -1
        )
        q = q.unflatten(-1, (self.num_heads, self.head_dim))
        k = k.unflatten(-1, (self.num_key_value_heads, self.head_dim))
        v = v.unflatten(-1, (self.num_key_value_heads, self.head_dim))
        q, k = rotary_emb(positions, self.q_norm(q), self.k_norm(k))
        return self.o_proj(self.attn(q, k, v).flatten(-2))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config, layer_id: int):
        super().__init__()
        self.self_attn = Qwen3Attention(config, layer_id)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        residual: torch.Tensor | None,
        rotary_emb,
    ):
        if residual is None:
            residual = hidden
            hidden = self.input_layernorm(hidden)
        else:
            hidden, residual = self.input_layernorm(hidden, residual)

        hidden = self.self_attn(positions, hidden, rotary_emb)
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        hidden = self.mlp(hidden)

        return hidden, residual


class Qwen3Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rotary_emb = RotaryEmbedding.from_config(config)

        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor):
        hidden = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden, residual = layer(positions, hidden, residual, self.rotary_emb)

        hidden, _ = self.norm(hidden, residual)
        return hidden


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.model = Qwen3Model(config)
        tied = getattr(config, "tie_word_embeddings", False)

        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            device="meta" if tied else None,
        )

        if tied:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden: torch.Tensor):
        return self.lm_head(hidden)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        params = dict(self.named_parameters())

        loaded: set[str] = set()
        layer = self.model.layers[0]
        q, kv = layer.self_attn.q_size, layer.self_attn.kv_size
        intermediate = layer.mlp.down_proj.in_features
        # HF checkpoint name -> packed projection, row offset, row count.
        shards = {
            "q_proj": ("qkv_proj", 0, q),
            "k_proj": ("qkv_proj", q, kv),
            "v_proj": ("qkv_proj", q + kv, kv),
            "gate_proj": ("gate_up_proj", 0, intermediate),
            "up_proj": ("gate_up_proj", intermediate, intermediate),
        }
        loaded_rows: dict[str, int] = {}

        for name, w in weights:
            path, _, kind = name.rpartition(".")
            prefix, _, proj = path.rpartition(".")
            if proj in shards and kind in ("weight", "bias"):
                packed, offset, size = shards[proj]
                target = f"{prefix}.{packed}.{kind}"
                if target not in params:
                    continue
                param = params[target]
                default_weight_loader(param.narrow(0, offset, size), w)
                # A partial checkpoint must not silently leave half a projection random.
                loaded_rows[target] = loaded_rows.get(target, 0) + size
                if loaded_rows[target] == param.size(0):
                    loaded.add(target)
            elif name in params:
                default_weight_loader(params[name], w)
                loaded.add(name)
        if (
            "lm_head.weight" in params
            and "lm_head.weight" not in loaded
            and "model.embed_tokens.weight" in loaded
        ):
            default_weight_loader(
                params["lm_head.weight"], params["model.embed_tokens.weight"]
            )
            loaded.add("lm_head.weight")

        missing = set(params) - loaded
        if missing:
            print(f"[WARN] {len(missing)} params not loaded: {sorted(missing)[:8]}...")
