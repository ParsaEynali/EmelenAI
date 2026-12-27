from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

TARGET_PARAMETER_COUNT = 50_000_000


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 260
    d_model: int = 704
    nhead: int = 8
    num_layers: int = 8
    dim_feedforward: int = 2880
    max_seq_len: int = 2048
    pad_token_id: int = 256


class DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.nhead,
            batch_first=True,
        )
        self.linear1 = nn.Linear(config.d_model, config.dim_feedforward)
        self.linear2 = nn.Linear(config.dim_feedforward, config.d_model)
        self.norm1 = nn.LayerNorm(config.d_model)
        self.norm2 = nn.LayerNorm(config.d_model)

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normalized = self.norm1(x)
        attention, _ = self.self_attn(
            normalized,
            normalized,
            normalized,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + attention
        normalized = self.norm2(x)
        x = x + self.linear2(F.gelu(self.linear1(normalized)))
        return x


class ChatTransformer(nn.Module):
    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        if self.config.d_model % self.config.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.token_embedding = nn.Embedding(
            self.config.vocab_size,
            self.config.d_model,
        )
        self.position_embedding = nn.Embedding(
            self.config.max_seq_len,
            self.config.d_model,
        )
        self.layers = nn.ModuleList(
            DecoderLayer(self.config) for _ in range(self.config.num_layers)
        )
        self.final_norm = nn.LayerNorm(self.config.d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        sequence_length = input_ids.shape[1]
        if sequence_length == 0:
            raise ValueError("input_ids cannot be empty")
        if sequence_length > self.config.max_seq_len:
            raise ValueError("input sequence exceeds max_seq_len")
        positions = torch.arange(
            sequence_length,
            device=input_ids.device,
        ).unsqueeze(0)
        x = self.token_embedding(input_ids) * math.sqrt(self.config.d_model)
        x = x + self.position_embedding(positions)
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=input_ids.device,
            ),
            diagonal=1,
        )
        for layer in self.layers:
            x = layer(x, causal_mask, key_padding_mask)
        x = self.final_norm(x)
        return F.linear(x, self.token_embedding.weight)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


@torch.no_grad()
def generate(
    model: ChatTransformer,
    prompt_ids: list[int],
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    eos_token_id: int | None = 258,
) -> list[int]:
    if not prompt_ids:
        raise ValueError("prompt_ids cannot be empty")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")
    if temperature < 0:
        raise ValueError("temperature cannot be negative")
    was_training = model.training
    model.eval()
    generated = []
    ids = list(prompt_ids)
    device = model.token_embedding.weight.device
    for _ in range(max_new_tokens):
        context = ids[-model.config.max_seq_len :]
        input_ids = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(input_ids)[0, -1]
        if temperature == 0:
            next_id = int(torch.argmax(logits).item())
        else:
            probabilities = torch.softmax(logits / temperature, dim=-1)
            next_id = int(torch.multinomial(probabilities, 1).item())
        generated.append(next_id)
        ids.append(next_id)
        if eos_token_id is not None and next_id == eos_token_id:
            break
    if was_training:
        model.train()
    return generated
