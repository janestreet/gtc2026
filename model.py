from dataclasses import dataclass

import torch
import torch.nn as nn

from padded_matmul import LinearWithPadding

class RopeInit(nn.Module):
    def __init__(self, num_pos_embeddings: int, base: float = 10000):
        super().__init__()
        pos_inv_freqs = 1.0 / (
            base ** (torch.arange(0, num_pos_embeddings, 2).float() / num_pos_embeddings)
        )
        self.register_buffer("pos_inv_freqs", pos_inv_freqs, persistent=False)

    def forward(
        self, batch_size: int, num_events: int, device: str | torch.device
    ) -> torch.Tensor:
        positions = torch.arange(num_events, device=device)[None, :]
        # Shape [batch, num_events, head_size // 2]
        theta = torch.einsum("bi,j->bij", positions, self.pos_inv_freqs)
        # Shape [batch, num_events, head_size]
        theta = torch.cat([theta, theta], dim=-1)
        cos = torch.cos(theta).unsqueeze(dim=1)
        sin = torch.sin(theta).unsqueeze(dim=1)
        # Shape [batch, 1, num_events, head_size, 2]
        return torch.stack([cos, sin], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # computation is in fp32
        x_fp32 = x.float()
        x_normed = (
            x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        ).type_as(x)
        return x_normed * self.scale


class LinearWrapper(nn.Linear):
    def forward(self, x, seq_lens):
        return super().forward(x)


class AttentionBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, use_padded_matmul: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        linear_cls = LinearWithPadding if use_padded_matmul else LinearWrapper
        self.qkv_proj = linear_cls(hidden_size, 3 * hidden_size, bias=False)
        self.out_proj = linear_cls(hidden_size, hidden_size, bias=False)
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads

        self.qk_norm = RMSNorm(self.head_size)

    def apply_rope(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, x.shape[-1] // 2, dim=-1)
        rotated_x = torch.cat([-x2, x1], dim=-1)
        x_out = x * rope[..., 0] + rotated_x * rope[..., 1]
        return x_out.to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        padding_mask: torch.Tensor,
        seq_lens: torch.Tensor,
    ):
        batch_size, num_tokens, hidden_size = x.shape
        y = self.norm(x)
        query, key, value = self.qkv_proj(y, seq_lens).split(self.hidden_size, dim=2)

        query = query.view(
            batch_size, num_tokens, self.num_heads, self.head_size
        ).transpose(1, 2)
        key = key.view(batch_size, num_tokens, self.num_heads, self.head_size).transpose(
            1, 2
        )
        value = value.view(
            batch_size, num_tokens, self.num_heads, self.head_size
        ).transpose(1, 2)

        query = self.qk_norm(query)
        key = self.qk_norm(key)

        with torch.autocast("cuda", enabled=False):
            query = self.apply_rope(query, rope)
            key = self.apply_rope(key, rope)

        attn_mask = None if padding_mask is None else ~padding_mask[:, None, None]
        attn_out = nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask
        )

        attn_out = attn_out.transpose(1, 2).view(batch_size, num_tokens, self.hidden_size)
        return self.out_proj(attn_out, seq_lens) + x


class GatedMlpBlock(nn.Module):
    def __init__(self, hidden_size: int, projection_size: int, use_padded_matmul: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        linear_cls = LinearWithPadding if use_padded_matmul else LinearWrapper
        self.up_and_gate = linear_cls(hidden_size, 2 * projection_size)
        self.down = linear_cls(projection_size, hidden_size)
        self.projection_size = projection_size

    def forward(self, x: torch.Tensor, seq_lens: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        up, gate = self.up_and_gate(y, seq_lens).split(self.projection_size, dim=-1)
        y = nn.functional.silu(up) * gate
        return self.down(y, seq_lens) + x


class Block(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, projection_size: int, use_padded_matmul: bool = False):
        super().__init__()
        self.attn = AttentionBlock(hidden_size, num_heads, use_padded_matmul=use_padded_matmul)
        self.mlp = GatedMlpBlock(hidden_size, projection_size, use_padded_matmul=use_padded_matmul)

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        padding_mask: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        x = self.attn(x, rope, padding_mask, seq_lens)
        x = self.mlp(x, seq_lens)
        return x


@dataclass
class Config:
    hidden_size: int
    projection_size: int
    num_heads: int
    num_blocks: int
    num_inputs: int
    num_outputs: int
    use_padded_matmul: bool = False


class Model(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.rope_init = RopeInit(config.hidden_size // config.num_heads)
        self.input_proj = nn.Linear(config.num_inputs, config.hidden_size)
        self.blocks = nn.ModuleList(
            [
                Block(config.hidden_size, config.num_heads, config.projection_size, use_padded_matmul=config.use_padded_matmul)
                for _ in range(config.num_blocks)
            ]
        )
        self.output_proj = nn.Linear(config.hidden_size, config.num_outputs)

    def forward(self, x: torch.Tensor, seq_lens: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, num_tokens, _ = x.shape
        if seq_lens is not None:
            idx = torch.arange(num_tokens, device=x.device)
            padding_mask = seq_lens[:, None] <= idx[None, :]
        else:
            padding_mask = None
        rope = self.rope_init(batch_size, num_tokens, x.device)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x, rope, padding_mask, seq_lens)
        return self.output_proj(x)


def test_forward():
    batch_size = 4
    num_tokens = 1024
    device = torch.device("cuda")
    config = Config(
        hidden_size=1536,
        projection_size=1536 * 2,
        num_heads=12,
        num_blocks=10,
        num_inputs=128,
        num_outputs=128,
    )
    model = Model(config).to(device)
    x = torch.randn(batch_size, num_tokens, config.num_inputs, device=device)

    seq_lens = torch.randint(128, num_tokens, (batch_size,), device=device)
    expected_shape = (batch_size, num_tokens, config.num_outputs)

    out = model(x, seq_lens=seq_lens)
    assert out.shape == expected_shape

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x, seq_lens=seq_lens)
    assert out.shape == expected_shape

    loss = out.square().sum()
    loss.backward()


if __name__ == "__main__":
    test_forward()
