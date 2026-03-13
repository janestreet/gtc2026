import math

import cuda.tile as ct
import torch
import torch.nn as nn


@ct.kernel(num_ctas=1, occupancy=1)
def matmul_padding_kernel(
    lhs, rhs, out, num_valid_tokens, bias,
    BLOCK_M: ct.Constant[int], BLOCK_N: ct.Constant[int], BLOCK_K: ct.Constant[int], k: ct.Constant[int],
    HAS_BIAS: ct.Constant[bool], TRANPOSE_RHS: ct.Constant[bool]
):
    start_idx = ct.bid(0)
    num_ctas = ct.num_blocks(0)

    num_k_tiles = ct.cdiv(k, BLOCK_K)

    batch_size = lhs.shape[0]
    num_m_blocks = ct.cdiv(lhs.shape[1], BLOCK_M)
    num_n_blocks = ct.cdiv(rhs.shape[0] if TRANPOSE_RHS else rhs.shape[1], BLOCK_N)

    for idx in range(start_idx, batch_size * num_m_blocks * num_n_blocks, num_ctas):
        block_n_idx = idx % num_n_blocks
        idx = idx // num_n_blocks
        block_m_idx = idx % num_m_blocks
        batch = idx // num_m_blocks
        # batch, block_m_idx, block_n_idx = swizzle_2d_from_bid(lhs.shape[1], rhs.shape[1], BLOCK_M, BLOCK_N, 8, idx)
        num_tokens = ct.gather(num_valid_tokens, batch, padding_value=0)
        if num_tokens > block_m_idx * BLOCK_M:
            acc = ct.full((BLOCK_M, BLOCK_N), 0, dtype=ct.float32)
            for k_idx in range(num_k_tiles):
                lhs_chunk = ct.load(
                    lhs,
                    index=(batch, block_m_idx, k_idx),
                    shape=(1, BLOCK_M, BLOCK_K),
                    padding_mode=ct.PaddingMode.ZERO,
                    latency=9,
                ).reshape((BLOCK_M, BLOCK_K))
                rhs_chunk = ct.load(
                    rhs,
                    index=(k_idx, block_n_idx),
                    shape=(BLOCK_K, BLOCK_N),
                    order=(1, 0) if TRANPOSE_RHS else (0, 1),
                    padding_mode=ct.PaddingMode.ZERO,
                    latency=9,
                )

                acc = ct.mma(lhs_chunk, rhs_chunk, acc)

            if HAS_BIAS:
                bias_vec = ct.load(
                    bias,
                    index=(block_n_idx,),
                    shape=(BLOCK_N,),
                    padding_mode=ct.PaddingMode.ZERO,
                )
                acc = acc + bias_vec[None, :]

            ct.store(
                out,
                index=(batch, block_m_idx, block_n_idx),
                tile=ct.astype(acc.reshape((1, BLOCK_M, BLOCK_N)), ct.bfloat16),
            )
        else:
            ct.store(
                out,
                index=(batch, block_m_idx, block_n_idx),
                tile=ct.full((1, BLOCK_M, BLOCK_N), 0, dtype=ct.bfloat16),
            )


@torch.library.custom_op("padding_ops::matmul_padding", mutates_args=())
def matmul_padding(lhs: torch.Tensor, rhs: torch.Tensor, num_valid_tokens: torch.Tensor, bias: torch.Tensor | None = None, transpose_rhs: bool = False) -> torch.Tensor:
    batch_size, m, k = lhs.shape
    n = rhs.shape[0 if transpose_rhs else 1]
    assert k == rhs.shape[1 if transpose_rhs else 0]
    assert lhs.dtype == rhs.dtype == torch.bfloat16

    out = lhs.new_empty(batch_size, m, n)
    bias_for_launch = bias if bias is not None else lhs.new_empty(1,)
    BLOCK_M, BLOCK_N, BLOCK_K = 128, 256, 64
    NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count
    grid = (NUM_SMS, 1, 1)
    ct.launch(
        torch.cuda.current_stream(),
        grid,
        matmul_padding_kernel,
        (lhs, rhs, out, num_valid_tokens, bias_for_launch, BLOCK_M, BLOCK_N, BLOCK_K, k, bias is not None, transpose_rhs),
    )
    return out


@matmul_padding.register_fake
def _(lhs, rhs, num_valid_tokens, bias=None, transpose_rhs=False):
    batch_size, m, k = lhs.shape
    n = rhs.shape[0 if transpose_rhs else 1]
    return lhs.new_empty(batch_size, m, n)


class MatmulPadding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, seq_lens):
        x_bf16 = x.to(torch.bfloat16)
        ctx.save_for_backward(x_bf16, weight, bias, seq_lens)
        weight_bf16 = weight.to(torch.bfloat16)
        out = matmul_padding(x_bf16, weight_bf16, seq_lens, bias=bias, transpose_rhs = True)
        return out

    @staticmethod
    def backward(ctx, dout):
        x, weight, bias, seq_lens = ctx.saved_tensors

        orig_dtype = dout.dtype
        weight_bf16 = weight.to(torch.bfloat16)
        dout_bf16 = dout.to(torch.bfloat16)
        dx = matmul_padding(dout_bf16, weight_bf16, seq_lens, transpose_rhs = False)
        dx = dx.to(orig_dtype)
        dw = dout_bf16.view(-1, dout_bf16.shape[-1]).t().mm(x.view(-1, x.shape[-1]))

        if bias is not None:
            db = dout.sum(dim=0)
        else:
            db = None
        return dx, dw, db, None


class LinearWithPadding(nn.Module):
    def __init__(self, in_features, out_features, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((out_features, in_features)))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.bias = None

    def forward(self, x, seq_lens):
        return MatmulPadding.apply(x, self.weight, self.bias, seq_lens)
