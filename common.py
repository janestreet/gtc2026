import itertools

import torch
import torch.nn as nn


class EwmaDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        input_size: int,
        max_num_tokens: int = 1024,
        num_samples: int = 1024,
        alpha: float = 0.9,
    ):
        self.input_size = input_size
        self.num_samples = num_samples
        self.max_num_tokens = max_num_tokens
        self.alpha = alpha

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        inputs = torch.randn(self.max_num_tokens, self.input_size)
        h0 = torch.zeros(self.input_size)
        targets = []
        for i in range(self.max_num_tokens):
            h0 = self.alpha * inputs[i] + (1 - self.alpha) * h0
            targets.append(h0)
        targets = torch.stack(targets, dim=0)
        if self.max_num_tokens > 1:
            num_tokens = torch.randint(1, self.max_num_tokens, (1,))
        else:
            num_tokens = torch.ones((1,), dtype=torch.int)
        return {"inputs": inputs, "targets": targets, "seq_lens": num_tokens.squeeze()}

    def __len__(self) -> int:
        return self.num_samples


def loss_func(preds, targets, seq_lens):
    num_tokens = preds.shape[1]
    idx = torch.arange(num_tokens, device=preds.device)
    padding_mask = seq_lens[:, None] <= idx[None, :]
    masked_preds = preds.float() * (~padding_mask).unsqueeze(2)
    masked_targets = targets.float() * (~padding_mask).unsqueeze(2)
    loss = nn.functional.mse_loss(masked_preds, masked_targets, reduction="sum")
    return loss / (seq_lens.sum() * preds.shape[-1])


class StepTimer:
    def __init__(self, num_batches: int):
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(num_batches + 1)]
        self.iteration = 0

    def start(self):
        assert self.iteration == 0
        self.events[0].record()
        self.iteration = 1

    def step(self):
        self.events[self.iteration].record()
        self.iteration += 1

    def finish(self):
        assert self.iteration == len(self.events), f'{self.iteration=} {len(self.events)=}'

    def all_timings(self):
        return [start.elapsed_time(stop) for start, stop in itertools.pairwise(self.events)]
