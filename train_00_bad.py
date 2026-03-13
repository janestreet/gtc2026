import collections

import torch
from common import EwmaDataset, StepTimer, loss_func
from model import Config, Model


class Logger:
    def __init__(self, responders: list[str]):
        self.responders = responders
        self.preds_squared = {resp: torch.tensor(0.0) for resp in responders}
        self.targets_squared = {resp: torch.tensor(0.0) for resp in responders}
        self.covar_accum = {resp: torch.tensor(0.0) for resp in responders}
        self.gradients_avg = collections.defaultdict(list)

    def update(self, preds, targets):
        for i, resp in enumerate(self.responders):
            self.preds_squared[resp] += (preds[..., i] ** 2).sum()
            self.targets_squared[resp] += (targets[..., i] ** 2).sum()
            self.covar_accum[resp] += (preds[..., i] * targets[..., i]).sum()

    def compute_corrs(self):
        corrs = {}
        for resp in self.responders:
            preds_std = self.preds_squared[resp] ** 0.5
            targets_std = self.targets_squared[resp] ** 0.5
            corrs[resp] = self.covar_accum[resp] / (preds_std * targets_std).item()
        return corrs

    def log_gradients_average(self, model):
        for name, param in model.named_parameters():
            self.gradients_avg[name].append(param.abs().mean())


def train(dataloader, model, timer):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    logger = Logger([f"symbol_{i}" for i in range(128)])
    timer.start()
    for batch in dataloader:
        # Move everything to the GPU
        batch = {k: v.to(device) for k, v in batch.items()}
        preds = model(batch["inputs"], batch["seq_lens"])
        loss = loss_func(preds, batch["targets"], batch["seq_lens"])
        if loss.isnan():
            raise ValueError("Training diverged!")
        optimizer.zero_grad()
        loss.backward()
        logger.log_gradients_average(model)
        optimizer.step()
        logger.update(preds.cpu(), batch["targets"].cpu())
        timer.step()
    timer.finish()

    corrs = logger.compute_corrs()
    print(f"Worst corr {min(corrs.values()):.3f}, best corr {max(corrs.values()):.3f}")

def main():
    torch.manual_seed(4242)

    input_size = 256
    batch_size = 32
    num_batches = 10

    dataset = EwmaDataset(
        input_size, max_num_tokens=4096, num_samples=num_batches * batch_size
    )
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    timer = StepTimer(num_batches)

    config = Config(
        hidden_size=1536,
        projection_size=1536 * 2,
        num_heads=12,
        num_blocks=10,
        num_inputs=input_size,
        num_outputs=input_size,
    )
    model = Model(config)
    train(dataloader, model, timer)
    torch.cuda.synchronize()

    # We skip the first couple of timings because those incorporate a lot of startup
    # cost that we don't want to measure in our steady-state training average.
    timings = timer.all_timings()
    mean_time = sum(timings[5:]) / len(timings[5:])
    print(f"Mean step time: {mean_time:.2f}ms")

if __name__ == "__main__":
    main()
