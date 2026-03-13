import argparse
import collections

import torch
import torch.utils.cpp_extension
from common import EwmaDataset, StepTimer, loss_func
from model import Config, Model


def load_kernel():
    return torch.utils.cpp_extension.load(
        name="sum_many",
        sources=["sum_many.cpp", "sum_many.cu"],
        extra_cflags=["-O3"],
    )


class Logger:
    def __init__(self, responders: list[str], device: str | torch.device):
        self.responders = responders
        self.preds_squared = torch.zeros(len(responders), device=device)
        self.targets_squared = torch.zeros(len(responders), device=device)
        self.covar_accum = torch.zeros(len(responders), device=device)
        self.gradients_avg = collections.defaultdict(list)
        self.kernel = load_kernel()

    def update(self, preds, targets):
        self.preds_squared += (preds**2).view(-1, len(self.responders)).sum(dim=0)
        self.targets_squared += (targets**2).view(-1, len(self.responders)).sum(dim=0)
        self.covar_accum += (preds * targets).view(-1, len(self.responders)).sum(dim=0)

    def compute_corrs(self):
        preds_std = self.preds_squared**0.5
        targets_std = self.targets_squared**0.5
        corrs = self.covar_accum / (preds_std * targets_std)
        return {resp: corrs[i].item() for i, resp in enumerate(self.responders)}

    def log_gradients_average(self, model):
        avgs = self.kernel.sum_many([p.grad for p in model.parameters()])


def train(dataloader, model: Model, timer):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    compiled_model = torch.compile(model)
    logger = Logger([f"symbol_{i}" for i in range(model.config.num_outputs)], device)

    copy_stream = torch.cuda.Stream()
    copy_event = torch.cuda.Event()

    timer.start()
    for batch in dataloader:
        # Move everything to the GPU on another stream
        with torch.cuda.stream(copy_stream):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            copy_event.record()

        # Make the main stream wait on the copy
        copy_event.wait()
        for tensor in batch.values():
            tensor.record_stream(torch.cuda.current_stream())

        with torch.autocast("cuda", dtype=torch.bfloat16):
            preds = compiled_model(batch["inputs"], batch["seq_lens"])

        loss = loss_func(preds, batch["targets"], batch["seq_lens"])
        torch._assert_async(~loss.isnan())
        optimizer.zero_grad()
        loss.backward()
        logger.log_gradients_average(model)
        optimizer.step()
        logger.update(preds, batch["targets"])
        timer.step()
    timer.finish()

    corrs = logger.compute_corrs()
    print(f"Worst corr {min(corrs.values()):.3f}, best corr {max(corrs.values()):.3f}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-blocks",      type=int, default=10,   help="number of transformer blocks in the model")
    parser.add_argument("--max-num-tokens",  type=int, default=4096, help="maximum length of any sequence in the training batch")
    parser.add_argument("--input-size",      type=int, default=256,  help="number of input features per token")
    parser.add_argument("--output-size",     type=int, default=256,  help="number of output features per token")
    parser.add_argument("--batch-size",      type=int, default=32,   help="number of sequences per training batch")
    parser.add_argument("--num-batches",     type=int, default=10,   help="total number of training batches to run in the test")
    parser.add_argument("--hidden-size",     type=int, default=1536, help="hidden dimension of the transformer")
    parser.add_argument("--projection-size", type=int, default=3072, help="projection dimension in the feed-forward blocks")
    parser.add_argument("--num-heads",       type=int, default=12,   help="number of attention heads per block")
    parser.add_argument("--seed",            type=int, default=4242, help="random seed for reproducibility")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    dataset = EwmaDataset(
        args.input_size, max_num_tokens=args.max_num_tokens, num_samples=args.num_batches * args.batch_size
    )
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=8
    )
    timer = StepTimer(args.num_batches)

    config = Config(
        hidden_size=args.hidden_size,
        projection_size=args.projection_size,
        num_heads=args.num_heads,
        num_blocks=args.num_blocks,
        num_inputs=args.input_size,
        num_outputs=args.output_size,
        use_padded_matmul=True,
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
