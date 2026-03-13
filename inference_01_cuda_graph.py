import argparse

import torch
import torch.nn as nn
from common import EwmaDataset, StepTimer
from model import Config, Model


def inference(dataloader, model: Model, timer):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    def convert_to_bf16(module):
        if isinstance(module, nn.Linear):
            module.weight.data = module.weight.data.to(torch.bfloat16)

    model.apply(convert_to_bf16)

    compiled_model = torch.compile(model)
    # Prefetch the data
    batches = list(dataloader)

    inputs_tensor = torch.randn(*batches[0]["inputs"].shape, device="cuda")

    graph = torch.cuda.CUDAGraph()

    for idx in range(3):
        batch = batches[idx]
        inputs_tensor.copy_(batch["inputs"], non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
            preds = compiled_model(inputs_tensor)
    torch.cuda.synchronize()

    inputs_tensor.copy_(batches[0]["inputs"], non_blocking=True)
    with torch.cuda.graph(graph):
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
            preds_tensor = compiled_model(inputs_tensor)


    timer.start()
    for batch in batches:
        inputs_tensor.copy_(batch["inputs"], non_blocking=True)
        graph.replay()
        timer.step()
    timer.finish()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-blocks",      type=int, default=10,   help="number of transformer blocks in the model")
    parser.add_argument("--max-num-tokens",  type=int, default=1,    help="maximum length of any sequence in the inference batch")
    parser.add_argument("--input-size",      type=int, default=256,  help="number of input features per token")
    parser.add_argument("--output-size",     type=int, default=256,  help="number of output features per token")
    parser.add_argument("--batch-size",      type=int, default=1,    help="number of sequences per inference batch")
    parser.add_argument("--num-batches",     type=int, default=10,   help="total number of inference batches to run in the test")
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
        dataset, batch_size=args.batch_size, pin_memory=True, num_workers=8
    )
    timer = StepTimer(args.num_batches)

    config = Config(
        hidden_size=args.hidden_size,
        projection_size=args.projection_size,
        num_heads=args.num_heads,
        num_blocks=args.num_blocks,
        num_inputs=args.input_size,
        num_outputs=args.output_size,
    )
    model = Model(config)

    inference(dataloader, model, timer)
    torch.cuda.synchronize()

    timings = timer.all_timings()
    mean_time = sum(timings[2:]) / len(timings[2:])
    print(f"Mean step time: {mean_time:.2f}ms")


if __name__ == "__main__":
    main()
