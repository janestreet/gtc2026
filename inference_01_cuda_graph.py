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


def main():
    torch.manual_seed(4242)

    input_size = 256
    batch_size = 1
    num_batches = 10

    dataset = EwmaDataset(
        input_size, max_num_tokens=1, num_samples=num_batches * batch_size
    )
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, pin_memory=True, num_workers=8
    )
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

    inference(dataloader, model, timer)
    torch.cuda.synchronize()

    timings = timer.all_timings()
    mean_time = sum(timings[2:]) / len(timings[2:])
    print(f"Mean step time: {mean_time:.2f}ms")


if __name__ == "__main__":
    main()
