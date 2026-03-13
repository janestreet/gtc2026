# Five bottlenecks, five fixes: how we avoid leaving GPU performance on the table

This repo has all of the code that we used to get timings and profiles for our
[GTC talk](https://www.nvidia.com/gtc/session-catalog/sessions/gtc26-s82065/).

## Training optimizations

You can see the raw code available by looking directly at the train*.py files, but
looking at the train*.diff files is informative for seeing specifically what we needed
to change to enable a specific optimization.

The full sequence of applied optimizations for training

- train_00_bad.py: the training you get without doing anything special
- train_01_baseline.py
    - Enable torch.compile
    - Enable tensor cores
- train_02_vectorized.py: Enable vectorization of responder metrics
- train_03_cuda.py
    - Manual kernel fusion for responder metrics
    - See sum_many.* for more details
- train_04_stream.py: Overlapping dataloading with compute using CUDA streams
- train_05_cutile.py
    - A padding-aware GEMM kernel to reduce matmul compute
    - See the padded_matmul.py for the implementation

## Inference optimizations

Similarly, we have the raw inference files and the .diff availble to see the CUDA graph
optimization.

- inference_00_basic.py: basic decoding inference
- inference_01_cuda_graph.py: apply CUDA graphs

## Reproduction steps

You'll need a system with

1. An NVIDIA GPU
2. A working [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) installation in
   your `PATH`
3. A C toolchain that can compile torch extensions (e.g. you need the
    `python3-dev` package)

Our only python dependencies are `torch` and `cuda-tile`. You'll need to install those
before you can run the scripts:

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install PyTorch with CUDA support (adjust cu130 to match your CUDA version).
# See https://pytorch.org/get-started/locally/ for options.
pip install torch --index-url https://download.pytorch.org/whl/cu130

# Install remaining dependencies
pip install -r requirements.txt
```

After installing, you can run the training scripts directly e.g.

```bash
python train_01_baseline.py
```

You may need to use a smaller model or smaller batch size in order to run on a
GPU with less RAM. Consider passing a smaller `--num-blocks` or a smaller
`--max-num-tokens` to reduce the RAM requirements. For example, the following command
should work on A100 or L40S

```bash
python train_01_baseline.py --max-num-tokens 1024
```
