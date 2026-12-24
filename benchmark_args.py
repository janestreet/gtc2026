import argparse


def parse_benchmark_args(parser: argparse.ArgumentParser, *, warmup_batches: int) -> argparse.Namespace:
    """Require at least one timed batch after discarding the warmup."""
    minimum = warmup_batches + 1
    parser.add_argument(
        "--num-batches",
        type=int,
        default=10,
        help=f"total batches including {warmup_batches} warmup batches (minimum {minimum})",
    )
    args = parser.parse_args()
    if args.num_batches < minimum:
        parser.error(f"--num-batches must be at least {minimum} to measure a batch after warmup")
    args.warmup_batches = warmup_batches
    return args
