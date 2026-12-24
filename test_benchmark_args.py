import argparse
import io
import unittest
from unittest.mock import patch

from benchmark_args import parse_benchmark_args


class BenchmarkArgsTest(unittest.TestCase):
    def test_warmup_only_run_is_rejected(self):
        for warmup in (2, 5):
            with self.subTest(warmup=warmup), patch("sys.argv", ["bench", "--num-batches", str(warmup)]):
                with patch("sys.stderr", new_callable=io.StringIO) as stderr, self.assertRaises(SystemExit) as error:
                    parse_benchmark_args(argparse.ArgumentParser(), warmup_batches=warmup)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(f"--num-batches must be at least {warmup + 1}", stderr.getvalue())

    def test_one_measured_batch_is_enough(self):
        for warmup in (2, 5):
            with self.subTest(warmup=warmup), patch("sys.argv", ["bench", "--num-batches", str(warmup + 1)]):
                args = parse_benchmark_args(argparse.ArgumentParser(), warmup_batches=warmup)
                self.assertEqual(args.num_batches - args.warmup_batches, 1)
