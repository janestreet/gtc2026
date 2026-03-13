DIFFS = train_01_baseline.diff train_02_vectorized.diff train_03_cuda.diff train_04_stream.diff train_05_cutile.diff inference_01_cuda_graph.diff

all: $(DIFFS)

train_01_baseline.diff:   train_00_bad.py        train_01_baseline.py
	diff -u $^ > $@ || true
train_02_vectorized.diff: train_01_baseline.py   train_02_vectorized.py
	diff -u $^ > $@ || true
train_03_cuda.diff:       train_02_vectorized.py train_03_cuda.py
	diff -u $^ > $@ || true
train_04_stream.diff:     train_03_cuda.py       train_04_stream.py
	diff -u $^ > $@ || true
train_05_cutile.diff:     train_04_stream.py     train_05_cutile.py
	diff -u $^ > $@ || true
inference_01_cuda_graph.diff: inference_00_basic.py inference_01_cuda_graph.py
	diff -u $^ > $@ || true

clean:
	rm -rf *.diff

.PHONY: all clean
