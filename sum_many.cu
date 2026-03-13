#include "sum_many.h"

static constexpr const int THREAD_BLOCK_SIZE = 1024;
static constexpr int WARP_SIZE = 32;
static constexpr int NUM_WARPS = THREAD_BLOCK_SIZE / WARP_SIZE;

#define FULL_MASK 0xffffffff

__device__ float warp_reduce(float val) {
    // Iterate to sum values down the warp
    for (int offset = 16; offset > 0; offset /= 2) {
        // Exchange and add values with the thread at the current offset
        val += __shfl_down_sync(FULL_MASK, val, offset);
    }
    return val;
}

__device__ float sum_block(float x) {
  int warp_idx = threadIdx.x / WARP_SIZE;
  int lane_idx = threadIdx.x % WARP_SIZE;
  __shared__ float partial_sums[NUM_WARPS];

  x = warp_reduce(x);
  if (lane_idx == 0) partial_sums[warp_idx] = x;
  __syncthreads();

  if (warp_idx == 0) {
    x = (lane_idx < NUM_WARPS) ? partial_sums[lane_idx] : 0.0f;
    return warp_reduce(x);
  } else {
    return 0.0f;
  }
}

__global__ void sum_many_kernel(Tensors tensors, float *out) {
  const float *input = tensors.tensors[blockIdx.x];
  int size = tensors.sizes[blockIdx.x];

  float sum = 0;
  for (int i = threadIdx.x; i < size; i += THREAD_BLOCK_SIZE) {
    sum += abs(input[i]);
  }

  sum = sum_block(sum);
  if (threadIdx.x == 0) {
    out[blockIdx.x] = sum / float(size);
  }
}

void sum_many(float *out, const Tensors &tensors, int num_tensors) {
  sum_many_kernel<<<num_tensors, THREAD_BLOCK_SIZE>>>(tensors, out);
}
