#include <torch/extension.h>
#include <ATen/ATen.h>
#include "sum_many.h"
#include <vector>

template <typename T> inline uint8_t *get_tensor_bytes(const at::Tensor &tensor) {
  return reinterpret_cast<uint8_t *>(tensor.data_ptr<T>());
}

at::Tensor sum_many_torch(std::vector<at::Tensor> tensors) {
  if (tensors.empty())
    return at::Tensor();
  at::Tensor out =
      tensors[0].new_empty({static_cast<int64_t>(tensors.size())}, at::kFloat);

  Tensors input_tensors = {};
  size_t num_tensors = tensors.size();
  for (int i = 0; i < num_tensors; ++i) {
    const at::Tensor &tensor = tensors[i];
    input_tensors.tensors[i] = tensor.data_ptr<float>();
    input_tensors.sizes[i] = tensor.numel();
  }
  sum_many(out.data_ptr<float>(), input_tensors, num_tensors);

  return out;
}

PYBIND11_MODULE(sum_many, m) {
  m.def("sum_many", &sum_many_torch, "Sum many tensors");
}
