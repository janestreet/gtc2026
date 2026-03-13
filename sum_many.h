struct Tensors {
  static constexpr int MAX_NUM_TENSORS = 1926;
  const float *tensors[MAX_NUM_TENSORS];
  int sizes[MAX_NUM_TENSORS];
};

void sum_many(float* out, const Tensors &args, int num_tensors);
