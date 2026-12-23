#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr) do { \
  cudaError_t rc = (expr); \
  if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(rc)); \
    return 1; \
  } \
} while (0)

__global__ void add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

int main() {
  constexpr int n = (1 << 22) + 3, block = 256;
  constexpr size_t bytes = n * sizeof(float);
  std::vector<float> h(n);
  float *a, *b, *c;
  CHECK(cudaMalloc(&a, bytes));
  CHECK(cudaMalloc(&b, bytes));
  CHECK(cudaMalloc(&c, bytes));
  for (int i=0; i<n; i++) h[i] = float(i);
  CHECK(cudaMemcpy(a, h.data(), bytes, cudaMemcpyHostToDevice));
  for (int i=0; i<n; i++) h[i] = 2;
  CHECK(cudaMemcpy(b, h.data(), bytes, cudaMemcpyHostToDevice));
  int resident;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, add, block, 0));
  std::printf("active blocks per SM (upper bound): %d\n", resident);
  for (int j=0; j<21; j++) {
    add<<<(n+block-1)/block,block>>>(a,b,c,n);
    CHECK(cudaGetLastError());
  }
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(h.data(), c, bytes, cudaMemcpyDeviceToHost));
  for (int i=0; i<n; i++) {
    if (h[i] != float(i+2)) {
      std::fprintf(stderr,"incorrect output at %d\n",i);
      return 2;
    }
  }
  CHECK(cudaFree(a));
  CHECK(cudaFree(b));
  CHECK(cudaFree(c));
  std::puts("PASS");
}
