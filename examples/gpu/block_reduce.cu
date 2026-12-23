#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

__device__ float warp_sum(float v) {
    unsigned lane = threadIdx.x % 32;
    for (unsigned d = 16; d; d /= 2) {
        float peer = __shfl_down_sync(0xffffffffu, v, d);
        if (lane < d) v += peer;
    }
    return v;
}

__global__ void sum_pass(const float* x, float* out, int n) {
    __shared__ float sums[8];
    unsigned t = threadIdx.x, lane = t % 32, warp = t / 32;
    int i = blockIdx.x * blockDim.x + t;
    float v = warp_sum(i < n ? x[i] : 0.0f);
    if (lane == 0) sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float total = warp_sum(lane < 8 ? sums[lane] : 0.0f);
        if (lane == 0) out[blockIdx.x] = total;
    }
}

int main() {
    constexpr int n = 1003, blocks = (n + 255) / 256;
    static_assert(blocks <= 256, "need another pass");
    float host[n], result, *input, *partial;
    for (int i = 0; i < n; ++i) host[i] = i + 1;
    check(cudaMalloc(&input, sizeof(host)));
    check(cudaMalloc(&partial, blocks * sizeof(float)));
    check(cudaMemcpy(input, host, sizeof(host), cudaMemcpyHostToDevice));
    sum_pass<<<blocks, 256>>>(input, partial, n);
    check(cudaGetLastError());
    sum_pass<<<1, 256>>>(partial, input, blocks);
    check(cudaGetLastError());
    check(cudaMemcpy(&result, input, sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaFree(partial));
    check(cudaFree(input));
    std::printf("sum = %.0f\n", result);
    return result == 503506.0f ? 0 : 1;
}
