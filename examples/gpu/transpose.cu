// nvcc -O3 -lineinfo examples/gpu/transpose.cu -o transpose
// ./transpose [height width]   (defaults to 1000 rows and 1024 columns)
#include <cuda_runtime.h>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <vector>

using std::size_t;
constexpr unsigned tile = 32, block_rows = 8;
constexpr int warmups = 5, repeats = 50;

#define CHECK(expr) do {                                                  \
    cudaError_t status = (expr);                                          \
    if (status != cudaSuccess) {                                          \
        std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__,       \
                     #expr, cudaGetErrorString(status));                  \
        std::exit(EXIT_FAILURE);                                          \
    }                                                                     \
} while (0)

extern "C" __global__ void transpose_naive(
    const float* src, float* dst, size_t height, size_t width) {
    const size_t col = size_t(blockIdx.x) * tile + threadIdx.x;
    const size_t row = size_t(blockIdx.y) * tile + threadIdx.y;
    for (unsigned j = 0; j < tile; j += block_rows) {
        if (row + j < height && col < width)
            dst[col * height + row + j] = src[(row + j) * width + col];
    }
}

template <unsigned stride>
__device__ __forceinline__ void transpose_block(
    const float* src, float* dst, size_t height, size_t width,
    float (&shared)[tile][stride]) {
    const unsigned x = threadIdx.x, y = threadIdx.y;
    const size_t col0 = size_t(blockIdx.x) * tile;
    const size_t row0 = size_t(blockIdx.y) * tile;
    for (unsigned j = 0; j < tile; j += block_rows) {
        if (row0 + y + j < height && col0 + x < width)
            shared[y + j][x] = src[(row0 + y + j) * width + col0 + x];
    }
    __syncthreads();
    // A valid output (r, c) reads exactly the slot loaded for input (c, r).
    for (unsigned j = 0; j < tile; j += block_rows) {
        if (col0 + y + j < width && row0 + x < height)
            dst[(col0 + y + j) * height + row0 + x] = shared[x][y + j];
    }
}

extern "C" __global__ void transpose_tile32(
    const float* src, float* dst, size_t height, size_t width) {
    __shared__ float shared[tile][tile];
    transpose_block(src, dst, height, width, shared);
}

extern "C" __global__ void transpose_tile33(
    const float* src, float* dst, size_t height, size_t width) {
    __shared__ float shared[tile][tile + 1];
    transpose_block(src, dst, height, width, shared);
}

static bool positive_size(const char* s, size_t& value) {
    for (const char* p = s; *p; ++p)
        if (*p < '0' || *p > '9') return false;
    errno = 0;
    const auto n = std::strtoull(s, nullptr, 10);
    if (errno || !n || n > std::numeric_limits<size_t>::max()) return false;
    value = static_cast<size_t>(n);
    return true;
}

int main(int argc, char** argv) try {
    size_t height = 1000, width = 1024;
    if ((argc != 1 && argc != 3) ||
        (argc == 3 && (!positive_size(argv[1], height) ||
                       !positive_size(argv[2], width)))) {
        std::fprintf(stderr, "Usage: %s [positive_height positive_width]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (height > std::numeric_limits<size_t>::max() / sizeof(float) / width) {
        std::fprintf(stderr, "Matrix byte count overflows size_t\n");
        return EXIT_FAILURE;
    }
    const size_t count = height * width, bytes = count * sizeof(float);
    const size_t gx = (width - 1) / tile + 1, gy = (height - 1) / tile + 1;
    int device;
    cudaDeviceProp prop{};
    CHECK(cudaGetDevice(&device));
    CHECK(cudaGetDeviceProperties(&prop, device));
    if (gx > size_t(prop.maxGridSize[0]) || gy > size_t(prop.maxGridSize[1])) {
        std::fprintf(stderr, "Grid exceeds device limits\n");
        return EXIT_FAILURE;
    }
    const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy));
    const dim3 block(tile, block_rows);
    std::printf("GPU=%s height=%zu width=%zu warmups=%d repeats=%d\n",
                prop.name, height, width, warmups, repeats);

    float *src, *dst;
    CHECK(cudaMalloc(&src, bytes));
    CHECK(cudaMalloc(&dst, bytes));
    std::vector<float> input(count), output(count);
    // Exactly representable integers, distinct for the default problem size.
    for (size_t i = 0; i < count; ++i)
        input[i] = float((i * 2654435761u + (i >> 24)) & 0xffffffu);
    CHECK(cudaMemcpy(src, input.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t begin, end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    const char* names[] = {"transpose_naive", "transpose_tile32", "transpose_tile33"};
    for (int variant = 0; variant < 3; ++variant) {
        auto launch = [&]() {
            if (variant == 0)
                transpose_naive<<<grid, block>>>(src, dst, height, width);
            else if (variant == 1)
                transpose_tile32<<<grid, block>>>(src, dst, height, width);
            else
                transpose_tile33<<<grid, block>>>(src, dst, height, width);
            CHECK(cudaGetLastError());
        };
        for (int i = 0; i < warmups; ++i) launch();
        CHECK(cudaDeviceSynchronize());
        // Poison every output with a NaN so unmodified cells fail the check.
        CHECK(cudaMemset(dst, 0xff, bytes));
        CHECK(cudaEventRecord(begin));
        for (int i = 0; i < repeats; ++i) launch();
        CHECK(cudaEventRecord(end));
        CHECK(cudaEventSynchronize(end));
        float elapsed_ms;
        CHECK(cudaEventElapsedTime(&elapsed_ms, begin, end));
        CHECK(cudaMemcpy(output.data(), dst, bytes, cudaMemcpyDeviceToHost));
        for (size_t r = 0; r < height; ++r) {
            for (size_t c = 0; c < width; ++c) {
                const float expected = input[r * width + c];
                const float actual = output[c * height + r];
                if (actual != expected) {
                    std::fprintf(stderr, "%s FAIL at output[%zu,%zu]: got %g, expected %g\n",
                                 names[variant], c, r, actual, expected);
                    return EXIT_FAILURE;
                }
            }
        }
        if (!(elapsed_ms > 0)) {
            std::fprintf(stderr, "Invalid CUDA event interval\n");
            return EXIT_FAILURE;
        }
        const double ms = double(elapsed_ms) / repeats;
        const double gbps = 2.0 * bytes / (ms * 1e6);
        std::printf("%s PASS  %.6f ms  %.3f effective GB/s\n", names[variant], ms, gbps);
    }
    CHECK(cudaEventDestroy(end));
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaFree(dst));
    CHECK(cudaFree(src));
    return EXIT_SUCCESS;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Host error: %s\n", e.what());
    return EXIT_FAILURE;
}
