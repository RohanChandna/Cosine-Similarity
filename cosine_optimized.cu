#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <random>
#include <fstream>
#include <iomanip>

// CUDA headers
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// Error checking macro for CUDA calls
#define CUDA_CHECK(call) {                                    \
    cudaError_t error = call;                                 \
    if (error != cudaSuccess) {                               \
        fprintf(stderr, "CUDA Error at %s:%d: %s\n",          \
                __FILE__, __LINE__, cudaGetErrorString(error)); \
        exit(1);                                              \
    }                                                         \
}

// CPU implementation of cosine similarity for comparison
float cosine_similarity_cpu(const std::vector<float>& a, const std::vector<float>& b) {
    float dot_product = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;
    
    for (size_t i = 0; i < a.size(); i++) {
        dot_product += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    
    norm_a = sqrtf(norm_a);
    norm_b = sqrtf(norm_b);
    
    if (norm_a == 0.0f || norm_b == 0.0f) {
        return 0.0f;
    }
    
    return dot_product / (norm_a * norm_b);
}

// CUDA kernel for dot product (optimized with shared memory)
__global__ void dot_product_kernel(const float* a, const float* b, float* partial_dots, int n) {
    extern __shared__ float shared_mem[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Initialize shared memory
    shared_mem[tid] = 0.0f;
    
    if (idx < n) {
        shared_mem[tid] = a[idx] * b[idx];
    }
    
    __syncthreads();
    
    // Reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_mem[tid] += shared_mem[tid + stride];
        }
        __syncthreads();
    }
    
    // Write block result to global memory
    if (tid == 0) {
        partial_dots[blockIdx.x] = shared_mem[0];
    }
}

// CUDA kernel for vector norm (optimized)
__global__ void norm_kernel(const float* vec, float* partial_norms, int n) {
    extern __shared__ float shared_mem[];
    
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Initialize shared memory
    shared_mem[tid] = 0.0f;
    
    if (idx < n) {
        shared_mem[tid] = vec[idx] * vec[idx];
    }
    
    __syncthreads();
    
    // Reduction in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_mem[tid] += shared_mem[tid + stride];
        }
        __syncthreads();
    }
    
    // Write block result to global memory
    if (tid == 0) {
        partial_norms[blockIdx.x] = shared_mem[0];
    }
}

// GPU implementation of cosine similarity
float cosine_similarity_gpu(const float* a, const float* b, int n) {
    float *d_a, *d_b, *d_partial_dots, *d_partial_norm_a, *d_partial_norm_b;
    float *partial_dots, *partial_norm_a, *partial_norm_b;
    
    // Allocate device memory
    CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float)));
    
    // Copy data to device
    CUDA_CHECK(cudaMemcpy(d_a, a, n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b, n * sizeof(float), cudaMemcpyHostToDevice));
    
    // Set up kernel configuration
    int block_size = 256;
    int grid_size = (n + block_size - 1) / block_size;
    
    // Allocate memory for partial results
    CUDA_CHECK(cudaMalloc(&d_partial_dots, grid_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial_norm_a, grid_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial_norm_b, grid_size * sizeof(float)));
    
    partial_dots = new float[grid_size];
    partial_norm_a = new float[grid_size];
    partial_norm_b = new float[grid_size];
    
    // Launch kernels
    size_t shared_mem_size = block_size * sizeof(float);
    
    // Calculate dot product
    dot_product_kernel<<<grid_size, block_size, shared_mem_size>>>(d_a, d_b, d_partial_dots, n);
    CUDA_CHECK(cudaGetLastError());
    
    // Calculate norms
    norm_kernel<<<grid_size, block_size, shared_mem_size>>>(d_a, d_partial_norm_a, n);
    CUDA_CHECK(cudaGetLastError());
    
    norm_kernel<<<grid_size, block_size, shared_mem_size>>>(d_b, d_partial_norm_b, n);
    CUDA_CHECK(cudaGetLastError());
    
    CUDA_CHECK(cudaDeviceSynchronize());
    
    // Copy results back to host
    CUDA_CHECK(cudaMemcpy(partial_dots, d_partial_dots, grid_size * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(partial_norm_a, d_partial_norm_a, grid_size * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(partial_norm_b, d_partial_norm_b, grid_size * sizeof(float), cudaMemcpyDeviceToHost));
    
    // Final reduction on CPU
    float dot_product = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;
    
    for (int i = 0; i < grid_size; i++) {
        dot_product += partial_dots[i];
        norm_a += partial_norm_a[i];
        norm_b += partial_norm_b[i];
    }
    
    norm_a = sqrtf(norm_a);
    norm_b = sqrtf(norm_b);
    
    // Clean up
    delete[] partial_dots;
    delete[] partial_norm_a;
    delete[] partial_norm_b;
    
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_partial_dots));
    CUDA_CHECK(cudaFree(d_partial_norm_a));
    CUDA_CHECK(cudaFree(d_partial_norm_b));
    
    if (norm_a == 0.0f || norm_b == 0.0f) {
        return 0.0f;
    }
    
    return dot_product / (norm_a * norm_b);
}

// Test function
void test_cosine_similarity() {
    std::cout << "========================================\n";
    std::cout << "TESTING COSINE SIMILARITY\n";
    std::cout << "========================================\n";
    
    // Test cases
    std::vector<std::pair<std::vector<float>, std::vector<float>>> test_cases = {
        {{1.0f, 2.0f, 3.0f}, {1.0f, 2.0f, 3.0f}},      // Same vectors
        {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}},      // Orthogonal
        {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}},      // Different
        {{0.0f, 0.0f, 0.0f}, {1.0f, 2.0f, 3.0f}},      // Zero vector
        {{-1.0f, -2.0f, -3.0f}, {1.0f, 2.0f, 3.0f}},   // Opposite
    };
    
    for (size_t i = 0; i < test_cases.size(); i++) {
        const auto& vec1 = test_cases[i].first;
        const auto& vec2 = test_cases[i].second;
        
        float cpu_result = cosine_similarity_cpu(vec1, vec2);
        float gpu_result = cosine_similarity_gpu(vec1.data(), vec2.data(), vec1.size());
        
        std::cout << "\nTest Case " << i + 1 << ":\n";
        std::cout << "Vector A: ";
        for (float val : vec1) std::cout << val << " ";
        std::cout << "\nVector B: ";
        for (float val : vec2) std::cout << val << " ";
        std::cout << "\n";
        
        std::cout << "CPU Cosine Similarity: " << std::fixed << std::setprecision(6) << cpu_result << "\n";
        std::cout << "GPU Cosine Similarity: " << std::fixed << std::setprecision(6) << gpu_result << "\n";
        
        float diff = fabs(cpu_result - gpu_result);
        if (diff < 1e-5) {
            std::cout << "✓ Results match!\n";
        } else {
            std::cout << "✗ Results differ by: " << diff << "\n";
        }
    }
}

// Benchmark function
void benchmark_cosine_similarity(int vector_size, int iterations) {
    std::cout << "\n========================================\n";
    std::cout << "BENCHMARKING\n";
    std::cout << "========================================\n";
    std::cout << "Vector size: " << vector_size << "\n";
    std::cout << "Iterations: " << iterations << "\n";
    
    // Generate random vectors
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    
    std::vector<float> vec1(vector_size);
    std::vector<float> vec2(vector_size);
    
    for (int i = 0; i < vector_size; i++) {
        vec1[i] = dist(gen);
        vec2[i] = dist(gen);
    }
    
    // Warm-up GPU
    cosine_similarity_gpu(vec1.data(), vec2.data(), vector_size);
    
    // Time CPU
    auto start_cpu = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; i++) {
        cosine_similarity_cpu(vec1, vec2);
    }
    auto end_cpu = std::chrono::high_resolution_clock::now();
    auto cpu_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_cpu - start_cpu).count();
    float cpu_avg_time = cpu_time / (float)iterations;
    
    // Time GPU
    auto start_gpu = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; i++) {
        cosine_similarity_gpu(vec1.data(), vec2.data(), vector_size);
    }
    auto end_gpu = std::chrono::high_resolution_clock::now();
    auto gpu_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_gpu - start_gpu).count();
    float gpu_avg_time = gpu_time / (float)iterations;
    
    // Calculate speedup
    float speedup = cpu_avg_time / gpu_avg_time;
    
    // Get device info
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    std::cout << "\nResults:\n";
    std::cout << "CPU Time (average): " << cpu_avg_time << " ms\n";
    std::cout << "GPU Time (average): " << gpu_avg_time << " ms\n";
    std::cout << "Speedup: " << std::fixed << std::setprecision(2) << speedup << "x\n";
    std::cout << "\nGPU Device: " << prop.name << "\n";
    std::cout << "Compute Capability: " << prop.major << "." << prop.minor << "\n";
    std::cout << "GPU Memory: " << prop.totalGlobalMem / (1024 * 1024) << " MB\n";
    
    // Write timing data to file
    std::ofstream time_file("output_times.txt");
    if (time_file.is_open()) {
        time_file << cpu_avg_time << " " << gpu_avg_time;
        time_file.close();
    }
}

// Angle calculation
void calculate_angles() {
    std::cout << "\n========================================\n";
    std::cout << "ANGLE CALCULATION FROM COSINE SIMILARITY\n";
    std::cout << "========================================\n";
    
    // Test vectors
    std::vector<float> vec1 = {3.0f, 4.0f, 5.0f};
    std::vector<float> vec2 = {1.0f, 2.0f, 3.0f};
    
    float cos_sim = cosine_similarity_gpu(vec1.data(), vec2.data(), vec1.size());
    float angle_rad = acosf(cos_sim);
    float angle_deg = angle_rad * 180.0f / M_PI;
    
    std::cout << "Vector A: [3.0, 4.0, 5.0]\n";
    std::cout << "Vector B: [1.0, 2.0, 3.0]\n";
    std::cout << "Cosine Similarity: " << std::fixed << std::setprecision(6) << cos_sim << "\n";
    std::cout << "Angle between vectors: " << std::fixed << std::setprecision(2) << angle_deg << " degrees\n";
    
    // Write to output file
    std::ofstream output_file("output.txt");
    if (output_file.is_open()) {
        output_file << "Cosine Similarity: " << cos_sim << "\n";
        output_file << "Angle (degrees): " << angle_deg << "\n";
        output_file.close();
    }
}

int main() {
    std::cout << "========================================\n";
    std::cout << "CUDA COSINE SIMILARITY OPTIMIZATION\n";
    std::cout << "Authors: Rohan Chandna\n";
    std::cout << "========================================\n\n";
    
    // Run tests
    test_cosine_similarity();
    
    // Calculate angles
    calculate_angles();
    
    // Run benchmark with large vectors
    benchmark_cosine_similarity(1000000, 100);
    
    std::cout << "\n========================================\n";
    std::cout << "EXECUTION COMPLETE\n";
    std::cout << "========================================\n";
    
    return 0;
}