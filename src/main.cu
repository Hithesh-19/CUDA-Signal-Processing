#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) \
                  << std::endl; \
        return 1; \
    } \
} while (0)

// GPU moving average filter
__global__ void movingAverage(
    const float* input,
    float* output,
    int samplesPerSignal,
    int totalSignals,
    int windowSize
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSamples = samplesPerSignal * totalSignals;

    if (index >= totalSamples) return;

    int sampleIndex = index % samplesPerSignal;
    int signalStart = index - sampleIndex;

    int halfWindow = windowSize / 2;
    float sum = 0.0f;
    int count = 0;

    for (int j = -halfWindow; j <= halfWindow; j++) {
        int neighbor = sampleIndex + j;

        if (neighbor >= 0 && neighbor < samplesPerSignal) {
            sum += input[signalStart + neighbor];
            count++;
        }
    }

    output[index] = sum / count;
}

// CPU moving average filter for comparison
void cpuMovingAverage(
    const std::vector<float>& input,
    std::vector<float>& output,
    int samplesPerSignal,
    int totalSignals,
    int windowSize
) {
    int halfWindow = windowSize / 2;

    for (int s = 0; s < totalSignals; s++) {
        for (int i = 0; i < samplesPerSignal; i++) {
            float sum = 0.0f;
            int count = 0;

            for (int j = -halfWindow; j <= halfWindow; j++) {
                int neighbor = i + j;

                if (neighbor >= 0 && neighbor < samplesPerSignal) {
                    sum += input[s * samplesPerSignal + neighbor];
                    count++;
                }
            }

            output[s * samplesPerSignal + i] = sum / count;
        }
    }
}

bool readSignal(const fs::path& path, std::vector<float>& data) {
    std::ifstream file(path);
    if (!file) return false;

    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty()) {
            try {
                data.push_back(std::stof(line));
            } catch (...) {
                std::cerr << "Invalid data in " << path << std::endl;
                return false;
            }
        }
    }

    return !data.empty();
}

bool saveSignal(
    const fs::path& path,
    const float* data,
    int count
) {
    std::ofstream file(path);
    if (!file) return false;

    file << std::setprecision(8);

    for (int i = 0; i < count; i++) {
        file << data[i] << '\n';
    }

    return true;
}

int main(int argc, char* argv[]) {
    std::string inputDir = "dataset";
    std::string outputDir = "output";
    int windowSize = 5;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "--input" && i + 1 < argc)
            inputDir = argv[++i];
        else if (arg == "--output" && i + 1 < argc)
            outputDir = argv[++i];
        else if (arg == "--window" && i + 1 < argc)
            windowSize = std::stoi(argv[++i]);
        else {
            std::cerr << "Usage: " << argv[0]
                      << " [--input DIR] [--output DIR] [--window ODD]"
                      << std::endl;
            return 1;
        }
    }

    if (windowSize <= 0 || windowSize % 2 == 0) {
        std::cerr << "Window size must be a positive odd number."
                  << std::endl;
        return 1;
    }

    std::vector<fs::path> files;

    for (const auto& entry : fs::directory_iterator(inputDir)) {
        if (entry.is_regular_file() &&
            entry.path().extension() == ".csv") {
            files.push_back(entry.path());
        }
    }

    std::sort(files.begin(), files.end());

    if (files.empty()) {
        std::cerr << "No CSV files found in " << inputDir << std::endl;
        return 1;
    }

    std::vector<float> input;
    int samplesPerSignal = -1;

    for (const auto& file : files) {
        std::vector<float> signal;

        if (!readSignal(file, signal)) {
            std::cerr << "Could not read " << file << std::endl;
            return 1;
        }

        if (samplesPerSignal == -1)
            samplesPerSignal = static_cast<int>(signal.size());

        if (static_cast<int>(signal.size()) != samplesPerSignal) {
            std::cerr << "Signals have different sample counts."
                      << std::endl;
            return 1;
        }

        input.insert(input.end(), signal.begin(), signal.end());
    }

    int totalSignals = static_cast<int>(files.size());
    int totalSamples = static_cast<int>(input.size());

    std::cout << "Signals loaded: " << totalSignals << std::endl;
    std::cout << "Samples per signal: " << samplesPerSignal << std::endl;
    std::cout << "Total samples: " << totalSamples << std::endl;

    int device = 0;
    cudaDeviceProp properties;
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    CUDA_CHECK(cudaSetDevice(device));

    std::cout << "GPU: " << properties.name << std::endl;

    std::vector<float> cpuOutput(totalSamples);
    std::vector<float> gpuOutput(totalSamples);

    auto cpuStart = std::chrono::high_resolution_clock::now();

    cpuMovingAverage(
        input, cpuOutput, samplesPerSignal,
        totalSignals, windowSize
    );

    auto cpuEnd = std::chrono::high_resolution_clock::now();

    double cpuTime = std::chrono::duration<double, std::milli>(
        cpuEnd - cpuStart
    ).count();

    float *d_input = nullptr, *d_output = nullptr;

    size_t bytes = totalSamples * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_input, bytes));
    CUDA_CHECK(cudaMalloc(&d_output, bytes));

    CUDA_CHECK(cudaMemcpy(
        d_input, input.data(), bytes, cudaMemcpyHostToDevice
    ));

    int threads = 256;
    int blocks = (totalSamples + threads - 1) / threads;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    movingAverage<<<blocks, threads>>>(
        d_input, d_output, samplesPerSignal,
        totalSignals, windowSize
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float gpuTime = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpuTime, start, stop));

    CUDA_CHECK(cudaMemcpy(
        gpuOutput.data(), d_output, bytes, cudaMemcpyDeviceToHost
    ));

    float maxError = 0.0f;

    for (int i = 0; i < totalSamples; i++) {
        maxError = std::max(
            maxError, std::fabs(cpuOutput[i] - gpuOutput[i])
        );
    }

    fs::create_directories(outputDir);
    fs::create_directories("results");

    int offset = 0;

    for (const auto& file : files) {
        fs::path outputPath =
            fs::path(outputDir) / file.filename();

        if (!saveSignal(
            outputPath, gpuOutput.data() + offset,
            samplesPerSignal
        )) {
            std::cerr << "Could not write " << outputPath << std::endl;
            return 1;
        }

        offset += samplesPerSignal;
    }

    std::ofstream report("results/performance.csv");
    report << "Metric,Value\n";
    report << "Signals," << totalSignals << "\n";
    report << "Samples per signal," << samplesPerSignal << "\n";
    report << "Total samples," << totalSamples << "\n";
    report << "Window size," << windowSize << "\n";
    report << "CPU time (ms)," << cpuTime << "\n";
    report << "GPU kernel time (ms)," << gpuTime << "\n";
    report << "Maximum absolute error," << maxError << "\n";

    std::cout << "\nProcessing completed successfully!" << std::endl;
    std::cout << "CPU time: " << cpuTime << " ms" << std::endl;
    std::cout << "GPU kernel time: " << gpuTime << " ms" << std::endl;
    std::cout << "Maximum CPU/GPU error: " << maxError << std::endl;
    std::cout << "Filtered files saved in: " << outputDir << std::endl;
    std::cout << "Performance report: results/performance.csv"
              << std::endl;

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    return 0;
}
