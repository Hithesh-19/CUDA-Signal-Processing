# GPU-Accelerated Signal Processing Using CUDA

## Project Description

This project implements a GPU-accelerated moving average low-pass
filter using NVIDIA CUDA and C++.

The program processes 200 noisy signal files, each containing
5,000 samples, for a total of 1,000,000 samples.

The CUDA kernel processes signal samples in parallel on an
NVIDIA GPU. A CPU implementation is also included to verify
the correctness of the GPU results and compare execution times.

## Project Features

- CUDA-based parallel signal processing.
- Moving average low-pass filtering.
- Processing of multiple CSV signal files.
- CPU implementation for comparison.
- GPU and CPU execution time measurement.
- Maximum absolute error validation.
- CSV output files and performance report.
- Command-line input, output, and filter window options.

## Dataset

The dataset is generated using Python and NumPy.

- Number of signals: 200
- Samples per signal: 5,000
- Total samples: 1,000,000
- Signal type: 10 Hz sine wave with added random noise.

Generate the dataset using:

    python3 -m pip install numpy
    python3 generate_data.py

## Requirements

- NVIDIA CUDA Toolkit
- NVIDIA CUDA-compatible GPU
- C++17-compatible CUDA compiler
- Python 3
- NumPy

## Compilation

Compile the CUDA program:

    make

## Execution

Run the program:

    ./cuda_signal_processing --input dataset --output output --window 5

The window size must be a positive odd number.

## Performance Results

Test environment: NVIDIA L4 GPU.

| Metric | Result |
|---|---:|
| Signals processed | 200 |
| Total samples | 1,000,000 |
| CPU time | 3.45798 ms |
| GPU kernel time | 0.022368 ms |
| Maximum absolute error | 0 |

Note: GPU kernel time measures kernel execution only and excludes
host-to-device and device-to-host memory transfers. CPU and GPU
timings therefore do not represent identical end-to-end timing scopes.

Detailed results are saved in:

    results/performance.csv

## Output

The filtered signal files are saved in the output directory.

The program generates 200 filtered CSV files.

## Project Structure

    CUDA-Signal-Processing/
    |
    |-- src/
    |   |-- main.cu
    |
    |-- dataset/
    |-- output/
    |-- results/
    |   |-- performance.csv
    |
    |-- screenshots/
    |-- generate_data.py
    |-- Makefile
    |-- README.md

## Author

CUDA Signal Processing Project
