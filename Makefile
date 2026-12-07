.RECIPEPREFIX = >
NVCC = nvcc
TARGET = cuda_signal_processing
SOURCE = src/main.cu

all:
>$(NVCC) -O2 -std=c++17 $(SOURCE) -o $(TARGET)

clean:
>rm -f $(TARGET)
