#include <stdio.h>
#include <stdlib.h>

#define N 256         
#define ITER 1000      

__global__ void heat_step(double *oldM, double *newM) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > 0 && i < N-1 && j > 0 && j < N-1) {
        int idx = i * N + j;

        newM[idx] = 0.25 * (
            oldM[(i-1) * N + j] +
            oldM[(i+1) * N + j] +
            oldM[i * N + (j-1)] +
            oldM[i * N + (j+1)]
        );
    }
}

int main() {
    double *h_old, *h_result;
    double *d_old, *d_new;

    size_t size = N * N * sizeof(double);

    h_old = (double*)malloc(size);
    h_result = (double*)malloc(size);

    for (int i = 0; i < N * N; i++)
        h_old[i] = 0.0;

    h_old[(N/2) * N + (N/2)] = 100.0;

    cudaMalloc(&d_old, size);
    cudaMalloc(&d_new, size);

    cudaMemcpy(d_old, h_old, size, cudaMemcpyHostToDevice);

    dim3 threads(16, 16);
    dim3 blocks(N / threads.x, N / threads.y);

    for (int k = 0; k < ITER; k++) {
        heat_step<<<blocks, threads>>>(d_old, d_new);
        double *tmp = d_old;
        d_old = d_new;
        d_new = tmp;
    }
    cudaMemcpy(h_result, d_old, size, cudaMemcpyDeviceToHost);
    printf("Heat diffusion result (section of matrix):\n");
    for (int i = 120; i < 136; i++) {
        for (int j = 120; j < 136; j++)
            printf("%6.2f ", h_result[i * N + j]);
        printf("\n");
    }
    cudaFree(d_old);
    cudaFree(d_new);
    free(h_old);
    free(h_result);

    return 0;
}
