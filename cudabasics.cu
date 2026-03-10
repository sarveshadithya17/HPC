#include <stdio.h>

__global__ void printThreadInfo()
{
    printf("Block ID: %d Thread ID: %d\n", blockIdx.x, threadIdx.x);
}

int main()
{
    int blocks = 3;
    int threads = 4;

    printThreadInfo<<<blocks, threads>>>();

    cudaDeviceSynchronize();

    return 0;
}