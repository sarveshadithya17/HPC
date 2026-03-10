#include <iostream>
#include <chrono>

using namespace std;

__global__ void vectorAdd(int *A, int *B, int *C, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if(i < N)
        C[i] = A[i] + B[i];
}

int main()
{
    int N = 1 << 24;

    int *A = new int[N];
    int *B = new int[N];
    int *C_cpu = new int[N];
    int *C_gpu = new int[N];

    for(int i=0;i<N;i++)
    {
        A[i] = 1;
        B[i] = 2;
    }

    // CPU execution
    auto start = chrono::high_resolution_clock::now();

    for(int i=0;i<N;i++)
        C_cpu[i] = A[i] + B[i];

    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> cpu_time = end - start;

    cout<<"CPU Time: "<<cpu_time.count()<<" seconds"<<endl;

    // GPU memory
    int *d_A,*d_B,*d_C;

    cudaMalloc(&d_A, N*sizeof(int));
    cudaMalloc(&d_B, N*sizeof(int));
    cudaMalloc(&d_C, N*sizeof(int));

    cudaMemcpy(d_A,A,N*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(d_B,B,N*sizeof(int),cudaMemcpyHostToDevice);

    start = chrono::high_resolution_clock::now();

    vectorAdd<<<(N+255)/256,256>>>(d_A,d_B,d_C,N);

    cudaDeviceSynchronize();

    end = chrono::high_resolution_clock::now();
    chrono::duration<double> gpu_time = end - start;

    cout<<"GPU Time: "<<gpu_time.count()<<" seconds"<<endl;

    cudaMemcpy(C_gpu,d_C,N*sizeof(int),cudaMemcpyDeviceToHost);
    cout<<"Speed-up [CPU/GPU] = "<<cpu_time/gpu_time<<"x"<<endl;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    delete[] A;
    delete[] B;
    delete[] C_cpu;
    delete[] C_gpu;

    return 0;
}