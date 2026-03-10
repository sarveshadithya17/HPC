#include <iostream>
#include <chrono>

using namespace std;

__global__ void matMulKernel(int *A, int *B, int *C, int N)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if(row < N && col < N)
    {
        int sum = 0;

        for(int k=0;k<N;k++)
            sum += A[row*N+k] * B[k*N+col];

        C[row*N + col] = sum;
    }
}

void cpuMatMul(int *A,int *B,int *C,int N)
{
    for(int i=0;i<N;i++)
    {
        for(int j=0;j<N;j++)
        {
            int sum=0;

            for(int k=0;k<N;k++)
                sum += A[i*N+k] * B[k*N+j];

            C[i*N+j]=sum;
        }
    }
}

int main()
{
    int N = 1024;

    int size = N*N*sizeof(int);

    int *A = new int[N*N];
    int *B = new int[N*N];
    int *C_cpu = new int[N*N];
    int *C_gpu = new int[N*N];

    for(int i=0;i<N*N;i++)
    {
        A[i] = 1;
        B[i] = 2;
    }

    auto start = chrono::high_resolution_clock::now();

    cpuMatMul(A,B,C_cpu,N);

    auto end = chrono::high_resolution_clock::now();

    chrono::duration<double> cpu_time = end-start;

    cout<<"CPU Matrix Time: "<<cpu_time.count()<<" s"<<endl;

    int *d_A,*d_B,*d_C;

    cudaMalloc(&d_A,size);
    cudaMalloc(&d_B,size);
    cudaMalloc(&d_C,size);

    cudaMemcpy(d_A,A,size,cudaMemcpyHostToDevice);
    cudaMemcpy(d_B,B,size,cudaMemcpyHostToDevice);

    dim3 threads(16,16);
    dim3 blocks((N+15)/16,(N+15)/16);

    start = chrono::high_resolution_clock::now();

    matMulKernel<<<blocks,threads>>>(d_A,d_B,d_C,N);

    cudaDeviceSynchronize();

    end = chrono::high_resolution_clock::now();

    chrono::duration<double> gpu_time = end-start;

    cout<<"GPU Matrix Time: "<<gpu_time.count()<<" s"<<endl;

    cudaMemcpy(C_gpu,d_C,size,cudaMemcpyDeviceToHost);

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