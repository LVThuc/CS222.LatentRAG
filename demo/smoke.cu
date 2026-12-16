// Three normalized document vectors, one query. No checkpoint required.
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#define CHECK(expr) do { cudaError_t err=(expr); if(err!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(err));return 1;} } while(0)
__global__ void score(const float *docs, const float *query, float *scores) {
    int i = threadIdx.x;
    scores[i] = docs[2*i]*query[0] + docs[2*i+1]*query[1];
}
int main() {
    float inputs[] = {1,0, 0,1, 0.6f,0.8f, 0.6f,0.8f};
    float *data, result[3];
    CHECK(cudaMalloc(&data, sizeof(inputs)+sizeof(result)));
    CHECK(cudaMemcpy(data,inputs,sizeof(inputs),cudaMemcpyHostToDevice));
    score<<<1,3>>>(data,data+6,data+8);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(result,data+8,sizeof(result),cudaMemcpyDeviceToHost));
    CHECK(cudaFree(data));
    printf("CUDA scores: %.3f %.3f %.3f\n",result[0],result[1],result[2]);
    for(int i=0;i<3;i++)
        if(!(fabsf(result[i] - (i==2?1.f:inputs[6+i])) < 1e-5f)) return 1;
}
