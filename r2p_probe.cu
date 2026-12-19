#include "r2p_load4.cuh"
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { \
    cudaError_t e=(x); \
    if(e!=cudaSuccess) { \
        fprintf(stderr,"%s\n",cudaGetErrorString(e)); \
        exit(1); \
    } \
} while(0)

__global__ void probe(
    const uint2* in,
    uint2* out,
    const unsigned* masks
) {
    int t=threadIdx.x;

    uint2 d[4];

    void const* ptr[4];

    #pragma unroll
    for(int i=0;i<4;++i) {
        d[i]=make_uint2(0x12345678,0x87654321);
        ptr[i]=in+i;
    }

    r2p_load4(d,ptr,masks[t]);

    #pragma unroll
    for(int i=0;i<4;++i)
        out[t*4+i]=d[i];
}

int main() {
    uint2 *in,*out;
    unsigned* masks;

    CHECK(cudaMallocManaged(&in,4*sizeof(uint2)));
    CHECK(cudaMallocManaged(&out,64*sizeof(uint2)));
    CHECK(cudaMallocManaged(&masks,16*sizeof(unsigned)));

    for(int i=0;i<4;++i)
        in[i]=make_uint2(100+i,200+i);

    for(unsigned i=0;i<16;++i)
        masks[i]=0xa5a5a5f0u|i;

    probe<<<1,16>>>(in,out,masks);
    CHECK(cudaDeviceSynchronize());

    for(int t=0;t<16;++t)
    for(int i=0;i<4;++i) {

        uint2 expected=(t&(1u<<i))
            ? in[i]
            : make_uint2(0x12345678,0x87654321);

        uint2 actual=out[t*4+i];

        if(actual.x!=expected.x ||
           actual.y!=expected.y) {

            printf("FAIL mask=%d bit=%d\n",t,i);
            return 2;
        }
    }

    puts("All 16 predicate masks: PASS");

    CHECK(cudaFree(in));
    CHECK(cudaFree(out));
    CHECK(cudaFree(masks));
}
