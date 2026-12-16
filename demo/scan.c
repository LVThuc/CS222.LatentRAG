#include <immintrin.h>
#include <math.h>
#include <stdint.h>

// The published FP16 document vectors are unnormalized. Accumulate in FP32.
void scan(const uint16_t *docs, int rows, const float *q, float *out, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<rows;i++) {
        __m256 dot=_mm256_setzero_ps(), norm=dot;
        for(int j=0;j<1024;j+=8){
            __m256 d=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(docs+1024LL*i+j)));
            dot=_mm256_fmadd_ps(d,_mm256_loadu_ps(q+j),dot);
            norm=_mm256_fmadd_ps(d,d,norm);
        }
        float a=0,b=0;
        for(int j=0;j<8;j++){ a+=dot[j]; b+=norm[j]; }
        out[i]=b>0 ? a/sqrtf(b) : -INFINITY;
    }
}
