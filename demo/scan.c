#include <immintrin.h>
#include <math.h>
#include <stdint.h>

// The published FP16 document vectors are unnormalized. Accumulate in FP32.
static inline float cosine(const uint16_t *docs, const float *q) {
    __m256 dot=_mm256_setzero_ps(), norm=dot;
    for(int j=0;j<1024;j+=8){
        __m256 d=_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(docs+j)));
        dot=_mm256_fmadd_ps(d,_mm256_loadu_ps(q+j),dot);
        norm=_mm256_fmadd_ps(d,d,norm);
    }
    float a=0,b=0;
    for(int j=0;j<8;j++){ a+=dot[j]; b+=norm[j]; }
    return b>0 ? a/sqrtf(b) : -INFINITY;
}

void scan(const uint16_t *docs, int rows, const float *q, float *out, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<rows;i++) out[i]=cosine(docs+1024LL*i,q);
}

void scan_ids(const uint16_t **shards, int stride, const int32_t *ids, int n,
              const float *q, float *out, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++) {
        int id=ids[i];
        out[i]=cosine(shards[id/stride]+1024LL*(id%stride),q);
    }
}
