// GGUF CPU decoder. Input shape and packed byte lengths are checked in Python.
// No writes to the model. Each OpenMP worker owns a separate output row.
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <omp.h>

using Byte = uint8_t;
static inline float fp16(const Byte *p) {
    uint16_t bits;
    std::memcpy(&bits, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}

static inline __m256 integers(const Byte *p) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)p)));
}

static inline __m256i bytes8(const Byte *p) {
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p));
}

static inline __m256i extract(__m256i x, int shift, int mask) {
    return _mm256_and_si256(_mm256_srl_epi32(x,_mm_cvtsi32_si128(shift)),_mm256_set1_epi32(mask));
}

static inline __m256i high_bits(Byte b) {
    auto lanes = _mm256_setr_epi32(0,1,2,3,4,5,6,7);
    return _mm256_slli_epi32(_mm256_and_si256(
        _mm256_srlv_epi32(_mm256_set1_epi32(b),lanes),_mm256_set1_epi32(1)),4);
}

static inline float reduce(__m256 sum) {
    auto v = _mm_add_ps(_mm256_castps256_ps128(sum),_mm256_extractf128_ps(sum,1));
    v = _mm_hadd_ps(v,v);
    return _mm_cvtss_f32(_mm_hadd_ps(v,v));
}

static float project_row(const Byte *b, const float *x, int width, int type, int block, int stride) {
    auto acc = _mm256_setzero_ps();
    for (int j=0; j<width; j+=block,b+=stride,x+=block) {
        const float d=fp16(b+(type==14 ? 208 : 0));
        if (type==8) {
            for(int k=0;k<32;k+=8) {
                auto w = _mm256_mul_ps(_mm256_set1_ps(d), integers(b+2+k));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x+k),w,acc);
            }
        } else if (type==2 || type==6 || type==7) {
            const int zero = type==2 ? 8 : (type==6 ? 16 : 0);
            const float bias = type==7 ? fp16(b+2) : 0;
            for(int k=0;k<32;k+=8) {
                auto q = extract(bytes8(b+stride-16+k%16), k/16*4, 15);
                if(type!=2) q = _mm256_or_si256(q,high_bits(b[stride-20+k/8]));
                auto v = _mm256_cvtepi32_ps(_mm256_sub_epi32(q,_mm256_set1_epi32(zero)));
                auto w = _mm256_fmadd_ps(v,_mm256_set1_ps(d),_mm256_set1_ps(bias));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x+k),w,acc);
            }
        } else if (type==14) {
            for(int k=0;k<256;k+=8) {
                const int group=k/128, lane=k%128/32;
                auto lo = extract(bytes8(b+64*group+k%64),lane/2*4,15);
                auto hi = extract(bytes8(b+128+group*32+k%32),2*lane,3);
                auto q = _mm256_or_si256(lo,_mm256_slli_epi32(hi,4));
                auto v = _mm256_cvtepi32_ps(_mm256_sub_epi32(q,_mm256_set1_epi32(32)));
                auto w = _mm256_mul_ps(v,_mm256_set1_ps(d*int8_t(b[192+k/16])));
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(x+k),w,acc);
            }
        } else {
            const float dm=fp16(b+2);
            for(int g=0;g<8;g++) {
                const int i=g%4;
                int scale = g<4 ? b[4+i]&63 : (b[12+i]&15)|((b[4+i]>>6)<<4);
                int bias = g<4 ? b[8+i]&63 : (b[12+i]>>4)|((b[8+i]>>6)<<4);
                for(int k=0;k<32;k+=8) {
                    auto q = extract(bytes8(b+stride-128+32*(g/2)+k),4*(g%2),15);
                    if (type==13) {
                        auto hi=extract(bytes8(b+16+k),g,1);
                        q=_mm256_or_si256(q,_mm256_slli_epi32(hi,4));
                    }
                    auto w = _mm256_fmsub_ps(_mm256_cvtepi32_ps(q),_mm256_set1_ps(d*scale),
                                               _mm256_set1_ps(dm*bias));
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(x+32*g+k),w,acc);
                }
            }
        }
    }
    return reduce(acc);
}

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
extern "C" API void ht_project(const Byte *data, const float *input, float *out,
                                int rows, int width, int type, int threads) {
    const int block = type<10 ? 32 : 256;
    const int stride = type==2 ? 18 : type==6 ? 22 : type==7 ? 24 : type==8 ? 34 :
                       type==12 ? 144 : type==13 ? 176 : 210;
    const int pitch = width/block*stride;
    #pragma omp parallel for schedule(static) num_threads(threads) if(rows*width>=131072)
    for(int r=0;r<rows;r++)
        out[r]=project_row(data+r*pitch,input,width,type,block,stride);
}
