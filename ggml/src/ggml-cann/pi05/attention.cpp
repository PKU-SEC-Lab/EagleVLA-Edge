#include "kernel_operator.h"

#include <cstdlib>
using namespace AscendC;

// Experiment only: preserve FP16 projection rounding, then produce the final
// FP32 Q and suffix K/V layout directly. One core per action token.
extern "C" __global__ __aicore__ void eagle_attention_ready(GM_ADDR  q,
                                                            GM_ADDR  k,
                                                            GM_ADDR  v,
                                                            GM_ADDR  cosine,
                                                            GM_ADDR  sine,
                                                            GM_ADDR  output,
                                                            uint32_t prefix,
                                                            uint32_t total,
                                                            uint32_t groups) {
    const uint32_t               token = GetBlockIdx() / groups, group = GetBlockIdx() % groups;
    constexpr uint32_t           D = 256;
    TPipe                        pipe;
    TQue<QuePosition::VECIN, 1>  hq, cq, sq;
    TQue<QuePosition::VECOUT, 1> oq;
    TBuf<TPosition::VECCALC>     xb, ab, bb;
    pipe.InitBuffer(hq, 1, D * sizeof(half));
    pipe.InitBuffer(cq, 1, D * 4);
    pipe.InitBuffer(sq, 1, D * 4);
    pipe.InitBuffer(oq, 1, D * 4);
    pipe.InitBuffer(xb, D * 4);
    pipe.InitBuffer(ab, D * 4);
    pipe.InitBuffer(bb, D * 4);
    GlobalTensor<float> cg, sg;
    cg.SetGlobalBuffer((__gm__ float *) cosine + token * D, D);
    sg.SetGlobalBuffer((__gm__ float *) sine + token * D, D);
    auto c = cq.AllocTensor<float>(), s = sq.AllocTensor<float>();
    DataCopy(c, cg, D);
    DataCopy(s, sg, D);
    cq.EnQue(c);
    sq.EnQue(s);
    c      = cq.DeQue<float>();
    s      = sq.DeQue<float>();
    auto x = xb.Get<float>(), a = ab.Get<float>(), b = bb.Get<float>();
    for (uint32_t head = group; head < 10; head += groups) {
        GlobalTensor<half>  ig;
        GlobalTensor<float> og;
        if (head < 8) {
            ig.SetGlobalBuffer((__gm__ half *) q + (token * 8 + head) * D, D);
            og.SetGlobalBuffer((__gm__ float *) output + (2 * total + token * 8 + head) * D, D);
        } else if (head == 8) {
            ig.SetGlobalBuffer((__gm__ half *) k + token * D, D);
            og.SetGlobalBuffer((__gm__ float *) output + (prefix + token) * D, D);
        } else {
            ig.SetGlobalBuffer((__gm__ half *) v + token * D, D);
            og.SetGlobalBuffer((__gm__ float *) output + (total + prefix + token) * D, D);
        }
        auto h = hq.AllocTensor<half>();
        DataCopy(h, ig, D);
        hq.EnQue(h);
        h      = hq.DeQue<half>();
        auto y = oq.AllocTensor<float>();
        if (head == 9) {
            Cast(y, h, RoundMode::CAST_NONE, D);
        } else {
            Cast(x, h, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            Mul(a, x, c, D);
            Mul(b, x[128], s, 128);
            Mul(b[128], x, s[128], 128);
            PipeBarrier<PIPE_V>();
            Sub(y, a, b, 128);
            Add(y[128], a[128], b[128], 128);
            PipeBarrier<PIPE_V>();
            if (head < 8) {
                Muls(y, y, 0.0625f, D);
            }
        }
        oq.EnQue(y);
        y = oq.DeQue<float>();
        DataCopy(og, y, D);
        oq.FreeTensor(y);
        hq.FreeTensor(h);
    }
    cq.FreeTensor(c);
    sq.FreeTensor(s);
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" void eagle_launch_attention_ready(void *   q,
                                             void *   k,
                                             void *   v,
                                             void *   c,
                                             void *   s,
                                             void *   out,
                                             uint32_t prefix,
                                             uint32_t total,
                                             void *   stream) {
    static const uint32_t groups = []() {
        const char * p = std::getenv("EAGLE_ATTENTION_GROUPS");
        int          n = p ? std::atoi(p) : 1;
        return uint32_t(n == 2 || n == 4 || n == 5 || n == 10 ? n : 1);
    }();
    eagle_attention_ready<<<10 * groups, nullptr, stream>>>((uint8_t *) q, (uint8_t *) k, (uint8_t *) v, (uint8_t *) c,
                                                            (uint8_t *) s, (uint8_t *) out, prefix, total, groups);
}
#endif
