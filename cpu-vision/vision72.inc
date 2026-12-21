// Included in ggml-cpu/ops.cpp for the isolated PaddleOCR-VL benchmark.
// The upstream tiled implementation is retained as vision72_original.
// See LICENSE.llama.cpp for the license of the surrounding ggml code.
#if defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
// Experimental path only for the unmasked, noncausal vision encoder.
static bool vision72(ggml_tensor *dst, int ir0, int ir1, float scale) {
    // D is the head width. R is divisible by both microkernel sizes.
    // B preserves the upstream softmax reduction order. Q bounds per-thread
    // scratch space and determines how often K and V are repacked.
    constexpr int D = 72, R = 24, B = 64, Q = 384;
    const auto *q = dst->src[0], *k = dst->src[1], *v = dst->src[2];
    const int n = q->ne[1];
    alignas(64) float queries[Q * D], result[Q * D], keys[D * B], values[B * D], scores[R * B],
        maxima[Q], sums[Q];
    for (int ir = ir0; ir < ir1;) {
        const int h = ir / n, row = ir % n, count = std::min(Q, std::min(ir1 - ir, n - row));
        const int rounded = ((count + R - 1) / R) * R;
        memset(result, 0, rounded * D * sizeof(float));
        std::fill(maxima, maxima + count, -INFINITY);
        std::fill(sums, sums + count, 0.0f);
        for (int i = 0; i < count; ++i) {
            memcpy(queries + i * D, (const char *)q->data + (row + i) * q->nb[1] + h * q->nb[2],
                   D * sizeof(float));
        }
        if (count < rounded)
            memset(queries + count * D, 0, (rounded - count) * D * sizeof(float));
        for (int j = 0; j < n; j += B) {
            const int width = std::min(B, n - j);
            if (width < B) {
                memset(keys, 0, sizeof(keys));
                memset(values, 0, sizeof(values));
            }
            // Each pack feeds up to sixteen 24-row blocks. Retain the original
            // 64-key softmax order and FP32 accumulation.
            for (int a = 0; a < width; a++) {
                const auto *kp = (const ggml_fp16_t *)((const char *)k->data + (j + a) * k->nb[1] +
                                                       h * k->nb[2]);
                const auto *vp = (const ggml_fp16_t *)((const char *)v->data + (j + a) * v->nb[1] +
                                                       h * v->nb[2]);
                alignas(32) float temp[D];
                ggml_cpu_fp16_to_fp32(kp, temp, D);
                ggml_cpu_fp16_to_fp32(vp, values + a * D, D);
                for (int d = 0; d < D; d++)
                    keys[d * B + a] = temp[d];
            }
            for (int i = 0; i < count; i += R) {
                memset(scores, 0, sizeof(scores));
                for (int r = 0; r < R; r += 6)
                    for (int c = 0; c < B; c += 16) {
                        simd_gemm_ukernel<6, 2>(scores + r * B + c, queries + (i + r) * D, keys + c,
                                                D, B);
                    }
                ggml_vec_scale_f32(R * B, scores, scale);
                for (int r = 0; r < std::min(R, count - i); ++r) {
                    float *p = scores + r * B;
                    if (width < B)
                        std::fill(p + width, p + B, -INFINITY);
                    __m256 m = _mm256_load_ps(p);
                    for (int c = 8; c < B; c += 8)
                        m = _mm256_max_ps(m, _mm256_load_ps(p + c));
                    alignas(32) float tmp[8];
                    _mm256_store_ps(tmp, m);
                    float tile_max;
                    ggml_vec_max_f32(8, &tile_max, tmp);
                    if (!std::isfinite(tile_max))
                        return false;
                    float &old = maxima[i + r];
                    if (tile_max > old) {
                        float factor = expf(old - tile_max);
                        ggml_vec_scale_f32(D, result + (i + r) * D, factor);
                        sums[i + r] *= factor;
                        old = tile_max;
                    }
                    sums[i + r] += ggml_vec_soft_max_f32(B, p, p, old);
                }
                for (int r = 0; r < R; r += 4)
                    for (int c = 0; c < D; c += 24) {
                        simd_gemm_ukernel<4, 3>(result + (i + r) * D + c, scores + r * B,
                                                values + c, B, D);
                    }
            }
        }
        for (int i = 0; i < count; i++) {
            ggml_vec_scale_f32(D, result + i * D, sums[i] == 0.0f ? 0.0f : 1.0f / sums[i]);
            memcpy((char *)dst->data + (row + i) * dst->nb[2] + h * dst->nb[1], result + i * D,
                   D * sizeof(float));
        }
        ir += count;
    }
    return true;
}
#endif

static void ggml_compute_forward_flash_attn_ext_tiled(const ggml_compute_params *params,
                                                      ggml_tensor *dst, int ir0, int ir1) {
    const ggml_tensor *q = dst->src[0];
    const ggml_tensor *k = dst->src[1];
    const ggml_tensor *v = dst->src[2];
    const ggml_tensor *mask = dst->src[3];
    const ggml_tensor *sinks = dst->src[4];

#if defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
    float vision_scale, vision_bias, vision_softcap;
    memcpy(&vision_scale, (float *)dst->op_params, sizeof(float));
    memcpy(&vision_bias, (float *)dst->op_params + 1, sizeof(float));
    memcpy(&vision_softcap, (float *)dst->op_params + 2, sizeof(float));
    if (q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
        q->ne[0] == 72 && q->ne[2] == 16 && q->ne[3] == 1 && q->ne[1] <= 10240 &&
        ggml_are_same_shape(q, k) && ggml_are_same_shape(q, v) && ggml_is_contiguous(dst) &&
        dst->type == GGML_TYPE_F32 && dst->ne[0] == 72 && dst->ne[1] == 16 &&
        dst->ne[2] == q->ne[1] && dst->ne[3] == 1 && q->nb[0] == 4 && k->nb[0] == 2 &&
        v->nb[0] == 2 && !mask && !sinks && !dst->src[5] && !dst->src[6] && !dst->src[7] &&
        vision_bias == 0.0f && vision_softcap == 0.0f && ir1 > ir0 &&
        vision72(dst, ir0, ir1, vision_scale)) {
#ifdef SDM_CHECK_VISION
        // Sample each worker range in every layer before the output is consumed.
        {
            for (int row : {ir0, (ir0 + ir1) / 2, ir1 - 1}) {
                float copy[72];
                auto *addr = (char *)dst->data + (row % q->ne[1]) * dst->nb[2] +
                             (row / q->ne[1]) * dst->nb[1];
                memcpy(copy, addr, sizeof(copy));
                vision72_original(params, dst, row, row + 1);
                GGML_ASSERT(!memcmp(addr, copy, sizeof(copy)));
            }
            if (ir0 == 0)
                fprintf(stderr, "vision72 checked\n");
        }
#endif
        return;
    }
#endif
    vision72_original(params, dst, ir0, ir1);
}
