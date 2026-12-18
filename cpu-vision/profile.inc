    struct vision_cost {
        int64_t start, attention, gemm, other;
        int n_attn, n_gemm;
    } measured = {};
    auto measure = [](ggml_tensor * t, bool ask, void * context) -> bool {
        auto & stats = *static_cast<vision_cost *>(context);
        if (ask) {
            stats.start = ggml_time_us();
            return true;
        }
        const int64_t cost = ggml_time_us() - stats.start;
        if (t->op == GGML_OP_FLASH_ATTN_EXT) {
            stats.attention += cost;
            ++stats.n_attn;
        } else if (t->op == GGML_OP_MUL_MAT) {
            stats.gemm += cost;
            ++stats.n_gemm;
        } else {
            stats.other += cost;
        }
        return true;
    };
    ggml_backend_sched_set_eval_callback(backends.sched.get(), measure, &measured);
    const auto t0 = ggml_time_us();
    auto status = ggml_backend_sched_graph_compute(backends.sched.get(), gf);
    const auto wall = ggml_time_us() - t0;
    ggml_backend_sched_set_eval_callback(backends.sched.get(), nullptr, nullptr);
    fprintf(stderr, "vision_us wall=%lld attention=%lld matmul=%lld other=%lld attn_ops=%d matmul_ops=%d\n",
            (long long) wall, (long long) measured.attention, (long long) measured.gemm, (long long) measured.other, measured.n_attn, measured.n_gemm);
