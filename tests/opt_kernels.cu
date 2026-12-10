// nvcc -std=c++17 -O3 -arch=sm_80 -Isrc tests/opt_kernels.cu -o build/test-opt-kernels
// Verifies bitwise/numerical accuracy of all optimized MoE, P4 (norm/residual_norm/combine_vec),
// and GDN auxiliary kernels (convolution_k4_vec4, delta_inputs_128, gated_norm_128).
#include "kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace kernels;

static void check(cudaError_t err) {
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}

template <class T>
struct Buf {
    T* p = nullptr;
    size_t n;
    explicit Buf(size_t n) : n(n) { check(cudaMalloc(&p, sizeof(T) * std::max<size_t>(n, 1))); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    void upload(const std::vector<T>& h) {
        check(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> host() const {
        std::vector<T> h(n);
        check(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

static std::vector<B> rand_bf16(size_t n, uint64_t seed, float scale = 1.0f) {
    std::vector<B> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = __float2bfloat16_rn(scale * (float(mix64(seed + i) >> 40) / float(1 << 24) * 2 - 1));
    return v;
}

static std::vector<float> rand_f32(size_t n, uint64_t seed, float scale = 1.0f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = scale * (float(mix64(seed + i) >> 40) / float(1 << 24) * 2 - 1);
    return v;
}

static void assert_bf16_close(const char* name, const std::vector<B>& a, const std::vector<B>& b,
                              float max_abs_tol) {
    if (a.size() != b.size())
        throw std::runtime_error(std::string(name) + ": size mismatch");
    float max_abs = 0.0f;
    size_t diff_bits = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        float fa = __bfloat162float(a[i]), fb = __bfloat162float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb))
            throw std::runtime_error(std::string(name) + ": nonfinite");
        max_abs = std::max(max_abs, std::abs(fa - fb));
        if (std::memcmp(&a[i], &b[i], sizeof(B)) != 0)
            ++diff_bits;
    }
    if (max_abs > max_abs_tol) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s: max_abs=%.6g > tol=%.6g (diff_bits=%zu/%zu)", name,
                      max_abs, max_abs_tol, diff_bits, a.size());
        throw std::runtime_error(msg);
    }
}

static void assert_f32_close(const char* name, const std::vector<float>& a,
                             const std::vector<float>& b, float max_abs_tol) {
    if (a.size() != b.size())
        throw std::runtime_error(std::string(name) + ": size mismatch");
    float max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            throw std::runtime_error(std::string(name) + ": nonfinite");
        max_abs = std::max(max_abs, std::abs(a[i] - b[i]));
    }
    if (max_abs > max_abs_tol) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s: max_abs=%.6g > tol=%.6g", name, max_abs, max_abs_tol);
        throw std::runtime_error(msg);
    }
}

static void test_norm_and_residual_norm() {
    const float eps = 1e-6f;
    for (int width : {64, 100, 2048, 4096}) {
        const int rows = 5;
        auto hx = rand_bf16(rows * width, 100 + width, 1.5f);
        auto hy = rand_bf16(rows * width, 200 + width, 0.8f);
        auto hw = rand_f32(width, 300 + width, 0.3f);

        // Reference CPU norm on hx
        std::vector<B> ref_norm(rows * width);
        for (int r = 0; r < rows; ++r) {
            double s = 0;
            for (int i = 0; i < width; ++i) {
                float v = __bfloat162float(hx[r * width + i]);
                s += double(v) * double(v);
            }
            float scale = 1.0f / std::sqrt(float(s) / width + eps);
            for (int i = 0; i < width; ++i)
                ref_norm[r * width + i] =
                    __float2bfloat16_rn(__bfloat162float(hx[r * width + i]) * scale * (1.0f + hw[i]));
        }

        Buf<B> dx(hx.size()), dy(hy.size()), dout(hx.size());
        Buf<float> dw(hw.size());
        dx.upload(hx);
        dy.upload(hy);
        dw.upload(hw);
        norm<<<rows, 256>>>(dx.p, dw.p, dout.p, width, eps);
        check(cudaDeviceSynchronize());
        assert_bf16_close("norm", dout.host(), ref_norm, 2e-2f);

        // Compare residual_norm against separate residual + norm on GPU
        Buf<B> dx_ref(hx.size()), dout_ref(hx.size());
        dx_ref.upload(hx);
        residual<<<(rows * width + 255) / 256, 256>>>(dx_ref.p, dy.p, rows * width);
        norm<<<rows, 256>>>(dx_ref.p, dw.p, dout_ref.p, width, eps);

        residual_norm<<<rows, 256>>>(dx.p, dy.p, dw.p, dout.p, width, eps);
        check(cudaDeviceSynchronize());
        // x update must be bit-exact
        assert_bf16_close("residual_norm.x", dx.host(), dx_ref.host(), 0.0f);
        // normed output must match closely (exact same reduction order as vectorized norm)
        assert_bf16_close("residual_norm.out", dout.host(), dout_ref.host(), 0.0f);
    }
    std::printf("norm & residual_norm checks passed\n");
}

static void test_swiglu_and_combine() {
    const float eps = 1e-6f;
    // SwiGLU
    for (int mid : {64, 100, 512}) {
        const int rows = 7, stride = ((2 * mid + 7) / 8) * 8;
        auto hin = rand_bf16(rows * stride, 400 + mid, 1.2f);
        std::vector<B> ref(rows * mid);
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < mid; ++i) {
                float g = __bfloat162float(hin[r * stride + i]);
                float u = __bfloat162float(hin[r * stride + mid + i]);
                float sg = __bfloat162float(__float2bfloat16_rn(g / (1.0f + std::exp(-g))));
                ref[r * mid + i] = __float2bfloat16_rn(sg * u);
            }
        }
        Buf<B> din(hin.size()), dout(ref.size());
        din.upload(hin);
        int items = (mid % 8 == 0 && stride % 8 == 0) ? rows * (mid >> 3) : rows * mid;
        swiglu<<<(items + 255) / 256, 256>>>(din.p, dout.p, rows, mid, stride, 0);
        check(cudaDeviceSynchronize());
        assert_bf16_close("swiglu", dout.host(), ref, 1e-2f);
    }

    // combine_vec<false> and combine_vec<true> vs legacy combine (+ norm)
    for (int hidden : {64, 100, 2048, 4096}) {
        const int rows = 6, top = 8, pitch = 1040, scalar = 1024;
        auto hx = rand_bf16(rows * hidden, 500 + hidden, 1.0f);
        auto hrouted = rand_bf16(rows * top * hidden, 600 + hidden, 0.5f);
        auto hw = rand_bf16(rows * top, 700 + hidden, 0.25f);
        auto hshared = rand_bf16(rows * hidden, 800 + hidden, 0.5f);
        auto hproj = rand_bf16(rows * pitch, 900 + hidden, 1.0f);
        auto hnw = rand_f32(hidden, 1000 + hidden, 0.2f);
        // Identity order for legacy combine so legacy reads same slot-ordered buffer
        std::vector<int> horder(rows * top);
        for (int i = 0; i < rows * top; ++i)
            horder[i] = i;

        Buf<B> dx_ref(hx.size()), dx_opt(hx.size()), dx_fused(hx.size()), drouted(hrouted.size()),
            dw(hw.size()), dshared(hshared.size()), dproj(hproj.size()), dnorm_ref(hx.size()),
            dnorm_fused(hx.size());
        Buf<int> dorder(horder.size());
        Buf<float> dnw(hnw.size());
        dx_ref.upload(hx);
        dx_opt.upload(hx);
        dx_fused.upload(hx);
        drouted.upload(hrouted);
        dw.upload(hw);
        dshared.upload(hshared);
        dproj.upload(hproj);
        dorder.upload(horder);
        dnw.upload(hnw);

        combine<<<(rows * hidden + 255) / 256, 256>>>(dx_ref.p, drouted.p, dorder.p, dw.p,
                                                      dshared.p, dproj.p, pitch, scalar, top,
                                                      hidden, rows * hidden);
        norm<<<rows, 256>>>(dx_ref.p, dnw.p, dnorm_ref.p, hidden, eps);

        combine_vec<false><<<rows, 256>>>(dx_opt.p, drouted.p, dw.p, dshared.p, dproj.p, pitch,
                                          scalar, top, hidden);
        combine_vec<true><<<rows, 256>>>(dx_fused.p, drouted.p, dw.p, dshared.p, dproj.p, pitch,
                                         scalar, top, hidden, dnw.p, dnorm_fused.p, eps);
        check(cudaDeviceSynchronize());

        assert_bf16_close("combine_vec<false>.x", dx_opt.host(), dx_ref.host(), 0.0f);
        assert_bf16_close("combine_vec<true>.x", dx_fused.host(), dx_ref.host(), 0.0f);
        assert_bf16_close("combine_vec<true>.norm", dnorm_fused.host(), dnorm_ref.host(), 0.0f);
    }
    std::printf("swiglu & combine_vec<false/true> bitwise checks passed\n");
}

static void test_convolution() {
    const int channels = 8192, pitch = 12352, kernel = 4, taps = 3;
    auto hweights = rand_bf16(channels * kernel, 1100, 0.5f);

    for (int length : {1, 3, 4, 31, 32, 33, 64, 129}) {
        for (int pos : {0, 17}) {
            const int rows = length;
            auto hproj = rand_bf16(size_t(rows) * pitch, 1200 + length * 13 + pos, 0.8f);
            auto hhist = rand_bf16(size_t(taps) * channels, 1300 + length * 7 + pos, 0.6f);
            Segment seg{};
            seg.first = 0;
            seg.length = length;
            seg.slot = 0;
            seg.position = pos;
            seg.draft = -1;
            std::vector<Segment> hsegs = {seg};

            std::vector<ConvolutionTile> htiles;
            if (length > ConvolutionTile::width) {
                for (int off = 0; off < length; off += ConvolutionTile::width)
                    htiles.push_back(
                        {0, off, std::min(ConvolutionTile::width, length - off)});
            }

            Buf<B> dproj(hproj.size()), dw(hweights.size()), dhist_ref(hhist.size()),
                dhist_opt(hhist.size()), dval_ref(size_t(rows) * channels),
                dval_opt(size_t(rows) * channels);
            Buf<Segment> dsegs(1);
            Buf<ConvolutionTile> dtiles(std::max<size_t>(htiles.size(), 1));
            dproj.upload(hproj);
            dw.upload(hweights);
            dhist_ref.upload(hhist);
            dhist_opt.upload(hhist);
            dsegs.upload(hsegs);
            if (!htiles.empty())
                dtiles.upload(htiles);

            int blocks_ref = (channels + 127) / 128;
            int blocks_opt = (channels / 4 + 63) / 64;
            if (htiles.empty()) {
                convolution<false, false><<<dim3(blocks_ref, 1), 128>>>(
                    dproj.p, dw.p, dhist_ref.p, dval_ref.p, dsegs.p, channels, pitch, kernel);
                convolution_k4_vec4<false><<<dim3(blocks_opt, 1), 64>>>(
                    dproj.p, dw.p, dhist_opt.p, dval_opt.p, dsegs.p, channels, pitch);
            } else {
                convolution<false, true><<<dim3(blocks_ref, int(htiles.size())), 128>>>(
                    dproj.p, dw.p, dhist_ref.p, dval_ref.p, dsegs.p, channels, pitch, kernel,
                    nullptr, 0, dtiles.p);
                convolution_k4_vec4<true><<<dim3(blocks_opt, int(htiles.size())), 64>>>(
                    dproj.p, dw.p, dhist_opt.p, dval_opt.p, dsegs.p, channels, pitch, dtiles.p);
            }
            check(cudaDeviceSynchronize());
            assert_bf16_close("convolution.values", dval_opt.host(), dval_ref.host(), 0.0f);
            assert_bf16_close("convolution.history", dhist_opt.host(), dhist_ref.host(), 0.0f);
        }
    }
    std::printf("convolution_k4_vec4 (tiled & untiled) bitwise checks passed\n");
}

static void test_delta_inputs_and_gated_norm() {
    const int kh = 16, vh = 32, dk = 128, dv = 128;
    const int kw = kh * dk, vw = vh * dv, channels = 2 * kw + vw, pitch = channels + vw + 2 * vh;
    const float eps = 1e-6f;

    for (int n : {1, 4, 33}) {
        auto hvalues = rand_bf16(size_t(n) * channels, 1400 + n, 1.0f);
        auto hproj = rand_bf16(size_t(n) * pitch, 1500 + n, 1.0f);
        auto halog = rand_f32(vh, 1600 + n, 0.5f);
        auto hbias = rand_f32(vh, 1700 + n, 0.5f);
        auto hctx = rand_bf16(size_t(n) * vw, 1800 + n, 1.0f);
        auto hgnw = rand_f32(dv, 1900 + n, 0.5f);

        Buf<B> dval(hvalues.size()), dproj(hproj.size()), dctx_ref(hctx.size()),
            dctx_opt(hctx.size()), dqk_bf16(size_t(n) * 2 * kw);
        Buf<float> dalog(vh), dbias(vh), dqk_ref(size_t(n) * 2 * kw), dqk_opt(size_t(n) * 2 * kw),
            dgnw(dv);
        Buf<float2> dgates_ref(size_t(n) * vh), dgates_opt(size_t(n) * vh),
            dgates_bf16(size_t(n) * vh);
        dval.upload(hvalues);
        dproj.upload(hproj);
        dalog.upload(halog);
        dbias.upload(hbias);
        dctx_ref.upload(hctx);
        dctx_opt.upload(hctx);
        dgnw.upload(hgnw);

        delta_inputs<<<dim3(n, kh), 256>>>(dval.p, dproj.p, dalog.p, dbias.p, dqk_ref.p,
                                           dgates_ref.p, kh, vh, dk, vw, channels, pitch);
        delta_inputs_128<float><<<dim3(n, (kh + 7) / 8), 256>>>(
            dval.p, dproj.p, dalog.p, dbias.p, dqk_opt.p, dgates_opt.p, kh, vh, vw, channels,
            pitch);
        delta_inputs_128<B><<<dim3(n, (kh + 7) / 8), 256>>>(
            dval.p, dproj.p, dalog.p, dbias.p, dqk_bf16.p, dgates_bf16.p, kh, vh, vw, channels,
            pitch);

        gated_norm<<<dim3(n, vh), 256>>>(dctx_ref.p, dproj.p, dgnw.p, vh, dv, pitch, channels, eps);
        gated_norm_128<<<dim3(n, (vh + 7) / 8), 256>>>(dctx_opt.p, dproj.p, dgnw.p, vh, pitch,
                                                       channels, eps);
        check(cudaDeviceSynchronize());

        auto qk_ref_h = dqk_ref.host();
        assert_f32_close("delta_inputs_128<float>.qk", dqk_opt.host(), qk_ref_h, 1e-6f);
        std::vector<B> qk_ref_bf16(qk_ref_h.size());
        for (size_t i = 0; i < qk_ref_h.size(); ++i)
            qk_ref_bf16[i] = __float2bfloat16_rn(qk_ref_h[i]);
        assert_bf16_close("delta_inputs_128<B>.qk", dqk_bf16.host(), qk_ref_bf16, 1e-3f);
        auto gr = dgates_ref.host(), go = dgates_opt.host(), gb = dgates_bf16.host();
        for (size_t i = 0; i < gr.size(); ++i) {
            if (gr[i].x != go[i].x || gr[i].y != go[i].y || gr[i].x != gb[i].x ||
                gr[i].y != gb[i].y)
                throw std::runtime_error("delta_inputs_128.gates differed");
        }
        assert_bf16_close("gated_norm_128", dctx_opt.host(), dctx_ref.host(), 1e-3f);
    }
    std::printf("delta_inputs_128<float/B> & gated_norm_128 checks passed\n");
}

static void test_delta_scan_vec() {
    const int kh = 4, vh = 8, dk = 128, dv = 128, slots = 2;
    const int kw = kh * dk, vw = vh * dv, channels = 2 * kw + vw;
    const int n = 10;
    std::vector<Segment> hsegs = {{0, 4, 0, 5, -1, 0, 0}, {4, 6, 1, 0, -1, 0, 0}};
    auto hstate = rand_f32(size_t(slots) * vh * dv * dk, 2000, 0.2f);
    auto hqk = rand_f32(size_t(n) * 2 * kw, 2100, 0.08f);
    std::vector<B> hqk_bf16(hqk.size());
    for (size_t i = 0; i < hqk.size(); ++i)
        hqk_bf16[i] = __float2bfloat16_rn(hqk[i]);
    auto hval = rand_bf16(size_t(n) * channels, 2200, 0.5f);
    std::vector<float2> hgates(size_t(n) * vh);
    for (size_t i = 0; i < hgates.size(); ++i)
        hgates[i] = make_float2(0.95f, 0.4f);

    // CPU reference
    std::vector<float> ref_state = hstate;
    std::vector<B> ref_out(size_t(n) * vw);
    for (const Segment& s : hsegs) {
        if (s.position == 0)
            std::fill(ref_state.begin() + size_t(s.slot) * vh * dv * dk,
                      ref_state.begin() + size_t(s.slot + 1) * vh * dv * dk, 0.0f);
        for (int t = s.first; t < s.first + s.length; ++t) {
            for (int h = 0; h < vh; ++h) {
                const int key_head = h / (vh / kh);
                const float2 g = hgates[size_t(t) * vh + h];
                const float* qp = hqk.data() + size_t(t) * 2 * kw + key_head * dk;
                const float* kp = qp + kw;
                for (int v = 0; v < dv; ++v) {
                    float* col = ref_state.data() + ((size_t(s.slot) * vh + h) * dv + v) * dk;
                    double pred = 0;
                    for (int i = 0; i < dk; ++i) {
                        col[i] *= g.x;
                        pred += col[i] * kp[i];
                    }
                    float val = __bfloat162float(hval[size_t(t) * channels + 2 * kw + h * dv + v]);
                    float ch = (val - float(pred)) * g.y;
                    double y = 0;
                    for (int i = 0; i < dk; ++i) {
                        col[i] += ch * kp[i];
                        y += col[i] * qp[i];
                    }
                    ref_out[(size_t(t) * vh + h) * dv + v] = __float2bfloat16_rn(float(y));
                }
            }
        }
    }

    Buf<float> dstate_f32(hstate.size()), dstate_bf16(hstate.size()), dqk(hqk.size());
    Buf<B> dqk_bf16(hqk_bf16.size()), dval(hval.size()), dout_f32(ref_out.size()),
        dout_bf16(ref_out.size());
    Buf<float2> dgates(hgates.size());
    Buf<Segment> dsegs(hsegs.size());
    dstate_f32.upload(hstate);
    dstate_bf16.upload(hstate);
    dqk.upload(hqk);
    dqk_bf16.upload(hqk_bf16);
    dval.upload(hval);
    dgates.upload(hgates);
    dsegs.upload(hsegs);

    dim3 grid(dv / 4, vh, int(hsegs.size()));
    delta_scan<4, false, float><<<grid, 128>>>(dqk.p, dval.p, dgates.p, dstate_f32.p, dout_f32.p,
                                               dsegs.p, kh, vh, dk, dv, channels);
    delta_scan<4, false, B><<<grid, 128>>>(dqk_bf16.p, dval.p, dgates.p, dstate_bf16.p, dout_bf16.p,
                                           dsegs.p, kh, vh, dk, dv, channels);
    check(cudaDeviceSynchronize());

    assert_f32_close("delta_scan<4,float>.state", dstate_f32.host(), ref_state, 1e-5f);
    assert_bf16_close("delta_scan<4,float>.out", dout_f32.host(), ref_out, 1e-2f);
    assert_f32_close("delta_scan<4,B>.state", dstate_bf16.host(), ref_state, 5e-3f);
    assert_bf16_close("delta_scan<4,B>.out", dout_bf16.host(), ref_out, 2e-2f);
    std::printf("delta_scan<4,float/B> float4 checks passed\n");
}

static void test_attention_prep_and_gate() {
    const int heads = 16, kvh = 2, d = 256, page_stride = 16;
    const float theta = 10000000.0f, eps = 1e-6f;
    const int qwidth = heads * d, kvwidth = kvh * d, pitch = 2 * (qwidth + kvwidth);

    for (int rotary : {64, 128}) {
        const int n = 17, num_pages = 32;
        auto hproj = rand_bf16(size_t(n) * pitch, 2300 + rotary, 1.0f);
        auto hqw = rand_f32(d, 2400 + rotary, 0.3f);
        auto hkw = rand_f32(d, 2500 + rotary, 0.3f);
        std::vector<float> hinv(rotary / 2);
        for (int j = 0; j < rotary / 2; ++j)
            hinv[j] = float(std::pow(double(theta), -2.0 * j / rotary));

        std::vector<Row> hrows(n);
        for (int i = 0; i < n; ++i) {
            hrows[i].token = i;
            hrows[i].slot = i % 2;
            hrows[i].pos = i * 19 + 3;
        }
        std::vector<int> hpages(2 * page_stride);
        for (size_t i = 0; i < hpages.size(); ++i)
            hpages[i] = int(i % num_pages);

        const size_t cache_elems = size_t(num_pages) * page_size * 2 * kvwidth;
        Buf<B> dproj(hproj.size()), dq_ref(size_t(n) * qwidth), dq_opt(size_t(n) * qwidth),
            dcache_ref(cache_elems), dcache_opt(cache_elems);
        Buf<float> dqw(d), dkw(d), dinv(hinv.size());
        Buf<Row> drows(n);
        Buf<int> dpages(hpages.size());
        dproj.upload(hproj);
        dqw.upload(hqw);
        dkw.upload(hkw);
        dinv.upload(hinv);
        drows.upload(hrows);
        dpages.upload(hpages);
        check(cudaMemset(dcache_ref.p, 0, cache_elems * sizeof(B)));
        check(cudaMemset(dcache_opt.p, 0, cache_elems * sizeof(B)));

        prepare_attention<<<dim3(n, heads + kvh), 256>>>(
            dproj.p, drows.p, dpages.p, dqw.p, dkw.p, dq_ref.p, dcache_ref.p, heads, kvh, d,
            rotary, theta, eps, page_stride);
        prepare_attention_256<<<dim3(n, (heads + kvh + 7) / 8), 256>>>(
            dproj.p, drows.p, dpages.p, dqw.p, dkw.p, dinv.p, dq_opt.p, dcache_opt.p, heads, kvh,
            rotary, eps, page_stride);
        check(cudaDeviceSynchronize());

        assert_bf16_close("prepare_attention_256.q", dq_opt.host(), dq_ref.host(), 2e-2f);
        assert_bf16_close("prepare_attention_256.cache", dcache_opt.host(), dcache_ref.host(),
                          2e-2f);
    }

    for (int dd : {128, 256}) {
        const int n = 17, qw = heads * dd, kvw = kvh * dd, p = 2 * (qw + kvw);
        auto hproj = rand_bf16(size_t(n) * p, 2600 + dd, 1.0f);
        auto hout = rand_bf16(size_t(n) * qw, 2700 + dd, 1.0f);
        Buf<B> dproj(hproj.size()), dout_ref(hout.size()), dout_opt(hout.size());
        dproj.upload(hproj);
        dout_ref.upload(hout);
        dout_opt.upload(hout);

        gate_attention<<<dim3(n, heads), dd>>>(dout_ref.p, dproj.p, heads, kvh);
        gate_attention_vec<<<dim3(n, (heads + 7) / 8), 256>>>(dout_opt.p, dproj.p, heads, kvh, dd);
        check(cudaDeviceSynchronize());

        assert_bf16_close("gate_attention_vec", dout_opt.host(), dout_ref.host(), 0.0f);
    }
    std::printf("prepare_attention_256 & gate_attention_vec checks passed\n");
}

int main() {
    try {
        test_norm_and_residual_norm();
        test_swiglu_and_combine();
        test_convolution();
        test_delta_inputs_and_gated_norm();
        test_delta_scan_vec();
        test_attention_prep_and_gate();
        std::printf("ALL OPT KERNEL TESTS PASSED\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
}
