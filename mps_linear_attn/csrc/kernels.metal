#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Causal Conv1D
// =============================================================================
// x: (B, D, T), weight: (D, W), bias: (D,), out: (B, D, T)
// Each thread handles one (b, d, t) element.
// We embed the causal window in registers — W <= 4.

kernel void causal_conv1d_fwd(
    device const half* x       [[buffer(0)]],
    device const half* weight  [[buffer(1)]],
    device const half* bias    [[buffer(2)]],
    device       half* out     [[buffer(3)]],
    constant int& B            [[buffer(4)]],
    constant int& D            [[buffer(5)]],
    constant int& T            [[buffer(6)]],
    constant int& W            [[buffer(7)]],
    constant int& has_bias     [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]])
{
    int b = gid.z;
    int d = gid.y;
    int t = gid.x;
    if (b >= B || d >= D || t >= T) return;

    float acc = 0.0f;
    for (int w = 0; w < W; w++) {
        int src_t = t - (W - 1 - w);
        if (src_t >= 0) {
            acc += float(x[b * D * T + d * T + src_t]) * float(weight[d * W + w]);
        }
    }
    if (has_bias) acc += float(bias[d]);
    // SiLU: x * sigmoid(x)
    float sig = 1.0f / (1.0f + exp(-acc));
    out[b * D * T + d * T + t] = half(acc * sig);
}

kernel void causal_conv1d_fwd_f32(
    device const float* x       [[buffer(0)]],
    device const float* weight  [[buffer(1)]],
    device const float* bias    [[buffer(2)]],
    device       float* out     [[buffer(3)]],
    constant int& B             [[buffer(4)]],
    constant int& D             [[buffer(5)]],
    constant int& T             [[buffer(6)]],
    constant int& W             [[buffer(7)]],
    constant int& has_bias      [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]])
{
    int b = gid.z;
    int d = gid.y;
    int t = gid.x;
    if (b >= B || d >= D || t >= T) return;

    float acc = 0.0f;
    for (int w = 0; w < W; w++) {
        int src_t = t - (W - 1 - w);
        if (src_t >= 0) {
            acc += x[b * D * T + d * T + src_t] * weight[d * W + w];
        }
    }
    if (has_bias) acc += bias[d];
    float sig = 1.0f / (1.0f + exp(-acc));
    out[b * D * T + d * T + t] = acc * sig;
}

// =============================================================================
// Gated Delta Rule - Fused Recurrent Step (single token decode)
// =============================================================================
// One threadgroup handles one (b, h) pair.
// State: [B, H, K, V] stored as (b*H + h, K, V) in row-major.
// q, k: [B, H, K], v, out: [B, H, V], g, beta: [B, H]
//
// Math per (b,h):
//   state *= exp(g)
//   kv_mem = (state * k[..., None]).sum(dim=K)   => [V]
//   delta = (v - kv_mem) * beta                  => [V]
//   state += k[..., None] * delta[None, ...]     => outer product
//   o = (state * q[..., None]).sum(dim=K)        => [V]

kernel void delta_rule_recurrent_step(
    device const half* q     [[buffer(0)]],   // [B, H, K]
    device const half* k     [[buffer(1)]],   // [B, H, K]
    device const half* v     [[buffer(2)]],   // [B, H, V]
    device const float* g    [[buffer(3)]],   // [B, H]  log-space gate
    device const half* beta  [[buffer(4)]],   // [B, H]
    device       half* state [[buffer(5)]],   // [B, H, K, V]  read+write
    device       half* out   [[buffer(6)]],   // [B, H, V]
    constant int& B          [[buffer(7)]],
    constant int& H          [[buffer(8)]],
    constant int& K          [[buffer(9)]],
    constant int& V          [[buffer(10)]],
    constant float& scale    [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]],     // (h_idx, b_idx)
    uint  tid [[thread_index_in_threadgroup]], // lane within TG
    uint  tg_size [[threads_per_threadgroup]])
{
    int b = gid.y;
    int h = gid.x;
    if (b >= B || h >= H) return;

    int bh = b * H + h;
    device const half* q_bh    = q    + bh * K;
    device const half* k_bh    = k    + bh * K;
    device const half* v_bh    = v    + bh * V;
    device       half* s_bh    = state + bh * K * V;  // [K, V]
    device       half* out_bh  = out  + bh * V;

    float g_val  = exp(g[bh]);
    float beta_val = float(beta[bh]);
    float sc = scale;

    // Each thread processes a slice of V
    for (int vi = tid; vi < V; vi += tg_size) {
        // 1. Decay state column vi and compute kv_mem[vi]
        float kv_mem = 0.0f;
        for (int ki = 0; ki < K; ki++) {
            float s = float(s_bh[ki * V + vi]) * g_val;
            s_bh[ki * V + vi] = half(s);
            kv_mem += s * float(k_bh[ki]);
        }

        // 2. delta[vi]
        float delta = (float(v_bh[vi]) - kv_mem) * beta_val;

        // 3. Update state column vi: s[k,vi] += k[k] * delta
        for (int ki = 0; ki < K; ki++) {
            s_bh[ki * V + vi] = half(float(s_bh[ki * V + vi]) + float(k_bh[ki]) * delta);
        }

        // 4. Output[vi] = sum_k state[k,vi] * q[k] * scale
        float o = 0.0f;
        for (int ki = 0; ki < K; ki++) {
            o += float(s_bh[ki * V + vi]) * float(q_bh[ki]);
        }
        out_bh[vi] = half(o * sc);
    }
}
