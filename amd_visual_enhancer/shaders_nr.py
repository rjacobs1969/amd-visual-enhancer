"""Compute shaders (GLSL) for the neural rendering network."""

COMMON = """#version 460
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : enable
#define f16 float16_t
#define f16v4 f16vec4

// Round to the 8-bit float format (E4M3) that the network was trained with.
f16 F(f16 x) {
    uint16_t bits = float16BitsToUint16(x), a = bits & 0x7fffus, sign = bits & 0x8000us;
    if (a >= 0x5f00us) return uint16BitsToFloat16(sign | 0x5f00us);
    if (a < 0x2400us) return x == 0.0hf ? 0.0hf : f16(roundEven(float(x) * 512.0) / 512.0);
    return uint16BitsToFloat16(sign | ((a + 0x3fus + ((a >> 7) & 1us)) & 0xff80us));
}
f16v4 F4(f16v4 v) { return f16v4(F(v.x), F(v.y), F(v.z), F(v.w)); }
f16 activation(f16 a) {
    float g = clamp(float(a), -4.0, 4.0);
    return F(f16(float(a) * (g * (abs(g) * -0.055908203125 + 0.447265625) + 0.89453125)));
}
"""

# out = finish(W x + residual * skip). FINISH: 0 nothing, 1 round, 2 activation.
# Weights are [group][input][output], so that both versions below read them in rows.
_LINEAR_IO = """
layout(std430, binding = 0) readonly buffer X { TYPE x[]; };
layout(std430, binding = 1) readonly buffer W { TYPE w[]; };
layout(std430, binding = 2) writeonly buffer O { TYPE o[]; };
#if RESIDUAL
layout(std430, binding = 3) readonly buffer R { TYPE r[]; };
layout(std430, binding = 4) readonly buffer S { TYPE s[]; };  // skip scales, repeated for 16 rows
#endif
layout(push_constant) uniform P { uint tokens, x_first, o_first, r_first; };
const uint GI = IN / GROUPS, GO = OUT / GROUPS;
f16 finish(f16 v) {
#if FINISH == 1
    return F(v);
#elif FINISH == 2
    return activation(v);
#else
    return v;
#endif
}
"""

LINEAR = (
    COMMON
    + "layout(local_size_x = 64) in;\n#define TYPE f16v4\n"
    + _LINEAR_IO
    + """
void main() {
    uint index = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_WorkGroupSize.x * gl_NumWorkGroups.x;
    uint token = index / (OUT / 4), quad = index % (OUT / 4);
    if (token >= tokens) return;
    uint group = quad / (GO / 4), column = quad % (GO / 4);
    vec4 sum = vec4(0);
    uint xi = (x_first + token) * (IN / 4) + group * (GI / 4), wi = group * GI * (GO / 4) + column;
    for (uint i = 0; i < GI / 4; i++) {
        vec4 v = vec4(x[xi + i]);
#if ROUND_INPUT
        v = vec4(F4(f16v4(v)));
#endif
        sum += v.x * vec4(w[wi]) + v.y * vec4(w[wi + GO / 4]) + v.z * vec4(w[wi + GO / 2]) + v.w * vec4(w[wi + 3 * GO / 4]);
        wi += GO;
    }
#if RESIDUAL
    sum += vec4(r[(r_first + token) * (OUT / 4) + quad]) * vec4(s[quad]);
#endif
    f16v4 v = f16v4(sum);
    o[(o_first + token) * (OUT / 4) + quad] = f16v4(finish(v.x), finish(v.y), finish(v.z), finish(v.w));
}
"""
)

LINEAR_MATRIX = (
    COMMON.replace("#define f16 ", "#extension GL_KHR_cooperative_matrix : require\n"
                   "#extension GL_KHR_memory_scope_semantics : require\n"
                   "#extension GL_KHR_shader_subgroup_basic : require\n#define f16 ", 1)
    + "layout(local_size_x = LOCAL) in;\n#define TYPE f16\n"
    + _LINEAR_IO
    + """
#define ROW gl_CooperativeMatrixLayoutRowMajor
// BLOCKS: output columns / N handled in one pass, sharing the input reads
void main() {
    uint index = (gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x) * gl_NumSubgroups + gl_SubgroupID;
    const uint per_token = OUT / (BLOCKS * N);
    uint token = index / per_token * M, slot = index % per_token;
    if (token >= tokens) return;
    uint group = slot * BLOCKS * N / GO, column = slot * BLOCKS * N % GO;
    coopmat<f16, gl_ScopeSubgroup, M, N, gl_MatrixUseAccumulator> sum[BLOCKS];
    [[unroll]] for (uint b = 0; b < BLOCKS; b++) {
#if RESIDUAL
        coopmat<f16, gl_ScopeSubgroup, M, N, gl_MatrixUseAccumulator> skip;
        coopMatLoad(sum[b], r, (r_first + token) * OUT + group * GO + column + b * N, OUT, ROW);
        coopMatLoad(skip, s, group * GO + column + b * N, OUT, ROW);
        for (uint i = 0; i < sum[b].length(); i++) sum[b][i] *= skip[i];
#else
        sum[b] = coopmat<f16, gl_ScopeSubgroup, M, N, gl_MatrixUseAccumulator>(0.0hf);
#endif
    }
    for (uint k = 0; k < GI; k += K) {
        coopmat<f16, gl_ScopeSubgroup, M, K, gl_MatrixUseA> a;
        coopMatLoad(a, x, (x_first + token) * IN + group * GI + k, IN, ROW);
#if ROUND_INPUT
        for (uint i = 0; i < a.length(); i++) a[i] = F(a[i]);
#endif
        [[unroll]] for (uint b = 0; b < BLOCKS; b++) {
            coopmat<f16, gl_ScopeSubgroup, K, N, gl_MatrixUseB> m;
            coopMatLoad(m, w, (group * GI + k) * GO + column + b * N, GO, ROW);
            sum[b] = coopMatMulAdd(a, m, sum[b]);
        }
    }
    [[unroll]] for (uint b = 0; b < BLOCKS; b++) {
#if FINISH
        for (uint i = 0; i < sum[b].length(); i++) sum[b][i] = finish(sum[b][i]);
#endif
        coopMatStore(sum[b], o, (o_first + token) * OUT + group * GO + column + b * N, OUT, ROW);
    }
}
"""
)  # fmt: skip

# One workgroup = one head of one 8x8 window. Cells outside the picture are zeros, not masked.
WINDOW_ATTENTION = (
    COMMON
    + """
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Q { f16v4 qkv[]; };   // [pixel][Q, K, V][C]
layout(std430, binding = 1) readonly buffer B { f16 bias[]; };    // [head][query][key]
layout(std430, binding = 2) readonly buffer T { float scale[]; };
layout(std430, binding = 3) writeonly buffer O { f16v4 o[]; };
layout(push_constant) uniform P { int width, height, shift_x, shift_y; };
const uint HEADS = C / 32;
shared f16v4 keys[64][8];
shared f16v4 values[64][8];
void main() {
    uint windows_x = uint(width + shift_x + 7) / 8, windows_y = uint(height + shift_y + 7) / 8;
    uint index = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint window = index / HEADS, head = index % HEADS, me = gl_LocalInvocationID.x;
    if (window >= windows_x * windows_y) return;
    ivec2 p = ivec2(window % windows_x, window / windows_x) * 8 + ivec2(me % 8, me / 8) - ivec2(shift_x, shift_y);
    bool inside = p.x >= 0 && p.y >= 0 && p.x < width && p.y < height;
    uint pixel = uint(p.y * width + p.x), base = pixel * 3 * (C / 4) + head * 8;
    vec4 query[8];
    float qq = 0.0, kk = 0.0;
    for (uint i = 0; i < 8; i++) {
        query[i] = inside ? vec4(qkv[base + i]) : vec4(0);
        vec4 key = inside ? vec4(qkv[base + C / 4 + i]) : vec4(0);
        qq += dot(query[i], query[i]);
        kk += dot(key, key);
        keys[me][i] = f16v4(key);
        values[me][i] = inside ? F4(qkv[base + C / 2 + i]) : f16v4(0);
    }
    float qs = inversesqrt(max(qq, 6.198883056640625e-5)) * scale[head], ks = inversesqrt(max(kk, 6.198883056640625e-5));
    for (uint i = 0; i < 8; i++) {
        query[i] = vec4(F4(f16v4(query[i] * qs)));
        keys[me][i] = F4(f16v4(vec4(keys[me][i]) * ks));
    }
    barrier();
    if (!inside) return;
    float weight[64], total = 0.0;
    for (uint k = 0; k < 64; k++) {
        float score = float(bias[(head * 64 + me) * 64 + k]);
        [[unroll]] for (uint i = 0; i < 8; i++) score += dot(query[i], vec4(keys[k][i]));
        // The network's own exponential: straight lines between powers of two.
        float t = clamp(score * 1.4375 + 9.625, 1.0, 18.21875);
        weight[k] = float(uint16BitsToFloat16(uint16_t(uint(roundEven(t * 32.0)) << 5)));
        total += weight[k];
    }
    vec4 sum[8] = vec4[8](vec4(0), vec4(0), vec4(0), vec4(0), vec4(0), vec4(0), vec4(0), vec4(0));
    float inverse = 1.0 / total;
    for (uint k = 0; k < 64; k++) {
        float probability = float(F(f16(weight[k] * inverse)));
        [[unroll]] for (uint i = 0; i < 8; i++) sum[i] += probability * vec4(values[k][i]);
    }
    for (uint i = 0; i < 8; i++) o[pixel * (C / 4) + head * 8 + i] = F4(f16v4(sum[i]));
}
"""
)

# The bottleneck looks at the whole picture at once: first normalise, then attend.
GLOBAL_NORMALIZE = (
    COMMON
    + """
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Q { f16v4 qkv[]; };            // [token][Q, K, V][1024]
layout(std430, binding = 1) readonly buffer T { float scale[]; };
layout(push_constant) uniform P { uint tokens; };
void main() {
    uint index = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_WorkGroupSize.x * gl_NumWorkGroups.x;
    uint part = index % 3, head = index / 3 % 32, token = index / 96;
    if (token >= tokens) return;
    uint base = (token * 3 + part) * 256 + head * 8;
    float sum = 0.0;
    if (part < 2) for (uint i = 0; i < 8; i++) sum += dot(vec4(qkv[base + i]), vec4(qkv[base + i]));
    float s = part == 2 ? 1.0 : inversesqrt(max(sum, 6.198883056640625e-5));
    if (part == 0) s *= 5.65625 * scale[head];
    for (uint i = 0; i < 8; i++) qkv[base + i] = F4(f16v4(vec4(qkv[base + i]) * s));
}
"""
)

GLOBAL_ATTENTION = (
    COMMON
    + """
layout(local_size_x = 32) in;
layout(std430, binding = 0) readonly buffer Q { f16v4 qkv[]; };
layout(std430, binding = 1) writeonly buffer O { f16v4 o[]; };
layout(push_constant) uniform P { uint tokens; };
void main() {
    uint token = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x, head = gl_LocalInvocationID.x;
    if (token >= tokens) return;
    vec4 query[8], sum[8];
    for (uint i = 0; i < 8; i++) { query[i] = vec4(qkv[token * 768 + head * 8 + i]); sum[i] = vec4(0); }
    float total = 0.0;
    for (uint k = 0; k < tokens; k++) {
        uint base = k * 768 + 256 + head * 8;
        float score = 0.0;
        [[unroll]] for (uint i = 0; i < 8; i++) score += dot(query[i], vec4(qkv[base + i]));
        float t = (clamp(score * 0.09051513671875 + 1.708984375, 1.439453125, 1.9775390625) - 1.0) * 16.0;
        f16 weight = uint16BitsToFloat16(uint16_t(uint(roundEven(t * 64.0)) << 4));
        total += float(weight);
        float rounded = float(F(weight));
        [[unroll]] for (uint i = 0; i < 8; i++) sum[i] += rounded * vec4(qkv[base + 256 + i]);
    }
    for (uint i = 0; i < 8; i++) o[token * 256 + head * 8 + i] = F4(f16v4(sum[i] / total));
}
"""
)

POOL = (
    COMMON
    + """
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer X { f16v4 x[]; };
layout(std430, binding = 1) writeonly buffer O { f16v4 o[]; };
layout(push_constant) uniform P { uint width, height; };  // of the output
void main() {
    uint index = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_WorkGroupSize.x * gl_NumWorkGroups.x;
    uint pixel = index / (C / 4), c = index % (C / 4);
    if (pixel >= width * height) return;
    uint row = width * 2 * (C / 4), a = (pixel / width) * 2 * row + (pixel % width) * 2 * (C / 4) + c;
    o[index] = F4(f16v4((vec4(x[a]) + vec4(x[a + C / 4]) + vec4(x[a + row]) + vec4(x[a + row + C / 4])) * 0.25));
}
"""
)

# Doubles the size of `low` and adds the matching encoder features.
MERGE = (
    COMMON
    + """
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer L { f16v4 low[]; };
layout(std430, binding = 1) readonly buffer S { f16v4 skip[]; };
layout(std430, binding = 2) readonly buffer W { f16v4 scales[]; };  // [low, skip][C]
layout(std430, binding = 3) writeonly buffer O { f16v4 o[]; };
layout(push_constant) uniform P { uint width, height, round_output; };
void main() {
    uint index = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_WorkGroupSize.x * gl_NumWorkGroups.x;
    uint pixel = index / (C / 4), c = index % (C / 4);
    if (pixel >= width * height) return;
    uint source = (pixel / width / 2) * (width / 2) + (pixel % width) / 2;
    f16v4 v = f16v4(vec4(low[source * (C / 4) + c]) * vec4(scales[c]) + vec4(F4(skip[index])) * vec4(scales[C / 4 + c]));
    o[index] = round_output != 0 ? F4(v) : v;
}
"""
)

FIRST = (
    COMMON
    + """
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer I { f16v4 picture[]; };
layout(std430, binding = 1) readonly buffer G { f16v4 noise[]; };
layout(std430, binding = 2) readonly buffer W { f16v4 w[]; };        // [16 features][32]
layout(std430, binding = 3) writeonly buffer O { f16v4 o[]; };
layout(push_constant) uniform P { uint pixels; float style; };
void main() {
    uint pixel = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_WorkGroupSize.x * gl_NumWorkGroups.x;
    if (pixel >= pixels) return;
    vec3 c = (vec3(picture[pixel].xyz) - 0.5) * 0.125, g = vec3(noise[pixel].xyz);
    // In games features 2, 3 and 13 are the previous output moved along the motion vectors. A video has
    // no motion vectors, and without them that input makes colours drift: always use the picture itself.
    float f[16] = float[16](g.y, g.z, c.g, c.b, g.x, 1.0, style, 1.0, c.r, c.g, 1.0, 1.0, c.b, c.r, 1.0, 0.0);
    for (uint q = 0; q < 8; q++) {
        vec4 sum = vec4(0);
        for (uint i = 0; i < 16; i++) sum += f[i] * vec4(w[i * 8 + q]);
        o[pixel * 8 + q] = f16v4(sum);
    }
}
"""
)

LAST = (
    COMMON
    + """
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer X { f16v4 x[]; };
layout(std430, binding = 1) readonly buffer W { f16v4 w[]; };        // [3][32]
layout(std430, binding = 2) writeonly buffer O { f16v4 o[]; };
layout(push_constant) uniform P { uint pixels; };
void main() {
    uint pixel = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_WorkGroupSize.x * gl_NumWorkGroups.x;
    if (pixel >= pixels) return;
    vec3 sum = vec3(0);
    for (uint q = 0; q < 8; q++) {
        vec4 v = vec4(x[pixel * 8 + q]);
        sum += vec3(dot(v, vec4(w[q])), dot(v, vec4(w[8 + q])), dot(v, vec4(w[16 + q])));
    }
    o[pixel] = f16v4(f16vec3(sum), 0);
}
"""
)
