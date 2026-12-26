@group(0) @binding(0) var<uniform> params: vec4<u32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.x {
        return;
    }
    let v = input[i];
    out[3u * i] = tanh(v);
    out[3u * i + 1u] = select(0.0, 1.0, v != v);
    out[3u * i + 2u] = max(v, 0.0);
}
