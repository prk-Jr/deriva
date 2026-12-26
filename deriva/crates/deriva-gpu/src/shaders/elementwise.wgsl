@group(0) @binding(0) var<uniform> params: vec4<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

fn relu(x: f32) -> f32 {
    return select(x, 0.0, x < 0.0);
}

fn stable_tanh(x: f32) -> f32 {
    let t = exp(-2.0 * abs(x));
    let y = (1.0 - t) / (1.0 + t);
    return select(y, -y, x < 0.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.x {
        return;
    }
    switch params.y {
        case 0u: { out[i] = a[i] + b[i]; }
        case 1u: { out[i] = a[i] * b[i]; }
        case 2u: { out[i] = relu(a[i]); }
        case 4u: { out[i] = relu(a[i] + b[i]); }
        default: { out[i] = stable_tanh(a[i]); }
    }
}
