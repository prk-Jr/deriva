@group(0) @binding(0) var<uniform> dims: vec4<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> a_tile: array<array<f32, 8>, 8>;
var<workgroup> b_tile: array<array<f32, 8>, 8>;

@compute @workgroup_size(8, 8)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let row = id.y;
    let col = id.x;
    let m = dims.x;
    let k = dims.y;
    let n = dims.z;
    var total = 0.0;

    for (var start = 0u; start < k; start += 8u) {
        let a_col = start + local.x;
        let b_row = start + local.y;
        var a_entry = 0.0;
        var b_entry = 0.0;
        if row < m && a_col < k {
            a_entry = a[row * k + a_col];
        }
        if b_row < k && col < n {
            b_entry = b[b_row * n + col];
        }

        a_tile[local.y][local.x] = a_entry;
        b_tile[local.y][local.x] = b_entry;
        workgroupBarrier();

        for (var i = 0u; i < 8u; i += 1u) {
            total += a_tile[local.y][i] * b_tile[i][local.x];
        }
        workgroupBarrier();
    }

    if row < m && col < n {
        out[row * n + col] = total;
    }
}
