//! Equivalent-work CPU timings. Run in release with an explicit four-thread pool.
// Criterion generates an undocumented public entry point in this binary.
#![allow(missing_docs)]
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use deriva_cpu::layout::CHUNK;
use deriva_cpu::matmul::{Method, matmul_with};
use deriva_cpu::packing::pack_columns;
use deriva_cpu::{kernels, parallel, reductions, sequential};
use deriva_tensor::Tensor;
use std::hint::black_box;
use std::time::Duration;

fn benchmarks(c: &mut Criterion) {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let n = 262_144;
    let input: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();
    let tensor = Tensor::vector(&input);
    let mut output = vec![0.0; n];
    let mut group = c.benchmark_group("map");
    group.throughput(Throughput::Elements(n as u64));
    for (name, f) in [
        ("cheap", (|x: f64| x * 2.0 + 1.0) as fn(f64) -> f64),
        ("tanh", f64::tanh as fn(f64) -> f64),
    ] {
        // All variants apply the identical f to the identical input. Only the
        // tensor cases include output allocation and Tensor construction.
        let expected = sequential::map(&tensor, f);
        assert_eq!(pool.install(|| parallel::map(&tensor, f)), expected);
        group.bench_function(format!("{name}/sequential_reuse"), |b| {
            b.iter(|| {
                kernels::map_into(black_box(&mut output), black_box(&input), f);
                black_box(&output);
            })
        });
        group.bench_function(format!("{name}/rayon4_reuse"), |b| {
            b.iter(|| {
                pool.install(|| {
                    parallel::map_into(black_box(&mut output), black_box(&input), CHUNK, f);
                    black_box(&output);
                })
            })
        });
        group.bench_function(format!("{name}/sequential_tensor"), |b| {
            b.iter(|| black_box(sequential::map(black_box(&tensor), f)))
        });
        group.bench_function(format!("{name}/rayon4_tensor"), |b| {
            b.iter(|| pool.install(|| black_box(parallel::map(black_box(&tensor), f))))
        });
    }
    group.finish();
    let mut group = c.benchmark_group("sum");
    group.throughput(Throughput::Elements(n as u64));
    assert_eq!(
        sequential::sum(&tensor).to_bits(),
        pool.install(|| reductions::sum(&tensor)).to_bits()
    );
    group.bench_function("sequential", |b| {
        b.iter(|| black_box(sequential::sum(black_box(&tensor))))
    });
    group.bench_function("rayon4", |b| {
        b.iter(|| pool.install(|| black_box(reductions::sum(black_box(&tensor)))))
    });
    group.finish();
    let size = 96;
    let a = Tensor::arange(size * size)
        .map(|x| x / 1000.0)
        .reshape(&[size, size])
        .unwrap();
    let b = a.transpose(0, 1).unwrap().to_contiguous();
    let expected = matmul_with(Method::Textbook, &a, &b).unwrap();
    let mut group = c.benchmark_group("matmul96_end_to_end");
    group.throughput(Throughput::Elements((2 * size * size * size) as u64));
    for method in Method::ALL {
        assert_eq!(matmul_with(method, &a, &b).unwrap(), expected);
        group.bench_function(format!("{method:?}"), |bench| {
            bench.iter(|| {
                pool.install(|| {
                    black_box(matmul_with(method, black_box(&a), black_box(&b)).unwrap())
                })
            })
        });
    }
    group.finish();
    let data = b.to_vec();
    let mut packed = Vec::new();
    pack_columns(&mut packed, &data, size, size);
    let expected = packed.clone();
    let mut group = c.benchmark_group("pack96");
    group.throughput(Throughput::Elements((size * size) as u64));
    group.bench_function("reuse_capacity", |bench| {
        bench.iter(|| {
            pack_columns(black_box(&mut packed), black_box(&data), size, size);
            black_box(&packed);
        })
    });
    group.bench_function("allocate", |bench| {
        bench.iter(|| {
            let mut fresh = Vec::new();
            pack_columns(&mut fresh, black_box(&data), size, size);
            black_box(fresh);
        })
    });
    assert_eq!(packed, expected);
    group.finish();
}
criterion_group! { name=benches; config=Criterion::default().sample_size(10).warm_up_time(Duration::from_millis(100)).measurement_time(Duration::from_millis(200)); targets=benchmarks }
criterion_main!(benches);
