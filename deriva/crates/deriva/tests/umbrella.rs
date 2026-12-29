//! The umbrella's modules are the course crates themselves, not copies:
//! values made through one path work with functions reached through another.

use deriva::prelude::*;

#[test]
fn every_part_is_reachable_through_one_name() {
    // Part I: the derivative of x² at 3 is 6.
    let slope = deriva::numerical::central_difference(|x| x * x, 3.0, 1e-5).unwrap();
    assert!((slope - 6.0).abs() < 1e-8);

    // Part II: d/dx (x · x) at 3 is 6.
    let x = deriva::autograd::Value::new(3.0);
    let y = &x * &x;
    y.backward();
    assert_eq!(x.grad(), 6.0);

    // Parts III and V: the Part V kernel agrees with the Part III product.
    let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let product = deriva::cpu::matmul::matmul(&a, &a).unwrap();
    assert_eq!(product.to_vec(), a.matmul(&a).unwrap().to_vec());

    // Part VI: the constructor is reachable; opening a device (which needs
    // a GPU) is left to Part VI's own tests.
    let _open: fn() -> Result<deriva::gpu::Gpu, deriva::gpu::OpenError> = deriva::gpu::Gpu::new;
    assert_eq!(deriva::gpu::MAX_ELEMENTS, 1 << 20);
}

#[test]
fn types_from_different_modules_fit_together() {
    // A Part IV dataset, a Part XI scaler and a Part VII model archive.
    let data = Dataset::new(
        Tensor::from_vec(vec![1.0, 2.0, 3.0, 5.0], &[2, 2]).unwrap(),
        vec![0, 1],
        2,
    )
    .unwrap();
    let scaler = Scaler::fit(&data).unwrap();
    let mlp = deriva::engine::model::Model::new(
        &[2, 3, 2],
        deriva::engine::model::HiddenActivation::Relu,
        Init::He,
        &mut Random::new(1),
    )
    .unwrap();
    let classes = vec!["a".to_string(), "b".to_string()];
    let model = TabularModel::new(classes, scaler, mlp).unwrap();
    let bytes = model.to_bytes().unwrap();
    assert_eq!(kind_of(&bytes).unwrap(), Kind::Tabular);

    // Part IX layers and Part X models through the prelude.
    let window = Window::new(4, 4, 3, 1, 1).unwrap();
    let conv = Conv2d::new(window, 1, 2, Init::He, &mut Random::new(2)).unwrap();
    assert_eq!(conv.parameter_count(), 9 * 2 + 2);
    let config = TransformerConfig {
        vocab: 3,
        dim: 4,
        heads: 1,
        layers: 1,
        hidden: 4,
        positions: true,
    };
    let transformer = Transformer::new(config, &mut Random::new(3)).unwrap();
    assert_eq!(transformer.forward(&[0, 2]).unwrap().shape(), [2, 3]);
}
