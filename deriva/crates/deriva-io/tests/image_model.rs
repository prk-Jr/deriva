//! The image model file: a checked architecture and every parameter.

mod support;

use deriva_io::archive::{ArchiveError, Kind, Writer};
use deriva_io::{CnnLayer, CnnSpec, ImageModel};
use deriva_nn::{Layer, Random};
use deriva_tensor::Tensor;
use support::{bits, every_prefix_fails, names};

fn classes() -> Vec<String> {
    names(&["plus", "cross", "ell", "tee"])
}

fn images() -> Tensor {
    let mut random = Random::new(3);
    let pixels = (0..3 * 64).map(|_| random.normal()).collect();
    Tensor::from_vec(pixels, &[3, 64]).unwrap()
}

#[test]
fn the_part_nine_network_has_the_part_nine_size() {
    let spec = CnnSpec::part_nine(8, 8, 4);
    // conv 1→8: 9·8 + 8; conv 8→16: 72·16 + 16; linear 16→4: 64 + 4.
    assert_eq!(spec.parameter_count().unwrap(), 80 + 1168 + 68);
    assert_eq!(spec.outputs().unwrap(), 4);
    let model = ImageModel::new(spec, classes(), &mut Random::new(7)).unwrap();
    assert_eq!(model.parameter_count(), 1316);
    assert_eq!(model.scores(&images()).unwrap().shape(), [3, 4]);
}

#[test]
fn a_reloaded_model_gives_bit_identical_scores() {
    let model =
        ImageModel::new(CnnSpec::part_nine(8, 8, 4), classes(), &mut Random::new(7)).unwrap();
    let bytes = model.to_bytes().unwrap();
    let loaded = ImageModel::from_bytes(&bytes).unwrap();
    assert_eq!(loaded.spec(), model.spec());
    assert_eq!(loaded.classes(), model.classes());
    let (before, after) = (
        model.scores(&images()).unwrap(),
        loaded.scores(&images()).unwrap(),
    );
    assert_eq!(bits(&before), bits(&after));
    assert_eq!(
        model.predict(&images()).unwrap(),
        loaded.predict(&images()).unwrap()
    );
    assert_eq!(loaded.to_bytes().unwrap(), bytes);
    assert_eq!(loaded.describe(), model.describe());
}

#[test]
fn every_layer_kind_survives_a_round_trip() {
    let spec = CnnSpec {
        height: 6,
        width: 5,
        layers: vec![
            CnnLayer::Conv {
                size: 2,
                step: 1,
                padding: 0,
                filters: 2,
            },
            CnnLayer::Relu,
            CnnLayer::AvgPool { size: 2, step: 1 },
            CnnLayer::Linear { outputs: 3 },
            CnnLayer::Relu,
            CnnLayer::Linear { outputs: 2 },
        ],
    };
    // conv: 4·2 + 2; the pooled 2×4×3 = 24 numbers feed 24·3 + 3; then 3·2 + 2.
    assert_eq!(spec.parameter_count().unwrap(), 10 + 75 + 8);
    let model = ImageModel::new(spec, names(&["a", "b"]), &mut Random::new(1)).unwrap();
    let loaded = ImageModel::from_bytes(&model.to_bytes().unwrap()).unwrap();
    assert_eq!(loaded.spec(), model.spec());
    let input = Tensor::from_vec((0..60).map(|i| i as f64 / 7.0).collect(), &[2, 30]).unwrap();
    assert_eq!(
        bits(&model.scores(&input).unwrap()),
        bits(&loaded.scores(&input).unwrap())
    );
}

#[test]
fn impossible_architectures_are_refused_before_building() {
    let conv = |size, padding, filters| CnnLayer::Conv {
        size,
        step: 1,
        padding,
        filters,
    };
    let message = |height, width, layers: Vec<CnnLayer>| {
        let spec = CnnSpec {
            height,
            width,
            layers,
        };
        spec.parameter_count().unwrap_err().to_string()
    };
    assert_eq!(
        message(0, 8, vec![CnnLayer::Relu]),
        "images of 0×8 pixels; each side must be between 1 and 32"
    );
    assert_eq!(
        message(8, 33, vec![CnnLayer::Relu]),
        "images of 8×33 pixels; each side must be between 1 and 32"
    );
    assert_eq!(
        message(8, 8, vec![]),
        "0 layers; a network needs between 1 and 64"
    );
    assert_eq!(
        message(8, 8, vec![CnnLayer::Relu; 65]),
        "65 layers; a network needs between 1 and 64"
    );
    assert_eq!(
        message(8, 8, vec![CnnLayer::Linear { outputs: 2 }, conv(3, 1, 4)]),
        "layer 1 needs an image, not a flat vector"
    );
    assert_eq!(
        message(
            8,
            8,
            vec![
                CnnLayer::GlobalAvgPool,
                CnnLayer::AvgPool { size: 2, step: 2 }
            ]
        ),
        "layer 1 needs an image, not a flat vector"
    );
    assert_eq!(
        message(8, 6, vec![CnnLayer::GlobalAvgPool]),
        "layer 0: global pooling needs a square image"
    );
    for layer in [conv(3, 3, 4), conv(3, 1, 0)] {
        assert_eq!(
            message(8, 8, vec![layer]),
            "layer 0: a convolution needs filters and padding below its size"
        );
    }
    assert_eq!(
        message(8, 8, vec![CnnLayer::Linear { outputs: 0 }]),
        "layer 0: a linear layer needs at least one output"
    );
    assert!(message(8, 8, vec![conv(9, 0, 1)]).contains("window"));
    assert_eq!(
        message(32, 32, vec![conv(5, 2, 8)]),
        "entries of the window matrices is 26214400, more than the limit of 16777216"
    );
    // 64 small convolutions have only 640 parameters, but each builds its own
    // 9,437,184-entry matrix: the second one already passes the limit.
    assert_eq!(
        message(32, 32, vec![conv(3, 1, 1); 64]),
        "entries of the window matrices is 18874368, more than the limit of 16777216"
    );
    // The Part IX network on 32×32 images needs about 11 million: allowed.
    assert!(CnnSpec::part_nine(32, 32, 4).parameter_count().is_ok());
    // A 3×3 window on 32×32 pixels needs 1024 · 1024 · 9 entries: allowed.
    let fits = CnnSpec {
        height: 32,
        width: 32,
        layers: vec![conv(3, 1, 8)],
    };
    assert_eq!(fits.parameter_count().unwrap(), 9 * 8 + 8);
    // The count, not a placeholder: 1024 · 4095 + 4095 = 4,197,375.
    assert_eq!(
        message(32, 32, vec![CnnLayer::Linear { outputs: 4095 }]),
        "parameter numbers is 4197375, more than the limit of 4194304"
    );
    // A 1×1 convolution with many filters has few parameters but huge
    // outputs: each 8×8 image would become 1,024 · 64 numbers.
    assert_eq!(
        message(8, 8, vec![conv(1, 0, 2000)]),
        "filters in a convolution is 2000, more than the limit of 1024"
    );
    assert_eq!(
        message(1, 1, vec![conv(1, 0, 1025)]),
        "filters in a convolution is 1025, more than the limit of 1024"
    );
    let most = CnnSpec {
        height: 1,
        width: 1,
        layers: vec![conv(1, 0, 1024)],
    };
    assert_eq!(most.parameter_count().unwrap(), 2048);
    assert_eq!(
        message(32, 32, vec![conv(1, 0, 1024)]),
        "numbers per image in a layer is 1048576, more than the limit of 65536"
    );
    // The patch matrix counts too: 64 channels · 1,024 positions · 9.
    assert_eq!(
        message(32, 32, vec![conv(1, 0, 64), conv(3, 1, 1)]),
        "numbers per image in a layer is 589824, more than the limit of 65536"
    );
    let wide = vec![CnnLayer::GlobalAvgPool, CnnLayer::Linear { outputs: 70000 }];
    assert_eq!(
        message(8, 8, wide),
        "numbers per image in a layer is 70000, more than the limit of 65536"
    );
    let spec = CnnSpec::part_nine(8, 8, 3);
    let error = ImageModel::new(spec, classes(), &mut Random::new(1))
        .err()
        .unwrap();
    assert_eq!(
        error.to_string(),
        "the network gives 3 scores for 4 classes"
    );
}

#[test]
fn damaged_files_are_refused() {
    let model =
        ImageModel::new(CnnSpec::part_nine(8, 8, 4), classes(), &mut Random::new(7)).unwrap();
    let bytes = model.to_bytes().unwrap();
    every_prefix_fails(&bytes, ImageModel::from_bytes);
    let mut long = bytes.clone();
    long.extend_from_slice(&[1, 2, 3]);
    assert!(matches!(
        ImageModel::from_bytes(&long),
        Err(ArchiveError::TrailingBytes(3))
    ));
    // After the class names: rows, columns, layer count, then the first tag.
    let first_tag = 11 + 4 + (4 + 4) + (4 + 5) + (4 + 3) + (4 + 3) + 12;
    assert_eq!(bytes[first_tag], 1);
    let mut tag = bytes.clone();
    tag[first_tag] = 6;
    assert_eq!(
        ImageModel::from_bytes(&tag).err().unwrap().to_string(),
        "unknown layer tag 6"
    );
    let mut filters = bytes.clone();
    // Eight filters become nine: the stored weights no longer fit.
    filters[first_tag + 13] = 9;
    assert!(ImageModel::from_bytes(&filters).is_err());
    let mut nan = bytes.clone();
    let last = nan.len() - 8;
    nan[last..].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(matches!(
        ImageModel::from_bytes(&nan),
        Err(ArchiveError::NonFinite { .. })
    ));
}

#[test]
fn a_huge_declared_network_is_refused_without_building_it() {
    // A valid header that promises 4 million parameters but holds none.
    let mut writer = Writer::new(Kind::Image);
    writer.size("classes", 1).unwrap();
    writer.text("a class name", "a").unwrap();
    for size in [32, 32, 1] {
        writer.size("a size", size).unwrap();
    }
    writer.u8(5);
    writer.size("outputs", 4000).unwrap();
    let error = ImageModel::from_bytes(&writer.finish()).err().unwrap();
    assert!(matches!(error, ArchiveError::Truncated));
}
