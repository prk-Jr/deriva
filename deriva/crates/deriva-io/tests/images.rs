//! The image format: exact round trips and strict headers.

use deriva_io::DataError;
use deriva_io::images::{ImageSet, MAX_SIDE, read_image_file, read_images};
use deriva_nn::{Dataset, Random};
use deriva_tensor::Tensor;

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| name.to_string()).collect()
}

/// Two 2×3 images with awkward values: thirds, a tiny number, negative zero.
fn small() -> ImageSet {
    let pixels = vec![
        1.0 / 3.0,
        -0.0,
        1e-300,
        0.1,
        2.5,
        -7.0,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        1.0,
    ];
    let data = Dataset::new(Tensor::from_vec(pixels, &[2, 6]).unwrap(), vec![1, 0], 2).unwrap();
    ImageSet::new(2, 3, names(&["dot", "bar"]), data).unwrap()
}

#[test]
fn the_text_starts_with_a_versioned_header() {
    let text = small().to_text();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[..3],
        ["deriva-images 1", "size 2 3", "classes dot bar"]
    );
    assert_eq!(lines[4], "0,1,0,1,0,1,dot");
    assert_eq!(lines.len(), 5);
}

#[test]
fn reading_the_text_gives_back_the_same_bits() {
    let original = small();
    let read = read_images(&original.to_text()).unwrap();
    assert_eq!((read.height(), read.width()), (2, 3));
    assert_eq!(read.classes(), original.classes());
    assert_eq!(read.data().labels(), original.data().labels());
    let bits =
        |set: &ImageSet| -> Vec<u64> { set.data().features().iter().map(f64::to_bits).collect() };
    assert_eq!(bits(&read), bits(&original));
}

#[test]
fn noisy_values_survive_a_round_trip() {
    let mut random = Random::new(5);
    let pixels: Vec<f64> = (0..64 * 10).map(|_| random.normal()).collect();
    let labels = (0..10).map(|i| i % 4).collect();
    let data = Dataset::new(Tensor::from_vec(pixels, &[10, 64]).unwrap(), labels, 4).unwrap();
    let set = ImageSet::new(8, 8, names(&["plus", "cross", "ell", "tee"]), data).unwrap();
    let read = read_images(&set.to_text()).unwrap();
    assert_eq!(read, set);
}

#[test]
fn headers_are_checked_line_by_line() {
    let body = "0,1,a\n";
    let header = |line, expected: &'static str, found: &str| DataError::Header {
        line,
        expected,
        found: found.to_string(),
    };
    let cases = [
        (
            format!("P2\nsize 1 2\nclasses a\n{body}"),
            header(1, "deriva-images 1", "P2"),
        ),
        (
            format!("deriva-images\nsize 1 2\nclasses a\n{body}"),
            header(1, "deriva-images 1", "deriva-images"),
        ),
        (
            format!("deriva-images2\nsize 1 2\nclasses a\n{body}"),
            header(1, "deriva-images 1", "deriva-images2"),
        ),
        (
            format!("deriva-images 2\nsize 1 2\nclasses a\n{body}"),
            DataError::UnsupportedVersion {
                found: "2".to_string(),
            },
        ),
        (
            format!("deriva-images 1\nsize 1\nclasses a\n{body}"),
            header(2, "size <rows> <columns>", "size 1"),
        ),
        (
            format!("deriva-images 1\nsize 1 two\nclasses a\n{body}"),
            header(2, "size <rows> <columns>", "size 1 two"),
        ),
        (
            format!("deriva-images 1\nsize 1 2\nlabels a\n{body}"),
            header(3, "classes <name> <name> …", "labels a"),
        ),
        (
            "deriva-images 1\nsize 1 2\nclasses a\n\n".to_string(),
            DataError::Empty,
        ),
        (
            format!("deriva-images 1\nsize 0 2\nclasses a\n{body}"),
            DataError::Zero { what: "image rows" },
        ),
        (
            format!("deriva-images 1\nsize 1 33\nclasses a\n{body}"),
            DataError::TooLarge {
                what: "image columns",
                value: 33,
                limit: MAX_SIDE,
            },
        ),
        (
            format!("deriva-images 1\nsize 1 2\nclasses a a\n{body}"),
            DataError::ClassName {
                name: "a".to_string(),
            },
        ),
        (
            format!("deriva-images 1\nsize 1 2\nclasses a\n{body}0,1,b\n"),
            DataError::UnknownLabel {
                line: 5,
                label: "b".to_string(),
            },
        ),
        (
            format!("deriva-images 1\nsize 1 2\nclasses a\n{body}0,a\n"),
            DataError::Fields {
                line: 5,
                expected: 3,
                found: 2,
            },
        ),
    ];
    for (text, expected) in cases {
        assert_eq!(read_images(&text).unwrap_err(), expected, "{text:?}");
    }
}

#[test]
fn new_sets_refuse_pieces_that_do_not_fit() {
    let data = small().data().clone();
    let mismatch = |what, expected, found| DataError::Mismatch {
        what,
        expected,
        found,
    };
    let two = names(&["dot", "bar"]);
    assert_eq!(
        ImageSet::new(3, 3, two.clone(), data.clone()),
        Err(mismatch("pixels per image", 9, 6))
    );
    assert_eq!(
        ImageSet::new(2, 3, names(&["dot", "bar", "box"]), data.clone()),
        Err(mismatch("classes", 3, 2))
    );
    for bad in ["", "two words", "a,b", "\"q\""] {
        let classes = names(&["dot", bad]);
        let expected = DataError::ClassName {
            name: bad.to_string(),
        };
        assert_eq!(ImageSet::new(2, 3, classes, data.clone()), Err(expected));
    }
    let most: Vec<String> = (0..256).map(|i| format!("c{i}")).collect();
    let wide = Dataset::new(Tensor::zeros(&[1, MAX_SIDE]).unwrap(), vec![0], 256).unwrap();
    assert!(ImageSet::new(1, MAX_SIDE, most, wide).is_ok());
    let many: Vec<String> = (0..257).map(|i| format!("c{i}")).collect();
    let expected = DataError::TooLarge {
        what: "classes",
        value: 257,
        limit: 256,
    };
    assert_eq!(ImageSet::new(2, 3, many, data.clone()), Err(expected));
    let tall = ImageSet::new(1, 3, two.clone(), data.clone());
    assert_eq!(tall, Err(mismatch("pixels per image", 3, 6)));
    assert_eq!(
        ImageSet::new(2, 0, two, data),
        Err(DataError::Zero {
            what: "image columns"
        })
    );
}

#[test]
fn prediction_files_may_leave_out_every_label() {
    let text = "deriva-images 1\nsize 1 2\nclasses a b\n0,1\n0.5,-2\n";
    let file = read_image_file(text).unwrap();
    assert_eq!((file.height(), file.width()), (1, 2));
    assert_eq!(file.labels(), None);
    assert_eq!(file.images().to_vec(), [0.0, 1.0, 0.5, -2.0]);
    assert_eq!(read_images(text), Err(DataError::MissingLabels));
    let labelled = read_image_file("deriva-images 1\nsize 1 2\nclasses a b\n0,1,b\n").unwrap();
    assert_eq!(labelled.labels(), Some(&[1][..]));
    assert_eq!(labelled.into_set().unwrap().data().labels(), [1]);
}

#[test]
fn every_row_must_agree_with_the_first() {
    let mixed = "deriva-images 1\nsize 1 2\nclasses a\n0,1\n0,1,a\n";
    let expected = DataError::Fields {
        line: 5,
        expected: 2,
        found: 3,
    };
    assert_eq!(read_image_file(mixed).unwrap_err(), expected);
    let short = "deriva-images 1\nsize 1 2\nclasses a\n0\n";
    let expected = DataError::Fields {
        line: 4,
        expected: 3,
        found: 1,
    };
    assert_eq!(read_image_file(short).unwrap_err(), expected);
}

#[test]
fn header_words_may_be_separated_by_several_spaces() {
    let text = "deriva-images  1\nsize 1  2\nclasses  a   b\n0,1,b\n";
    let set = read_images(text).unwrap();
    assert_eq!(set.classes(), ["a", "b"]);
    let extra = "deriva-images 1 beta\nsize 1 2\nclasses a\n0,1,a\n";
    let expected = DataError::Header {
        line: 1,
        expected: "deriva-images 1",
        found: "deriva-images 1 beta".to_string(),
    };
    assert_eq!(read_images(extra).unwrap_err(), expected);
    let nameless = "deriva-images 1\nsize 1 2\nclasses\n0,1\n";
    assert!(matches!(
        read_images(nameless).unwrap_err(),
        DataError::Header { line: 3, .. }
    ));
}
