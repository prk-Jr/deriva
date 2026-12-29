//! The shared container: header, kinds and bounded reads.

use deriva_io::archive::{
    ArchiveError, HEADER, Kind, MAGIC, MAX_TEXT, Reader, VERSION, Writer, kind_of,
};
use deriva_tensor::{Tensor, Var};

fn sample() -> Vec<u8> {
    let mut writer = Writer::new(Kind::Image);
    writer.u8(7);
    writer.size("a size", 300).unwrap();
    writer.number("a number", -0.0).unwrap();
    writer.text("a word", "héllo").unwrap();
    writer.finish()
}

#[test]
fn the_header_holds_magic_version_and_kind() {
    let bytes = sample();
    assert_eq!(bytes[..8], MAGIC);
    assert_eq!(bytes[..8], *b"DRVAIO\0\0");
    assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), VERSION);
    assert_eq!((bytes[10], HEADER), (2, 11));
    assert_eq!(kind_of(&bytes).unwrap(), Kind::Image);
    // One byte, a u32, an f64, then a u32 length and six UTF-8 bytes.
    assert_eq!(bytes.len(), HEADER + 1 + 4 + 8 + 4 + 6);
}

#[test]
fn a_reader_gives_back_what_the_writer_wrote() {
    let bytes = sample();
    let mut reader = Reader::new(&bytes, Kind::Image).unwrap();
    assert_eq!(reader.u8().unwrap(), 7);
    assert_eq!(reader.size("a size", 300).unwrap(), 300);
    let zero = reader.number("a number").unwrap();
    assert_eq!(zero.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(reader.text("a word").unwrap(), "héllo");
    assert_eq!(reader.remaining(), 0);
    reader.finish().unwrap();
}

#[test]
fn bad_headers_are_named() {
    let bytes = sample();
    assert!(matches!(
        kind_of(&bytes[..10]),
        Err(ArchiveError::BadHeader)
    ));
    let mut magic = bytes.clone();
    magic[0] = b'X';
    assert!(matches!(kind_of(&magic), Err(ArchiveError::BadHeader)));
    let mut last_magic = bytes.clone();
    last_magic[7] = 1;
    assert!(matches!(kind_of(&last_magic), Err(ArchiveError::BadHeader)));
    let mut version = bytes.clone();
    version[8] = 2;
    assert!(matches!(
        kind_of(&version),
        Err(ArchiveError::UnsupportedVersion(2))
    ));
    let mut kind = bytes.clone();
    kind[10] = 9;
    assert!(matches!(kind_of(&kind), Err(ArchiveError::UnknownKind(9))));
    for byte in [1, 3] {
        kind[10] = byte;
        assert!(kind_of(&kind).is_ok());
    }
    let error = Reader::new(&bytes, Kind::Text).err().unwrap();
    assert_eq!(
        error.to_string(),
        "expected a text model, found an image model"
    );
}

#[test]
fn every_read_is_checked() {
    let bytes = sample();
    let mut reader = Reader::new(&bytes, Kind::Image).unwrap();
    reader.u8().unwrap();
    let error = reader.size("a size", 299).unwrap_err();
    assert_eq!(
        error.to_string(),
        "a size is 300, more than the limit of 299"
    );

    let short = &bytes[..bytes.len() - 1];
    let mut reader = Reader::new(short, Kind::Image).unwrap();
    reader.u8().unwrap();
    reader.size("a size", 300).unwrap();
    reader.number("a number").unwrap();
    assert!(matches!(
        reader.text("a word"),
        Err(ArchiveError::Truncated)
    ));

    let mut long = bytes.clone();
    long.extend_from_slice(&[0, 0]);
    let mut reader = Reader::new(&long, Kind::Image).unwrap();
    reader.u8().unwrap();
    reader.size("a size", 300).unwrap();
    reader.number("a number").unwrap();
    reader.text("a word").unwrap();
    assert!(matches!(
        reader.finish(),
        Err(ArchiveError::TrailingBytes(2))
    ));
}

#[test]
fn non_finite_numbers_and_long_texts_are_refused_both_ways() {
    let mut writer = Writer::new(Kind::Text);
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            writer.number("a weight", value),
            Err(ArchiveError::NonFinite { what: "a weight" })
        ));
    }
    let long = "x".repeat(MAX_TEXT + 1);
    assert!(matches!(
        writer.text("a name", &long),
        Err(ArchiveError::TooLarge { .. })
    ));
    assert!(writer.text("a name", &long[1..]).is_ok());

    let mut bytes = Writer::new(Kind::Text).finish();
    bytes.extend_from_slice(&f64::NAN.to_le_bytes());
    bytes.extend_from_slice(&f64::NEG_INFINITY.to_le_bytes());
    bytes.extend_from_slice(&2_u32.to_le_bytes());
    bytes.extend_from_slice(&[0xff, 0xfe]);
    let mut reader = Reader::new(&bytes, Kind::Text).unwrap();
    for _ in 0..2 {
        assert!(matches!(
            reader.number("a weight"),
            Err(ArchiveError::NonFinite { .. })
        ));
    }
    assert_eq!(
        reader.text("a name").unwrap_err().to_string(),
        "a name is not valid UTF-8"
    );
}

#[test]
fn parameters_must_match_the_architecture() {
    let a = Var::new(Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap());
    let b = Var::new(Tensor::vector(&[0.5]));
    let mut writer = Writer::new(Kind::Image);
    writer.parameters(&[a.clone(), b.clone()]).unwrap();
    let bytes = writer.finish();
    // Count, then per parameter: rank, dimensions, numbers.
    assert_eq!(bytes.len(), HEADER + 4 + (1 + 8 + 48) + (1 + 4 + 8));

    let fresh = [
        Var::new(Tensor::zeros(&[2, 3]).unwrap()),
        Var::new(Tensor::zeros(&[1]).unwrap()),
    ];
    let mut reader = Reader::new(&bytes, Kind::Image).unwrap();
    reader.parameters(&fresh).unwrap();
    reader.finish().unwrap();
    assert_eq!(fresh[0].value().to_vec(), a.value().to_vec());
    assert_eq!(fresh[1].value().to_vec(), [0.5]);

    let transposed = [Var::new(Tensor::zeros(&[3, 2]).unwrap()), b.clone()];
    let error = Reader::new(&bytes, Kind::Image)
        .unwrap()
        .parameters(&transposed)
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "parameter 0 has shape [2, 3], the architecture needs [3, 2]"
    );
    let error = Reader::new(&bytes, Kind::Image)
        .unwrap()
        .parameters(std::slice::from_ref(&b))
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "the file holds 2 parameters, the architecture has 1"
    );

    let extra = [fresh[0].clone(), fresh[1].clone(), b.clone()];
    let error = Reader::new(&bytes, Kind::Image)
        .unwrap()
        .parameters(&extra)
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "the file holds 2 parameters, the architecture has 3"
    );

    a.set_value(Tensor::from_vec(vec![f64::NAN; 6], &[2, 3]).unwrap())
        .unwrap();
    let mut writer = Writer::new(Kind::Image);
    assert!(matches!(
        writer.parameters(&[a, b]),
        Err(ArchiveError::NonFinite {
            what: "a parameter"
        })
    ));
}
