//! Reading a training text.

use deriva_io::DataError;
use deriva_io::corpus::{Corpus, MAX_VOCABULARY};

#[test]
fn the_text_is_normalized_and_encoded() {
    let corpus = Corpus::from_bytes(b"abca\r\nb  \n\n", 3).unwrap();
    assert_eq!(corpus.text(), "abca\nb");
    assert_eq!(corpus.vocabulary().len(), 4); // \n, a, b, c
    assert_eq!(corpus.ids(), [1, 2, 3, 1, 0, 2]);
    assert_eq!(corpus.vocabulary().decode(corpus.ids()), corpus.text());
}

#[test]
fn bad_texts_are_refused_with_a_reason() {
    assert_eq!(Corpus::from_bytes(b" \n\t\n", 1), Err(DataError::Empty));
    let short = DataError::TooShort {
        characters: 3,
        needed: 4,
    };
    assert_eq!(Corpus::from_bytes(b"abc", 4), Err(short));
    assert!(Corpus::from_bytes(b"abcd", 4).is_ok());
    let invalid = Corpus::from_bytes(b"ok\nstill ok\nbad \xff byte", 1);
    assert_eq!(invalid, Err(DataError::NotText { line: 3 }));
}

#[test]
fn huge_vocabularies_are_refused() {
    let text: String = (0..=MAX_VOCABULARY as u32)
        .map(|i| char::from_u32(0x4e00 + i).unwrap())
        .collect();
    let expected = DataError::TooLarge {
        what: "distinct characters",
        value: MAX_VOCABULARY + 1,
        limit: MAX_VOCABULARY,
    };
    assert_eq!(Corpus::from_bytes(text.as_bytes(), 1), Err(expected));
    let fits: String = text.chars().skip(1).collect();
    assert!(Corpus::from_bytes(fits.as_bytes(), 1).is_ok());
}
