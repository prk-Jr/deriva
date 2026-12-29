//! The comma-separated reader: shapes, labels and every rejection.

use deriva_io::{Columns, DataError, parse_table};

const FLOWERS: &str = "5.1,3.5,1.4,0.2,Iris-setosa
7.0,3.2,4.7,1.4,Iris-versicolor
6.3,3.3,6.0,2.5,Iris-virginica
4.9,3.0,1.4,0.2,Iris-setosa
";

fn error(text: &str, header: bool, columns: Columns) -> DataError {
    parse_table(text, header, columns).unwrap_err()
}

#[test]
fn labeled_rows_become_a_dataset_with_sorted_classes() {
    let table = parse_table(FLOWERS, false, Columns::Labeled).unwrap();
    assert_eq!((table.rows(), table.width()), (4, 4));
    assert_eq!(table.lines(), [1, 2, 3, 4]);
    let classes = table.classes();
    assert_eq!(
        classes,
        ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
    );
    let data = table.to_dataset(&classes).unwrap();
    assert_eq!(data.labels(), [0, 1, 2, 0]);
    assert_eq!(data.classes(), 3);
    assert_eq!(data.features().shape(), [4, 4]);
    assert_eq!(data.features().to_vec()[4..8], [7.0, 3.2, 4.7, 1.4]);
}

#[test]
fn class_numbers_do_not_depend_on_row_order() {
    let reversed: String = FLOWERS.lines().rev().map(|l| format!("{l}\n")).collect();
    let a = parse_table(FLOWERS, false, Columns::Labeled).unwrap();
    let b = parse_table(&reversed, false, Columns::Labeled).unwrap();
    assert_eq!(a.classes(), b.classes());
}

#[test]
fn a_header_is_skipped_but_must_match_the_rows() {
    let text = format!("sl,sw,pl,pw,species\n{FLOWERS}");
    let table = parse_table(&text, true, Columns::Labeled).unwrap();
    assert_eq!((table.rows(), table.lines()[0]), (4, 2));
    let short = format!("sl,sw,species\n{FLOWERS}");
    let expected = DataError::Fields {
        line: 1,
        expected: 5,
        found: 3,
    };
    assert_eq!(error(&short, true, Columns::Labeled), expected);
    assert_eq!(error("a,b,c\n", true, Columns::Labeled), DataError::Empty);
}

#[test]
fn trailing_empty_lines_are_ignored_and_crlf_is_accepted() {
    let text = "1,2,a\r\n3,4,b\r\n\n\n";
    let table = parse_table(text, false, Columns::Labeled).unwrap();
    assert_eq!(table.rows(), 2);
    assert_eq!(table.labels().unwrap(), ["a", "b"]);
}

#[test]
fn known_widths_accept_rows_with_or_without_labels() {
    let unlabeled = parse_table("1,2\n3,4\n", false, Columns::Features(2)).unwrap();
    assert_eq!(unlabeled.labels(), None);
    assert_eq!(unlabeled.features().to_vec(), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        unlabeled.to_dataset(&["a".to_string()]),
        Err(DataError::MissingLabels)
    );
    let labeled = parse_table("1,2,a\n3,4,b\n", false, Columns::Features(2)).unwrap();
    assert_eq!(labeled.labels().unwrap(), ["a", "b"]);
    let expected = DataError::Fields {
        line: 1,
        expected: 3,
        found: 4,
    };
    assert_eq!(error("1,2,3,a\n", false, Columns::Features(2)), expected);
    let mixed = DataError::Fields {
        line: 2,
        expected: 2,
        found: 3,
    };
    assert_eq!(error("1,2\n3,4,b\n", false, Columns::Features(2)), mixed);
    let zero = DataError::Fields {
        line: 1,
        expected: 1,
        found: 1,
    };
    assert_eq!(error("1\n", false, Columns::Features(0)), zero);
}

#[test]
fn every_problem_names_its_line_and_field() {
    let cases = [
        ("", DataError::Empty),
        ("\n\n", DataError::Empty),
        ("1,a\n\n2,b\n", DataError::BlankLine { line: 2 }),
        (
            "7\n",
            DataError::Fields {
                line: 1,
                expected: 2,
                found: 1,
            },
        ),
        (
            "1,2,a\n3,b\n",
            DataError::Fields {
                line: 2,
                expected: 3,
                found: 2,
            },
        ),
        (
            "1,2,a\n3,x4,b\n",
            DataError::Number {
                line: 2,
                field: 2,
                text: "x4".to_string(),
            },
        ),
        (
            "1, 2,a\n",
            DataError::Number {
                line: 1,
                field: 2,
                text: " 2".to_string(),
            },
        ),
        ("1,NaN,a\n", DataError::NotFinite { line: 1, field: 2 }),
        ("inf,2,a\n", DataError::NotFinite { line: 1, field: 1 }),
        ("1,2,\"a\"\n", DataError::Quoted { line: 1, field: 3 }),
        ("1,2,\n", DataError::EmptyLabel { line: 1 }),
    ];
    for (text, expected) in cases {
        assert_eq!(error(text, false, Columns::Labeled), expected, "{text:?}");
    }
}

#[test]
fn unknown_labels_and_huge_rows_are_refused() {
    let table = parse_table("1,a\n2,c\n", false, Columns::Labeled).unwrap();
    let known = ["a".to_string(), "b".to_string()];
    let expected = DataError::UnknownLabel {
        line: 2,
        label: "c".to_string(),
    };
    assert_eq!(table.to_dataset(&known), Err(expected));
    let wide = format!("{}a\n", "1,".repeat(4097));
    let expected = DataError::TooLarge {
        what: "numbers per row",
        value: 4097,
        limit: 4096,
    };
    assert_eq!(error(&wide, false, Columns::Labeled), expected);
    let widest = format!("{}a\n", "1,".repeat(4096));
    assert!(parse_table(&widest, false, Columns::Labeled).is_ok());
}

#[test]
fn messages_read_like_sentences() {
    let message = error("1,2,a\n3,x4,b\n", false, Columns::Labeled).to_string();
    assert_eq!(message, "line 2, field 2: \"x4\" is not a number");
    let message = error("1,2,a\n3,b\n", false, Columns::Labeled).to_string();
    assert_eq!(message, "line 2: expected 3 fields, found 2");
}
