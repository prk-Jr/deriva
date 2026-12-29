//! Reads the course's data files with deriva-io, writes a tiny image file,
//! and shows how a damaged row is reported.

use std::error::Error;
use std::fs;

use deriva_io::{Columns, Corpus, ImageSet, parse_table, read_images};
use deriva_nn::Dataset;
use deriva_tensor::Tensor;

const IRIS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../deriva-engine/data/iris.csv"
);
const TEXT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../deriva-attention/data/declaration.txt"
);

fn main() -> Result<(), Box<dyn Error>> {
    let table = parse_table(&fs::read_to_string(IRIS)?, false, Columns::Labeled)?;
    let classes = table.classes();
    let data = table.to_dataset(&classes)?;
    println!(
        "iris.csv: {} rows, {} numbers per row, classes {classes:?}",
        data.examples(),
        data.width()
    );

    let corpus = Corpus::from_bytes(&fs::read(TEXT)?, 34)?;
    println!(
        "declaration.txt: {} characters, {} distinct",
        corpus.ids().len(),
        corpus.vocabulary().len()
    );

    // A plus and a cross, 3×3 pixels each.
    let pixels = vec![
        0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, //
        1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.5,
    ];
    let images = Dataset::new(Tensor::from_vec(pixels, &[2, 9])?, vec![0, 1], 2)?;
    let names = vec!["plus".to_string(), "cross".to_string()];
    let set = ImageSet::new(3, 3, names, images)?;
    let text = set.to_text();
    print!("{text}");
    println!("read back identical: {}", read_images(&text)? == set);

    let damaged = "5.1,3.5,1.4,0.2,Iris-setosa\n4.9,3.0,1.4,O.2,Iris-setosa\n";
    match parse_table(damaged, false, Columns::Labeled) {
        Ok(_) => println!("the damaged rows were accepted"),
        Err(error) => println!("damaged rows: {error}"),
    }
    Ok(())
}
