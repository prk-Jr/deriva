//! A small text format for labelled greyscale images.
//!
//! ```text
//! deriva-images 1
//! size 8 8
//! classes plus cross ell tee
//! 0,0.25,…,-0.125,plus
//! ```
//!
//! Line 1 names the format and its version, line 2 the rows and columns of
//! every image, line 3 the classes in label order (words on these lines are
//! separated by spaces). Each later line is one image: `rows · columns`
//! pixels, row by row, then its class name. A file for prediction may leave
//! out the class names, on every row.

use deriva_nn::Dataset;
use deriva_tensor::Tensor;

use crate::DataError;
use crate::csv::RowReader;

/// The first word of every image file.
pub const FORMAT: &str = "deriva-images";

/// The only version this reader understands.
pub const VERSION: u32 = 1;

/// The largest number of rows or columns accepted. A convolution over an
/// image of side `s` builds a selection matrix with about `9 s⁴` entries, so
/// larger images would need far more memory than the course's layers use.
pub const MAX_SIDE: usize = 32;

/// The largest number of classes accepted.
pub const MAX_CLASSES: usize = 256;

/// Images of one size, one per row of a dataset, with named classes.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageSet {
    height: usize,
    width: usize,
    classes: Vec<String>,
    data: Dataset,
}

impl ImageSet {
    /// Checks that the pieces fit together.
    ///
    /// # Errors
    ///
    /// [`DataError::Zero`] or [`DataError::TooLarge`] for a side outside
    /// `1..=MAX_SIDE`, [`DataError::ClassName`] for a name the file cannot
    /// hold, and [`DataError::Mismatch`] if the dataset's width is not
    /// `height · width` or its class count differs from `classes`.
    pub fn new(
        height: usize,
        width: usize,
        classes: Vec<String>,
        data: Dataset,
    ) -> Result<Self, DataError> {
        check_side("image rows", height)?;
        check_side("image columns", width)?;
        check_classes(&classes)?;
        let pixels = height * width;
        if data.width() != pixels {
            return Err(mismatch("pixels per image", pixels, data.width()));
        }
        if data.classes() != classes.len() {
            return Err(mismatch("classes", classes.len(), data.classes()));
        }
        Ok(Self {
            height,
            width,
            classes,
            data,
        })
    }

    /// Rows of every image.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Columns of every image.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The class names in label order.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// The images, one per row, and their labels.
    pub fn data(&self) -> &Dataset {
        &self.data
    }

    /// The file's text. Every pixel is written in Rust's shortest form that
    /// parses back to the same `f64`, so reading the text gives the same
    /// bits.
    pub fn to_text(&self) -> String {
        let mut text = format!(
            "{FORMAT} {VERSION}\nsize {} {}\nclasses {}\n",
            self.height,
            self.width,
            self.classes.join(" ")
        );
        let values = self.data.features().to_vec();
        let rows = values.chunks(self.height * self.width);
        for (pixels, &label) in rows.zip(self.data.labels()) {
            for value in pixels {
                text.push_str(&value.to_string());
                text.push(',');
            }
            text.push_str(&self.classes[label]);
            text.push('\n');
        }
        text
    }
}

/// What an image file holds: the size, the classes, the pixels and, if
/// every row has one, the labels. Files without labels are for prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageFile {
    height: usize,
    width: usize,
    classes: Vec<String>,
    images: Tensor,
    labels: Option<Vec<usize>>,
}

impl ImageFile {
    /// Rows of every image.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Columns of every image.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The class names in label order.
    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    /// The pixels, one image per row.
    pub fn images(&self) -> &Tensor {
        &self.images
    }

    /// The label of every image, if the file has labels.
    pub fn labels(&self) -> Option<&[usize]> {
        self.labels.as_deref()
    }

    /// The images as a labelled set, for training.
    ///
    /// # Errors
    ///
    /// [`DataError::MissingLabels`] if the file has no labels.
    pub fn into_set(self) -> Result<ImageSet, DataError> {
        let labels = self.labels.ok_or(DataError::MissingLabels)?;
        let data = Dataset::new(self.images, labels, self.classes.len())
            .expect("the reader checked rows, labels and finite values");
        ImageSet::new(self.height, self.width, self.classes, data)
    }
}

/// Reads an image file whose rows all have a label or all have none; the
/// first image decides.
///
/// # Errors
///
/// [`DataError::Header`] or [`DataError::UnsupportedVersion`] for a bad
/// header, [`DataError::Empty`] if no image follows it, and the first
/// invalid row as for [`crate::parse_table`].
pub fn read_image_file(text: &str) -> Result<ImageFile, DataError> {
    let lines: Vec<&str> = text.lines().collect();
    let line = |index: usize| lines.get(index).copied().unwrap_or("");
    let words = |index: usize| line(index).split_whitespace().collect::<Vec<_>>();

    match words(0)[..] {
        [format, "1"] if format == FORMAT => {}
        [format, version] if format == FORMAT => {
            let found = version.to_string();
            return Err(DataError::UnsupportedVersion { found });
        }
        _ => return Err(header(1, "deriva-images 1", line(0))),
    }

    let expected_size = "size <rows> <columns>";
    let (height, width) = match words(1)[..] {
        ["size", rows, columns] => match (rows.parse(), columns.parse()) {
            (Ok(rows), Ok(columns)) => (rows, columns),
            _ => return Err(header(2, expected_size, line(1))),
        },
        _ => return Err(header(2, expected_size, line(1))),
    };
    check_side("image rows", height)?;
    check_side("image columns", width)?;

    let classes: Vec<String> = match words(2)[..] {
        ["classes", ref names @ ..] if !names.is_empty() => {
            names.iter().map(|name| name.to_string()).collect()
        }
        _ => return Err(header(3, "classes <name> <name> …", line(2))),
    };
    check_classes(&classes)?;

    let end = lines
        .iter()
        .rposition(|row| !row.is_empty())
        .map_or(0, |last| last + 1);
    if end <= 3 {
        return Err(DataError::Empty);
    }
    let pixels = height * width;
    let labeled = match lines[3].split(',').count() {
        found if found == pixels + 1 => true,
        found if found == pixels => false,
        found => {
            let (line, expected) = (4, pixels + 1);
            return Err(DataError::Fields {
                line,
                expected,
                found,
            });
        }
    };
    let mut reader = RowReader::new(pixels, labeled);
    for (index, row) in lines[3..end].iter().enumerate() {
        reader.push(row, index + 4)?;
    }
    let table = reader.finish();
    let labels = match labeled {
        true => Some(table.to_dataset(&classes)?.labels().to_vec()),
        false => None,
    };
    Ok(ImageFile {
        height,
        width,
        classes,
        images: table.features(),
        labels,
    })
}

/// Reads an image file in which every image has a label.
///
/// # Errors
///
/// As [`read_image_file`], and [`DataError::MissingLabels`] for a file
/// without labels.
pub fn read_images(text: &str) -> Result<ImageSet, DataError> {
    read_image_file(text)?.into_set()
}

fn check_side(what: &'static str, side: usize) -> Result<(), DataError> {
    if side == 0 {
        return Err(DataError::Zero { what });
    }
    if side > MAX_SIDE {
        let limit = MAX_SIDE;
        return Err(DataError::TooLarge {
            what,
            value: side,
            limit,
        });
    }
    Ok(())
}

fn check_classes(classes: &[String]) -> Result<(), DataError> {
    if classes.len() > MAX_CLASSES {
        return Err(DataError::TooLarge {
            what: "classes",
            value: classes.len(),
            limit: MAX_CLASSES,
        });
    }
    for (index, name) in classes.iter().enumerate() {
        let bad = |c: char| c.is_whitespace() || c == ',' || c == '"';
        if name.is_empty() || name.contains(bad) || classes[..index].contains(name) {
            return Err(DataError::ClassName { name: name.clone() });
        }
    }
    Ok(())
}

fn header(line: usize, expected: &'static str, found: &str) -> DataError {
    DataError::Header {
        line,
        expected,
        found: found.to_string(),
    }
}

fn mismatch(what: &'static str, expected: usize, found: usize) -> DataError {
    DataError::Mismatch {
        what,
        expected,
        found,
    }
}
