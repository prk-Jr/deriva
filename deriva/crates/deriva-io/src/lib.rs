//! Data files and model files for the Deriva engine.
//!
//! - Readers for comma-separated tables ([`parse_table`]), a small image
//!   format ([`read_images`]) and text corpora ([`Corpus`]). Every reader is
//!   strict and names the line of the first problem.
//! - Versioned files for the three kinds of model the course builds: an MLP
//!   on tables ([`TabularModel`]), a CNN on images ([`ImageModel`]) and a
//!   character transformer ([`TextModel`]). Loading checks the header, the
//!   version, every size and every number before a model is returned.
//!
//! ```
//! use deriva_io::{Columns, parse_table};
//! let table = parse_table("5.1,3.5,setosa\n6.2,2.9,versicolor\n", false, Columns::Labeled)?;
//! let classes = table.classes();
//! let data = table.to_dataset(&classes)?;
//! assert_eq!((data.examples(), data.width(), data.labels()), (2, 2, &[0, 1][..]));
//! # Ok::<(), deriva_io::DataError>(())
//! ```

pub mod archive;
pub mod corpus;
pub mod csv;
pub mod error;
pub mod image_model;
pub mod images;
pub mod scale;
pub mod tabular;
pub mod text_model;

pub use archive::{ArchiveError, Kind, kind_of};
pub use corpus::Corpus;
pub use csv::{Columns, Table, parse_table};
pub use error::DataError;
pub use image_model::{CnnLayer, CnnSpec, ImageModel};
pub use images::{ImageFile, ImageSet, read_image_file, read_images};
pub use scale::Scaler;
pub use tabular::TabularModel;
pub use text_model::TextModel;
