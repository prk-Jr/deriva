//! A text to train a character language model on.

use deriva_attention::Vocabulary;

use crate::DataError;

/// The largest number of distinct characters accepted. Every one becomes a
/// row of the embedding table and a column of the output layer.
pub const MAX_VOCABULARY: usize = 4096;

/// A text, its vocabulary and its token ids.
#[derive(Debug, Clone, PartialEq)]
pub struct Corpus {
    text: String,
    vocabulary: Vocabulary,
    ids: Vec<usize>,
}

impl Corpus {
    /// Reads UTF-8 bytes. Windows line endings (`\r\n`) become `\n`, and
    /// whitespace at the end is removed, so the same text gives the same
    /// tokens whatever editor saved it.
    ///
    /// # Errors
    ///
    /// [`DataError::NotText`] with the line of the first invalid byte,
    /// [`DataError::Empty`] for no characters, [`DataError::TooShort`] for
    /// fewer than `needed`, and [`DataError::TooLarge`] for more than
    /// [`MAX_VOCABULARY`] distinct characters.
    pub fn from_bytes(bytes: &[u8], needed: usize) -> Result<Self, DataError> {
        let text = std::str::from_utf8(bytes).map_err(|error| {
            let before = &bytes[..error.valid_up_to()];
            let line = 1 + before.iter().filter(|&&byte| byte == b'\n').count();
            DataError::NotText { line }
        })?;
        let text = text.replace("\r\n", "\n");
        let text = text.trim_end();
        let characters = text.chars().count();
        if characters == 0 {
            return Err(DataError::Empty);
        }
        if characters < needed {
            return Err(DataError::TooShort { characters, needed });
        }
        let vocabulary = Vocabulary::from_text(text);
        if vocabulary.len() > MAX_VOCABULARY {
            return Err(DataError::TooLarge {
                what: "distinct characters",
                value: vocabulary.len(),
                limit: MAX_VOCABULARY,
            });
        }
        let ids = vocabulary
            .encode(text)
            .expect("every character is in the text's own vocabulary");
        Ok(Self {
            text: text.to_string(),
            vocabulary,
            ids,
        })
    }

    /// The normalized text.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Its distinct characters.
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }

    /// The token id of every character.
    pub fn ids(&self) -> &[usize] {
        &self.ids
    }
}
