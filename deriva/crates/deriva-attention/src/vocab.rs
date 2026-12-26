//! Characters as numbered tokens.

use std::fmt;

/// A character that is not in the vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnknownCharacter {
    /// The character.
    pub character: char,
    /// Its position in the text, counted in characters from 0.
    pub position: usize,
}

impl fmt::Display for UnknownCharacter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "character {:?} at position {} is not in the vocabulary",
            self.character, self.position
        )
    }
}

impl std::error::Error for UnknownCharacter {}

/// The distinct characters of a text, in sorted order. A character's token
/// id is its position in that order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vocabulary {
    characters: Vec<char>,
}

impl Vocabulary {
    /// Every distinct character of `text`, sorted by code point.
    pub fn from_text(text: &str) -> Self {
        let mut characters: Vec<char> = text.chars().collect();
        characters.sort_unstable();
        characters.dedup();
        Self { characters }
    }

    /// The number of distinct tokens.
    pub fn len(&self) -> usize {
        self.characters.len()
    }

    /// Whether there are no tokens.
    pub fn is_empty(&self) -> bool {
        self.characters.is_empty()
    }

    /// The token id of one character, if it is in the vocabulary.
    pub fn id(&self, character: char) -> Option<usize> {
        self.characters.binary_search(&character).ok()
    }

    /// The token ids of every character of `text`.
    ///
    /// # Errors
    ///
    /// [`UnknownCharacter`] for the first character not in the vocabulary.
    pub fn encode(&self, text: &str) -> Result<Vec<usize>, UnknownCharacter> {
        text.chars()
            .enumerate()
            .map(|(position, character)| {
                self.id(character).ok_or(UnknownCharacter {
                    character,
                    position,
                })
            })
            .collect()
    }

    /// The characters of some token ids. An id outside the vocabulary
    /// becomes `'?'`.
    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter()
            .map(|&id| self.characters.get(id).copied().unwrap_or('?'))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_follow_sorted_order_and_round_trip() {
        let vocab = Vocabulary::from_text("hello");
        assert_eq!(vocab.len(), 4); // e, h, l, o
        assert_eq!(vocab.encode("hello").unwrap(), [1, 0, 2, 2, 3]);
        assert_eq!(vocab.decode(&[1, 0, 2, 2, 3]), "hello");
        assert_eq!(vocab.decode(&[9]), "?");
        assert!(!vocab.is_empty() && Vocabulary::from_text("").is_empty());
    }

    #[test]
    fn unknown_characters_are_reported_with_their_position() {
        let error = Vocabulary::from_text("ab").encode("abc").unwrap_err();
        let expected = UnknownCharacter {
            character: 'c',
            position: 2,
        };
        assert_eq!(error, expected);
        assert_eq!(
            error.to_string(),
            "character 'c' at position 2 is not in the vocabulary"
        );
    }
}
