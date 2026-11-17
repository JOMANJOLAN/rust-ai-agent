pub fn fixed_length_chunking(
    text: &str,
    chunk_size: usize,
    overlap: usize,
) -> anyhow::Result<Vec<String>> {
    if chunk_size <= overlap {
        anyhow::bail!("chunk_size greater than overlap");
    }
    if chunk_size == 0 {
        anyhow::bail!("chunk_size cannot be 0");
    }

    let chars = text.chars().collect::<Vec<_>>();

    let mut chunks = Vec::new();
    let mut start = 0;

    while start < chars.len() {
        let end = chars.len().min(start + chunk_size);
        let chunk = chars[start..end].iter().collect::<String>();
        if !chunk.trim().is_empty() {
            chunks.push(chunk);
        }
        if end == chars.len() {
            break;
        }
        start = end - overlap;
    }

    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_chunking() {
        let text = "abcdefghijklmnopqrstuvwxyz";
        let chunks = fixed_length_chunking(text, 10, 2).unwrap();
        assert_eq!(chunks, vec!["abcdefghij", "ijklmnopqr", "qrstuvwxyz",]);
    }

    #[test]
    fn test_short_text() {
        let text = "hello";
        let chunks = fixed_length_chunking(text, 100, 10).unwrap();
        assert_eq!(chunks, vec!["hello"]);
    }

    #[test]
    fn test_exact_size_text() {
        let text = "1234567890";
        let chunks = fixed_length_chunking(text, 10, 2).unwrap();
        assert_eq!(chunks, vec!["1234567890"]);
    }

    #[test]
    fn test_overlap() {
        let text = "abcdefghijklmnop";
        let chunks = fixed_length_chunking(text, 6, 2).unwrap();
        assert_eq!(chunks, vec!["abcdef", "efghij", "ijklmn", "mnop",]);
    }

    #[test]
    fn test_empty_text() {
        let chunks = fixed_length_chunking("", 10, 2).unwrap();
        assert!(chunks.is_empty());
    }

    #[test]
    #[should_panic]
    fn test_zero_chunk_size() {
        let chunks = fixed_length_chunking("hello", 0, 0).unwrap();
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_chinese_utf8_boundary() {
        let text = "你好世界你好世界";
        let chunks = fixed_length_chunking(text, 4, 1).unwrap();
        for chunk in &chunks {
            // Important:
            // every chunk must be valid UTF-8
            assert!(std::str::from_utf8(chunk.as_bytes()).is_ok());
        }
    }

    #[test]
    fn test_no_replacement_character() {
        let text = "你好世界";
        let chunks = fixed_length_chunking(text, 4, 1).unwrap();
        for chunk in chunks {
            assert!(
                !chunk.contains('�'),
                "chunk contains invalid UTF-8 replacement character"
            );
        }
    }
}
