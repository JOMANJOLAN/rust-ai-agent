use std::{fs, path::Path};

pub fn read_file(file_path: &str, start_line: usize, end_line: isize) -> anyhow::Result<String> {
    let file_path = Path::new(file_path);

    match file_path.extension().and_then(|s| s.to_str()) {
        Some("csv") => read_csv_as_markdown(file_path),
        _ => read_text_with_line_numbers(file_path, start_line, end_line),
    }
}

fn read_csv_as_markdown(file_path: &Path) -> anyhow::Result<String> {
    let mut reader = csv::Reader::from_path(file_path)?;
    let headers = reader.headers()?;

    let mut markdown = String::new();
    markdown.push_str(&format!(
        "|{}\n",
        headers
            .iter()
            .map(|header| format!(" {} |", header))
            .collect::<String>()
    ));
    markdown.push_str(&format!("|{}\n", "---|".repeat(headers.len())));

    for record in reader.records() {
        markdown.push_str(&format!(
            "|{}\n",
            record?
                .iter()
                .map(|item| format!(" {} |", item))
                .collect::<String>()
        ));
    }

    Ok(markdown)
}

fn read_text_with_line_numbers(
    file_path: &Path,
    start_line: usize,
    end_line: isize,
) -> anyhow::Result<String> {
    let content = fs::read_to_string(file_path)?;
    let lines = content.lines().collect::<Vec<_>>();

    let start_line = start_line.saturating_sub(1);
    let end_line = if end_line < 0 {
        (start_line as isize).max(lines.len() as isize + end_line + 1) as usize
    } else {
        lines.len().min(end_line as usize)
    };

    Ok(lines[start_line..end_line]
        .iter()
        .enumerate()
        .map(|(offset, line)| format!("{:>4} | {}\n", start_line + offset + 1, line))
        .collect::<String>())
}
