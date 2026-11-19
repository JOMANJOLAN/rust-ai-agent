use std::{
    fs::{self, File},
    io,
    path::Path,
};
use zip::ZipArchive;

pub fn unzip(zip_path: &str, extract_to: Option<&str>) -> anyhow::Result<String> {
    let zip_path = Path::new(zip_path);
    if !zip_path.exists() {
        anyhow::bail!("File not found: {}", zip_path.display());
    }
    let extract_to = match extract_to {
        Some(dir) => Path::new(dir),
        None => &zip_path.with_extension(""),
    };

    let file = File::open(zip_path)?;
    fs::create_dir_all(extract_to)?;

    let mut archive = ZipArchive::new(file)?;

    let mut names = Vec::<String>::with_capacity(archive.len());
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let name = entry.name()?;
        let out_path = extract_to.join(&*name);
        names.push(name.into());

        if entry.is_dir() {
            fs::create_dir_all(out_path)?;
        } else {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut out_file = File::create(out_path)?;
            io::copy(&mut entry, &mut out_file)?;
        }
    }

    let mut summary = format!(
        "Extract {} files to {}/

Contents:
",
        names.len(),
        extract_to.display()
    );
    for name in names.iter().take(20) {
        summary.push_str(&format!(". - {}\n", name));
    }
    if names.len() > 20 {
        summary.push_str(&format!(" ... and {} more files\n", names.len() - 20));
    }

    Ok(summary)
}
