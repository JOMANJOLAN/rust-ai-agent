use std::{fs, path::Path};

pub fn list_files(path: &str) -> anyhow::Result<String> {
    let path = Path::new(path);
    let mut dir_list = Vec::new();
    let mut file_list = Vec::new();

    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();

        if name.starts_with(".") {
            continue;
        }

        if entry.file_type()?.is_dir() {
            dir_list.push(format!("{}/", name));
        } else {
            file_list.push(name);
        }
    }

    dir_list.sort();
    file_list.sort();

    let mut list = format!("Directory: {}\n", path.display());
    list.extend(
        dir_list
            .iter()
            .chain(file_list.iter())
            .map(|item| format!(". {}\n", item)),
    );

    Ok(list)
}
