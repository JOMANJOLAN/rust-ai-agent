use crate::{
    agent::ExecutionContext,
    tools::{file_unzip::execute::unzip, tool::Tool},
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::convert::identity;

#[derive(Debug, Deserialize, JsonSchema)]
pub struct UnzipFileArgs {
    zip_path: String,

    #[serde(default)]
    extract_to: Option<String>,
}

pub struct UnzipFileTool;

#[async_trait::async_trait]
impl Tool for UnzipFileTool {
    fn name(&self) -> &str {
        "unzip_file"
    }

    fn description(&self) -> &str {
        "Extract a zip archive so its contents can be explored with list_files and read_file."
    }

    fn parameters(&self) -> Value {
        serde_json::to_value(schemars::schema_for!(UnzipFileArgs))
            .expect("Schema is always serializable.")
    }

    async fn execute(
        &self,
        args_json: &str,
        _context: &ExecutionContext,
    ) -> anyhow::Result<String> {
        let args = serde_json::from_str::<UnzipFileArgs>(args_json)?;
        Ok(unzip(&args.zip_path, args.extract_to.as_deref())
            .map_or_else(|err| format!("Error: {}", err), identity))
    }
}
