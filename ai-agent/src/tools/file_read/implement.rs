use crate::{
    agent::ExecutionContext,
    tools::{file_read::execute::read_file, tool::Tool},
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::convert::identity;

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ReadFileArgs {
    pub file_path: String,

    #[serde(default = "default_start")]
    pub start_line: usize,

    #[serde(default = "default_end")]
    pub end_line: isize,
}

fn default_start() -> usize {
    1
}

fn default_end() -> isize {
    -1
}

pub struct ReadFileTool;

#[async_trait::async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &str {
        "read_file"
    }

    fn description(&self) -> &str {
        concat!(
            "Read a text file (returned with line numbers, optional closed line range `start_line ..= end_line`).",
            "Lines are 1-indexed. Positive `end_line` = inclusive end line; negative `end_line` resolves to an end line counted backward from the file end, then forms the closed range.",
            "CSV files are returned as Markdown tables.",
        )
    }

    fn parameters(&self) -> Value {
        serde_json::to_value(schemars::schema_for!(ReadFileArgs))
            .expect("Schema is always serializable.")
    }

    async fn execute(
        &self,
        args_json: &str,
        _context: &ExecutionContext,
    ) -> anyhow::Result<String> {
        let args = serde_json::from_str::<ReadFileArgs>(args_json)?;
        Ok(read_file(&args.file_path, args.start_line, args.end_line)
            .map_or_else(|err| format!("Error: {}", err), identity))
    }
}
