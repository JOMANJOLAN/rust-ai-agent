use crate::{
    agent::ExecutionContext,
    tools::{files_list::execute::list_files, tool::Tool},
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use std::convert::identity;

#[derive(Debug, Deserialize, JsonSchema)]
pub struct ListFilesArgs {
    #[serde(default = "default_path")]
    pub path: String,
}

fn default_path() -> String {
    ".".into()
}

pub struct ListFilesTool;

#[async_trait::async_trait]
impl Tool for ListFilesTool {
    fn name(&self) -> &str {
        "list_files"
    }

    fn description(&self) -> &str {
        "List files and directories at a given path, directories listed first."
    }

    fn parameters(&self) -> Value {
        serde_json::to_value(schemars::schema_for!(ListFilesArgs))
            .expect("Schema is always serializable.")
    }

    async fn execute(
        &self,
        args_json: &str,
        _context: &ExecutionContext,
    ) -> anyhow::Result<String> {
        let args = serde_json::from_str::<ListFilesArgs>(args_json)?;
        Ok(list_files(&args.path).map_or_else(|err| format!("Error: {}", err), identity))
    }
}
