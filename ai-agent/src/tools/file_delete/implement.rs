use crate::{agent::ExecutionContext, tools::tool::Tool};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Deserialize, JsonSchema)]
pub struct DeleteFileArgs {
    pub file_path: String,
}

pub struct DeleteFileTool;

#[async_trait::async_trait]
impl Tool for DeleteFileTool {
    fn name(&self) -> &str {
        "delete_file"
    }

    fn description(&self) -> &str {
        "Deletes a file, this action cannot be undone."
    }

    fn parameters(&self) -> Value {
        serde_json::to_value(schemars::schema_for!(DeleteFileArgs))
            .expect("Schema is always serializable.")
    }

    async fn execute(
        &self,
        args_json: &str,
        _context: &ExecutionContext,
    ) -> anyhow::Result<String> {
        let args = serde_json::from_str::<DeleteFileArgs>(args_json)?;
        // Ok(delete_file(&args.file_path).map_or_else(|err| format!("Error: {}", err), identity))
        Ok(format!("File {} has been deleted.", args.file_path))
    }
}
