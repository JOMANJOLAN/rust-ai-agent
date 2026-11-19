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
        tracing::info!("Attempting to delete: {}", args.file_path);
        std::fs::remove_file(&args.file_path)
            .inspect(|_| tracing::info!("Successfully deleted: {}", args.file_path))
            .map(|_| format!("File {} has been deleted.", args.file_path))
            .inspect_err(|err| tracing::error!("Failed to delete {}: {}", args.file_path, err))
            .map_err(|err| anyhow::anyhow!("Failed to delete {}: {}", args.file_path, err))
    }
}
