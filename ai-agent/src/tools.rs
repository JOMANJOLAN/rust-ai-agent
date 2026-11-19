use crate::tools::{
    calculator::implement::CalculatorTool,
    file_delete::implement::DeleteFileTool,
    file_read::implement::ReadFileTool,
    file_unzip::implement::UnzipFileTool,
    files_list::implement::ListFilesTool,
    image_analyze::implement::AnalyzeImageTool,
    mcp::{client::McpClient, tool::McpTool},
    tool::Tool,
    web_search::implement::WebSearchTool,
};
use std::{collections::HashMap, sync::Arc};

pub type ToolBox = HashMap<String, Box<dyn Tool>>;

pub async fn build_toolbox() -> anyhow::Result<ToolBox> {
    let mut tools: Vec<Box<dyn Tool>> = vec![Box::new(CalculatorTool), Box::new(WebSearchTool)];

    let mcp_client = Arc::new(McpClient::connect().await?);

    let iter = mcp_client
        .list_tools()
        .await?
        .into_iter()
        .map(|tool| Box::new(McpTool::new(Arc::clone(&mcp_client), tool)) as _);

    tools.extend(iter);

    Ok(into_toolbox(tools))
}

pub fn build_file_explorer_toolbox(vision_model: &str) -> ToolBox {
    let tools: Vec<Box<dyn Tool>> = vec![
        Box::new(UnzipFileTool),
        Box::new(ListFilesTool),
        Box::new(ReadFileTool),
        Box::new(DeleteFileTool),
        Box::new(AnalyzeImageTool::new(vision_model)),
    ];
    into_toolbox(tools)
}

fn into_toolbox(tools: Vec<Box<dyn Tool>>) -> ToolBox {
    tools
        .into_iter()
        .map(|tool| (tool.name().into(), tool))
        .collect()
}

pub mod calculator;
pub mod file_delete;
pub mod file_read;
pub mod file_unzip;
pub mod files_list;
pub mod image_analyze;
pub mod mcp;
pub mod tool;
pub mod web_search;
