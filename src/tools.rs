use crate::tools::{
    calculator::implement::CalculatorTool, tool::Tool, web_search::implement::WebSearchTool,
};
use std::collections::HashMap;

pub type ToolBox = HashMap<String, Box<dyn Tool>>;

pub fn build_toolbox() -> ToolBox {
    let tools: [Box<dyn Tool>; _] = [Box::new(CalculatorTool), Box::new(WebSearchTool)];

    tools
        .into_iter()
        .map(|tool| (tool.name().into(), tool))
        .collect()
}

pub mod calculator;
pub mod tool;
pub mod web_search;
