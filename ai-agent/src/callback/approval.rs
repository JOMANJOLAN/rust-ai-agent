use crate::agent::{
    ExecutionContext,
    callback::{BeforeToolCallback, ToolCallView},
};
use std::{
    collections::HashSet,
    io::{self, Write},
};

pub struct ApprovalCallback {
    dangerous_tools: HashSet<String>,
}

impl ApprovalCallback {
    pub fn new(dangerous_tools: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            dangerous_tools: dangerous_tools.into_iter().map(Into::into).collect(),
        }
    }
}

#[async_trait::async_trait]
impl BeforeToolCallback for ApprovalCallback {
    async fn call(
        &self,
        _context: &ExecutionContext,
        tool_call: ToolCallView<'_>,
    ) -> Option<String> {
        if !self.dangerous_tools.contains(tool_call.name) {
            return None;
        }

        println!();
        println!("{}", "=".repeat(40));
        println!("About to perform a risky operation");
        println!("Tool: {}", tool_call.name);
        println!("Arguments: {}", tool_call.arguments);

        let approval = tokio::task::spawn_blocking::<_, io::Result<_>>(|| {
            print!("Execute or not?(y/n): ");
            io::stdout().flush()?;
            let mut input = String::new();
            io::stdin().read_line(&mut input)?;
            Ok(input.trim().eq_ignore_ascii_case("y"))
        })
        .await
        .unwrap_or(Ok(false))
        .unwrap_or(false);

        if approval {
            println!("Approved, go ahead");
            println!();
            None
        } else {
            println!("Rejected, skipping execution");
            println!();
            Some(format!("User denied execution of {}", tool_call.name))
        }
    }
}
