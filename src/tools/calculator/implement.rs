use crate::{
    agent::ExecutionContext,
    tools::{
        calculator::execute::{CalculatorArgs, calculator},
        tool::Tool,
    },
};
use schemars::schema_for;

pub struct CalculatorTool;

#[async_trait::async_trait]
impl Tool for CalculatorTool {
    fn name(&self) -> &str {
        "calculator"
    }

    fn description(&self) -> &str {
        "Perform basic arithmetic operations: add, subtract, multiply, divide."
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::to_value(schema_for!(CalculatorArgs))
            .expect("Failed to serialize CalculatorArgs schema")
    }

    async fn execute(
        &self,
        args_json: &str,
        _context: &ExecutionContext,
    ) -> anyhow::Result<String> {
        let args = serde_json::from_str::<CalculatorArgs>(args_json)?;
        let result = calculator(&args.operator, args.first_number, args.second_number);
        match result {
            Ok(calc_result) => Ok(calc_result.to_string()),
            Err(err) => Ok(format!("Error: {}", err)),
        }
    }
}
