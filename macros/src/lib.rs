use proc_macro::TokenStream;
use proc_macro2::Span;
use serde::Deserialize;
use std::fs;
use syn::{Ident, LitStr, parse_macro_input};

#[derive(Debug, Deserialize)]
struct ModelGroup {
    models: Vec<String>,
    base_url: String,
    api_key: String,
}

struct ModelInfo {
    const_ident: Ident,
    type_ident: Ident,
    model: LitStr,
    base_url: LitStr,
    api_key: LitStr,
}

fn generate_model_constant_inner(filename: String) -> anyhow::Result<TokenStream> {
    let json_string = fs::read_to_string(filename)?;
    let groups = serde_json::from_str::<Vec<ModelGroup>>(&json_string)?;

    let mut model_infos = Vec::new();
    for group in &groups {
        for model in &group.models {
            let const_name = ensure_leading_alpha(to_upper_snake(model));
            let type_name = ensure_leading_alpha(to_camel_case(model));

            model_infos.push(ModelInfo {
                const_ident: Ident::new(&const_name, Span::call_site()),
                type_ident: Ident::new(&type_name, Span::call_site()),
                model: LitStr::new(model, Span::call_site()),
                base_url: LitStr::new(&group.base_url, Span::call_site()),
                api_key: LitStr::new(&group.api_key, Span::call_site()),
            });
        }
    }

    let expanded = model_infos.iter().map(|info| {
        let const_ident = &info.const_ident;
        let _type_ident = &info.type_ident;
        let model = &info.model;
        let _base_url = &info.base_url;
        let _api_key = &info.api_key;

        quote::quote! { pub const #const_ident: &'static str = #model; }
    });

    Ok(quote::quote! {
        #(#expanded)*
    }
    .into())
}

#[proc_macro]
pub fn generate_model_constant(input: TokenStream) -> TokenStream {
    let filename = parse_macro_input!(input as LitStr).value();
    generate_model_constant_inner(filename).map_or_else(
        |err| {
            syn::Error::new(Span::call_site(), err)
                .into_compile_error()
                .into()
        },
        |token_stream| token_stream,
    )
}

/// `deepseek-flash` -> `DEEPSEEK_FLASH`
fn to_upper_snake(input: &str) -> String {
    sanitize(input).to_ascii_uppercase()
}

/// `deepseek-flash` -> `DeepseekFlash`
fn to_camel_case(input: &str) -> String {
    let mut result = String::new();
    let mut capitalize_next = true;

    for c in sanitize(input).chars() {
        if c == '_' {
            capitalize_next = true;
        } else if capitalize_next {
            result.push(c.to_ascii_uppercase());
            capitalize_next = false;
        } else {
            result.push(c);
        }
    }

    result
}

/// Replace every non-alphanumeric character with `_`.
fn sanitize(input: &str) -> String {
    input
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

/// Rust identifiers cannot start with a digit.
fn ensure_leading_alpha(name: String) -> String {
    if name.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        format!("_{name}")
    } else {
        name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_to_upper_snake() {
        assert_eq!(to_upper_snake("deepseek-flash"), "DEEPSEEK_FLASH");
        assert_eq!(
            to_upper_snake("kimi-k2.7-code-highspeed"),
            "KIMI_K2_7_CODE_HIGHSPEED"
        );
    }

    #[test]
    fn converts_to_camel_case() {
        assert_eq!(to_camel_case("deepseek-flash"), "DeepseekFlash");
        assert_eq!(to_camel_case("deepseek-v4-pro"), "DeepseekV4Pro");
        assert_eq!(
            to_camel_case("kimi-k2.7-code-highspeed"),
            "KimiK27CodeHighspeed"
        );
    }
}
