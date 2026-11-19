use crate::llm_router::router::client_for;
use async_openai::types::chat::{
    ChatCompletionRequestMessageContentPartImageArgs,
    ChatCompletionRequestMessageContentPartTextArgs, ChatCompletionRequestUserMessageArgs,
    ChatCompletionRequestUserMessageContentPart, CreateChatCompletionRequestArgs, ImageUrl,
};
use base64::{Engine, engine::general_purpose::STANDARD};
use std::{ffi::OsStr, fs, path::Path};

pub async fn analyze_image(file_path: &str, query: &str, model: &str) -> anyhow::Result<String> {
    let file_path = Path::new(file_path);

    let bytes = fs::read(file_path)?;
    let mime = match file_path.extension().and_then(OsStr::to_str) {
        Some("png") => "image/png",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        _ => "image/jpeg",
    };

    let encoded = STANDARD.encode(bytes);
    let data_url = format!("data:{};base64,{}", mime, encoded);

    let message = ChatCompletionRequestUserMessageArgs::default()
        .content(vec![
            ChatCompletionRequestUserMessageContentPart::Text(
                ChatCompletionRequestMessageContentPartTextArgs::default()
                    .text(query)
                    .build()?,
            ),
            ChatCompletionRequestUserMessageContentPart::ImageUrl(
                ChatCompletionRequestMessageContentPartImageArgs::default()
                    .image_url(ImageUrl {
                        url: data_url,
                        detail: None,
                    })
                    .build()?,
            ),
        ])
        .build()?;

    let client = client_for(model)?;

    let request = CreateChatCompletionRequestArgs::default()
        .model(model)
        .messages(vec![message.into()])
        .max_tokens(4096_u32)
        .build()?;

    let response = client.chat().create(request).await?;

    response
        .choices
        .into_iter()
        .next()
        .and_then(|choice| choice.message.content)
        .ok_or_else(|| anyhow::anyhow!("No content in vision response"))
}
