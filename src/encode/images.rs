//! Choice and encoding of the images that fit into one request.

use std::collections::HashMap;

use oms_contracts::{
    BlobRef, CanonicalMessage, ContentBlock, MessageRole, ToolOutcome, ToolResultBlock,
};
use oms_provider_support::{
    ImageEncodeError, ImagePayloadResolver, MAX_INLINE_IMAGE_BYTES,
    resolve_and_encode_image_ref_with_limit,
};
use serde_json::Value;

use crate::error::OllamaError;

/// Maximum number of images in one request (`CS-37`).
///
/// Ollama documents no limit. It counts 768 tokens for an image, so 20 of them already fill about
/// 15,000 tokens of the context of a local model:
/// <https://github.com/ollama/ollama/blob/main/server/prompt.go>
pub const OLLAMA_MAX_REQUEST_IMAGES: usize = 20;

/// Maximum base64 size of all images in one request (`CS-37`).
///
/// Ollama documents no limit. This one bounds the memory for a request, and one image of
/// [`MAX_INLINE_IMAGE_BYTES`] still fits.
pub const OLLAMA_MAX_REQUEST_IMAGE_BASE64_BYTES: usize = 28 * 1024 * 1024;

/// Position of an image in the messages of a plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ImageSlot {
    pub(super) message: usize,
    pub(super) block: usize,
    pub(super) tool_result_part: Option<usize>,
}

/// Encoded images of a request. An image that is not in here is sent as placeholder text.
#[derive(Debug, Default)]
pub(super) struct RequestImages {
    encoded: HashMap<ImageSlot, Value>,
}

impl RequestImages {
    /// Encode the images of `messages`, newest first, within [`OLLAMA_MAX_REQUEST_IMAGES`] and
    /// [`OLLAMA_MAX_REQUEST_IMAGE_BASE64_BYTES`].
    ///
    /// An image that does not fit takes nothing from older images. A SHA-256 digest mismatch is an
    /// error.
    pub(super) fn resolve(
        messages: &[CanonicalMessage],
        resolver: Option<&dyn ImagePayloadResolver>,
    ) -> Result<Self, OllamaError> {
        let mut encoded = HashMap::new();
        let Some(resolver) = resolver else {
            return Ok(Self { encoded });
        };

        let mut remaining_base64 = OLLAMA_MAX_REQUEST_IMAGE_BASE64_BYTES;
        for (slot, blob_ref, media_type) in image_slots(messages).into_iter().rev() {
            if encoded.len() >= OLLAMA_MAX_REQUEST_IMAGES {
                break;
            }

            let max_bytes = MAX_INLINE_IMAGE_BYTES.min(remaining_base64 / 4 * 3);
            if let Some(image) = encode_image_ref(blob_ref, media_type, resolver, max_bytes)? {
                remaining_base64 = remaining_base64.saturating_sub(image.len());
                encoded.insert(slot, Value::String(image));
            }
        }
        Ok(Self { encoded })
    }

    /// Remove and return the image at `slot`, if it is sent.
    pub(super) fn take(&mut self, slot: ImageSlot) -> Option<Value> {
        self.encoded.remove(&slot)
    }
}

/// Images that the encoder can send, oldest first.
fn image_slots(messages: &[CanonicalMessage]) -> Vec<(ImageSlot, &BlobRef, &str)> {
    let mut slots = Vec::new();
    for (message, msg) in messages.iter().enumerate() {
        for (block, content) in msg.content.iter().enumerate() {
            let slot = ImageSlot {
                message,
                block,
                tool_result_part: None,
            };
            push_image_slots(msg.role, content, slot, &mut slots);
        }
    }
    slots
}

fn push_image_slots<'a>(
    role: MessageRole,
    content: &'a ContentBlock,
    slot: ImageSlot,
    slots: &mut Vec<(ImageSlot, &'a BlobRef, &'a str)>,
) {
    match (role, content) {
        (
            MessageRole::User,
            ContentBlock::ImageRef {
                blob_ref,
                media_type,
            },
        ) => slots.push((slot, blob_ref, media_type)),
        (
            MessageRole::Tool,
            ContentBlock::ToolResult(ToolResultBlock {
                outcome: ToolOutcome::Completed { output },
                ..
            }),
        ) => {
            let parts = output.content_blocks.iter().enumerate();
            slots.extend(parts.filter_map(|(part, block)| match block {
                ContentBlock::ImageRef {
                    blob_ref,
                    media_type,
                } => {
                    let slot = ImageSlot {
                        tool_result_part: Some(part),
                        ..slot
                    };
                    Some((slot, blob_ref, media_type.as_str()))
                }
                _ => None,
            }));
        }
        _ => {}
    }
}

/// Load one image of at most `max_bytes` and encode it as base64.
///
/// Returns `None` for an unsupported media type and for a payload that is missing, empty, too large
/// or not content-addressed, so that such an image does not block the later turns of the session.
fn encode_image_ref(
    blob_ref: &BlobRef,
    media_type: &str,
    resolver: &dyn ImagePayloadResolver,
    max_bytes: usize,
) -> Result<Option<String>, OllamaError> {
    match resolve_and_encode_image_ref_with_limit(blob_ref, media_type, resolver, max_bytes, None) {
        Ok(image) => Ok(Some(image.base64_data().to_owned())),
        Err(error @ ImageEncodeError::DigestMismatch(_)) => Err(OllamaError::ImageEncode(error)),
        Err(
            ImageEncodeError::MissingPayload { .. }
            | ImageEncodeError::UnsupportedMediaType { .. }
            | ImageEncodeError::EmptyPayload { .. }
            | ImageEncodeError::PayloadTooLarge { .. }
            | ImageEncodeError::NotContentAddressed { .. },
        ) => Ok(None),
    }
}
