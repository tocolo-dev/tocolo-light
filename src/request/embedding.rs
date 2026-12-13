//! A canonical user message represents one embedding input, including checkpoint-specific formatting.
//! Gemini Embedding 2 uses Google Cloud defaults (no PDF OCR or video soundtrack).
//! <https://docs.cloud.google.com/gemini/platform/models/embeddings/get-multimodal-embeddings>
use super::{
    ContentPart, CountBreakdown, Request, RequestCount, Role, SectionCapture, add_audio_tokens,
    add_tokens, count_part,
};
use crate::{AudioDirection, Counter, Engine, Error, Quality, Vision};

/// Track remaining seconds as a fraction to handle different PCM rates exactly.
/// Adding per-clip tokens would round every partial second independently.
struct AudioBudget {
    remaining: u128,
    denominator: u128,
}

impl AudioBudget {
    fn consume(&mut self, frames: u64, rate: u32) -> Result<(), Error> {
        let rate = u128::from(rate);
        let (mut a, mut b) = (self.denominator, rate);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let scale = rate / a;
        let too_many_rates =
            || Error::Invalid("too many distinct sample rates to combine exactly".into());
        let available = self
            .remaining
            .checked_mul(scale)
            .ok_or_else(too_many_rates)?;
        let used = (self.denominator / a)
            .checked_mul(u128::from(frames))
            .ok_or_else(too_many_rates)?;
        self.remaining = available.checked_sub(used).ok_or_else(|| {
            Error::Invalid(
                "Gemini Embedding 2 accepts up to 180 seconds of audio per request".into(),
            )
        })?;
        self.denominator = self
            .denominator
            .checked_mul(scale)
            .ok_or_else(too_many_rates)?;
        Ok(())
    }
}

/// Transformers 5.23 model-card flow. Count the body with the processor's
/// normalizer. A leading image moves the text directly after its closing marker.
/// Return the image, if any, for the usual bytes/dimensions validation below.
fn open_embed<'a>(
    counter: &Counter,
    parts: &'a [ContentPart],
    breakdown: &mut CountBreakdown,
) -> Result<&'a [ContentPart], Error> {
    let (text, images) = match parts.split_last() {
        Some((ContentPart::Text { text }, images)) => (text.as_str(), images),
        _ => ("", parts),
    };
    if !matches!(
        images,
        [] | [ContentPart::ImageBytes { .. } | ContentPart::ImageDimensions { .. }]
    ) {
        return Err(Error::Invalid(
            "OpenEmbed accepts one optional image followed by one optional text part".into(),
        ));
    }
    if text.contains("<|image_pad|>") || text.contains("<|video_pad|>") {
        return Err(Error::Invalid(
            "OpenEmbed reserves media placeholders for the processor".into(),
        ));
    }
    let count = |s: &str| match counter.engine.as_ref() {
        Engine::HfBpe(bpe) => Ok(bpe.count_open_embed_input(s)),
        _ => counter.text_tokens(s), // Unprovisioned text estimate.
    };
    breakdown.text = count(text)?;
    // im_start, im_end and the pooling marker each occupy one position.
    // The role and newline may merge with text, so tokenize them together.
    if images.is_empty() {
        let body = count(&format!("user\n{text}"))?;
        breakdown.text = breakdown.text.min(body);
        breakdown.framing = body - breakdown.text;
        add_tokens(&mut breakdown.framing, 3)?;
    } else {
        breakdown.framing = 4; // The isolated "user" role is one token.
    }
    Ok(images)
}

// The bare user template puts the document image before any text. Retrieval
// prefixes are task-specific and belong in the caller's text, if desired.
fn nemotron_embed<'a>(
    counter: &Counter,
    parts: &'a [ContentPart],
    breakdown: &mut CountBreakdown,
) -> Result<&'a [ContentPart], Error> {
    let image = |p: &ContentPart| {
        matches!(
            p,
            ContentPart::ImageBytes { .. } | ContentPart::ImageDimensions { .. }
        )
    };
    match parts {
        [ContentPart::Text { text }] => {
            breakdown.text = counter.nemotron_retrieval_tokens(&[text])?;
            Ok(&[])
        }
        [img] if image(img) => Ok(parts),
        [img, ContentPart::Text { text }] | [ContentPart::Text { text }, img] if image(img) => {
            // The single space after the image can merge into the text.
            let body = counter.nemotron_retrieval_tokens(&[" ", text])?;
            breakdown.text = body.min(counter.nemotron_retrieval_tokens(&[text])?);
            breakdown.framing = body - breakdown.text;
            Ok(std::slice::from_ref(img))
        }
        _ => Err(Error::Invalid(
            "Nemotron retrieval accepts at most one image and one text part".into(),
        )),
    }
}

pub(super) fn count(
    counter: &Counter,
    request: &Request,
    capture: Option<&mut SectionCapture>,
) -> Result<RequestCount, Error> {
    let [input] = request.messages.as_slice() else {
        return Err(Error::Invalid(
            "provide one embedding input per request".into(),
        ));
    };
    if input.role != Role::User
        || input.name.is_some()
        || input.tool_call_id.is_some()
        || input.reasoning_content.is_some()
        || !input.tool_calls.is_empty()
        || request.system.is_some()
        || !request.tools.is_empty()
        || request.response_format.is_some()
    {
        return Err(Error::Invalid(
            "embeddings require user content without chat instructions, tools or schemas".into(),
        ));
    }
    if input
        .content
        .iter()
        .all(|part| matches!(part, ContentPart::Text { text } if text.is_empty()))
    {
        return Err(Error::Invalid("empty embedding input".into()));
    }

    let model = counter.model();
    let single_text = matches!(input.content.as_slice(), [ContentPart::Text { .. }]);
    if model.vision.is_none()
        && model.audio.is_none()
        && model.video.is_none()
        && model.pdf.is_none()
        && !single_text
    {
        return Err(Error::Invalid(
            "text-only embeddings require exactly one text part per input".into(),
        ));
    }

    if model.vision == Some(Vision::Gemma4) {
        use ContentPart::{ImageBytes, ImageDimensions, Text};
        // A structured image supplies one placeholder. Grouped images can
        // introduce an extra space depending on the processor call.
        match input.content.as_slice() {
            [ImageBytes { .. } | ImageDimensions { .. }] => {}
            [Text { text }]
            | [ImageBytes { .. } | ImageDimensions { .. }, Text { text }]
            | [Text { text }, ImageBytes { .. } | ImageDimensions { .. }] => {
                if text.contains("<|image|>")
                    || text.contains("<|audio|>")
                    || text.contains("<|video|>")
                {
                    return Err(Error::Invalid(
                        "EmbeddingGemma 2 reserves media placeholders for the processor".into(),
                    ));
                }
            }
            _ => {
                return Err(Error::Invalid(
                    "EmbeddingGemma 2 accepts at most one image and one text part".into(),
                ));
            }
        }
    }

    let gemini = model.vision == Some(Vision::GeminiEmbedding);
    let qwen_vl = model.vision == Some(Vision::QwenVlEmbedding);
    if qwen_vl {
        // The checkpoint helper has one slot per modality, in this order.
        let parts = match input.content.as_slice() {
            [ContentPart::Video { .. }, rest @ ..] => rest,
            rest => rest,
        };
        let parts = match parts {
            [
                ContentPart::ImageBytes { .. } | ContentPart::ImageDimensions { .. },
                rest @ ..,
            ] => rest,
            rest => rest,
        };
        if !matches!(parts, [] | [ContentPart::Text { .. }]) {
            return Err(Error::Invalid(
                "Qwen3-VL embeddings accept up to one video, one image and one text part, in that order".into()
            ));
        }
    }
    let mut breakdown = CountBreakdown::default();
    let jina_image = model.vision == Some(Vision::JinaV4) && !single_text;
    if jina_image {
        // The checkpoint uses a different template for grouped pages. Text
        // keeps its caller-supplied Query or Passage prefix.
        if !matches!(
            input.content.as_slice(),
            [ContentPart::ImageBytes { .. } | ContentPart::ImageDimensions { .. }]
        ) {
            return Err(Error::Invalid(
                "Jina v4 embeddings require a single image or a single text part".into(),
            ));
        }
        // process_images adds a user header (3), instruction (4) and end (2).
        // The two vision delimiters are already in the image count.
        breakdown.framing = 9;
    }
    let mut warnings = Vec::new();
    // The Voyage SDK joins text in order even across intervening media.
    // https://github.com/voyage-ai/voyageai-python/blob/main/voyageai/_base.py
    let mut voyage_text = (model.provider == "voyageai" && !single_text).then(String::new);
    let mut images = 0;
    let mut pdfs = 0;
    let mut videos = 0;
    let mut audio = AudioBudget {
        remaining: 180,
        denominator: 1,
    };
    let parts = if model.vision == Some(Vision::OpenEmbed) {
        open_embed(counter, &input.content, &mut breakdown)?
    } else if model.vision == Some(Vision::NemotronRetrieval) {
        nemotron_embed(counter, &input.content, &mut breakdown)?
    } else {
        input.content.as_slice()
    };
    for part in parts {
        if let Some(joined) = &mut voyage_text
            && let ContentPart::Text { text } = part
        {
            joined.push_str(text);
            continue;
        }
        if qwen_vl
            && let ContentPart::Text { text } = part
            && (text.contains("<|image_pad|>") || text.contains("<|video_pad|>"))
        {
            return Err(Error::Invalid(
                "Qwen3-VL reserves media placeholders for the processor".into(),
            ));
        }
        if gemini {
            match part {
                ContentPart::ImageBytes { .. } | ContentPart::ImageDimensions { .. } => images += 1,
                ContentPart::PdfBytes { .. } => pdfs += 1,
                ContentPart::Video { .. } => videos += 1,
                ContentPart::AudioFrames {
                    frames,
                    sample_rate,
                } => {
                    let count = counter.audio(*frames, *sample_rate, AudioDirection::Input)?;
                    audio.consume(*frames, *sample_rate)?;
                    add_audio_tokens(counter, &mut breakdown, count)?;
                    continue;
                }
                ContentPart::AudioBytes { data } | ContentPart::WavBytes { data } => {
                    let wav_only = matches!(part, ContentPart::WavBytes { .. });
                    let (count, frames, rate) = counter.audio_bytes_with_duration(
                        data,
                        AudioDirection::Input,
                        !wav_only,
                        wav_only,
                    )?;
                    audio.consume(frames, rate)?;
                    add_audio_tokens(counter, &mut breakdown, count)?;
                    continue;
                }
                ContentPart::Text { .. } => {}
            }
            if images > 6 || pdfs > 1 || videos > 1 {
                return Err(Error::Invalid(
                    "Gemini Embedding 2 accepts up to 6 images, 1 PDF and 1 video per request"
                        .into(),
                ));
            }
        }
        count_part(counter, part, &mut breakdown, &mut warnings)?;
    }
    // A zero-duration clip contributes no content, even if the template
    // would add a system prompt and pooling marker afterwards.
    if (gemini || qwen_vl) && breakdown.checked_total()? == 0 {
        return Err(Error::Invalid("empty embedding input".into()));
    }
    if let Some(joined) = voyage_text {
        breakdown.text = counter.text_tokens(&joined)?;
    }
    let markers = model.embedding_special_tokens();
    if markers != 0 {
        add_tokens(&mut breakdown.framing, markers)?;
    }
    if qwen_vl {
        // Pinned Qwen3-VL embedding template under Transformers 5.23. The
        // default system message occupies 11 positions, the user header 3,
        // the user close and assistant prompt 5, and the pooling marker 1.
        // A leading media marker separates the user header from the text.
        breakdown.framing = 20;
        if breakdown.video == 0
            && breakdown.images == 0
            && let Some(ContentPart::Text { text }) = input.content.last()
            && text.starts_with(char::is_whitespace)
        {
            // The header newline may merge with the start of the text.
            let mut total = counter.text_tokens(&format!("user\n{text}"))?;
            add_tokens(&mut total, 18)?;
            breakdown.text = breakdown.text.min(total);
            breakdown.framing = total - breakdown.text;
        }
    }
    if let Some(cap) = capture {
        cap.messages.push(breakdown.clone());
        cap.message_extra_framing.push(0);
        cap.additive_messages = true;
    }
    let quality = if model.provider == "openai" && single_text {
        counter.text_quality()
    } else {
        Quality::Estimate
    };
    let method = if jina_image {
        "embedding:jina_v4_single_image"
    } else if model.vision == Some(Vision::OpenEmbed) {
        "embedding:open_embed_transformers_5_23"
    } else if model.vision == Some(Vision::NemotronRetrieval) {
        "embedding:nemotron_retrieval_bare"
    } else if qwen_vl {
        "embedding:qwen3_vl_default"
    } else if gemini {
        "embedding:google_cloud"
    } else if markers != 0 {
        "embedding:single_sequence"
    } else {
        "embedding"
    };
    Ok(RequestCount {
        total: breakdown.checked_total()?,
        quality,
        method: format!("{method}/{}", counter.text_method()),
        breakdown,
        cached_input_tokens: None,
        warnings,
    })
}
