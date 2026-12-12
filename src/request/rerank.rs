//! Default, untruncated query/document inputs for pinned rerankers.
use super::add_tokens;
use crate::{Count, CountUnit, Counter, Error, Model, Quality};

enum PairInput {
    Separate(u64),
    Labeled,
    Nemotron35,
    LlamaNemotronV2,
}

impl Model {
    pub(crate) fn supports_rerank_pair(&self) -> bool {
        self.rerank_recipe().is_some()
    }

    fn rerank_recipe(&self) -> Option<(&'static str, PairInput)> {
        let id = self.id.as_str();
        if self.task != "reranking" {
            return None;
        }
        let artifact = self.artifact.as_deref()?;
        // Voyage uses short API names and publishes its tokenizers under MongoDB.
        if matches!(
            id,
            "rerank-3" | "rerank-3-lite" | "rerank-2.5" | "rerank-2.5-lite"
        ) {
            return (self.provider == "MongoDB" && artifact.strip_prefix("MongoDB/") == Some(id))
                .then_some(("voyage_sum", PairInput::Separate(0)));
        }
        if artifact != id {
            return None;
        }
        Some(match id {
            "nlpai-lab/KURE-Reranker-nano" => ("kure_nano", PairInput::Separate(3)),
            "cross-encoder/ms-marco-MiniLM-L2-v2"
            | "cross-encoder/ms-marco-MiniLM-L4-v2"
            | "cross-encoder/ms-marco-MiniLM-L6-v2"
            | "cross-encoder/ms-marco-MiniLM-L12-v2" => ("minilm_v2", PairInput::Separate(3)),
            // The multilingual mMARCO tokenizer uses two separators between fields.
            "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1" => {
                ("mmarco_minilm_v2", PairInput::Separate(4))
            }
            "Alibaba-NLP/gte-multilingual-reranker-base" => {
                ("gte_multilingual", PairInput::Separate(4))
            }
            "Alibaba-NLP/gte-reranker-modernbert-base" => {
                ("gte_modernbert", PairInput::Separate(3))
            }
            "hindsight-ai/hs-rerank-1" => ("hs_rerank_1", PairInput::Separate(3)),
            // BGE inserts two separators between sequences.
            "BAAI/bge-reranker-v2-m3" | "dragonkue/bge-reranker-v2-m3-ko" => {
                ("bge_m3", PairInput::Separate(4))
            }
            "nlpai-lab/KURE-Reranker-base" => ("kure_base_default", PairInput::Labeled),
            "Qwen/Qwen3-Reranker-0.6B" | "Qwen/Qwen3-Reranker-4B" | "Qwen/Qwen3-Reranker-8B" => {
                ("qwen3_transformers_default", PairInput::Labeled)
            }
            "nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B" => {
                ("nemotron_agent_default", PairInput::Labeled)
            }
            "nvidia/Nemotron-3.5-Rerank-1B-BF16" | "nvidia/Nemotron-3.5-Rerank-8B-BF16" => {
                ("nemotron_3_5_default", PairInput::Nemotron35)
            }
            "nvidia/llama-nemotron-rerank-1b-v2" => {
                ("llama_nemotron_v2", PairInput::LlamaNemotronV2)
            }
            _ => return None,
        })
    }
}

impl Counter {
    // Both retrieval templates protect literal control tokens such as [IMG].
    // The pinned normalizer removes one inserted non-joiner after matching
    // controls. A fallback estimate has no such normalizer and uses plain text.
    pub(super) fn nemotron_retrieval_tokens(&self, fields: &[&str]) -> Result<u64, Error> {
        let escape = self.has_hf_engine();
        if let [text] = fields
            && (!escape || memchr::memchr2(b'[', b'<', text.as_bytes()).is_none())
        {
            return self.text_tokens(text);
        }
        let mut input = String::with_capacity(fields.iter().map(|s| s.len()).sum());
        for &text in fields {
            let mut start = 0;
            if escape {
                for i in memchr::memchr2_iter(b'[', b'<', text.as_bytes()) {
                    input.push_str(&text[start..=i]);
                    input.push('\u{200c}');
                    start = i + 1;
                }
            }
            input.push_str(&text[start..]);
        }
        self.text_tokens(&input)
    }

    /// Count one complete query/document pair before truncation or batch padding.
    /// Pass unformatted text. Use [`Self::text_tokens`] for raw text without pair framing.
    ///
    /// KURE Nano, BGE reranker v2 M3, MS MARCO and mMARCO MiniLM,
    /// GTE Multilingual, GTE ModernBERT and Hindsight use the tokenizer's
    /// sequence-pair processor. KURE Base and Nemotron Labs
    /// Agent Context Aware use their default templates. For the latter include
    /// any desired trace in the query. Qwen3 uses the Transformers example with
    /// its default instruction and single newlines. Its example cap of 8,192
    /// tokens is separate from the 32,768-token model window.
    ///
    /// Voyage rerank-3 and rerank-2.5 (including lite) sum the independently
    /// encoded query and document. The 32,000-token pair window does not
    /// enforce the provider's separate query and batch limits.
    ///
    /// Nemotron 3.5 escapes literal control tokens in each text field using its
    /// query/document template. Llama Nemotron v2 uses the model card's single
    /// sequence with a beginning-of-sequence token. Both keep whitespace.
    ///
    /// Call [`Self::check_context`] with the returned token count and zero reserved
    /// output to test the catalog limit. A hosted service can apply other limits
    /// or change the template. Each document incurs the entire query and framing.
    ///
    /// Returns [`Error::Artifact`] if the verified tokenizer is missing, or
    /// [`Error::Unsupported`] for other models and unrecognized dated revisions.
    pub fn rerank_pair(&self, query: &str, document: &str) -> Result<Count, Error> {
        let model = self.model();
        let id = model.id.as_str();
        if self.snapshot_fallback {
            return Err(Error::Unsupported(format!(
                "rerank pair for an unverified dated revision of {id}"
            )));
        }
        let (recipe, input) = model
            .rerank_recipe()
            .ok_or_else(|| Error::Unsupported(format!("rerank pair for {id}")))?;
        if self.text_quality() != Quality::Exact || !self.has_hf_engine() {
            return Err(Error::Artifact(format!(
                "install {id} to count a rerank pair"
            )));
        }

        let tokens = match input {
            PairInput::Separate(mut total) => {
                add_tokens(&mut total, self.text_tokens(query)?)?;
                add_tokens(&mut total, self.text_tokens(document)?)?;
                total
            }
            PairInput::Labeled => {
                // These defaults have 57 tokens through the instruction's newline
                // and 9 from the turn-end marker onward. Encode labels alongside
                // their values because punctuation and whitespace can merge.
                let fields = ["<Query>: ", query, "\n<Document>: ", document].concat();
                let mut total = 57 + 9;
                add_tokens(&mut total, self.text_tokens(&fields)?)?;
                total
            }
            PairInput::Nemotron35 => {
                self.nemotron_retrieval_tokens(&["query: ", query, "\n\npassage: ", document])?
            }
            PairInput::LlamaNemotronV2 => {
                let fields = ["question:", query, " \n \n passage:", document].concat();
                let mut total = 1; // BOS added by the single-sequence processor
                add_tokens(&mut total, self.text_tokens(&fields)?)?;
                total
            }
        };
        Ok(Count {
            tokens,
            quality: Quality::Exact,
            unit: CountUnit::Tokens,
            method: format!("rerank_pair:{recipe}:{}", self.text_method()),
        })
    }
}
