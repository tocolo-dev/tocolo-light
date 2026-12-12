"""Build the raw Transformers 5.23 DebertaV2Tokenizer with the pinned Tokenizers test stack."""

from sentencepiece import sentencepiece_model_pb2
from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers


def deberta_tokenizer(path):
    # Transformers 5.23 requires Tokenizers >=0.23.1. Keep the same input
    # pipeline available for the independently pinned 0.22.2 regression vectors.
    sp = sentencepiece_model_pb2.ModelProto.FromString(path.read_bytes())
    vocab = [(piece.piece, piece.score) for piece in sp.pieces]
    tok = Tokenizer(models.Unigram(vocab, sp.trainer_spec.unk_id, byte_fallback=False))
    tok.add_special_tokens(["[PAD]", "[CLS]", "[SEP]", "[UNK]", "[MASK]"])
    tok.add_tokens(
        [
            AddedToken(piece.piece, normalized=False)
            for piece in sp.pieces
            if piece.type == piece.USER_DEFINED
        ]
    )
    tok.normalizer = normalizers.Sequence(
        [
            normalizers.Replace(Regex(r"\s{2,}|[\n\r\t]"), " "),
            normalizers.NFC(),
            normalizers.Strip(left=False, right=True),
        ]
    )
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Metaspace(prepend_scheme="always")]
    )
    return tok
