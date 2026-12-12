"""Apply checkpoint-level Hugging Face settings missing from tokenizer.json."""

from tokenizers import Regex, Tokenizer, pre_tokenizers


def hf_tokenizer(path, pin):
    tokenizer = Tokenizer.from_file(str(path))
    if pin.get("format", "tokenizer.json") == "tokenizer.json" and "pattern" in pin:
        tokenizer.pre_tokenizer[0] = pre_tokenizers.Split(
            Regex(pin["pattern"]), behavior="isolated"
        )
    return tokenizer
