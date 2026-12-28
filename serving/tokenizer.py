"""Local checkpoint tokenizer shared by the HTTP serving frontends."""

from types import MappingProxyType

from transformers import AutoTokenizer


class CachedTokenizer:
    """Share read-only metadata across requests for one fixed model."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        # The backend materializes a new Python dictionary on every get_vocab().
        self._vocab = MappingProxyType(tokenizer.get_vocab())
        self.all_special_tokens = tuple(tokenizer.all_special_tokens)
        self.all_special_ids = tuple(tokenizer.all_special_ids)

    def get_vocab(self):
        return self._vocab

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)

    def __len__(self):
        return len(self._tokenizer)

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)


def load_tokenizer(model):
    return CachedTokenizer(AutoTokenizer.from_pretrained(model, local_files_only=True))
