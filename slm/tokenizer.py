"""Byte-level BPE tokenizer, trained from scratch on the pretraining mix.

Special tokens are passed to the trainer first, so they receive the lowest ids
(0..9). Every later stage (SFT, export, chat template) can rely on the same ids
and the vocabulary never needs resizing.
"""
from __future__ import annotations

import os
from typing import Iterable, Iterator

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .config import SPECIAL_TOKENS, VOCAB_SIZE


def train_bpe(texts: Iterable[str], out_dir: str, vocab_size: int = VOCAB_SIZE) -> str:
    """Train a byte-level BPE on `texts` and save it as a PreTrainedTokenizerFast.

    texts can be any iterator of strings, so we can stream the sample without
    holding it in memory.
    """
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    # ByteLevel: every byte is representable, so there is no <unk> at all.
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,          # first -> lowest ids
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)

    os.makedirs(out_dir, exist_ok=True)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        pad_token="<|eos|>",
        additional_special_tokens=[t for t in SPECIAL_TOKENS
                                   if t not in ("<|bos|>", "<|eos|>")],
    )
    fast.save_pretrained(out_dir)
    return out_dir


def load(path: str):
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast.from_pretrained(path)


def iter_corpus(sample_iter: Iterator[str], max_chars: int) -> Iterator[str]:
    """Yield texts until `max_chars` have been produced (for the ~1 GB sample)."""
    total = 0
    for t in sample_iter:
        yield t
        total += len(t)
        if total >= max_chars:
            return
