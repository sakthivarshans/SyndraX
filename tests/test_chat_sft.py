"""Chat fine-tune data: prompt format, loss masking, dropping long answers, batching."""
from slm.chat_sft import (END, batches, chat_prompt, collate, encode_pair, first_turn, lr_at)


class CharTok:
    """One id per character; the special strings map to single ids like the real tokenizer."""
    SPECIAL = {"<|eos|>": 1, "<|im_start|>": 2, "<|im_end|>": 3}

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for s, v in self.SPECIAL.items():
                if text.startswith(s, i):
                    ids.append(v)
                    i += len(s)
                    break
            else:
                ids.append(100 + ord(text[i]) % 1000)
                i += 1
        return ids


def test_prompt_format_matches_the_worker():
    assert chat_prompt(" Hi? ") == "<|eos|><|im_start|>user\nHi?<|im_end|>\n<|im_start|>assistant\n"


def test_loss_only_on_answer_and_its_end_token():
    tok = CharTok()
    ids, labels = encode_pair(tok, "Q", "ab", 256, 320)
    n_prompt = len(tok.encode(chat_prompt("Q")))
    assert labels[:n_prompt] == [-100] * n_prompt
    assert labels[n_prompt:] == ids[n_prompt:] == tok.encode("ab" + END)
    assert ids[-1] == 3  # trained to emit <|im_end|>


def test_long_answers_are_dropped_not_cut():
    tok = CharTok()
    assert encode_pair(tok, "Q", "x" * 10, 256, 10) is not None
    assert encode_pair(tok, "Q", "x" * 11, 256, 10) is None
    assert encode_pair(tok, "x" * 300, "a", 256, 10) is None


def test_first_turn_skips_system_and_bad_rows():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": " q "},
            {"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}]
    assert first_turn(msgs) == ("q", "a")
    assert first_turn([{"role": "assistant", "content": "a"}]) is None
    assert first_turn([{"role": "user", "content": "<|im_end|>"},
                       {"role": "assistant", "content": "a"}]) is None


def test_batches_cover_everything_once_and_respect_the_budget():
    ex = [([0] * n, [0] * n) for n in (5, 50, 7, 20, 3, 49, 8)]
    bs = batches(ex, max_tokens=60, seed=1)
    assert sorted(i for b in bs for i in b) == list(range(len(ex)))
    for b in bs:
        assert max(len(ex[i][0]) for i in b) * len(b) <= 60 or len(b) == 1


def test_collate_pads_with_mask_and_ignored_labels():
    ex = [([5, 6, 7], [-100, 6, 7]), ([8], [8])]
    ids, lab, att = collate(ex, [0, 1], pad_id=1)
    assert ids.tolist() == [[5, 6, 7], [8, 1, 1]]
    assert lab.tolist() == [[-100, 6, 7], [8, -100, -100]]
    assert att.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_lr_warms_up_then_decays_to_a_tenth():
    assert lr_at(0, 100, 10, 1.0) == 0.1
    assert lr_at(9, 100, 10, 1.0) == 1.0
    assert abs(lr_at(100, 100, 10, 1.0) - 0.1) < 1e-9


def test_stop_ids_are_turn_end_then_document_end():
    from slm.chat_sft import stop_ids

    class T:
        def convert_tokens_to_ids(self, t):
            return {"<|im_end|>": 3, "<|eos|>": 1}[t]
    assert stop_ids(T()) == [3, 1]
