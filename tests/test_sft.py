import json
import math

from slm import sft
from slm import tokenizer as T
from slm.export import CHAT_TEMPLATE

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]


def _tok(corpus_dir):
    tok = T.load(corpus_dir["tok"])
    tok.chat_template = CHAT_TEMPLATE
    return tok


def test_loss_is_masked_to_assistant_tokens_only(corpus_dir):
    tok = _tok(corpus_dir)
    ex = {"tools": TOOLS, "messages": [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'}]}
    ids, labels = sft.encode_example(tok, ex, max_len=4096)
    assert len(ids) == len(labels)
    trained = [i for i, l in zip(ids, labels) if l != -100]
    masked = [i for i, l in zip(ids, labels) if l == -100]
    assert trained and masked
    trained_txt = tok.decode(trained)
    assert "get_weather" in trained_txt and "Paris" in trained_txt
    assert "What is the weather" not in trained_txt      # prompt never trained
    assert "get_weather" in tok.decode(masked) or "<tools>" in tok.decode(masked)  # schema is context
    assert trained_txt.rstrip().endswith("<|im_end|>")    # learns to stop


def test_parse_decision_three_way():
    assert sft.parse_decision('<tool_call>\n{"name": "f", "arguments": {"a": 1}}\n</tool_call>')["type"] == "tool_call"
    assert sft.parse_decision("Paris is the capital.")["type"] == "answer"
    assert sft.parse_decision("Which city do you mean?")["type"] == "clarify"
    bad = sft.parse_decision("<tool_call>{not json}</tool_call>")
    assert bad["type"] == "tool_call" and bad["valid_json"] is False


def test_arg_f1_and_score():
    assert sft.arg_f1({"a": 1, "b": 2}, {"a": 1, "b": 2}) == 1.0
    assert sft.arg_f1({"a": 1}, {"a": 1, "b": 2}) == 2 * 1 * 0.5 / 1.5
    assert sft.arg_f1({"a": 9}, {"a": 1}) == 0.0
    gold = ['<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>',
            "Paris is a city."]
    pred = ['<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>',
            "Paris is a city."]
    s = sft.score(pred, gold)
    assert s["tool_name_accuracy"] == 1.0 and s["arg_f1"] == 1.0 and s["json_validity"] == 1.0
    s2 = sft.score(["<tool_call>{broken</tool_call>"], [gold[0]])
    assert s2["json_validity"] == 0.0 and s2["tool_name_accuracy"] == 0.0


def test_score_nan_when_no_tool_calls():
    s = sft.score(["hello there"], ["hi?"])
    assert math.isnan(s["json_validity"]) and math.isnan(s["arg_f1"])


def test_converters_on_hermes_and_glaive_shapes():
    hermes_row = {"tools": json.dumps(TOOLS), "conversations": [
        {"from": "system", "value": "sys"},
        {"from": "human", "value": "Weather in Paris?"},
        {"from": "gpt", "value": '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'}]}
    ex = sft.convert_hermes(hermes_row)
    assert ex["tools"][0]["function"]["name"] == "get_weather"
    assert [m["role"] for m in ex["messages"]] == ["user", "assistant"]

    glaive_row = {"system": 'SYSTEM: functions -\n{"name": "get_weather", "description": "d", "parameters": {}}',
                  "chat": "USER: Weather in Paris?\n\nASSISTANT: <functioncall> {\"name\": \"get_weather\", \"arguments\": '{\"city\": \"Paris\"}'}<|endoftext|>"}
    gx = sft.convert_glaive(glaive_row)
    assert gx["tools"][0]["name"] == "get_weather"
    assert "<tool_call>" in gx["messages"][-1]["content"]


def test_split_is_disjoint_and_complete():
    exs = [{"i": i} for i in range(100)]
    tr, te = sft.split_train_test(exs, test_frac=0.1)
    assert len(te) == 10 and len(tr) == 90
    assert {e["i"] for e in tr}.isdisjoint({e["i"] for e in te})
