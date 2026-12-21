# NOTE: comments tagged "[AI]" were added later to explain the code; untagged comments are the original ones.
"""
Test the tokenizer: BPE round-trips, special tokens, and conversation rendering.
Trains a tiny throwaway tokenizer in-process so the test is hermetic
(no dependency on ~/.cache/nanochat).

python -m pytest tests/test_tokenizer.py -v
"""

# [AI] BACKGROUND: a language model only sees integer token ids. The tokenizer (here Byte-Pair Encoding, BPE) maps
# [AI] text -> ids by starting from the 256 raw byte values and repeatedly merging the most frequent adjacent pair
# [AI] into a new token ("merges"). Special tokens like <|bos|> are extra reserved ids that mark structure
# [AI] (document start, user/assistant turns, tool calls) and never come out of ordinary BPE. These tests train a
# [AI] tiny tokenizer and check round-trips, special-token handling and how chats are converted to training data.
import pytest
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS

# [AI] (repeated 8x via `* 8` below so merges have enough counts to be learned; it mixes ASCII, digits,
# [AI] accented characters, CJK and emoji to exercise multi-byte UTF-8 handling, and code with newlines/indent)
# a small corpus is enough to exercise the BPE machinery
CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "hello world, hello tokenizer, hello hello hello",
    "Numbers like 12345 and unicode like naïve café 你好 🙂 should survive.",
    "def f(x):\n    return x + 1\n",
] * 8


# [AI] A fixture builds an object once and injects it into tests that name it as an argument. scope="module" =
# [AI] train the tokenizer once for this whole file (training is the slow part) and share it between tests.
@pytest.fixture(scope="module")
def tokenizer():
    # [AI] Vocabulary layout = 256 byte tokens + 35 learned merges (ids 0..290), then the special tokens take the
    # [AI] last len(SPECIAL_TOKENS) ids. A tiny vocab keeps the test fast and independent of ~/.cache/nanochat.
    vocab_size = 256 + len(SPECIAL_TOKENS) + 35 # bytes + specials + a few merges
    return RustBPETokenizer.train_from_iterator(iter(CORPUS), vocab_size)


# [AI] The requested vocab size must be honoured exactly (base bytes + merges + specials). If this drifts, the
# [AI] model's embedding table (sized from vocab_size) would no longer match the tokenizer's ids.
def test_vocab_size(tokenizer):
    assert tokenizer.get_vocab_size() == 256 + len(SPECIAL_TOKENS) + 35


# [AI] Core invariant: decode(encode(text)) == text for ANY text, including unicode/emoji and strings never
# [AI] seen in training ("zqxjkv"). BPE works on bytes, so unseen text just falls back to smaller pieces
# [AI] (ultimately single bytes); nothing is ever "unknown". Lossless round-tripping is what makes generation
# [AI] produce valid text and lets us trust token counts.
def test_encode_decode_roundtrip(tokenizer):
    for text in ["hello world", "naïve café 你好 🙂", "unseen tokens: zqxjkv"]:
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text


# [AI] Special tokens must (1) each have a unique id so the model can tell <|user_start|> from <|assistant_end|>,
# [AI] and (2) be reachable ONLY through encode_special. Plain encode() uses encode_ordinary, so a user who types
# [AI] the literal text "<|bos|>" gets ordinary byte-level tokens, not the control token. That prevents users
# [AI] (or training data) from injecting control tokens such as a fake <|assistant_end|>.
def test_special_tokens(tokenizer):
    # all special tokens encode to a unique single id
    ids = [tokenizer.encode_special(t) for t in SPECIAL_TOKENS]
    assert len(set(ids)) == len(SPECIAL_TOKENS)
    assert tokenizer.get_bos_token_id() == tokenizer.encode_special("<|bos|>")
    # specials are NOT special-cased in ordinary text encoding
    ids = tokenizer.encode("<|bos|>")
    assert len(ids) > 1, "special token strings in plain text should not collapse to one token"


# [AI] encode() can add a special token id at the start/end of the sequence (e.g. BOS at the start of every
# [AI] document for pretraining). Check both positions, and that names are resolved to the right ids.
def test_encode_prepend_append(tokenizer):
    bos = tokenizer.get_bos_token_id()
    ids = tokenizer.encode("hello", prepend="<|bos|>", append="<|user_end|>")
    assert ids[0] == bos
    assert ids[-1] == tokenizer.encode_special("<|user_end|>")


# [AI] Passing a list of strings encodes them in parallel (multi-threaded in tiktoken) and returns a list of id
# [AI] lists; each row must equal what single-string encoding gives, so batching is a pure speed optimisation.
def test_encode_batch(tokenizer):
    texts = ["hello", "world"]
    ids = tokenizer.encode(texts)
    assert isinstance(ids, list) and len(ids) == 2
    assert ids[0] == tokenizer.encode("hello")


# [AI] SFT (supervised finetuning) trains on chats. render_conversation flattens a chat into token ids PLUS a
# [AI] parallel 0/1 "mask": 1 = the loss is computed on this token, 0 = it's context only. The model should
# [AI] learn to produce assistant replies, not to imitate user text, so only assistant content and the
# [AI] <|assistant_end|> token (teaching the model when to stop) are supervised. The BOS token, the
# [AI] <|user_*|> markers and <|assistant_start|> (inserted by us at inference time) are not.
# [AI] Layout: <|bos|> <|user_start|> hi <|user_end|> <|assistant_start|> hello! <|assistant_end|> ...
def test_render_conversation_masks(tokenizer):
    conversation = {"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello!"},
        {"role": "user", "content": "bye"},
        {"role": "assistant", "content": "later"},
    ]}
    ids, mask = tokenizer.render_conversation(conversation)
    assert len(ids) == len(mask)
    # first token is bos and is not supervised
    assert ids[0] == tokenizer.get_bos_token_id() and mask[0] == 0
    # supervised tokens are exactly: assistant content + assistant_end tokens
    assistant_end = tokenizer.encode_special("<|assistant_end|>")
    supervised_ids = [i for i, m in zip(ids, mask) if m == 1]
    expected = tokenizer.encode("hello!") + [assistant_end] + tokenizer.encode("later") + [assistant_end]
    assert supervised_ids == expected
    # user content tokens are never supervised
    user_start = tokenizer.encode_special("<|user_start|>")
    assert all(m == 0 for i, m in zip(ids, mask) if i == user_start)


# [AI] The format has no separate system role: a leading system message is merged into the first user message
# [AI] as "<system>\n\n<user>". Rendering both forms must give identical (ids, mask), so training data
# [AI] written either way is equivalent.
def test_render_conversation_system_message_merged(tokenizer):
    without_system = {"messages": [
        {"role": "user", "content": "sys prompt\n\nhi"},
        {"role": "assistant", "content": "yo"},
    ]}
    with_system = {"messages": [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo"},
    ]}
    assert tokenizer.render_conversation(with_system) == tokenizer.render_conversation(without_system)


# [AI] Tool use: an assistant turn can be a list of parts. The model WRITES python code between
# [AI] <|python_start|>/<|python_end|> (supervised: it must learn to call the tool), but the result between
# [AI] <|output_start|>/<|output_end|> is produced by the Python interpreter at inference time, so it is context
# [AI] only (mask 0): training on it would teach the model to hallucinate tool outputs.
def test_render_conversation_tool_parts(tokenizer):
    # python tool calls are supervised, python outputs (come from the interpreter) are not
    conversation = {"messages": [
        {"role": "user", "content": "add"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "sure"},
            {"type": "python", "text": "1+1"},
            {"type": "python_output", "text": "2"},
            {"type": "text", "text": "it is 2"},
        ]},
    ]}
    ids, mask = tokenizer.render_conversation(conversation)
    python_start = tokenizer.encode_special("<|python_start|>")
    output_start = tokenizer.encode_special("<|output_start|>")
    output_end = tokenizer.encode_special("<|output_end|>")
    # the tool call and its delimiters are supervised
    assert mask[ids.index(python_start)] == 1
    # the interpreter output and its delimiters are not
    start, end = ids.index(output_start), ids.index(output_end)
    assert all(m == 0 for m in mask[start:end + 1])


# [AI] max_tokens caps the rendered length (long conversations could otherwise exceed the context window and
# [AI] cause out-of-memory errors in training). Both lists must be cut to exactly the same length so ids
# [AI] and mask stay aligned. ("hello " * 100 gives far more than 32 tokens.)
def test_render_conversation_truncation(tokenizer):
    conversation = {"messages": [
        {"role": "user", "content": "hello " * 100},
        {"role": "assistant", "content": "world " * 100},
    ]}
    ids, mask = tokenizer.render_conversation(conversation, max_tokens=32)
    assert len(ids) == 32 and len(mask) == 32


# [AI] Used for reinforcement learning / evaluation where the model must generate the reply: the final
# [AI] assistant message is dropped and the prompt ends with <|assistant_start|>, so the model's next tokens
# [AI] are the answer. The old answer must not leak into the prompt (otherwise the model could just copy it).
def test_render_for_completion(tokenizer):
    conversation = {"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "this gets stripped"},
    ]}
    ids = tokenizer.render_for_completion(conversation)
    # ends with assistant_start, primed for a completion
    assert ids[-1] == tokenizer.encode_special("<|assistant_start|>")
    # the assistant response itself must not be present
    stripped = tokenizer.encode("this gets stripped")
    assert not any(ids[i:i + len(stripped)] == stripped for i in range(len(ids)))
