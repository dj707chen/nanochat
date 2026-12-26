# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
BPE Tokenizer in the style of GPT-4: train with rustbpe, inference with tiktoken.
"""

import os
import copy
from collections.abc import Iterable
from functools import lru_cache
from typing import TYPE_CHECKING, Any, overload

# [AI] Needed only for the annotations of get_token_bytes. TYPE_CHECKING is False when the code runs, so importing
# [AI] this module still doesn't load torch.
if TYPE_CHECKING:
    import torch

"""
[AI] CONCEPT (special tokens): extra vocabulary entries that never come from BPE merges. They are matched by exact
string and mapped to reserved ids appended AFTER the regular BPE vocabulary (see train_from_iterator). The
model treats them like any other token id, but we use them as structural markers: document boundaries and
the turn/tool boundaries of a chat. Ordinary text never produces them because we encode user text with
encode_ordinary (which does not parse special-token strings).
"""
SPECIAL_TOKENS = [
    # every document begins with the Beginning of Sequence (BOS) token that delimits documents
    "<|bos|>",
    # tokens below are only used during finetuning to render Conversations into token ids
    "<|user_start|>", # user messages
    "<|user_end|>",
    "<|assistant_start|>", # assistant messages
    "<|assistant_end|>",
    "<|python_start|>", # assistant invokes python REPL tool
    "<|python_end|>",
    "<|output_start|>", # python REPL outputs back to assistant
    "<|output_end|>",
]

# NOTE: this split pattern deviates from GPT-4 in that we use \p{N}{1,2} instead of \p{N}{1,3}
# I did this because I didn't want to "waste" too many tokens on numbers for smaller vocab sizes.
# I verified that 2 is the sweet spot for vocab size of 32K. 1 is a bit worse, 3 was worse still.
#[AI] 
# [AI] CONCEPT (pre-tokenization regex): before BPE runs, the text is first chopped into "words" by this regex, and
# [AI] BPE merges only happen INSIDE each chunk, never across chunk boundaries. That stops merges like "dog." or
# [AI] "word\n\n" from becoming single tokens and keeps tokens linguistically sensible. Alternatives, in order:
# [AI]   '(?i:[sdmt]|ll|ve|re)        English contractions: 's 'd 'm 't 'll 've 're (case-insensitive)
# [AI]   [^\r\n\p{L}\p{N}]?+\p{L}+    a run of letters (\p{L} = any Unicode letter), optionally preceded by one
# [AI]                                non-letter/digit/newline char (e.g. a leading space: " hello")
# [AI]   \p{N}{1,2}                   numbers, split into groups of at most 2 digits (see NOTE above; \p{N} = digit)
# [AI]   ' ?[^\s\p{L}\p{N}]++[\r\n]*' punctuation/symbol runs, optional leading space, optional trailing newlines
# [AI]   \s*[\r\n]                    whitespace that ends with a newline
# [AI]   \s+(?!\S)                    whitespace not followed by a non-space (leaves the last space for the
# [AI]                                next word)
# [AI]   \s+                          any remaining whitespace
# [AI] The possessive quantifiers (?+, ++) are why this needs a regex engine that supports them
# [AI] (rustbpe/tiktoken do).
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

# -----------------------------------------------------------------------------
# Tokenizer based on rustbpe + tiktoken combo
import pickle
import rustbpe
import tiktoken

"""
[AI] CONCEPT (BPE, byte-pair encoding): a tokenizer turns text into integer ids the model can consume. BPE starts
from the 256 possible bytes and repeatedly merges the most frequent adjacent pair of tokens into a new token,
until the vocabulary reaches the desired size. Frequent words/fragments become single tokens (short
sequences), while any text (any language, emoji, ...) can still be encoded because the byte fallback exists.
Two libraries split the work: `rustbpe` is a fast TRAINER (learns the merges from a text corpus), and
`tiktoken` is a fast ENCODER/DECODER for inference, built from the learned merges. Neither alone does both.
"""
class RustBPETokenizer:
    """Light wrapper around tiktoken (for efficient inference) but train with rustbpe"""

    def __init__(self, enc: tiktoken.Encoding, bos_token: str) -> None:
        self.enc = enc
        # [AI] cache the BOS id (a plain int) once; it's used constantly to delimit documents
        self.bos_token_id = self.encode_special(bos_token)

    @classmethod
    def train_from_iterator(cls, text_iterator: Iterable[str], vocab_size: int) -> "RustBPETokenizer":
        # 1) train using rustbpe
        tokenizer = rustbpe.Tokenizer()
        # the special tokens are inserted later in __init__, we don't train them here
        """
        [AI] (they take up the LAST len(SPECIAL_TOKENS) ids of the requested total vocab_size,
        so BPE gets the rest)
        """
        vocab_size_no_special = vocab_size - len(SPECIAL_TOKENS)
        # [AI] 256 = the base byte alphabet; fewer slots than that couldn't even represent every byte
        assert vocab_size_no_special >= 256, f"vocab_size_no_special must be at least 256, got {vocab_size_no_special}"
        tokenizer.train_from_iterator(text_iterator, vocab_size_no_special, pattern=SPLIT_PATTERN)
        # 2) construct the associated tiktoken encoding for inference
        pattern = tokenizer.get_pattern()
        mergeable_ranks_list = tokenizer.get_mergeable_ranks()
        """
        [AI] token bytes -> rank. The rank is both the token id and the merge priority: during encoding,
        tiktoken repeatedly applies the lowest-rank (= earliest-learned) merge available.
        """
        mergeable_ranks = {bytes(k): v for k, v in mergeable_ranks_list}
        # [AI] special tokens get ids immediately after the last BPE id, so they never collide with learned tokens
        tokens_offset = len(mergeable_ranks)
        special_tokens = {name: tokens_offset + i for i, name in enumerate(SPECIAL_TOKENS)}
        enc = tiktoken.Encoding(
            name="rustbpe",
            pat_str=pattern,
            mergeable_ranks=mergeable_ranks, # dict[bytes, int] (token bytes -> merge priority rank)
            special_tokens=special_tokens, # dict[str, int] (special token name -> token id)
        )
        return cls(enc, "<|bos|>")

    """
    [AI] Reload a tokenizer previously written by save(): the tiktoken Encoding object is simply unpickled.
    (Only unpickle files you trust: pickle can execute arbitrary code on load.)
    """
    @classmethod
    def from_directory(cls, tokenizer_dir: str) -> "RustBPETokenizer":
        pickle_path = os.path.join(tokenizer_dir, "tokenizer.pkl")
        with open(pickle_path, "rb") as f:
            enc = pickle.load(f)
        return cls(enc, "<|bos|>")

    """
    [AI] Alternative constructor: use one of OpenAI's published vocabularies (e.g. "gpt2", "cl100k_base") instead
    of our own trained one; handy for comparisons/baselines.
    """
    @classmethod
    def from_pretrained(cls, tiktoken_name: str) -> "RustBPETokenizer":
        # https://github.com/openai/tiktoken/blob/eedc8563/tiktoken_ext/openai_public.py
        enc = tiktoken.get_encoding(tiktoken_name)
        # tiktoken calls the special document delimiter token "<|endoftext|>"
        # yes this is confusing because this token is almost always PREPENDED to the beginning of the document
        # it most often is used to signal the start of a new sequence to the LLM during inference etc.
        # so in nanoChat we always use "<|bos|>" short for "beginning of sequence", but historically it is often called "<|endoftext|>".
        return cls(enc, "<|endoftext|>")

    def get_vocab_size(self) -> int:
        """
        [AI] total number of ids = BPE tokens + special tokens (the model's embedding table / output layer size
        is derived from this)
        """
        return self.enc.n_vocab

    def get_special_tokens(self) -> set[str]:
        return self.enc.special_tokens_set

    def id_to_token(self, id: int) -> str:
        return self.enc.decode([id])

    """
    [AI] Look up the id of one special token string such as "<|python_start|>". lru_cache memoizes results so
    repeated lookups (e.g. in the generation loop or per-conversation rendering) are a dict hit.
    (Caveat: caching a method keys on `self` too, which also keeps the instance alive.)
    """
    @lru_cache(maxsize=32)
    def encode_special(self, text: str) -> int:
        return self.enc.encode_single_token(text)

    def get_bos_token_id(self) -> int:
        return self.bos_token_id

    """
    [AI] Text -> token ids. `text` is one string (returns list[int]) or a list of strings (returns list[list[int]],
    encoded in parallel with `num_threads` threads in tiktoken, which is much faster for big datasets).
    `prepend` / `append` take a special-token string or an int id (e.g. BOS at the start of every document).
    """
    # [AI] The two @overload stubs have no body and never run. They tell the editor which return type goes with which
    # [AI] input type (str -> list[int], list[str] -> list[list[int]]); the real method follows them.
    @overload
    def encode(self, text: str, prepend: str | int | None = None, append: str | int | None = None, num_threads: int = 8) -> list[int]: ...
    @overload
    def encode(self, text: list[str], prepend: str | int | None = None, append: str | int | None = None, num_threads: int = 8) -> list[list[int]]: ...
    def encode(
        self,
        text: str | list[str],
        prepend: str | int | None = None,
        append: str | int | None = None,
        num_threads: int = 8,
    ) -> list[int] | list[list[int]]:
        # text can be either a string or a list of strings

        # [AI] resolve prepend/append to int ids once, up front
        if prepend is not None:
            prepend_id = prepend if isinstance(prepend, int) else self.encode_special(prepend)
        if append is not None:
            append_id = append if isinstance(append, int) else self.encode_special(append)

        if isinstance(text, str):
            """
            [AI] encode_ordinary: pure BPE, special-token strings inside `text` are treated as normal text
            (so users can't inject e.g. "<|assistant_end|>" through their message content)
            """
            ids = self.enc.encode_ordinary(text)
            if prepend is not None:
                ids.insert(0, prepend_id) # TODO: slightly inefficient here? :( hmm
            if append is not None:
                ids.append(append_id)
        elif isinstance(text, list):
            ids = self.enc.encode_ordinary_batch(text, num_threads=num_threads)
            if prepend is not None:
                for ids_row in ids:
                    ids_row.insert(0, prepend_id) # TODO: same
            if append is not None:
                for ids_row in ids:
                    ids_row.append(append_id)
        else:
            raise ValueError(f"Invalid input type: {type(text)}")

        return ids

    # [AI] lets you write tokenizer("text") as shorthand for tokenizer.encode("text")
    @overload
    def __call__(self, text: str, *args: Any, **kwargs: Any) -> list[int]: ...
    @overload
    def __call__(self, text: list[str], *args: Any, **kwargs: Any) -> list[list[int]]: ...
    def __call__(self, *args: Any, **kwargs: Any) -> list[int] | list[list[int]]:
        return self.encode(*args, **kwargs)

    def decode(self, ids: list[int]) -> str:
        """
        [AI] ids -> text. Token boundaries can split a multi-byte UTF-8 character, so decoding a partial stream
        may produce replacement characters until the full character's bytes are available.
        """
        return self.enc.decode(ids)

    # [AI] Raw bytes of one token (no UTF-8 decoding); useful e.g. for computing each token's byte length.
    def decode_single_token_bytes(self, token_id: int) -> bytes:
        return self.enc.decode_single_token_bytes(token_id)

    def save(self, tokenizer_dir: str) -> None:
        # save the encoding object to disk
        os.makedirs(tokenizer_dir, exist_ok=True)
        pickle_path = os.path.join(tokenizer_dir, "tokenizer.pkl")
        with open(pickle_path, "wb") as f:
            pickle.dump(self.enc, f)
        print(f"Saved tokenizer encoding to {pickle_path}")

    """
    [AI] CONCEPT (chat format + loss mask): a language model only sees a flat token stream, so a multi-turn chat is
    "rendered" into one sequence using the special tokens as delimiters, roughly:
      <|bos|> <|user_start|> user text <|user_end|> <|assistant_start|> assistant text <|assistant_end|> ...
    (with <|python_start|>..<|python_end|> / <|output_start|>..<|output_end|> inside assistant turns for tool use).
    Alongside the ids we return a parallel `mask`: 1 = "train the model to predict this token", 0 = ignore it
    in the loss. In supervised finetuning we only want the model to learn to produce the ASSISTANT's tokens;
    user text, system text, and tool outputs (which come from Python at inference time, not the model) get 0.
    The model still reads the 0-masked tokens as context; they just don't contribute to the loss.
    """
    def render_conversation(self, conversation: dict[str, Any], max_tokens: int = 2048) -> tuple[list[int], list[int]]:
        """
        Tokenize a single Chat conversation (which we call a "doc" or "document" here).
        Returns:
        - ids: list[int] is a list of token ids of this rendered conversation
        - mask: list[int] of same length, mask = 1 for tokens that the Assistant is expected to train on.
        """
        # ids, masks that we will return and a helper function to help build them up.
        ids, mask = [], []
        # [AI] append one id (or a list of ids) and the same mask value for each of them, keeping ids/mask aligned
        def add_tokens(token_ids: int | list[int], mask_val: int) -> None:
            if isinstance(token_ids, int):
                token_ids = [token_ids]
            ids.extend(token_ids)
            mask.extend([mask_val] * len(token_ids))

        # sometimes the first message is a system message...
        # => just merge it with the second (user) message
        if conversation["messages"][0]["role"] == "system":
            # some conversation surgery is necessary here for now...
            conversation = copy.deepcopy(conversation) # avoid mutating the original
            messages = conversation["messages"]
            assert messages[1]["role"] == "user", "System message must be followed by a user message"
            messages[1]["content"] = messages[0]["content"] + "\n\n" + messages[1]["content"]
            messages = messages[1:]
        else:
            messages = conversation["messages"]
        assert len(messages) >= 1, f"Conversation has less than 1 message: {messages}"

        # fetch all the special tokens we need
        bos = self.get_bos_token_id()
        user_start, user_end = self.encode_special("<|user_start|>"), self.encode_special("<|user_end|>")
        assistant_start, assistant_end = self.encode_special("<|assistant_start|>"), self.encode_special("<|assistant_end|>")
        python_start, python_end = self.encode_special("<|python_start|>"), self.encode_special("<|python_end|>")
        output_start, output_end = self.encode_special("<|output_start|>"), self.encode_special("<|output_end|>")

        # now we can tokenize the conversation
        # [AI] BOS marks the start of the document; it is context only (mask 0), the model isn't trained to emit it here
        add_tokens(bos, 0)
        for i, message in enumerate(messages):

            # some sanity checking here around assumptions, to prevent footguns
            # [AI] (messages must strictly alternate user, assistant, user, ... starting with the user)
            must_be_from = "user" if i % 2 == 0 else "assistant"
            assert message["role"] == must_be_from, f"Message {i} is from {message['role']} but should be from {must_be_from}"

            # content can be either a simple string or a list of parts (e.g. containing tool calls)
            content = message["content"]

            if message["role"] == "user":
                assert isinstance(content, str), "User messages are simply expected to be strings"
                value_ids = self.encode(content)
                add_tokens(user_start, 0)
                add_tokens(value_ids, 0)
                add_tokens(user_end, 0)
            elif message["role"] == "assistant":
                """
                [AI] <|assistant_start|> has mask 0: at inference time WE insert it to prompt the model, so the
                model never needs to predict it. Everything after it up to and including <|assistant_end|>
                is supervised, so the model learns both what to say and when to stop.
                """
                add_tokens(assistant_start, 0)
                if isinstance(content, str):
                    # simple string => simply add the tokens
                    value_ids = self.encode(content)
                    add_tokens(value_ids, 1)
                elif isinstance(content, list):
                    for part in content:
                        value_ids = self.encode(part["text"])
                        if part["type"] == "text":
                            # string part => simply add the tokens
                            add_tokens(value_ids, 1)
                        elif part["type"] == "python":
                            # python tool call => add the tokens inside <|python_start|> and <|python_end|>
                            add_tokens(python_start, 1)
                            add_tokens(value_ids, 1)
                            add_tokens(python_end, 1)
                        elif part["type"] == "python_output":
                            # python output => add the tokens inside <|output_start|> and <|output_end|>
                            # none of these tokens are supervised because the tokens come from Python at test time
                            add_tokens(output_start, 0)
                            add_tokens(value_ids, 0)
                            add_tokens(output_end, 0)
                        else:
                            raise ValueError(f"Unknown part type: {part['type']}")
                else:
                    raise ValueError(f"Unknown content type: {type(content)}")
                add_tokens(assistant_end, 1)

        # truncate to max_tokens tokens MAX (helps prevent OOMs)
        # [AI] (a very long conversation can lose its tail, including <|assistant_end|>; ids and mask are cut together)
        ids = ids[:max_tokens]
        mask = mask[:max_tokens]
        return ids, mask

    def visualize_tokenization(self, ids: list[int], mask: list[int], with_token_id: bool = False) -> str:
        """Small helper function useful in debugging: visualize the tokenization of render_conversation"""
        # [AI] ANSI terminal escape codes for coloring text: green = supervised (mask 1), red = not supervised (mask 0)
        RED = '\033[91m'
        GREEN = '\033[92m'
        RESET = '\033[0m'
        GRAY = '\033[90m'
        tokens = []
        for i, (token_id, mask_val) in enumerate(zip(ids, mask)):
            token_str = self.decode([token_id])
            color = GREEN if mask_val == 1 else RED
            tokens.append(f"{color}{token_str}{RESET}")
            if with_token_id:
                tokens.append(f"{GRAY}({token_id}){RESET}")
        return '|'.join(tokens)

    def render_for_completion(self, conversation: dict[str, Any]) -> list[int]:
        """
        Used during Reinforcement Learning. In that setting, we want to
        render the conversation priming the Assistant for a completion.
        Unlike the Chat SFT case, we don't need to return the mask.
        """
        # We have some surgery to do: we need to pop the last message (of the Assistant)
        conversation = copy.deepcopy(conversation) # avoid mutating the original
        messages = conversation["messages"]
        assert messages[-1]["role"] == "assistant", "Last message must be from the Assistant"
        messages.pop() # remove the last message (of the Assistant) inplace

        # Now tokenize the conversation
        ids, mask = self.render_conversation(conversation)

        # Finally, to prime the Assistant for a completion, append the Assistant start token
        """
        [AI] The model then continues from here, i.e. it writes the assistant's reply (this mirrors what the
        Engine sees at inference time: a prompt ending in <|assistant_start|>).
        """
        assistant_start = self.encode_special("<|assistant_start|>")
        ids.append(assistant_start)
        return ids

# -----------------------------------------------------------------------------
# nanochat-specific convenience functions

"""
[AI] Load the tokenizer that tok_train.py saved under <base_dir>/tokenizer (imports are done lazily inside the
function, so importing this module stays light).
"""
def get_tokenizer() -> RustBPETokenizer:
    from nanochat.common import get_base_dir
    base_dir = get_base_dir()
    tokenizer_dir = os.path.join(base_dir, "tokenizer")
    return RustBPETokenizer.from_directory(tokenizer_dir)

"""
[AI] Load a 1D tensor giving the number of UTF-8 bytes each token id represents (written by tok_train.py). It is
used to compute a tokenizer-independent metric, bits-per-byte, so models with different vocabularies can be
compared fairly (loss per token isn't comparable across tokenizers, loss per byte is).
"""
def get_token_bytes(device: "str | torch.device" = "cpu") -> "torch.Tensor":
    import torch
    from nanochat.common import get_base_dir
    base_dir = get_base_dir()
    tokenizer_dir = os.path.join(base_dir, "tokenizer")
    token_bytes_path = os.path.join(tokenizer_dir, "token_bytes.pt")
    assert os.path.exists(token_bytes_path), f"Token bytes not found at {token_bytes_path}? It gets written by tok_train.py"
    with open(token_bytes_path, "rb") as f:
        token_bytes = torch.load(f, map_location=device)
    return token_bytes
