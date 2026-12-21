# NOTE: comments tagged "[AI]" were added later to explain the code; untagged comments are the original ones.
"""
New and upgraded chat mode because a lot of the code has changed since the last one.

Intended to be run single GPU only atm:
python -m scripts.chat_cli
"""
# [AI] OVERVIEW: a minimal terminal chat client. It loads a trained chat model (SFT or RL checkpoint) and runs a
# [AI] loop: read user text -> wrap it in the chat special tokens -> let the model generate the assistant reply
# [AI] token by token -> print the tokens as they stream in -> remember everything in one growing token list so
# [AI] the model sees the whole history on the next turn. The model itself is stateless; the "conversation" is
# [AI] just the token list `conversation_tokens`.
import argparse
import torch
from nanochat.common import compute_init, autodetect_device_type
from nanochat.engine import Engine
from nanochat.checkpoint_manager import load_model

# [AI] Command-line flags (single-letter short forms for convenience).
parser = argparse.ArgumentParser(description='Chat with the model')
# [AI] Which checkpoint family to load: "sft" (supervised fine-tuned chat model) or "rl" (after the
# [AI] reinforcement-learning stage). -g/-s pick a specific model tag / training step; by default the latest is
# [AI] used.
parser.add_argument('-i', '--source', type=str, default="sft", help="Source of the model: sft|rl")
parser.add_argument('-g', '--model-tag', type=str, default=None, help='Model tag to load')
parser.add_argument('-s', '--step', type=int, default=None, help='Step to load')
# [AI] If given, run non-interactively: answer this single prompt and exit (handy for scripts / quick tests).
parser.add_argument('-p', '--prompt', type=str, default='', help='Prompt the model, get a single response back')
# [AI] Sampling controls. Temperature rescales the logits before sampling: lower (<1) = more deterministic /
# [AI] conservative, higher = more random / diverse; 0 would be greedy decoding. top-k keeps only the k most
# [AI] likely next tokens before sampling, which avoids very unlikely (garbage) tokens. Defaults (0.6, 50) trade
# [AI] a little diversity for more coherent answers.
parser.add_argument('-t', '--temperature', type=float, default=0.6, help='Temperature for generation')
parser.add_argument('-k', '--top-k', type=int, default=50, help='Top-k sampling parameter')
parser.add_argument('--device-type', type=str, default='', choices=['cuda', 'cpu', 'mps'], help='Device type for evaluation: cuda|cpu|mps. empty => autodetect')
args = parser.parse_args()

# Init the model and tokenizer

# [AI] Pick the compute device (CUDA GPU / Apple MPS / CPU) unless overridden. This script is meant for a single
# [AI] process, so the distributed-training return values (ddp rank etc.) are unused.
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
# [AI] Load weights + tokenizer from the checkpoint. phase="eval" -> inference mode (no training behaviour).
# [AI] `meta` (checkpoint metadata) is not needed here.
model, tokenizer, meta = load_model(args.source, device, phase="eval", model_tag=args.model_tag, step=args.step)

# Special tokens for the chat state machine
# [AI] CHAT FORMAT. The tokenizer reserves special tokens (single ids that can't be produced by normal text) that
# [AI] mark the structure of a conversation. During SFT the model saw conversations rendered as: <|bos|>
# [AI] <|user_start|> user text <|user_end|> <|assistant_start|> assistant text <|assistant_end|> <|user_start|>
# [AI] ... Here we rebuild the same layout by hand so the prompt matches what the model was trained on. <|bos|>
# [AI] starts a conversation, and <|assistant_end|> is the token the model emits to say "I'm done with my reply".
bos = tokenizer.get_bos_token_id()
user_start, user_end = tokenizer.encode_special("<|user_start|>"), tokenizer.encode_special("<|user_end|>")
assistant_start, assistant_end = tokenizer.encode_special("<|assistant_start|>"), tokenizer.encode_special("<|assistant_end|>")

# Create Engine for efficient generation
# [AI] The Engine wraps the model for efficient text generation: it runs the prompt through the model once
# [AI] (prefill) while filling a KV cache (the stored keys/values of all earlier tokens), then generates one
# [AI] token at a time, where each step only has to process the newest token and re-use the cached keys/values
# [AI] instead of re-running the whole sequence. It also implements the calculator tool: if the model writes a
# [AI] <|python_start|> ... <|python_end|> expression, the Engine evaluates it and injects the result for the
# [AI] model to continue from.
engine = Engine(model, tokenizer)

print("\nNanoChat Interactive Mode")
print("-" * 50)
print("Type 'quit' or 'exit' to end the conversation")
print("Type 'clear' to start a new conversation")
print("-" * 50)

# [AI] The entire conversation so far as a flat list of token ids (starts with just <|bos|>). It grows by one
# [AI] user turn and one assistant turn per loop iteration; the 'clear' command resets it. Note that the whole
# [AI] list is passed to engine.generate on every turn, so the full history is re-processed (prefilled) each
# [AI] time; there is no KV cache reuse between turns, and the code does not truncate the history (very long
# [AI] chats could exceed the model's maximum context length).
conversation_tokens = [bos]

# [AI] Main REPL (read-eval-print loop).
while True:

    # [AI] Prompt mode: use the -p text as the (only) user message; interactive mode: read from stdin below.
    if args.prompt:
        # Get the prompt from the launch command
        user_input = args.prompt
    else:
        # Get the prompt interactively from the console
        try:
            user_input = input("\nUser: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

    # [AI] Commands are handled in Python and never sent to the model.
    # Handle special commands
    if user_input.lower() in ['quit', 'exit']:
        print("Goodbye!")
        break

    if user_input.lower() == 'clear':
        conversation_tokens = [bos]
        print("Conversation cleared.")
        continue

    if not user_input:
        continue

    # [AI] Append the user turn in training format: <|user_start|> + tokenized text + <|user_end|>.
    # [AI] tokenizer.encode turns the string into BPE token ids (the text itself is never fed to the model, only
    # [AI] ids).
    # Add User message to the conversation
    conversation_tokens.append(user_start)
    conversation_tokens.extend(tokenizer.encode(user_input))
    conversation_tokens.append(user_end)

    # [AI] Append <|assistant_start|>: this "primes" the model so the most natural continuation is the
    # [AI] assistant's reply.
    # Kick off the assistant
    conversation_tokens.append(assistant_start)
    # [AI] num_samples=1: one reply (batch of 1). max_tokens caps the reply length so a runaway generation stops
    # [AI] after 256 new tokens; temperature / top_k as discussed above.
    generate_kwargs = {
        "num_samples": 1,
        "max_tokens": 256,
        "temperature": args.temperature,
        "top_k": args.top_k,
    }
    response_tokens = []
    print("\nAssistant: ", end="", flush=True)
    # [AI] engine.generate is a Python generator that STREAMS tokens: each iteration is one decoding step across
    # [AI] the batch, yielding token_column (one new token id per sample, so a list of length num_samples) and
    # [AI] token_masks (1 = sampled by the model, 0 = forced by the Engine, e.g. a calculator result; unused
    # [AI] here). Because we print every token immediately (flush=True) the user sees the reply appear
    # [AI] incrementally instead of waiting for the full answer.
    for token_column, token_masks in engine.generate(conversation_tokens, **generate_kwargs):
        # [AI] With num_samples=1 there is exactly one column entry, so take it.
        token = token_column[0] # pop the batch dimension (num_samples=1)
        response_tokens.append(token)
        # [AI] Decode token by token for streaming. (A multi-byte character can be split across tokens, so
        # [AI] per-token decoding may occasionally show a replacement character mid-stream; the stored token ids
        # [AI] are unaffected.)
        token_text = tokenizer.decode([token])
        print(token_text, end="", flush=True)
    print()
    # [AI] The generator usually already yields <|assistant_end|> as its last token, but if generation stopped
    # [AI] for another reason (the 256-token cap, or a sampled <|bos|>) the reply would be unterminated. Training
    # [AI] data always ends an assistant turn with <|assistant_end|>, so we add it to keep the history
    # [AI] well-formed before the next user turn is appended.
    # we have to ensure that the assistant end token is the last token
    # so even if generation ends due to max tokens, we have to append it to the end
    if response_tokens[-1] != assistant_end:
        response_tokens.append(assistant_end)
    # [AI] Commit the assistant reply to the history so the next turn is conditioned on it (this is what gives
    # [AI] the chat "memory").
    conversation_tokens.extend(response_tokens)

    # In the prompt mode, we only want a single response and exit
    if args.prompt:
        break
