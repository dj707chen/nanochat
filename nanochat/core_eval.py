# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Functions for evaluating the CORE metric, as described in the DCLM paper.
https://arxiv.org/abs/2406.11794

TODOs:
- All tasks ~match except for squad. We get 31% reference is 37%. Figure out why.
"""
import random
from typing import Any

"""
[AI] OVERVIEW (CORE benchmark): CORE (from the DCLM paper) is a suite of ~20 small tasks used to score a base
(pretrained, not chat-tuned) language model. No weights are updated: each task is posed as TEXT the model
must continue, optionally preceded by a few solved examples ('few-shot' / in-context learning, where the
model infers the task purely from the prompt). Three task types are supported:
  - multiple_choice: same question, different answer choices; pick the choice the model finds most likely.
  - schema (Winograd-style): different contexts, same ending; pick the context that best explains the
    ending.
  - language_modeling: the model must reproduce a held-out continuation exactly (greedy decoding). 'Most
    likely' is measured by average per-token cross-entropy loss over just the answer tokens. Jinja2 is
    used only as a convenient string templating engine to build the prompts.
"""
from jinja2 import Template
import torch
import torch.distributed as dist
from torch import Tensor

from nanochat.tokenizer import RustBPETokenizer

# -----------------------------------------------------------------------------
# Prompt rendering utilities

"""
[AI] Builds one full prompt PER answer choice: [few-shot solved examples] + question + delimiter + choice.
All prompts share the same prefix and differ only in the final choice text; the model's loss on that
differing part is the score for the choice. Returns list[str] (one per choice).
"""
def render_prompts_mc(item: dict[str, Any], continuation_delimiter: str, fewshot_examples: list[dict[str, Any]] | None = None) -> list[str]:
    """Render complete prompts for a multiple choice question"""
    """
    [AI] Jinja2 template: `{% for %}` loops over few-shot examples, printing each one's question and its CORRECT
    choice (example.choices[example.gold]); `{%-`/`-%}` strip surrounding whitespace.
    """
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    prompts = [template.render(choice=choice, **context) for choice in item['choices']]
    return prompts


"""
[AI] Schema tasks (Winograd-like): the candidates are alternative CONTEXTS that precede an identical
continuation. One prompt per context option; the continuation text is the same in every prompt.
"""
def render_prompts_schema(item: dict[str, Any], continuation_delimiter: str, fewshot_examples: list[dict[str, Any]] | None = None) -> list[str]:
    """Render complete prompts for a schema question"""
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context_options[example.gold] }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ context }}{{ continuation_delimiter }}{{ item.continuation }}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    prompts = [template.render(context=context_option, **context)
               for context_option in item['context_options']]
    return prompts


"""
[AI] Language-modeling tasks: returns two prompts that differ only in whether the true continuation is appended.
The first marks the boundary (where the continuation starts in token space); the second is the one scored.
"""
def render_prompts_lm(item: dict[str, Any], continuation_delimiter: str, fewshot_examples: list[dict[str, Any]] | None = None) -> list[str]:
    """
    Render complete prompt for a language modeling task.
    Notice that we manually trim the context in the template,
    which in some datasets seems to have trailing whitespace (which we don't want).
    """
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context | trim }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ item.context | trim }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    context = {
        'fewshot_examples': fewshot_examples,
        'continuation_delimiter': continuation_delimiter,
        'item': item
    }
    # Return two prompts: without and with the continuation
    prompt_without = template.render(include_continuation=False, **context)
    prompt_with = template.render(include_continuation=True, **context)
    # Due to the way the data seems to be stored, I think I need to strip in the case of LM here.
    # Otherwise we may get trailing whitespaces in prompt_without (which get absorbed into the next
    # token in prompt_with), meaning we don't get a nice and clean prefix in the token space
    # to detect the final continuation. Tokenizers...
    prompt_without = prompt_without.strip()
    return [prompt_without, prompt_with]


"""
[AI] Used to locate, in TOKEN space, where the shared part of the prompts ends: a common prefix (multiple choice:
same question, different ending) or common suffix (schema: different context, same ending).
Returns how many leading (or trailing) tokens are identical across ALL sequences.
"""
def find_common_length(token_sequences: list[list[int]], direction: str = 'left') -> int:
    """
    Find the length of the common prefix or suffix across token sequences
    - direction: 'left' for prefix, 'right' for suffix
    """
    # [AI] Can't share more than the shortest sequence's length.
    min_len = min(len(seq) for seq in token_sequences)
    indices = {
        'left': range(min_len),
        # [AI] Negative indices -1, -2, ... walk backward from the end of each sequence.
        'right': range(-1, -min_len-1, -1)
    }[direction]
    # Find the first position where the token sequences differ
    for i, idx in enumerate(indices):
        token = token_sequences[0][idx]
        if not all(seq[idx] == token for seq in token_sequences):
            return i
    return min_len


"""
[AI] Batching: variable-length token lists -> one rectangular (bsz, seq_len) int64 tensor, padded on the RIGHT.
Because the model is causal (a position only sees earlier tokens), right padding doesn't affect the logits
at real positions, and padded positions are never scored (indices stop at each sequence's true end).
"""
def stack_sequences(tokens: list[list[int]], pad_token_id: int) -> Tensor:
    """Stack up a list of token sequences, pad to longest on the right"""
    bsz, seq_len = len(tokens), max(len(x) for x in tokens)
    # [AI] Pre-fill with the pad id, then overwrite the real tokens row by row.
    input_ids = torch.full((bsz, seq_len), pad_token_id, dtype=torch.long)
    for i, x in enumerate(tokens):
        input_ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
    return input_ids


"""
[AI] Tokenize all choice prompts (each prefixed with BOS). Since they share the same question text, the common
token prefix is the context; everything after it is the answer span [start, end) for each choice.
"""
def batch_sequences_mc(tokenizer: RustBPETokenizer, prompts: list[str]) -> tuple[list[list[int]], list[int], list[int]]:
    # In multiple choice, contexts are the same but the continuation is different (common prefix)
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    # figure out the start and end of each continuation
    answer_start_idx = find_common_length(tokens, direction='left')
    start_indices = [answer_start_idx] * len(prompts)
    end_indices = [len(x) for x in tokens]
    return tokens, start_indices, end_indices


"""
[AI] Same but mirrored: the continuation is the shared suffix, and the span to score for each option is the
shared-suffix region [end - suffix_length, end). We compare how likely the same ending is under each
context.
"""
def batch_sequences_schema(tokenizer: RustBPETokenizer, prompts: list[str]) -> tuple[list[list[int]], list[int], list[int]]:
    # In schema tasks, contexts vary but continuation is the same (common suffix)
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    # figure out the start and end of each context
    suffix_length = find_common_length(tokens, direction='right')
    end_indices = [len(x) for x in tokens]
    start_indices = [ei - suffix_length for ei in end_indices]
    return tokens, start_indices, end_indices


"""
[AI] Token-level boundary for the LM task: the 'without' prompt is a prefix of the 'with' prompt, so the
continuation to predict is tokens_with[start_idx:end_idx]. Only one sequence (batch of 1) is needed.
"""
def batch_sequences_lm(tokenizer: RustBPETokenizer, prompts: list[str]) -> tuple[list[list[int]], list[int], list[int]]:
    # In LM tasks, we have two prompts: without and with continuation
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    tokens_without, tokens_with = tokens
    start_idx, end_idx = len(tokens_without), len(tokens_with)
    assert start_idx < end_idx, "prompt without is supposed to be a prefix of prompt with"
    assert tokens_without == tokens_with[:start_idx], "prompt without is supposed to be a prefix of prompt with"
    # we only need the with continuation prompt in the LM task, i.e. batch size of 1
    return [tokens_with], [start_idx], [end_idx]


# [AI] Evaluation only: no gradients/autograd graph needed (saves memory and time).
"""
[AI] Runs the model over (B, T) token ids and returns the per-position cross-entropy loss (B, T) plus the
argmax token the model predicts at each position. 'Loss at position t' = how surprised the model is by
token t+1 given tokens <= t.
"""
@torch.no_grad()
def forward_model(model: torch.nn.Module, input_ids: Tensor) -> tuple[Tensor, Tensor]:
    """
    Take BxT tensor of token ids, return BxT tensor of losses and argmax predictions.
    The last column of losses is set to nan because we don't have autoregressive targets there.
    """
    batch_size, seq_len = input_ids.size()
    # [AI] Without targets the model returns logits of shape (B, T, vocab_size).
    outputs: Tensor = model(input_ids)
    # Roll the tensor to the left by one position to get the (autoregressive) target ids
    """
    [AI] roll(-1) shifts left: target_ids[:, t] = input_ids[:, t+1] (the next token); the first token wraps to
    the end.
    """
    target_ids = torch.roll(input_ids, shifts=-1, dims=1)
    # Calculate cross entropy at all positions
    # [AI] Flatten (B, T, V) -> (B*T, V) for cross_entropy; reduction='none' keeps one loss per position.
    losses = torch.nn.functional.cross_entropy(
        outputs.view(batch_size * seq_len, -1),
        target_ids.view(batch_size * seq_len),
        reduction='none'
    ).view(batch_size, seq_len)
    # Set the last column to be nan because there is no autoregressive loss there
    """
    [AI] The wrapped-around last column is meaningless (no real next token), so mark it NaN rather than let it
    leak.
    """
    losses[:, -1] = float('nan')
    # Get the argmax predictions at each position
    # [AI] Greedy prediction: highest-logit token at each position (used by the language_modeling task).
    predictions = outputs.argmax(dim=-1)
    return losses, predictions


"""
[AI] Score ONE benchmark item. Steps: sample few-shot examples -> render prompts -> tokenize and locate answer
spans -> (truncate to model context) -> batch + pad -> forward -> compare. Returns True if the model is
right. Note each call runs a tiny batch (one row per answer choice), so GPU utilization is low; throughput
comes from spreading examples across ranks in evaluate_task.
"""
@torch.no_grad()
def evaluate_example(
    idx: int,
    model: torch.nn.Module,
    tokenizer: RustBPETokenizer,
    data: list[dict[str, Any]],
    device: torch.device,
    task_meta: dict[str, Any],
) -> bool:
    """Evaluate a single example, return True if correct, False otherwise"""
    item = data[idx]
    task_type = task_meta['task_type']
    num_fewshot = task_meta['num_fewshot']
    continuation_delimiter = task_meta['continuation_delimiter']

    # Sample few-shot examples (excluding current item)
    fewshot_examples: list[dict[str, Any]] = []
    if num_fewshot > 0:
        """
        [AI] Per-example seeded RNG => the same few-shot examples are chosen every run/rank, making scores
        reproducible.
        """
        rng = random.Random(1234 + idx)
        available_indices = [i for i in range(len(data)) if i != idx]
        fewshot_indices = rng.sample(available_indices, num_fewshot)
        fewshot_examples = [data[i] for i in fewshot_indices]

    # Render prompts and batch sequences based on task type
    if task_type == 'multiple_choice':
        prompts = render_prompts_mc(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_mc(tokenizer, prompts)
    elif task_type == 'schema':
        prompts = render_prompts_schema(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_schema(tokenizer, prompts)
    elif task_type == 'language_modeling':
        prompts = render_prompts_lm(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_lm(tokenizer, prompts)
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    # Some models can't forward sequences beyond a certain length (e.g. GPT-2)
    # In these cases, we have to truncate sequences to max length and adjust the indices
    """
    [AI] If the model has a context limit, keep only the LAST max_tokens tokens (the end holds the answer).
    Cropping from the left shifts positions, so the answer-span indices are shifted down by the number of
    removed tokens.
    """
    if hasattr(model, 'max_seq_len') and model.max_seq_len is not None:
        max_tokens: int = model.max_seq_len
        new_tokens, new_start_idxs, new_end_idxs = [], [], []
        for t, s, e in zip(tokens, start_idxs, end_idxs):
            if len(t) > max_tokens:
                num_to_crop = len(t) - max_tokens
                new_tokens.append(t[-max_tokens:]) # take the last max_tokens tokens
                new_start_idxs.append(s - num_to_crop) # shift the indices down
                new_end_idxs.append(e - num_to_crop)
                assert s - num_to_crop >= 0, "this should never happen right?"
                assert e - num_to_crop >= 0, "this should never happen right?"
            else:
                new_tokens.append(t) # keep unchanged
                new_start_idxs.append(s)
                new_end_idxs.append(e)
        tokens, start_idxs, end_idxs = new_tokens, new_start_idxs, new_end_idxs

    # Stack up all the sequences into a batch
    # [AI] Any id works as padding since padded positions are never scored; BOS is convenient.
    pad_token_id = tokenizer.get_bos_token_id() # use BOS as pad token is ok
    input_ids = stack_sequences(tokens, pad_token_id)
    input_ids = input_ids.to(device)

    # Forward the model, get the autoregressive loss and argmax prediction at each token
    # [AI] One forward pass over all candidate sequences at once.
    losses, predictions = forward_model(model, input_ids)

    # See if the losses/predictions come out correctly
    if task_type == 'language_modeling':
        # language modeling task is currently always batch size 1
        si = start_idxs[0]
        ei = end_idxs[0]
        # predictions[i] predict input_ids[i+1] autoregressively
        """
        [AI] Off-by-one: the prediction made AT position i is for token i+1, so to check tokens [si, ei) we
        read the predictions from positions [si-1, ei-1). The task counts as correct only if ALL
        continuation tokens match.
        """
        predicted_tokens = predictions[0, si-1:ei-1]
        actual_tokens = input_ids[0, si:ei]
        is_correct = torch.all(predicted_tokens == actual_tokens).item()
    elif task_type in ['multiple_choice', 'schema']:
        # For MC/schema: find the option with lowest average loss
        """
        [AI] Score of each choice = mean cross-entropy over its answer tokens only (same si-1:ei-1 shift as
        above); the lowest loss = the choice the model considers most probable. Averaging over tokens
        (instead of summing) avoids systematically favoring shorter answers. Result is compared to the
        labeled gold index.
        """
        mean_losses = [losses[i, si-1:ei-1].mean().item()
                        for i, (si, ei) in enumerate(zip(start_idxs, end_idxs))]
        pred_idx = mean_losses.index(min(mean_losses))
        is_correct = pred_idx == item['gold']
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    return is_correct


"""
[AI] CONCEPT (data-parallel evaluation): with torchrun, rank r evaluates examples r, r+W, r+2W, ... of the
dataset (a strided split), then an all_reduce(SUM) combines the 0/1 results so every rank ends up with the
full correctness vector. Returns accuracy (fraction correct) for the task.
"""
def evaluate_task(
    model: torch.nn.Module,
    tokenizer: RustBPETokenizer,
    data: list[dict[str, Any]],
    device: torch.device,
    task_meta: dict[str, Any],
) -> float:
    """
    This function is responsible for evaluating one task across many examples.
    It also handles dispatch to all processes if the script is run with torchrun.
    """
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    """
    [AI] One slot per example; each rank fills in only its own examples, leaving 0 elsewhere, so a SUM merges
    them.
    """
    correct = torch.zeros(len(data), dtype=torch.float32, device=device)
    # stride the examples to each rank
    for idx in range(rank, len(data), world_size):
        is_correct = evaluate_example(idx, model, tokenizer, data, device, task_meta)
        correct[idx] = float(is_correct)
    # sync results across all the processes if running distributed
    if world_size > 1:
        # [AI] Wait until every rank has finished its share before reducing.
        dist.barrier()
        dist.all_reduce(correct, op=dist.ReduceOp.SUM)
    # compute the mean
    mean_correct = correct.mean().item()
    return mean_correct
