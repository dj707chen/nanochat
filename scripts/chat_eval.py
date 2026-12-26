# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Evaluate the Chat model.
All the generic code lives here, and all the evaluation-specific
code lives in nanochat directory and is imported from here.

Example runs:
python -m scripts.chat_eval -i sft -a ARC-Easy
torchrun --nproc_per_node=8 -m scripts.chat_eval -- -i sft -a ARC-Easy
"""

"""
[AI] OVERVIEW. Evaluating a *chat* model (after SFT/RL) on benchmark tasks from tasks/*.py. Every Task yields
"conversations" (a dict with a "messages" list of {"role", "content"} items, last one being the reference
assistant answer). Two evaluation styles exist, selected by task.eval_type:
  - generative: the model writes a free-form answer (GSM8K math, HumanEval code); we run the task's
    checker on it.
  - categorical: multiple choice (MMLU, ARC); we do NOT sample text, we look at which answer letter the
    model assigns the highest logit to. This is faster (one forward pass, batchable) and easier for
    small models.
"""
import argparse
from functools import partial
import torch
import torch.distributed as dist
from torch import Tensor

from nanochat.common import compute_init, compute_cleanup, get_dist_info, print0, autodetect_device_type
from nanochat.checkpoint_manager import load_model
from nanochat.engine import Engine
from nanochat.gpt import GPT
from nanochat.tokenizer import RustBPETokenizer

from tasks.common import Task
from tasks.humaneval import HumanEval
from tasks.mmlu import MMLU
from tasks.arc import ARC
from tasks.gsm8k import GSM8K

# -----------------------------------------------------------------------------
# Generative evaluation loop (we go one problem at a time, sample, evaluate)

"""
[AI] Generative evaluation: one problem at a time, sample num_samples completions, check each with the task's
own evaluator, and count the problem as solved if ANY sample passes (this is the "pass@k" metric with
k=num_samples; with the default k=1 it is plain accuracy). Problems are strided across GPU ranks (rank r
does r, r+W, r+2W, ...).
"""
def run_generative_eval(
    task_object: Task,
    tokenizer: RustBPETokenizer,
    model: GPT,
    engine: Engine,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    max_problems: int | None = None,
) -> float:

    # [AI] Read distributed info from the environment (ddp is False for a normal single-process run).
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    device = model.get_device()

    # [AI] max_problems lets you do a quick, truncated run on only the first N problems of the task.
    num_problems = len(task_object) if max_problems is None else min(len(task_object), max_problems)

    # Run the evaluation
    num_passed, total = 0, 0
    # [AI] Data parallelism over problems: this rank handles only every ddp_world_size-th problem.
    for i in range(ddp_rank, num_problems, ddp_world_size):
        conversation = task_object[i]

        # Tokenize the prompt
        """
        [AI] render_for_completion tokenizes the conversation in chat format WITHOUT the final assistant
        message and appends the <|assistant_start|> token, so the model is "primed" to produce the
        assistant's reply. Returns a list of ids.
        """
        encoded_prompt = tokenizer.render_for_completion(conversation)
        # Get the completions
        """
        [AI] generate_batch prefills the prompt once and then decodes num_samples sequences in parallel (the KV
        cache is replicated per sample). Each returned sequence is prompt + completion (as a list of token
        ids); the second return value (per-token masks) is unused here. temperature/top_k control sampling
        randomness (temperature=0 is greedy, so all num_samples would be identical); max_tokens caps the
        completion length. Because we handle one problem at a time with batch = num_samples, the GPU is
        poorly utilized when num_samples=1 (decoding is memory-bound).
        """
        results, _ = engine.generate_batch(
            encoded_prompt,
            num_samples=num_samples,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        # Decode the completions as text
        """
        [AI] Strip the prompt tokens off each result so that only the newly generated completion is decoded to
        text.
        """
        prefix_length = len(encoded_prompt)
        completions = [tokenizer.decode(result_tokens[prefix_length:]) for result_tokens in results]
        # Evaluate success criteria
        """
        [AI] The task decides what "correct" means (e.g. GSM8K: final number after '####' matches; HumanEval:
        generated code passes the unit tests). Returns one boolean/int per sample.
        """
        outcomes = [task_object.evaluate(conversation, completion) for completion in completions]
        # [AI] pass@k: success if at least one of the k samples is correct.
        passed = any(outcomes)

        # Keep stats
        total += 1
        num_passed += int(passed)

        # Logging (overwrite the same line in the console)
        # [AI] Live progress on one console line: "\r" returns the cursor to the line start and "\033[K" (ANSI
        # [AI] escape) erases the line, so each update overwrites the previous one; flush=True makes it appear
        # [AI] immediately.
        print(f"\r\033[KRank {ddp_rank} | {num_passed}/{total} ({100*num_passed/total:.2f}%)", end='', flush=True)

    # Finish the in-place progress line with a newline before final summary
    print()

    # Aggregate results across all ranks
    """
    [AI] Each rank only saw a subset of the problems, so sum the pass counts and totals over all ranks.
    all_reduce needs tensors living on the device (NCCL requirement); .item() copies the result back to a
    Python int (a host-device sync).
    """
    if ddp:
        num_passed_tensor = torch.tensor([num_passed], dtype=torch.long, device=device)
        total_tensor = torch.tensor([total], dtype=torch.long, device=device)
        dist.all_reduce(num_passed_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
        num_passed = num_passed_tensor.item()
        total = total_tensor.item()

    print0("=" * 50)
    print0(f"Final: {num_passed}/{total} ({100*num_passed/total:.2f}%)")

    # Return the accuracy
    return num_passed/total

# -----------------------------------------------------------------------------
# Categorical evaluation loop
# A lot easier because we don't have to sample. Therefore, we can actually go
# batches at a time and just check the logits for correct answer choices.

"""
[AI] Categorical (multiple-choice) evaluation. No sampling is needed: feed the prompt, look at the model's
output logits at the final position (where it would emit the answer letter), and compare the logits of
just the allowed letters (e.g. A/B/C/D). The letter with the highest logit is the prediction. Since
independent problems can be batched, we process batch_size problems per forward pass, which is much faster
than the generative loop.
"""
def run_categorical_eval(
    task_object: Task,
    tokenizer: RustBPETokenizer,
    model: GPT,
    batch_size: int,
    max_problems: int | None = None,
) -> float:

    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    device = model.get_device()
    """
    [AI] Prompts in a batch have different lengths, so shorter ones are padded on the right up to the longest.
    Any token works as padding: the model is causal (position t only attends to positions <= t), so pad
    tokens placed AFTER the real prompt cannot influence the logits at the real positions we read.
    """
    bos = tokenizer.get_bos_token_id() # use BOS as pad token is ok, these positions are ignored

    # We'll process batches of independent problems at a time because there is no sampling needed
    num_problems = len(task_object) if max_problems is None else min(len(task_object), max_problems)
    """
    [AI] Ceiling division via negative floor division: ceil(x / y) == -(-x // y). The last batch may be
    smaller.
    """
    ceil_div = lambda x, y: -(-x // y)
    num_batches = ceil_div(num_problems, batch_size)

    # Run the evaluation
    """
    [AI] Maps a letter string -> its token id. The answer letter must be exactly one token, and tokenizing the
    same few letters over and over would be wasted work.
    """
    letter_to_id_cache: dict[str, int] = {} # many letters will repeat often, let's save the tokenizer some work
    num_passed, total = 0, 0
    """
    [AI] Same striding as before, but over batches instead of single problems. i0:i1 is this batch's slice of
    problems.
    """
    for i in range(ddp_rank, num_batches, ddp_world_size):
        i0, i1 = i * batch_size, min((i + 1) * batch_size, num_problems)

        # Prepare the batch of problems. They might all be of different length, so we pad/collate them.
        """
        [AI] Build the batch: render each problem as a prompt (assistant answer removed, assistant-start token
        appended).
        """
        conversations = [task_object[ii] for ii in range(i0, i1)]
        prompt_ids = [tokenizer.render_for_completion(conversation) for conversation in conversations] # TODO: remake the way this works
        """
        [AI] Length of the longest prompt in this batch; everything is padded to this length to form a
        rectangular tensor.
        """
        max_length = max(len(ids) for ids in prompt_ids)
        """
        [AI] Index of the LAST real prompt token (the <|assistant_start|> token) of each row. The model's
        output at that position is its prediction for the next token, i.e. the answer letter. Needed
        because rows have different lengths.
        """
        answer_time_positions = [len(ids) - 1 for ids in prompt_ids] # where the last token is (and the predicted answer)
        """
        [AI] Right-pad every prompt with the BOS id to max_length (pad value is irrelevant, see the comment on
        `bos`).
        """
        padded_prompt_ids = [ids + [bos] * (max_length - len(ids)) for ids in prompt_ids]
        # [AI] Shape (B, T) int64 tensor of token ids, moved to the model's device.
        prompt_ids = torch.tensor(padded_prompt_ids, dtype=torch.long, device=device)

        # Get the logits for the whole batch of conversations in parallel (efficiency win here)
        # [AI] no_grad: this is inference only, so skip autograd bookkeeping (saves memory and time).
        with torch.no_grad():
            """
            [AI] Without targets the model returns logits for EVERY position: shape (B, T, V) with V = vocab
            size. We only need one position per row, so most of this tensor is unused work/memory (a
            possible optimization, not done here).
            """
            logits: Tensor = model(prompt_ids) # (B, T, V)

        # Focus on the available answer on just the letters corresponding to choices
        # Note that this helps the evaluation a lot because it specifically narrows the focus to only the available letters
        # The much harder alternative would be to just generate from the Assistant and check if it responded with the correct
        # letter (e.g. A, B, C, D), but evaluations typically make the task easier in this way.
        # [AI] Now score each problem in the batch separately, using the logits row computed above.
        for idx, conversation in enumerate(conversations):
            # get the token ids of all the available letters of this problem
            """
            [AI] Each multiple-choice conversation carries its allowed answer letters (see tasks/mmlu.py,
            tasks/arc.py).
            """
            letters = conversation['letters']
            letter_ids = []
            for letter in letters:
                if not letter in letter_to_id_cache:
                    encoded_letter = tokenizer.encode(letter)
                    assert len(encoded_letter) == 1, "Each letter must be a single token"
                    letter_to_id_cache[letter] = encoded_letter[0]
                letter_ids.append(letter_to_id_cache[letter])
            # focus logits just down to the answer position and the available letters of the answer
            answer_pos = answer_time_positions[idx]
            """
            [AI] Advanced indexing -> 1D tensor of length len(letters): the model's raw score (logit) for each
            allowed letter at the answer position. Restricting to valid letters means the model cannot
            "lose" by emitting some other token.
            """
            focus_logits = logits[idx, answer_pos, letter_ids]
            # get the argmax letter (the predicted answer)
            """
            [AI] Index (0..len(letters)-1) of the highest-scoring letter; .item() moves it to a Python int
            (host-device sync).
            """
            argmax_letter_id = focus_logits.argmax(dim=-1).item()
            predicted_letter = letters[argmax_letter_id]
            # evaluate the outcome
            """
            [AI] Compares the predicted letter to the reference answer letter stored in the conversation;
            returns a bool.
            """
            outcome = task_object.evaluate(conversation, predicted_letter)
            num_passed += int(outcome)
            total += 1

    # Aggregate results across all ranks
    if ddp:
        num_passed_tensor = torch.tensor([num_passed], dtype=torch.long, device=device)
        total_tensor = torch.tensor([total], dtype=torch.long, device=device)
        dist.all_reduce(num_passed_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tensor, op=dist.ReduceOp.SUM)
        num_passed = num_passed_tensor.item()
        total = total_tensor.item()

    # [AI] Plain accuracy over all evaluated problems (identical on every rank after the all_reduce above).
    average = num_passed/total
    print0(f"Final: {num_passed}/{total} ({100*average:.2f}%)")
    return average

# -----------------------------------------------------------------------------

"""
[AI] Glue: build the right Task object by name, then dispatch on its eval_type. Note that batch_size is only
used for categorical tasks, while num_samples / max_new_tokens / temperature / top_k only affect
generative tasks.
"""
def run_chat_eval(task_name: str, model: GPT, tokenizer: RustBPETokenizer, engine: Engine,
                   batch_size: int = 1, num_samples: int = 1, max_new_tokens: int = 512, temperature: float = 0.0, top_k: int = 50,
                   max_problems: int | None = None) -> float:
    # Create the evaluation object
    """
    [AI] Name -> factory. functools.partial pre-binds the constructor arguments (dataset subset and split)
    without creating the object yet; calling task_module() below instantiates it (this may download the
    dataset). We evaluate on the held-out "test" splits.
    """
    task_module = {
        'HumanEval': HumanEval,
        'MMLU': partial(MMLU, subset="all", split="test"),
        'ARC-Easy': partial(ARC, subset="ARC-Easy", split="test"),
        'ARC-Challenge': partial(ARC, subset="ARC-Challenge", split="test"),
        'GSM8K': partial(GSM8K, subset="main", split="test"),
    }[task_name]
    task_object = task_module()
    # Run the evaluation
    # [AI] Dispatch on the evaluation style of the task (see the overview at the top of the file).
    if task_object.eval_type == 'generative':
        acc = run_generative_eval(task_object, tokenizer, model, engine, num_samples, max_new_tokens, temperature, top_k, max_problems=max_problems)
    elif task_object.eval_type == 'categorical':
        acc = run_categorical_eval(task_object, tokenizer, model, batch_size, max_problems=max_problems)
    else:
        raise ValueError(f"Unsupported task evaluation type: {task_object.eval_type}")
    return acc

# -----------------------------------------------------------------------------
# [AI] Command-line entry point: parse arguments, load the model, evaluate the chosen tasks, print ChatCORE.
if __name__ == "__main__":

    # Parse command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--source', type=str, required=True, help="Source of the model: sft|rl")
    parser.add_argument('-a', '--task-name', type=str, default=None, help="Task name. Default = all tasks. Use | to split multiple tasks.")
    parser.add_argument('-t', '--temperature', type=float, default=0.0)
    parser.add_argument('-m', '--max-new-tokens', type=int, default=512)
    parser.add_argument('-n', '--num-samples', type=int, default=1)
    parser.add_argument('-k', '--top-k', type=int, default=50)
    parser.add_argument('-b', '--batch-size', type=int, default=8, help='Batch size for categorical evaluation')
    parser.add_argument('-g', '--model-tag', type=str, default=None, help='Model tag to load')
    parser.add_argument('-s', '--step', type=int, default=None, help='Step to load')
    parser.add_argument('-x', '--max-problems', type=int, default=None, help='Max problems to evaluate')
    parser.add_argument('--device-type', type=str, default='', choices=['cuda', 'cpu', 'mps'], help='Device type for evaluation: cuda|cpu|mps. empty => autodetect')
    args = parser.parse_args()

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)

    """
    [AI] Load a chat checkpoint (source 'sft' or 'rl') in eval mode, and wrap it in an Engine for fast KV-
    cached sampling.
    """
    model, tokenizer, meta = load_model(args.source, device, phase="eval", model_tag=args.model_tag, step=args.step)
    engine = Engine(model, tokenizer)

    # Get the tasks to evaluate on
    all_tasks = ['ARC-Easy', 'ARC-Challenge', 'MMLU', 'GSM8K', 'HumanEval']
    """
    [AI] Accuracy that a random/trivial guesser would get on each task. Used to "center" the scores for
    ChatCORE. Multiple choice with 4 options -> 25%. Open-ended tasks (math answer, code) have ~0% chance
    level.
    """
    baseline_accuracies = {
        'ARC-Easy': 0.25, # multiple choice 1 of 4 => 25%
        'ARC-Challenge': 0.25, # multiple choice 1 of 4 => 25%
        'MMLU': 0.25, # multiple choice 1 of 4 => 25%
        'GSM8K': 0.0, # open-ended => 0%
        'HumanEval': 0.0, # open-ended => 0%
    }
    # [AI] Default: all tasks. Otherwise a '|'-separated list, e.g. -a "ARC-Easy|GSM8K".
    task_names = all_tasks if args.task_name is None else args.task_name.split('|')

    # Run all the task evaluations sequentially
    results = {}
    for task_name in task_names:
        acc = run_chat_eval(
            task_name,
            model, tokenizer, engine,
            batch_size=args.batch_size,
            num_samples=args.num_samples,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            max_problems=args.max_problems,
        )
        results[task_name] = acc
        print0(f"{task_name} accuracy: {100 * acc:.2f}%")

    """
    [AI] Note: ChatCORE is only computed if ALL five tasks were evaluated; otherwise the mean would not be
    comparable.
    """
    # calculate the ChatCORE metric if we can (similar to CORE, it's the mean centered accuracy)
    # this way, ChatCORE ranges from 0 (at random baseline) to 1 (peak performance)
    all_tasks_were_evaluated = all(task_name in results for task_name in all_tasks)
    if all_tasks_were_evaluated:
        centered_mean = 0
        for task_name, acc in results.items():
            baseline_acc = baseline_accuracies.get(task_name, 0.0)
            # [AI] Rescale so baseline -> 0 and perfect -> 1 (same idea as the CORE metric in base_eval.py).
            centered_acc = (acc - baseline_acc) / (1.0 - baseline_acc)
            centered_mean += centered_acc
        chatcore_metric = centered_mean / len(results)
        print0(f"ChatCORE metric: {chatcore_metric:.4f}")

    # [AI] Tear down the distributed process group (if any).
    compute_cleanup()
