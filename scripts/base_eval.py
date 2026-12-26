# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Unified evaluation script for base models.

Supports three evaluation modes (comma-separated):
  --eval core    : CORE metric (accuracy on ICL tasks)
  --eval bpb     : Bits per byte on train/val splits
  --eval sample  : Generate samples from the model

Default is all three: --eval core,bpb,sample

Examples:

    # Evaluate a nanochat model (e.g. d24) using 8 GPUs
    torchrun --nproc_per_node=8 -m scripts.base_eval --model-tag d24 --device-batch-size=16

    # Quick/approximate evaluation using a single GPU
    python -m scripts.base_eval --model-tag d24 --device-batch-size=16 --max-per-task=100 --split-tokens=524288
"""
"""
[AI] OVERVIEW (for readers new to LLM evaluation). A *base* model is a pretrained next-token predictor with no
chat or instruction tuning, so we cannot just "ask" it questions. This script measures it in three
complementary ways:
  1) CORE: accuracy on a suite of in-context-learning (ICL) tasks (from the DCLM paper), "centered" so
    that random guessing scores 0 and perfection scores 1. Answers are chosen by comparing the model's
    likelihood of candidate continuations, not by free-form generation.
  2) BPB (bits per byte): validation loss converted to a unit that does not depend on the tokenizer's
    vocab, so models with different tokenizers remain comparable.
  3) sample: print a few generations so a human can eyeball whether the model is sensible.
When launched with torchrun, each GPU ("rank") handles a slice of the work and the partial results are
summed across ranks with all_reduce (that happens inside evaluate_task / evaluate_bpb).
"""
import os
import csv
import time
import json
import yaml
import shutil
import random
import zipfile
import tempfile
import argparse
from typing import Any
import torch

from nanochat.common import compute_init, compute_cleanup, print0, get_base_dir, autodetect_device_type, download_file_with_lock
from nanochat.gpt import GPT
from nanochat.tokenizer import RustBPETokenizer, get_token_bytes
from nanochat.checkpoint_manager import load_model
from nanochat.core_eval import evaluate_task
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.loss_eval import evaluate_bpb
from nanochat.engine import Engine

# -----------------------------------------------------------------------------
# CORE evaluation

"""
[AI] The "eval bundle" is a zip with the CORE benchmark data: core.yaml (task list), eval_meta_data.csv (random
baselines) and eval_data/*.jsonl (one file per task). It is downloaded once and cached under the base dir.
"""
EVAL_BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"


# [AI] Callback handed to download_file_with_lock below: it runs once the zip has been downloaded to file_path.
def place_eval_bundle(file_path: str) -> None:
    """Unzip eval_bundle.zip and place it in the base directory."""
    base_dir = get_base_dir()
    eval_bundle_dir = os.path.join(base_dir, "eval_bundle")
    """
    [AI] Extract into a scratch directory first and then move the folder into place, so that a half-extracted
    bundle is never left at the final location (the existence of eval_bundle_dir is what marks the
    download as done).
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        with zipfile.ZipFile(file_path, 'r') as zip_ref:
            zip_ref.extractall(tmpdir)
        extracted_bundle_dir = os.path.join(tmpdir, "eval_bundle")
        shutil.move(extracted_bundle_dir, eval_bundle_dir)
    print0(f"Placed eval_bundle directory at {eval_bundle_dir}")


"""
[AI] CORE metric: run every ICL task in core.yaml, compute each task's accuracy, "center" it against the random
baseline of that task, and average the centered scores. Centering makes tasks with different chance levels
(e.g. 4-way multiple choice = 25%, 2-way = 50%) contribute on the same 0..1 scale.
"""
def evaluate_core(model: GPT, tokenizer: RustBPETokenizer, device: torch.device, max_per_task: int = -1) -> dict[str, Any]:
    """
    Evaluate a base model on the CORE benchmark.
    Returns dict with results, centered_results, and core_metric.
    """
    base_dir = get_base_dir()
    eval_bundle_dir = os.path.join(base_dir, "eval_bundle")
    # Download the eval bundle if needed
    if not os.path.exists(eval_bundle_dir):
        download_file_with_lock(EVAL_BUNDLE_URL, "eval_bundle.zip", postprocess_fn=place_eval_bundle)

    """
    [AI] core.yaml lists the ICL tasks: each has a label, a task type, a dataset file, and the number of few-
    shot examples.
    """
    config_path = os.path.join(eval_bundle_dir, "core.yaml")
    data_base_path = os.path.join(eval_bundle_dir, "eval_data")
    eval_meta_data = os.path.join(eval_bundle_dir, "eval_meta_data.csv")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    tasks = config['icl_tasks']

    # Load random baseline values
    """
    [AI] Random-guess accuracy per task, as a PERCENTAGE (0-100) in the CSV (e.g. 25 for 4-way multiple
    choice). That is why it is multiplied by 0.01 when centering below.
    """
    random_baselines: dict[str, float] = {}
    with open(eval_meta_data, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            task_name = row['Eval Task']
            random_baseline = row['Random baseline']
            random_baselines[task_name] = float(random_baseline)

    # Evaluate each task
    results: dict[str, float] = {}
    centered_results: dict[str, float] = {}
    """
    [AI] Tasks are evaluated sequentially. Each task is a list of examples; evaluate_task
    (nanochat/core_eval.py) splits the examples across ranks.
    """
    for task in tasks:
        start_time = time.time()
        label = task['label']
        """
        [AI] Per-task settings passed to evaluate_task. task_type is one of:
          - 'multiple_choice': same question, several candidate answers; pick the answer the model finds
            most likely.
          - 'schema': same continuation, several candidate contexts; pick the context under which the
            continuation is most likely (Winograd-style tasks).
          - 'language_modeling': the model must reproduce the continuation exactly when greedily
            decoding.
        num_fewshot is how many solved examples are pasted before the question in the prompt (in-context
        learning); continuation_delimiter is the string placed between the question/context and the answer
        (default a space).
        """
        task_meta = {
            'task_type': task['icl_task_type'],
            'dataset_uri': task['dataset_uri'],
            'num_fewshot': task['num_fewshot'][0],
            'continuation_delimiter': task.get('continuation_delimiter', ' ')
        }
        print0(f"Evaluating: {label} ({task_meta['num_fewshot']}-shot, type: {task_meta['task_type']})... ", end='')

        data_path = os.path.join(data_base_path, task_meta['dataset_uri'])
        with open(data_path, 'r', encoding='utf-8') as f:
            # [AI] Each line of the dataset file is one JSON object (a "JSONL" file): one evaluation example.
            data = [json.loads(line.strip()) for line in f]

        # Shuffle for consistent subsampling when using max_per_task
        """
        [AI] The shuffle uses a fixed seed so that --max-per-task always selects the same random subset (the
        files may be sorted in some way, so just taking the first N could be biased). This makes quick
        runs reproducible.
        """
        shuffle_rng = random.Random(1337)
        shuffle_rng.shuffle(data)
        if max_per_task > 0:
            data = data[:max_per_task]

        """
        [AI] Under the hood (nanochat/core_eval.py), for every example: render the few-shot prompt(s),
        tokenize, pad into a batch, run one forward pass, and then
          - multiple_choice / schema: pick the candidate with the lowest mean cross-entropy loss over
            its answer tokens;
          - language_modeling: check that the argmax prediction equals the true continuation at every
            position.
        Examples are strided across ranks and the per-example correctness vector is all_reduce-summed, so
        the returned accuracy (a float in 0..1) is identical on every rank.
        """
        accuracy = evaluate_task(model, tokenizer, data, device, task_meta)
        results[label] = accuracy
        random_baseline = random_baselines[label]
        """
        [AI] Centered accuracy = (acc - baseline) / (1 - baseline), with baseline in 0..1 (hence the 0.01
        factor, see above). 0 means "no better than random guessing", 1 means perfect; it can be negative
        if worse than chance.
        """
        centered_result = (accuracy - 0.01 * random_baseline) / (1.0 - 0.01 * random_baseline)
        centered_results[label] = centered_result
        elapsed = time.time() - start_time
        print0(f"accuracy: {accuracy:.4f} | centered: {centered_result:.4f} | time: {elapsed:.2f}s")

    # [AI] CORE = unweighted mean of the centered accuracies over all tasks (every task counts equally).
    core_metric = sum(centered_results.values()) / len(centered_results)
    out = {
        "results": results,
        "centered_results": centered_results,
        "core_metric": core_metric
    }
    return out

# -----------------------------------------------------------------------------
# Main

def main() -> None:
    parser = argparse.ArgumentParser(description="Base model evaluation")
    parser.add_argument('--eval', type=str, default='core,bpb,sample', help='Comma-separated evaluations to run: core,bpb,sample (default: all)')
    parser.add_argument('--model-tag', type=str, default=None, help='nanochat model tag to identify the checkpoint directory')
    parser.add_argument('--step', type=int, default=None, help='Model step to load (default = last)')
    parser.add_argument('--max-per-task', type=int, default=-1, help='Max examples per CORE task (-1 = all)')
    parser.add_argument('--device-batch-size', type=int, default=32, help='Per-device batch size for BPB evaluation')
    parser.add_argument('--split-tokens', type=int, default=40*524288, help='Number of tokens to evaluate per split for BPB')
    parser.add_argument('--device-type', type=str, default='', help='cuda|cpu|mps (empty = autodetect)')
    args = parser.parse_args()

    # Parse evaluation modes
    # [AI] --eval is a comma-separated list; turn it into a set and reject unknown names early.
    eval_modes = set(mode.strip() for mode in args.eval.split(','))
    valid_modes = {'core', 'bpb', 'sample'}
    invalid = eval_modes - valid_modes
    if invalid:
        parser.error(f"Invalid eval modes: {invalid}. Valid: {valid_modes}")

    # Distributed / precision setup
    """
    [AI] Pick cuda/mps/cpu, then compute_init sets up the (optional) distributed process group when launched
    with torchrun and returns this process's rank/world-size info plus the torch device to use.
    """
    device_type = autodetect_device_type() if args.device_type == '' else args.device_type
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    # Load model and tokenizer
    """
    [AI] Load a pretrained checkpoint (phase="eval" puts the model in eval mode) together with its tokenizer,
    and the metadata saved at training time (model config, step number, ...).
    """
    model, tokenizer, meta = load_model("base", device, phase="eval", model_tag=args.model_tag, step=args.step)
    # [AI] The context length the model was trained with; the BPB data loader uses it as the row length.
    sequence_len = meta["model_config"]["sequence_len"]
    """
    [AI] 1D tensor of shape (vocab_size,): number of UTF-8 bytes each token id represents (0 for special
    tokens). Needed by BPB to normalize the loss per byte of text instead of per token.
    """
    token_bytes = get_token_bytes(device=device)
    model_name = f"base_model (step {meta['step']})"
    model_slug = f"base_model_{meta['step']:06d}"

    print0(f"Evaluating model: {model_name}")
    print0(f"Eval modes: {', '.join(sorted(eval_modes))}")

    # Results to log
    core_results = None
    bpb_results = {}
    samples = []
    unconditioned_samples = []

    # --- Sampling ---
    """
    [AI] Sampling is only for human inspection. Only rank 0 does it (below), otherwise every GPU would print
    duplicates.
    """
    if 'sample' in eval_modes:
        print0("\n" + "="*80)
        print0("Model Samples")
        print0("="*80)
        if ddp_rank == 0:
            prompts = [
                "The capital of France is",
                "The chemical symbol of gold is",
                "If yesterday was Friday, then tomorrow will be",
                "The opposite of hot is",
                "The planets of the solar system are:",
                "My favorite color is",
                "If 5*x + 3 = 13, then x is",
            ]
            """
            [AI] Engine = nanochat's inference wrapper: runs the prompt through the model once (prefill), then
            decodes token by token using a KV cache so past tokens are not recomputed.
            """
            engine = Engine(model, tokenizer)
            print0("\nConditioned samples:")
            for prompt in prompts:
                """
                [AI] Prepending <|bos|> (beginning-of-sequence) mimics how pretraining documents start, so the
                model is in a familiar state. The result is a list of token ids.
                """
                tokens = tokenizer(prompt, prepend="<|bos|>")
                """
                [AI] temperature=0 means greedy decoding (always take the most likely next token), so the
                output is deterministic. max_tokens=16 is just enough to see the start of an answer. The
                returned sequence includes the prompt tokens, which is why the decoded string starts with
                the prompt; the second return value (token masks) is unused.
                """
                sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
                sample_str = tokenizer.decode(sample[0])
                print0("-" * 80)
                print0(sample_str)
                samples.append(sample_str)

            print0("\nUnconditioned samples:")
            """
            [AI] Unconditioned generation: the prompt is only <|bos|>, so the model free-runs and produces "a
            typical document". With temperature=1.0 it samples from its true predicted distribution (no
            sharpening), and num_samples=8 gives 8 different continuations; the prompt is prefilled once
            and its KV cache is shared/copied to every sample.
            """
            tokens = tokenizer("", prepend="<|bos|>")
            uncond, _ = engine.generate_batch(tokens, num_samples=8, max_tokens=128, temperature=1.0)
            for sample in uncond:
                sample_str = tokenizer.decode(sample)
                print0("-" * 80)
                print0(sample_str)
                unconditioned_samples.append(sample_str)

    # --- BPB evaluation ---
    """
    [AI] Bits per byte: total cross-entropy loss (in bits) divided by the number of UTF-8 bytes of the target
    text. Unlike mean loss per token it does not change when the tokenizer/vocab size changes, so it is
    the fair metric for comparing models with different tokenizers. Lower is better.
    """
    if 'bpb' in eval_modes:
        print0("\n" + "="*80)
        print0("BPB Evaluation")
        print0("="*80)
        """
        [AI] Tokens consumed per evaluation step across ALL ranks (each rank processes device_batch_size rows
        of sequence_len tokens). split_tokens is rounded down to a whole number of steps so every step is
        full-size.
        """
        tokens_per_step = args.device_batch_size * sequence_len * ddp_world_size
        if args.split_tokens % tokens_per_step != 0:
            # Adjust to nearest multiple
            args.split_tokens = (args.split_tokens // tokens_per_step) * tokens_per_step
            print0(f"Adjusted split_tokens to {args.split_tokens} (must be divisible by {tokens_per_step})")
        # [AI] Number of forward passes (batches) per rank; each rank sees different rows from the data loader.
        steps = args.split_tokens // tokens_per_step

        for split_name in ["train", "val"]:
            """
            [AI] Streaming data loader: reads text documents of this split, tokenizes them, and packs them
            (best-fit packing, each document starting with <|bos|>) into rows of sequence_len tokens,
            yielding (inputs, targets) batches where targets are inputs shifted by one. Each rank draws a
            distinct part of the data.
            """
            loader = tokenizing_distributed_data_loader_bos_bestfit(tokenizer, args.device_batch_size, sequence_len, split_name, device=device)
            """
            [AI] Runs `steps` batches without gradients, sums loss (nats) and target bytes over all ranks, and
            returns total_nats / (ln(2) * total_bytes), i.e. nats converted to bits and normalized per
            byte. 'train' and 'val' are both reported so you can see how much the model has overfit to (or
            memorized) its training split.
            """
            bpb = evaluate_bpb(model, loader, steps, token_bytes)
            bpb_results[split_name] = bpb
            print0(f"{split_name} bpb: {bpb:.6f}")

    # --- CORE evaluation ---
    """
    [AI] CORE needs all ranks to participate (the work is split across them), so it is NOT guarded by ddp_rank
    == 0.
    """
    if 'core' in eval_modes:
        print0("\n" + "="*80)
        print0("CORE Evaluation")
        print0("="*80)
        core_results = evaluate_core(model, tokenizer, device, max_per_task=args.max_per_task)

        # Write CSV output
        """
        [AI] Results were already all-reduced inside evaluate_task, so every rank holds the same numbers; only
        rank 0 writes the CSV (one row per task plus the final CORE row) to avoid concurrent writes to the
        same file.
        """
        if ddp_rank == 0:
            base_dir = get_base_dir()
            output_csv_path = os.path.join(base_dir, "base_eval", f"{model_slug}.csv")
            os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
            with open(output_csv_path, 'w', encoding='utf-8', newline='') as f:
                f.write(f"{'Task':<35}, {'Accuracy':<10}, {'Centered':<10}\n")
                for label in core_results["results"]:
                    acc = core_results["results"][label]
                    centered = core_results["centered_results"][label]
                    f.write(f"{label:<35}, {acc:<10.6f}, {centered:<10.6f}\n")
                f.write(f"{'CORE':<35}, {'':<10}, {core_results['core_metric']:<10.6f}\n")
            print0(f"\nResults written to: {output_csv_path}")
            print0(f"CORE metric: {core_results['core_metric']:.4f}")

    # [AI] Tear down the distributed process group (if any).
    compute_cleanup()


if __name__ == "__main__":
    main()
