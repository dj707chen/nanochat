# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Reinforcement learning on GSM8K via "GRPO".

I put GRPO in quotes because we actually end up with something a lot
simpler and more similar to just REINFORCE:

1) Delete trust region, so there is no KL regularization to a reference model
2) We are on policy, so there's no need for PPO ratio+clip.
3) We use DAPO style normalization that is token-level, not sequence-level.
4) Instead of z-score normalization (r - mu)/sigma, only use (r - mu) as the advantage.

1 GPU:
python -m scripts.chat_rl

8 GPUs:
torchrun --standalone --nproc_per_node=8 -m scripts.chat_rl -- --run=default
"""

"""
[AI] OVERVIEW (concept: reinforcement learning from a verifiable reward). After SFT the model can already
attempt GSM8K math word problems. Here we improve it with a policy-gradient loop (REINFORCE-like):
- SAMPLE: for a question, let the current model write several different answers ("rollouts"), using random
  sampling so the answers differ.
- REWARD: check each answer against the known final number (reward 1.0 if correct, else 0.0).
- ADVANTAGE: compare each answer to the average of its siblings (advantage = reward - mean reward of the
  group). Better-than-average answers get positive advantage, worse-than-average answers negative.
- UPDATE: raise the log-probability of the tokens of positive-advantage answers and lower it for negative
  ones.
"""
#[AI] 
"""
[AI] Here the "policy" is just the language model, an "action" is a generated token, and a "rollout"/"episode"
is one whole generated answer. No separate reward model is needed because GSM8K answers can be checked
automatically.
"""
import argparse
import os
import itertools
from collections.abc import Iterator
from typing import Any
import wandb
import torch
import torch.distributed as dist
from torch import Tensor
from nanochat.common import compute_init, compute_cleanup, print0, get_base_dir, DummyWandb, autodetect_device_type
from nanochat.checkpoint_manager import save_checkpoint, load_model
from nanochat.engine import Engine
from nanochat.tokenizer import RustBPETokenizer
from tasks.gsm8k import GSM8K

# -----------------------------------------------------------------------------
# CLI arguments
"""
[AI] Command-line flags. Terminology: an "example" is one GSM8K question; a "sample" is one sampled answer to a
question.
"""
parser = argparse.ArgumentParser(description="Reinforcement learning on GSM8K")
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# Model loading
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
# Training horizon
# [AI] How many passes over the GSM8K training questions (with the default 1, each question is used about once).
parser.add_argument("--num-epochs", type=int, default=1, help="number of epochs over GSM8K")
# Batch sizes / sampling
"""
[AI] Max number of sequences pushed through the model in one forward pass on one GPU. It is used both as the
generation batch size and as the training micro-batch size, so it bounds memory (activations / KV cache).
"""
parser.add_argument("--device-batch-size", type=int, default=8, help="max batch size per forward pass")
"""
[AI] Questions per optimizer step across all GPUs. The sequences per step = examples_per_step * num_samples
(default 16 * 16 = 256 rollouts).
"""
parser.add_argument("--examples-per-step", type=int, default=16, help="total examples per optimization step across all ranks")
"""
[AI] Rollouts per question (the "group" used for the baseline). More samples give a better estimate of the mean
reward and a higher chance that at least one answer differs in correctness (needed for a non-zero learning
signal), but cost more generation time. Should be a multiple of --device-batch-size (see get_batch).
"""
parser.add_argument("--num-samples", type=int, default=16, help="number of samples per example/question")
# Generation
"""
[AI] Hard cap on the length of each generated answer; answers that hit it are cut off (and typically get reward
0).
"""
parser.add_argument("--max-new-tokens", type=int, default=256, help="max tokens to generate per sample")
"""
[AI] Sampling temperature: logits are divided by it before softmax. 1.0 samples from the model's own
distribution (needed for on-policy RL: we update the same distribution we sampled from; lower values would
sample from a different, sharper one). top-k restricts sampling to the k most likely tokens at each
position.
"""
parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature")
parser.add_argument("--top-k", type=int, default=50, help="top-k sampling (0 = disabled)")
# Optimization
"""
[AI] Learning rates by parameter type (AdamW for embeddings/unembedding, Muon for transformer weight matrices).
In RL these are further scaled down by --init-lr-frac (very small, since RL updates are noisy and can
easily destabilize the model).
"""
parser.add_argument("--embedding-lr", type=float, default=0.2, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.004, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--weight-decay", type=float, default=0.0, help="weight decay for embedding/unembedding parameters (Adam)")
parser.add_argument("--init-lr-frac", type=float, default=0.05, help="initial LR as fraction of base LR")
# Evaluation / checkpointing
# [AI] Every N steps, measure pass@k on held-out test questions (and save a checkpoint every --save-every steps).
parser.add_argument("--eval-every", type=int, default=60, help="evaluate pass@k every N steps")
parser.add_argument("--eval-examples", type=int, default=400, help="number of examples for pass@k evaluation")
parser.add_argument("--save-every", type=int, default=60, help="save checkpoint every N steps")
args = parser.parse_args()
user_config = vars(args).copy()
# -----------------------------------------------------------------------------

# Init compute/precision
# [AI] Compute setup; with torchrun each GPU runs one process (rank) that processes different questions.
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="nanochat-rl", name=args.run, config=user_config)

# Init model and tokenizer
"""
[AI] Start from the SFT checkpoint (output of chat_sft.py). phase="eval" initially puts it in eval mode; the
loop calls model.train() / model.eval() explicitly where needed.
"""
model, tokenizer, meta = load_model("sft", device, phase="eval", model_tag=args.model_tag, step=args.model_step)
"""
[AI] The Engine does fast autoregressive generation with a KV cache (stores the keys/values of past tokens so
each new token only needs a forward pass over ONE position instead of re-processing the whole sequence),
batched over samples. It holds a reference to the same `model` object that we train, so rollouts are
always sampled from the current weights (on-policy).
"""
engine = Engine(model, tokenizer) # for sampling rollouts

# -----------------------------------------------------------------------------
# Rollout / sampling generator loop that yields batches of examples for training

"""
[AI] GSM8K: grade-school math word problems. Training questions are used for RL, the test split for pass@k
evaluation.
"""
train_task = GSM8K(subset="main", split="train")
val_task = GSM8K(subset="main", split="test")
# [AI] Total optimizer steps = (questions per epoch // questions per step) * epochs.
num_steps = (len(train_task) // args.examples_per_step) * args.num_epochs
print0(f"Calculated number of steps: {num_steps}")

"""
[AI] get_batch is an infinite generator that produces one "group" per next(): all rollouts for ONE question,
together with their rewards and advantages. no_grad: generating and scoring rollouts needs no autograd
graph (the gradient is computed later by a separate forward pass on these same tokens). Note that
generation therefore happens inside the training loop (synchronously): sampling and learning alternate
rather than overlapping.
"""
@torch.no_grad()
def get_batch() -> Iterator[tuple[list[list[int]], Tensor, Tensor, Tensor, Tensor]]:
    # [AI] <|assistant_end|> is reused as the filler token for padding shorter samples to equal length below.
    assistant_end = tokenizer.encode_special("<|assistant_end|>") # ok to use this token, it's only for padding and isn't used in the loss.
    """
    [AI] Each rank walks through its own strided subset of questions (rank r takes r, r+world_size, ...) so
    GPUs never sample the same question in the same step. itertools.cycle repeats this list forever
    (epochs are bounded by num_steps).
    """
    rank_indices = range(ddp_rank, len(train_task), ddp_world_size) # each rank is responsible for different examples in the training data
    for example_idx in itertools.cycle(rank_indices):

        """
        [AI] The training conversation has both the user question and the reference assistant answer (with the
        ground-truth number); the reference is only used for reward checking.
        """
        # First get the full conversation of both user and assistant messages
        conversation = train_task[example_idx]

        # Tokenize the conversation, deleting the last Assistant message and priming the Assistant for a completion instead
        # (i.e. keep the <|assistant_start|>, but delete everything after it)
        """
        [AI] The prompt is the tokenized conversation up to and including <|assistant_start|>, so the model
        continues as the assistant. prefix_length remembers how many tokens are prompt, to separate prompt
        from generated tokens later.
        """
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)

        # Generate num_samples samples using batched generation, use loop to avoid OOMs
        """
        [AI] CONCEPT - multiple rollouts per prompt: sample num_samples different answers to the same question.
        They share the prompt, so the Engine prefills the prompt once and copies its KV cache to every
        sample, and then decodes all samples in parallel as one batch (one forward pass per generated
        token for the whole batch). Generation is autoregressive (one new token per forward pass), so it
        is typically the most time-consuming part of an RL step.
        """
        model.eval() # ensure the model is in eval mode
        generated_token_sequences = []
        masks = []
        """
        [AI] Generate in chunks of device_batch_size samples to bound the batch size (KV cache + activations
        memory). If num_samples is not a multiple of device_batch_size the remainder would be dropped
        (integer division), so keep it a multiple.
        """
        num_sampling_steps = args.num_samples // args.device_batch_size # go sequentially to prevent OOMs
        for sampling_step in range(num_sampling_steps):
            """
            [AI] Different seed for every (step, question, chunk) so the chunks of the same question don't
            produce identical samples. Hash of a tuple of ints is deterministic across runs, which keeps
            runs reproducible.
            """
            seed = hash((step, example_idx, sampling_step)) & 0x7FFFFFFF # positive half of int32
            """
            [AI] Returns (sequences, masks): each sequence is prompt + generated tokens (the terminating
            <|assistant_end|> token is not included). mask is 1 for tokens that were sampled by the model
            and 0 for the prompt and for tokens forced by the Engine (e.g. calculator outputs inserted
            between <|output_start|>/<|output_end|>), which the model did not choose. Since the
            terminating <|assistant_end|> is stripped from the result, that end-of-answer token is not
            among the trained targets here.
            """
            generated_token_sequences_batch, masks_batch = engine.generate_batch(
                tokens,
                num_samples=args.device_batch_size,
                max_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                seed=seed, # must make sure to change the seed for each sampling step
            )
            generated_token_sequences.extend(generated_token_sequences_batch)
            masks.extend(masks_batch)

        """
        [AI] REWARD: the decoded answer is scored by GSM8K's checker; reward is 1.0 if the final answer is
        correct, else 0.0 (a sparse, verifiable, outcome-only reward: no credit for partially correct
        reasoning).
        """
        # Calculate the rewards for each sample
        rewards = []
        for sample_tokens in generated_token_sequences:
            # Get just the generated tokens (after the prompt)
            # [AI] Drop the prompt so that only the model's own answer is decoded to text and judged.
            generated_tokens = sample_tokens[prefix_length:]
            # Decode the generated response
            generated_text = tokenizer.decode(generated_tokens)
            # Calculate the reward
            reward = train_task.reward(conversation, generated_text)
            rewards.append(reward)

        """
        [AI] Samples have different lengths; to stack them into one rectangular (num_samples, max_length)
        tensor we pad the short ones on the right. PERFORMANCE: padded positions are real compute in the
        training forward pass (masked out of the loss only), so one very long sample makes the whole group
        more expensive.
        """
        # Pad the sequences so that their lengths (in time) match
        max_length = max(len(seq) for seq in generated_token_sequences)
        """
        [AI] Pad token ids with <|assistant_end|> (any valid id works since padding gets mask 0 and its loss is
        ignored).
        """
        padded_generated_token_sequences = [seq + [assistant_end] * (max_length - len(seq)) for seq in generated_token_sequences]
        padded_masks = [mask + [0] * (max_length - len(mask)) for mask in masks]
        # Stack up the sequences and masks into PyTorch tensors
        # [AI] Shapes: ids and mask_ids are (num_samples, max_length).
        ids = torch.tensor(padded_generated_token_sequences, dtype=torch.long, device=device)
        mask_ids = torch.tensor(padded_masks, dtype=torch.long, device=device)
        # Generate autoregressive inputs and targets to the Transformer
        """
        [AI] Standard next-token setup: the model reads inputs[:, t] and is scored on predicting targets[:, t]
        = ids[:, t+1].
        """
        inputs = ids[:, :-1]
        targets = ids[:, 1:].clone() # clone to avoid in-place modification:
        """
        [AI] LOSS MASKING: only tokens the model itself sampled keep their target; everything else (prompt,
        forced tool outputs, padding) becomes -1 and is ignored by the cross-entropy. So gradients only
        reflect the model's own decisions.
        """
        targets[mask_ids[:, 1:] == 0] = -1 # <-- inplace modification right here. -1 is the ignore index
        # NOTE also that the Engine returns mask=0 for BOTH the prompt tokens AND the tool use tokens.
        # So we will (correctly) end up not training on the prompt tokens, or the tool use forced tokens.
        # [AI] (num_samples,) float rewards, one per rollout.
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)
        # Calculate the advantages by simply subtracting the mean (instead of z-score (x-mu)/sigma)
        """
        [AI] Group baseline: the mean reward of the samples for this question. Subtracting a baseline keeps the
        gradient estimator unbiased but reduces its variance (we learn from "better or worse than typical
        for this question", not from easy-vs-hard questions). If all samples got the same reward (all
        right or all wrong), every advantage is 0 and that question contributes no gradient.
        """
        mu = rewards.mean()
        advantages = rewards - mu
        # yield inputs/targets as (B, T) of ids and rewards as (B,) of floats
        """
        [AI] Everything the training step needs for one question: raw sequences (for logging lengths), (B, T)
        inputs/targets, (B,) rewards and advantages (B = num_samples).
        """
        yield generated_token_sequences, inputs, targets, rewards, advantages

# -----------------------------------------------------------------------------
# Simple evaluation loop for GSM8K pass@k
"""
[AI] pass@k evaluation: sample k answers per test question; the question counts as solved if at least one of
the k answers is correct. pass@1 is the ordinary accuracy; larger k measures whether the model *can* find
the right answer with a few tries. This function is a generator yielding one record per question so
progress can be consumed incrementally.
"""
def run_gsm8k_eval(task: GSM8K, tokenizer: RustBPETokenizer, engine: Engine,
    max_examples: int | None = None,
    num_samples: int = 1,
    max_completion_tokens: int = 256,
    temperature: float = 0.0,
    top_k: int = 50
) -> Iterator[dict[str, Any]]:
    """
    Evaluates GSM8K task and returns a list of records of evaluation outcomes.
    In a distributed setting, all ranks cooperate but this function will NOT
    do the reduction across ranks. This is the responsibility of the caller.
    Because the evaluation can take a while, this function will yield records one by one.
    """
    max_examples = min(max_examples, len(task)) if max_examples is not None else len(task)
    """
    [AI] Distributed evaluation: each rank handles a strided subset of the test questions; results are summed
    across ranks by the caller (see the pass@k computation in the training loop).
    """
    for idx in range(ddp_rank, max_examples, ddp_world_size):
        conversation = task[idx]
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)
        # Generate k samples using batched generation inside the Engine
        # [AI] All k samples are generated in one batched call, so k can't exceed the per-device batch size.
        assert num_samples <= args.device_batch_size # usually this is true. we can add a loop if not...
        generated_token_sequences, masks = engine.generate_batch(
            tokens,
            num_samples=num_samples,
            max_tokens=max_completion_tokens,
            temperature=temperature,
            top_k=top_k
        )
        # Check each sample for correctness
        outcomes = []
        for sample_tokens in generated_token_sequences:
            generated_tokens = sample_tokens[prefix_length:]
            generated_text = tokenizer.decode(generated_tokens)
            is_correct = task.evaluate(conversation, generated_text)
            outcomes.append({
                "is_correct": is_correct
            })
        # A bit bloated because I wanted to do more complex logging at one point.
        record = {
            "idx": idx,
            "outcomes": outcomes,
        }
        yield record

# -----------------------------------------------------------------------------
# Training loop

# Init the optimizer
"""
[AI] Combined optimizer: AdamW for embedding / unembedding parameters, Muon for the 2D matrices inside
transformer blocks; here weight_decay applies to the Adam-managed params.
"""
optimizer = model.setup_optimizer(
    unembedding_lr=args.unembedding_lr,
    embedding_lr=args.embedding_lr,
    matrix_lr=args.matrix_lr,
    weight_decay=args.weight_decay,
)

# Set the initial learning rate as a fraction of the base learning rate
"""
[AI] RL starts with LRs at only init_lr_frac (5%) of the base values. "initial_lr" is saved for the schedule
below.
"""
for group in optimizer.param_groups:
    group["lr"] = group["lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]

# Learning rate scheduler: simple rampdown to zero over num_steps
# [AI] Linear decay of the LR multiplier from 1.0 (step 0) toward 0 at the final step.
def get_lr_multiplier(it: int) -> float:
    lrm = 1.0 - it / num_steps
    return lrm

# Calculate the number of examples each rank handles to achieve the desired examples_per_step
"""
[AI] Batch accounting: one optimizer step uses examples_per_step questions in total, split evenly across ranks.
Each question yields num_samples rollouts, so one step trains on examples_per_step * num_samples
sequences.
"""
print0(f"Total sequences per step: {args.examples_per_step * args.num_samples}") # total batch size in sequences/step
assert args.examples_per_step % ddp_world_size == 0, "Desired examples per step must be divisible by the number of ranks"
examples_per_rank = args.examples_per_step // ddp_world_size # per GPU
print0(f"Calculated examples per rank: {examples_per_rank}")

# Kick off the training loop
# [AI] Create the (lazy) rollout generator; nothing is sampled until the first next().
batch_iterator = get_batch()
"""
[AI] One iteration = [optional eval] -> collect rollouts & accumulate policy-gradient grads for
examples_per_rank questions -> log -> one optimizer step -> [optional checkpoint]. `step` is also read by
get_batch (as a global) to derive seeds.
"""
for step in range(num_steps):

    # Evaluate the model once in a while and log to wandb
    """
    [AI] Periodic pass@k evaluation on held-out test questions using temperature 1.0 sampling
    (device_batch_size samples per question, so k ranges over 1..device_batch_size). Tracking pass@1 vs
    pass@k shows whether RL sharpens the model.
    """
    if step % args.eval_every == 0:
        model.eval()
        """
        [AI] passk[k-1] will hold the number of solved questions at k (summed over this rank's questions, then
        over all ranks).
        """
        passk = torch.zeros(args.device_batch_size, device=device) # pass@k for k=1..device_batch_size
        records_iter = run_gsm8k_eval(val_task, tokenizer, engine, num_samples=args.device_batch_size, max_examples=args.eval_examples, temperature=1.0)
        records = list(records_iter) # collect all records
        """
        [AI] For each k: count questions where any of the FIRST k samples is correct (a simple pass@k estimate
        using the first k of the n drawn samples).
        """
        for k in range(1, args.device_batch_size + 1):
            passk[k - 1] = sum(any(o["is_correct"] for o in r["outcomes"][:k]) for r in records)
        """
        [AI] Each rank saw only its own subset of questions; sum the solved-counts and question counts over
        ranks (all_reduce SUM), then divide to get a global fraction.
        """
        num_records = torch.tensor(len(records), dtype=torch.long, device=device)
        if ddp:
            dist.all_reduce(num_records, op=dist.ReduceOp.SUM)
            dist.all_reduce(passk, op=dist.ReduceOp.SUM)
        passk = passk / num_records.item() # normalize by the total number of records
        print_passk = [f"Pass@{k}: {passk[k - 1].item():.4f}" for k in range(1, args.device_batch_size + 1)]
        print0(f"Step {step} | {', '.join(print_passk)}")
        log_passk = {f"pass@{k}": passk[k - 1].item() for k in range(1, args.device_batch_size + 1)}
        wandb_run.log({
            "step": step,
            **log_passk,
        })

    """
    [AI] Policy-gradient step. For each of this rank's questions we sample rollouts (inside get_batch), compute
    the loss, and call backward(); gradients ACCUMULATE across questions/passes and only one optimizer
    step is taken at the end.
    """
    # Forward/Backward on rollouts over multiple examples in the dataset
    rewards_list = []
    sequence_lengths = []
    for example_step in range(examples_per_rank):
        # Get one batch corresponding to one example in the training dataset
        # [AI] next() runs get_batch for one question: this is where all the sampling/reward computation happens.
        sequences_all, inputs_all, targets_all, rewards_all, advantages_all = next(batch_iterator)
        # Evaluate the loss and gradients
        # [AI] Back to train mode for the gradient computation (get_batch/eval put the model in eval mode).
        model.train() # ensure the model is in train mode
        # We need one more loop because we can never exceed the device_batch_size
        """
        [AI] The group of num_samples sequences may be larger than device_batch_size, so it is processed in
        several chunks ("passes") to cap memory; their gradients add up.
        """
        assert inputs_all.size(0) % args.device_batch_size == 0
        num_passes = inputs_all.size(0) // args.device_batch_size
        for pass_idx in range(num_passes):
            # Pluck out the batch for this pass
            # [AI] Slice out rows [b0, b1) of the group: this micro-batch has shape (device_batch_size, T).
            b0, b1 = pass_idx * args.device_batch_size, (pass_idx + 1) * args.device_batch_size
            inputs = inputs_all[b0:b1]
            targets = targets_all[b0:b1]
            rewards = rewards_all[b0:b1]
            advantages = advantages_all[b0:b1]
            # Calculate log probabilities. Note that the loss calculates NLL = -logp, so we negate
            """
            [AI] With loss_reduction='none' the model returns the per-token cross-entropy, i.e. -log p(target
            token | previous tokens); negating gives log-probabilities log pi(token), shape (B, T). For
            ignored targets (-1) the loss is 0, so logp = 0 there.
            """
            logp = -model(inputs, targets, loss_reduction='none').view_as(inputs) # (B, T)
            # Calculate the PG objective. Note that ignore_index=-1 ensures that invalid tokens have loss 0.
            """
            [AI] POLICY-GRADIENT OBJECTIVE (REINFORCE): sum over tokens of advantage * log pi(token). Its
            gradient pushes up the probability of every token in a better-than-average answer and pushes
            down the tokens of a worse-than-average one. advantages.unsqueeze(-1) is (B, 1) and broadcasts
            over all T positions of a sequence: every token in an answer gets the same sequence-level
            advantage (credit assignment is coarse).
            """
            pg_obj = (logp * advantages.unsqueeze(-1)).sum()
            # normalize by the number of valid tokens, number of passes, and examples_per_rank
            """
            [AI] Token-level normalization (DAPO-style): divide by the total number of trained (non-ignored)
            tokens instead of averaging per sequence first, so each token has equal weight and long
            answers aren't down-weighted. The extra divisions by num_passes and examples_per_rank make the
            accumulated gradients over all passes/questions come out as an average rather than a sum.
            """
            num_valid = (targets >= 0).sum().clamp(min=1)
            pg_obj = pg_obj / (num_valid * num_passes * examples_per_rank)
            # Note, there is no need to add PPO ratio+clip because we are on policy
            # Finally, formulate the loss that we want to minimize (instead of objective we wish to maximize)
            # [AI] Optimizers minimize, so we minimize the negative of the objective we want to maximize.
            loss = -pg_obj
            """
            [AI] Accumulates gradients in .grad (no optimizer step yet). Every sequence here is scored with the
            same weights that sampled it (one gradient step per batch of rollouts), which is why no
            importance ratio / clipping is required.
            """
            loss.backward()
            print0(f"Step {step}/{num_steps} | Example step {example_step} | Pass {pass_idx} | loss: {loss.item():.6f} | Average reward: {rewards.mean().item()}")
        # For logging
        rewards_list.append(rewards_all.mean().item())
        sequence_lengths.extend(len(seq) for seq in sequences_all)

    # A bunch of logging for how the rollouts went this step
    """
    [AI] Per-step statistics: mean reward is the training accuracy on the freshly sampled rollouts and the main
    signal that RL is working; the mean sequence length shows whether answers get longer or shorter.
    """
    mean_reward = sum(rewards_list) / len(rewards_list)
    mean_sequence_length = sum(sequence_lengths) / len(sequence_lengths)
    # [AI] Average the statistics across ranks so rank 0 logs a global number.
    if ddp: # aggregate across ranks
        mean_reward_tensor = torch.tensor(mean_reward, dtype=torch.float, device=device)
        mean_sequence_length_tensor = torch.tensor(mean_sequence_length, dtype=torch.float, device=device)
        dist.all_reduce(mean_reward_tensor, op=dist.ReduceOp.AVG)
        dist.all_reduce(mean_sequence_length_tensor, op=dist.ReduceOp.AVG)
        mean_reward = mean_reward_tensor.item()
        mean_sequence_length = mean_sequence_length_tensor.item()
    print0(f"Step {step}/{num_steps} | Average reward: {mean_reward} | Average sequence length: {mean_sequence_length:.2f}")
    wandb_run.log({
        "step": step,
        "reward": mean_reward,
        "sequence_length": mean_sequence_length,
    })

    """
    [AI] Apply the accumulated gradient once per step. With multiple GPUs, the optimizer itself averages
    gradients across ranks (the model isn't wrapped in DDP), so all ranks stay in sync.
    """
    # Update the model parameters
    lrm = get_lr_multiplier(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
    optimizer.step()
    model.zero_grad(set_to_none=True)
    wandb_run.log({
        "step": step,
        "lrm": lrm,
    })

    # Master process saves the model once in a while. Skip first step. Save last step.
    """
    [AI] Only rank 0 saves (weights are identical across ranks); the optimizer state is not stored, so RL runs
    can't resume exactly from these checkpoints.
    """
    if master_process and ((step > 0 and step % args.save_every == 0) or step == num_steps - 1):
        base_dir = get_base_dir()
        depth = model.config.n_layer
        output_dirname = args.model_tag if args.model_tag else f"d{depth}" # base the model tag on the depth of the base model
        checkpoint_dir = os.path.join(base_dir, "chatrl_checkpoints", output_dirname)
        model_config_kwargs = model.config.__dict__ # slightly naughty, abusing the simplicity of GPTConfig, TODO nicer
        save_checkpoint(
            checkpoint_dir,
            step,
            model.state_dict(),
            None, # note: we don't bother to save the optimizer state
            {
                "model_config": model_config_kwargs,
            }
        )
        print(f"✅ Saved model checkpoint to {checkpoint_dir}")

wandb_run.finish() # wandb run finish
compute_cleanup()
