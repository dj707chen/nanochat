# NOTE: comments and """ blocks tagged "[AI]" were added later to explain the code; untagged ones are the original.
"""
Common utilities for nanochat.
"""

import os
import re
import logging
import urllib.request
from collections.abc import Callable
from typing import Any
import torch
import torch.distributed as dist
from filelock import FileLock

# The dtype used for compute (matmuls, activations). Master weights stay fp32 for optimizer precision.
# Linear layers cast their weights to this dtype in forward, replacing torch.amp.autocast.
# Override with NANOCHAT_DTYPE env var: "bfloat16", "float16", "float32"
"""
[AI] CONCEPT (mixed precision): modern GPUs have tensor cores that run matmuls much faster (and with half the
memory traffic) in 16-bit formats than in fp32. bfloat16 keeps fp32's exponent range (just fewer mantissa
bits), so training is stable without loss scaling; fp16 has a narrow range and normally needs a GradScaler.
Here we keep fp32 'master' weights for the optimizer and only run the compute in COMPUTE_DTYPE.
"""
_DTYPE_MAP = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
"""
[AI] INTENT: pick the dtype used for compute. Priority: explicit env var > CUDA capability > fp32 fallback.
Returns (dtype, human-readable reason string) so the reason can be logged by training scripts.
"""
def _detect_compute_dtype() -> tuple[torch.dtype, str]:
    env = os.environ.get("NANOCHAT_DTYPE")
    if env is not None:
        return _DTYPE_MAP[env], f"set via NANOCHAT_DTYPE={env}"
    if torch.cuda.is_available():
        # bf16 requires SM 80+ (Ampere: A100, A10, etc.)
        # Older GPUs like V100 (SM 70) and T4 (SM 75) only have fp16 tensor cores
        """
        [AI] (major, minor) compute capability, e.g. (8, 0) for A100 and (9, 0) for H100; tuples compare
        lexicographically, so `>= (8, 0)` means 'Ampere or newer'.
        """
        capability = torch.cuda.get_device_capability()
        if capability >= (8, 0):
            return torch.bfloat16, f"auto-detected: CUDA SM {capability[0]}{capability[1]} (bf16 supported)"
        # fp16 training requires GradScaler (not yet implemented), so fall back to fp32.
        # Users can still force fp16 via NANOCHAT_DTYPE=float16 if they know what they're doing.
        return torch.float32, f"auto-detected: CUDA SM {capability[0]}{capability[1]} (pre-Ampere, bf16 not supported, using fp32)"
    # Note: MPS on recent macOS also handles bf16 fine, opt in via NANOCHAT_DTYPE=bfloat16
    return torch.float32, "auto-detected: no CUDA (CPU/MPS)"
# [AI] Evaluated once at import time; other modules import COMPUTE_DTYPE so the whole process agrees on one dtype.
COMPUTE_DTYPE, COMPUTE_DTYPE_REASON = _detect_compute_dtype()

"""
[AI] INTENT: purely cosmetic. Wraps the standard logging.Formatter to add ANSI terminal colors to log level
names and to bold a few interesting substrings (sizes, percentages, shard ids) in INFO messages.
"""
class ColoredFormatter(logging.Formatter):
    """Custom formatter that adds colors to log messages."""
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m', # Magenta
    }
    RESET = '\033[0m'
    BOLD = '\033[1m'
    """
    [AI] Called by the logging machinery once per log record. Note: this mutates record.levelname in place
    (the colored string replaces the plain name) before the base class builds the final line.
    """
    def format(self, record: logging.LogRecord) -> str:
        # Add color to the level name
        levelname = record.levelname
        if levelname in self.COLORS:
            record.levelname = f"{self.COLORS[levelname]}{self.BOLD}{levelname}{self.RESET}"
        # Format the message
        message = super().format(record)
        # Add color to specific parts of the message
        if levelname == 'INFO':
            # Highlight numbers and percentages
            # [AI] In the regex, group 1 captures e.g. '12.5 GB' / '80%' / '3 docs'; the replacement (\1)
            # [AI] re-emits it wrapped in bold escape codes. (rf-string: the f-part fills in the codes, the
            # [AI] r-part keeps '\1' as a backreference.)
            message = re.sub(r'(\d+\.?\d*\s*(?:GB|MB|%|docs))', rf'{self.BOLD}\1{self.RESET}', message)
            message = re.sub(r'(Shard \d+)', rf'{self.COLORS["INFO"]}{self.BOLD}\1{self.RESET}', message)
        return message

"""
[AI] INTENT: install one colored console handler on the root logger, so every module's `logging.getLogger(...)`
inherits it and prints timestamped, colored INFO-level messages.
"""
def setup_default_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(ColoredFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logging.basicConfig(
        level=logging.INFO,
        handlers=[handler]
    )

# [AI] Runs at import time, so merely importing nanochat.common configures logging for the process.
setup_default_logging()
logger = logging.getLogger(__name__)

"""
[AI] INTENT: single place that decides where nanochat stores everything it generates (downloaded data shards,
tokenizer, checkpoints, eval bundles). Defaults to ~/.cache/nanochat; override with NANOCHAT_BASE_DIR.
"""
def get_base_dir() -> str:
    # co-locate nanochat intermediates with other cached data in ~/.cache (by default)
    if os.environ.get("NANOCHAT_BASE_DIR"):
        nanochat_dir = os.environ.get("NANOCHAT_BASE_DIR")
    else:
        home_dir = os.path.expanduser("~")
        cache_dir = os.path.join(home_dir, ".cache")
        nanochat_dir = os.path.join(cache_dir, "nanochat")
    os.makedirs(nanochat_dir, exist_ok=True)
    return nanochat_dir

"""
[AI] CONCEPT (multi-process safety): under torchrun, every rank runs the same script, so all N processes would
try to download the same file simultaneously. A FileLock (an OS-level lock tied to a .lock file) lets
exactly one process download while the others wait; afterwards the others see the file exists and skip the
work. This is 'double-checked locking': check cheaply without the lock, then re-check once the lock is
held.
"""
def download_file_with_lock(url: str, filename: str, postprocess_fn: Callable[[str], None] | None = None) -> str:
    """
    Downloads a file from a URL to a local path in the base directory.
    Uses a lock file to prevent concurrent downloads among multiple ranks.
    """
    base_dir = get_base_dir()
    file_path = os.path.join(base_dir, filename)
    lock_path = file_path + ".lock"

    if os.path.exists(file_path):
        return file_path

    with FileLock(lock_path):
        # Only a single rank can acquire this lock
        # All other ranks block until it is released

        # Recheck after acquiring lock
        if os.path.exists(file_path):
            return file_path

        # Download the content as bytes
        print(f"Downloading {url}...")
        with urllib.request.urlopen(url) as response:
            """
            [AI] Reads the entire body into memory at once -- fine for small files, but not intended for
            multi-GB downloads.
            """
            content = response.read() # bytes

        # Write to local file
        with open(file_path, 'wb') as f:
            f.write(content)
        print(f"Downloaded to {file_path}")

        # Run the postprocess function if provided
        if postprocess_fn is not None:
            postprocess_fn(file_path)

    return file_path

"""
[AI] CONCEPT (DDP ranks): torchrun launches one process per GPU and gives each a RANK env var (0..world_size-1).
Printing from every rank would repeat each message N times, so only rank 0 prints. Without torchrun the
env var is absent and we default to rank 0 (i.e. single-process runs print normally).
"""
def print0(s: str = "", **kwargs: Any) -> None:
    ddp_rank = int(os.environ.get('RANK', 0))
    if ddp_rank == 0:
        print(s, **kwargs)

def print_banner() -> None:
    # Cool DOS Rebel font ASCII banner made with https://manytools.org/hacker-tools/ascii-banner/
    banner = """
                                                       █████                █████
                                                      ░░███                ░░███
     ████████    ██████   ████████    ██████   ██████  ░███████    ██████  ███████
    ░░███░░███  ░░░░░███ ░░███░░███  ███░░███ ███░░███ ░███░░███  ░░░░░███░░░███░
     ░███ ░███   ███████  ░███ ░███ ░███ ░███░███ ░░░  ░███ ░███   ███████  ░███
     ░███ ░███  ███░░███  ░███ ░███ ░███ ░███░███  ███ ░███ ░███  ███░░███  ░███ ███
     ████ █████░░████████ ████ █████░░██████ ░░██████  ████ █████░░███████  ░░█████
    ░░░░ ░░░░░  ░░░░░░░░ ░░░░ ░░░░░  ░░░░░░   ░░░░░░  ░░░░ ░░░░░  ░░░░░░░░   ░░░░░
    """
    print0(banner)

"""
[AI] CONCEPT (Distributed Data Parallel): torchrun communicates the job layout via environment variables:
  RANK = global process id, LOCAL_RANK = GPU index on this machine, WORLD_SIZE = total number of processes.
If all three exist we were launched in distributed mode.
"""
def is_ddp_requested() -> bool:
    """
    True if launched by torchrun (env present), even before init.
    Used to decide whether we *should* initialize a PG.
    """
    return all(k in os.environ for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))

# [AI] Distinct from is_ddp_requested: this is True only after dist.init_process_group() has actually run.
def is_ddp_initialized() -> bool:
    """
    True if torch.distributed is available and the process group is initialized.
    Used at cleanup to avoid destroying a non-existent PG.
    """
    return dist.is_available() and dist.is_initialized()

"""
[AI] Returns (is_ddp, rank, local_rank, world_size). In the non-distributed case this degenerates to
(False, 0, 0, 1): one process, rank 0, world size 1, so the same code path works for both modes.
Data loaders use rank/world_size to decide which slice of the data each process reads.
"""
def get_dist_info() -> tuple[bool, int, int, int]:
    if is_ddp_requested():
        # We rely on torchrun's env to decide if we SHOULD init.
        # (Initialization itself happens in compute init.)
        assert all(var in os.environ for var in ['RANK', 'LOCAL_RANK', 'WORLD_SIZE'])
        ddp_rank = int(os.environ['RANK'])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        return True, ddp_rank, ddp_local_rank, ddp_world_size
    else:
        return False, 0, 0, 1

"""
[AI] INTENT: choose the best available accelerator. CUDA = NVIDIA GPU, MPS = Apple-silicon GPU (Metal),
CPU = fallback (slow but always works).
"""
def autodetect_device_type() -> str:
    # prefer to use CUDA if available, otherwise use MPS, otherwise fallback on CPU
    if torch.cuda.is_available():
        device_type = "cuda"
    elif torch.backends.mps.is_available():
        device_type = "mps"
    else:
        device_type = "cpu"
    print0(f"Autodetected device type: {device_type}")
    return device_type

"""
[AI] INTENT: one-stop setup every script calls at startup: seeds, matmul precision, and (if launched via
torchrun on CUDA) the distributed process group. Returns the info needed to partition work across ranks
plus the torch.device this process should put its tensors on.
"""
def compute_init(device_type: str = "cuda") -> tuple[bool, int, int, int, torch.device]: # cuda|cpu|mps
    """Basic initialization that we keep doing over and over, so make common."""

    assert device_type in ["cuda", "mps", "cpu"], "Invalid device type atm"
    if device_type == "cuda":
        assert torch.cuda.is_available(), "Your PyTorch installation is not configured for CUDA but device_type is 'cuda'"
    if device_type == "mps":
        assert torch.backends.mps.is_available(), "Your PyTorch installation is not configured for MPS but device_type is 'mps'"

    # Reproducibility
    # Note that we set the global seeds here, but most of the code uses explicit rng objects.
    # The only place where global rng might be used is nn.Module initialization of the model weights.
    # [AI] Seed the global CPU RNG (and CUDA RNG below) so model weight init etc. is repeatable across runs.
    torch.manual_seed(42)
    if device_type == "cuda":
        torch.cuda.manual_seed(42)
    # skipping full reproducibility for now, possibly investigate slowdown later
    # torch.use_deterministic_algorithms(True)

    # Precision
    if device_type == "cuda":
        """
        [AI] 'high' lets fp32 matmuls use TF32 tensor cores on Ampere+ GPUs: ~10-bit mantissa instead of 23 for
        the multiply, with fp32 accumulation. Faster, with a small precision loss; only affects remaining
        fp32 matmuls.
        """
        torch.set_float32_matmul_precision("high") # uses tf32 instead of fp32 for matmuls, see https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html

    # Distributed setup: Distributed Data Parallel (DDP), optional, and requires CUDA
    """
    [AI] Note: this local variable shadows the module-level function is_ddp_requested(); harmless here since the
    function is not called again inside compute_init.
    """
    is_ddp_requested, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    if is_ddp_requested and device_type == "cuda":
        # [AI] Each process drives exactly one GPU: rank i on a node uses GPU i (LOCAL_RANK).
        device = torch.device("cuda", ddp_local_rank)
        torch.cuda.set_device(device)  # make "cuda" default to this device
        """
        [AI] NCCL is NVIDIA's GPU collective-communication library (all-reduce, broadcast, ...). Passing
        device_id binds this process group to the GPU. The barrier makes every rank wait until all ranks
        have reached this point.
        """
        dist.init_process_group(backend="nccl", device_id=device)
        dist.barrier()
    else:
        device = torch.device(device_type) # mps|cpu

    if ddp_rank == 0:
        logger.info(f"Distributed world size: {ddp_world_size}")

    return is_ddp_requested, ddp_rank, ddp_local_rank, ddp_world_size, device

# [AI] Tear down the NCCL process group so the process exits cleanly (no-op if DDP was never initialized).
def compute_cleanup() -> None:
    """Companion function to compute_init, to clean things up before script exit"""
    if is_ddp_initialized():
        dist.destroy_process_group()

"""
[AI] Null-object pattern: scripts call wandb.log(...)/wandb.finish() unconditionally; when logging is disabled
(or on non-zero ranks) they get this stand-in whose methods do nothing, avoiding `if wandb:` everywhere.
"""
class DummyWandb:
    """Useful if we wish to not use wandb but have all the same signatures"""
    def __init__(self) -> None:
        pass
    def log(self, *args: Any, **kwargs: Any) -> None:
        pass
    def finish(self) -> None:
        pass

# hardcoded BF16 peak flops for various GPUs
# inspired by torchtitan: https://github.com/pytorch/torchtitan/blob/main/torchtitan/tools/utils.py
# and PR: https://github.com/karpathy/nanochat/pull/147
"""
[AI] CONCEPT (MFU, Model FLOPs Utilization): MFU = achieved FLOPs/sec divided by the GPU's theoretical peak
FLOPs/sec; it tells you how efficiently training uses the hardware. This function looks up that peak
(bf16 tensor-core throughput, in FLOPs/sec) from the GPU's name string. Values are hardcoded from vendor
spec sheets and are approximate, not measured.
"""
def get_peak_flops(device_name: str) -> float:
    name = device_name.lower()

    # Table order matters: more specific patterns first.
    """
    [AI] Each entry is (list of substrings that must ALL appear in the lowercase device name, peak FLOPs/sec).
    First match wins, so e.g. ["h100", "nvl"] must come before the generic ["h100"].
    """
    _PEAK_FLOPS_TABLE = (
        # NVIDIA Blackwell
        (["gb200"], 2.5e15),
        (["grace blackwell"], 2.5e15),
        (["b200"], 2.25e15),
        (["b100"], 1.8e15),
        # NVIDIA Hopper
        (["h200", "nvl"], 836e12),
        (["h200", "pcie"], 836e12),
        (["h200"], 989e12),
        (["h100", "nvl"], 835e12),
        (["h100", "pcie"], 756e12),
        (["h100"], 989e12),
        (["h800", "nvl"], 989e12),
        (["h800"], 756e12),
        # NVIDIA Ampere data center
        (["a100"], 312e12),
        (["a800"], 312e12),
        (["a40"], 149.7e12),
        (["a30"], 165e12),
        # NVIDIA Ada data center
        (["l40s"], 362e12),
        (["l40-s"], 362e12),
        (["l40 s"], 362e12),
        (["l4"], 121e12),
        # AMD CDNA accelerators
        (["mi355"], 2.5e15),
        (["mi325"], 1.3074e15),
        (["mi300x"], 1.3074e15),
        (["mi300a"], 980.6e12),
        (["mi250x"], 383e12),
        (["mi250"], 362.1e12),
        # Consumer RTX
        (["5090"], 209.5e12),
        (["4090"], 165.2e12),
        (["3090"], 71e12),
    )
    # [AI] Linear scan; the table is tiny and this runs only a few times per process.
    for patterns, flops in _PEAK_FLOPS_TABLE:
        if all(p in name for p in patterns):
            return flops
    if "data center gpu max 1550" in name:
        # Ponte Vecchio (PVC) - dynamic based on compute units
        max_comp_units = torch.xpu.get_device_properties("xpu").max_compute_units
        return 512 * max_comp_units * 1300 * 10**6

    # Unknown GPU - return inf so MFU shows as 0% rather than a wrong guess
    logger.warning(f"Peak flops undefined for: {device_name}, MFU will show as 0%")
    # [AI] inf as peak means MFU = achieved/inf = 0, a visibly 'unknown' value rather than a misleading number.
    return float('inf')

"""
[AI] CONCEPT (memory-bound inference): generating one token at a time (decode) has to stream essentially all
model weights (plus the KV cache) from GPU memory for every step, so speed is limited by memory bandwidth
rather than FLOPs. MBU (Model Bandwidth Utilization) = achieved bytes/sec / peak bandwidth; this function
supplies the denominator from the device name, using approximate spec-sheet values.
"""
def get_peak_bandwidth(device_name: str) -> float:
    """Peak HBM/GDDR memory bandwidth in bytes/sec. The decode phase of inference
    is memory-bandwidth-bound, so this is the roofline for tokens/sec (see MBU)."""
    name = device_name.lower()

    # Table order matters: more specific patterns first.
    # [AI] Same matching scheme as the FLOPs table above: all substrings must match; most specific entries first.
    _PEAK_BANDWIDTH_TABLE = (
        # NVIDIA Blackwell (HBM3e)
        (["gb200"], 8.0e12),
        (["grace blackwell"], 8.0e12),
        (["b200"], 8.0e12),
        (["b100"], 8.0e12),
        # NVIDIA Hopper
        (["h200"], 4.8e12),
        (["h100", "nvl"], 3.9e12),
        (["h100", "pcie"], 2.0e12),
        (["h100"], 3.35e12), # SXM
        (["h800", "pcie"], 2.0e12),
        (["h800"], 3.35e12), # SXM
        # NVIDIA Ampere data center (A100 80GB; the 40GB variant is 1.6e12)
        (["a100"], 2.0e12),
        (["a800"], 2.0e12),
        (["a40"], 696e9),
        (["a30"], 933e9),
        # NVIDIA Ada data center
        (["l40s"], 864e9),
        (["l40-s"], 864e9),
        (["l40 s"], 864e9),
        (["l4"], 300e9),
        # AMD CDNA accelerators
        (["mi355"], 8.0e12),
        (["mi325"], 6.0e12),
        (["mi300x"], 5.3e12),
        (["mi300a"], 5.3e12),
        (["mi250x"], 3.28e12),
        (["mi250"], 3.28e12),
        # Consumer RTX
        (["5090"], 1.79e12),
        (["4090"], 1.01e12),
        (["3090"], 936e9),
    )
    for patterns, bandwidth in _PEAK_BANDWIDTH_TABLE:
        if all(p in name for p in patterns):
            return bandwidth

    # Unknown GPU - return inf so MBU shows as 0% rather than a wrong guess
    logger.warning(f"Peak bandwidth undefined for: {device_name}, MBU will show as 0%")
    return float('inf')
