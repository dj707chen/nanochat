"""nanochat for Apple silicon."""

import platform
import sys

if sys.platform != "darwin" or platform.machine() != "arm64":
    raise RuntimeError("nanochat requires macOS on Apple silicon. Run native arm64 Python outside Rosetta.")
