"""ComfyUI finds the node "MAGI-2 · Load Smaller Model" and the workflows through this file."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from vmcompressor.comfyui import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
