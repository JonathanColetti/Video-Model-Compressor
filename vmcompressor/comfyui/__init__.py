"""The ComfyUI nodes, one file per model. To add one, write a class like the one in magi2.py and list it here."""
from vmcompressor.comfyui.magi2 import LoadSmallerMagi2

NODE_CLASS_MAPPINGS = {"VMCompressorLoadMagi2": LoadSmallerMagi2}
NODE_DISPLAY_NAME_MAPPINGS = {"VMCompressorLoadMagi2": "MAGI-2 · Load Smaller Model"}
