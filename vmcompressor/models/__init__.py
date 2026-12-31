"""One file per model. To add a model, write a class like the one in base.py and list it here."""
from importlib import import_module

MODELS = {"magi2": "vmcompressor.models.magi2:Magi2", "lingbot": "vmcompressor.models.lingbot:LingBot"}


def get(name: str):
    module, cls = MODELS[name].split(":")
    return getattr(import_module(module), cls)
