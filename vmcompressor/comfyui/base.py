"""What every "Load Smaller Model" node shares. The nodes that make the video come from another node pack."""
from __future__ import annotations


class LoadSmaller:
    """Uses the load node of the other pack, after teaching that pack to run a model with fewer experts."""

    FUNCTION = "load"
    uses = ""  # name of the load node in the other pack
    pack, url = "", ""  # the other pack and where to get it
    settings: tuple[str, ...] = ("model",)  # inputs of that node that ours shows too
    setup = ""  # script that installs the model

    @classmethod
    def loader(cls):
        from nodes import NODE_CLASS_MAPPINGS as installed  # ComfyUI's own list of nodes

        if cls.uses not in installed:
            raise RuntimeError(f"Install {cls.pack} first: {cls.url}")
        return installed[cls.uses]

    @staticmethod
    def prepare(node) -> None:
        """Teach the other pack other numbers of experts. Full models have to run exactly as before."""
        raise NotImplementedError

    @classmethod
    def INPUT_TYPES(cls):
        try:
            required = cls.loader().INPUT_TYPES()["required"]
        except RuntimeError:  # say so when the node runs, and keep ComfyUI starting
            return {"required": {"model": ([f"Install {cls.pack} first"],)}}
        return {"required": {name: required[name] for name in cls.settings}}

    @classmethod
    def VALIDATE_INPUTS(cls, model):
        try:
            cls.loader()
        except RuntimeError as e:
            return str(e)
        if model in cls.INPUT_TYPES()["required"]["model"][0]:
            return True
        return f"{model} is not installed. Run {cls.setup}, then restart ComfyUI."

    def load(self, **settings):
        node = self.loader()
        self.prepare(node)
        return node().load(**settings)
