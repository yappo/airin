"""Import the tokenizer from the locally verified, pinned model directory."""
from importlib import import_module
import sys
from types import ModuleType

def load_tokenizer(root):
    package = ModuleType("pinned_qwen_checkpoint")
    package.__path__ = [str(root.resolve())]
    sys.modules[package.__name__] = package
    cls = import_module(package.__name__ + ".tokenization_qwen4").Qwen4Tokenizer
    return cls.from_pretrained(str(root.resolve()), local_files_only=True)

