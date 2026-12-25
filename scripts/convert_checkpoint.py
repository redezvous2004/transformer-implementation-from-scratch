"""Turn the original `full_model.pth` (a pickle of whole Python objects) into a safe, portable checkpoint folder.

    python scripts/convert_checkpoint.py full_model.pth checkpoint/

The original file can only be opened by Python 3.9 + torch 1.9 + torchtext 0.10 + spaCy 3.7, and unpickling runs code. Here every
class that is not needed is replaced by an empty stand-in, so nothing but torch and safetensors is required. Output: `model.safetensors`
(half precision), the two vocabularies as JSON and `config.json`.

The notebook sized the decoder embedding by the *source* vocabulary (42,498 rows for a 20,340-word target vocabulary). The extra rows
can never be looked up, so dropping them leaves every translation unchanged and removes 11.3 M parameters.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import pickle
import re
import zipfile
from pathlib import Path

import torch
from safetensors.torch import save_file


class _Stub:
    """Accepts whatever a pickle does to an object; keeps its attributes."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __call__(self, *args, **kwargs):
        return _Stub()

    def __setstate__(self, state) -> None:
        if isinstance(state, dict):
            self.__dict__.update({str(key): value for key, value in state.items()})

    def _ignore(self, *args) -> None:
        pass

    __setitem__ = append = extend = add = _ignore


_ALLOWED = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("collections", "Counter"): collections.Counter,
    ("__builtin__", "set"): set,
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("torch._utils", "_rebuild_parameter"): torch._utils._rebuild_parameter,
    ("torch", "FloatStorage"): "float32",
}


class _Reader(pickle.Unpickler):
    def __init__(self, archive: zipfile.ZipFile) -> None:
        self.archive, self.root = archive, archive.namelist()[0].split("/")[0]
        super().__init__(io.BytesIO(archive.read(f"{self.root}/data.pkl")))

    def find_class(self, module: str, name: str):
        return _ALLOWED.get((module, name)) or type(name, (_Stub,), {})

    def persistent_load(self, pid):
        values = torch.frombuffer(bytearray(self.archive.read(f"{self.root}/data/{pid[2]}")), dtype=torch.float32)
        return torch.storage.TypedStorage(wrap_storage=values.untyped_storage(), dtype=torch.float32, _internal=True)


def _parameters(module, prefix: str = "") -> dict[str, torch.Tensor]:
    found = {prefix + name: p.detach().clone() for name, p in module._parameters.items() if p is not None}
    for name, child in module._modules.items():
        found.update(_parameters(child, f"{prefix}{name}."))
    return found


_RENAMES = [
    (r"^encoder\.embed\.embed\.", "source_embedding."),
    (r"^decoder\.embed\.embed\.", "target_embedding."),
    (r"^out\.", "generator."),
    (r"^(en|de)coder\.norm\.", r"\1coder_norm."),
    (r"^(en|de)coder\.layers\.", r"\1coder."),
    (r"\.attn1\.", ".self_attention."),
    (r"\.attn2\.", ".cross_attention."),
    (r"\.attn\.", ".attention."),
    (r"\.w_q\.", ".query."), (r"\.w_k\.", ".key."), (r"\.w_v\.", ".value."), (r"\.out\.", ".output."),
    (r"\.ffn\.w_1\.", ".feed_forward.0."), (r"\.ffn\.w_2\.", ".feed_forward.3."),
    (r"\.sublayer\.(\d)\.norm\.", r".norms.\1."),
    (r"gamma$", "weight"),
]


def convert(source: Path, target: Path) -> None:
    with zipfile.ZipFile(source) as archive:
        checkpoint = _Reader(archive).load()
    english, vietnamese = (checkpoint[field].vocab.itos for field in ("src_field", "trg_field"))
    weights = {}
    for name, tensor in _parameters(checkpoint["model"]).items():
        for pattern, replacement in _RENAMES:
            name = re.sub(pattern, replacement, name)
        weights[name] = tensor
    weights["target_embedding.weight"] = weights["target_embedding.weight"][: len(vietnamese)].clone()

    options = checkpoint["opt"]
    config = {"d_model": options["d_model"], "layers": options["n_layers"], "heads": options["heads"], "d_ff": 2048,
              "dropout": options["dropout"]}
    target.mkdir(parents=True, exist_ok=True)
    save_file({name: tensor.half().contiguous() for name, tensor in weights.items()}, target / "model.safetensors")
    (target / "vocab.en.json").write_text(json.dumps(english, ensure_ascii=False), encoding="utf-8")
    (target / "vocab.vi.json").write_text(json.dumps(vietnamese, ensure_ascii=False), encoding="utf-8")
    (target / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"{sum(t.numel() for t in weights.values()) / 1e6:.1f} M parameters -> {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    convert(**vars(parser.parse_args()))
