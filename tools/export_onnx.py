"""Convert the acoustic model to compressed ONNX files for the browser.

    uv run python tools/export_onnx.py          # both versions
    uv run python tools/export_onnx.py cpu      # one of them

Written to ~/.cache/aloud/onnx (about 360 MB each), with vocab.json:

* q8_cpu.onnx: int8 weights (one scale per output channel), activations scaled to uint8
  at run time. For the WebAssembly engine. About as accurate as the original on
  `aloud eval-swaps`.
* q8_gpu.onnx: 8-bit weights in blocks of 32, float activations (MatMulNBits). For WebGPU.

onnxruntime's own quantiser writes full-size temporary files (1.3 GB); this doesn't.
It needs about 4 GB of memory.
"""

import gc
import io
import json
import sys

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from transformers import Wav2Vec2ForCTC

from aloud.config import ACOUSTIC_MODEL, CACHE_DIR

OUT = CACHE_DIR / "onnx"
BLOCK = 32


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_values):
        return self.model(input_values).logits


def export() -> onnx.ModelProto:
    try:
        net = Wav2Vec2ForCTC.from_pretrained(ACOUSTIC_MODEL, local_files_only=True)
    except OSError:
        net = Wav2Vec2ForCTC.from_pretrained(ACOUSTIC_MODEL)
    buf = io.BytesIO()
    with torch.inference_mode():
        torch.onnx.export(
            Logits(net).eval(), (torch.randn(1, 48000),), buf, input_names=["input_values"], output_names=["logits"],
            dynamic_axes={"input_values": {0: "batch", 1: "samples"}, "logits": {0: "batch", 1: "frames"}},
            opset_version=17, dynamo=False)
    del net
    gc.collect()
    model = onnx.ModelProto()
    model.ParseFromString(buf.getbuffer())
    return model


def cpu_weights(name: str, w: np.ndarray) -> list:
    scale = (np.maximum(np.abs(w).max(axis=0), 1e-12) / 127).astype(np.float32)
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return [numpy_helper.from_array(q, name + "_q"), numpy_helper.from_array(scale, name + "_s"),
            numpy_helper.from_array(np.zeros(scale.shape, np.int8), name + "_z")]


def gpu_weights(name: str, w: np.ndarray) -> list:
    k, n = w.shape
    blocks = -(-k // BLOCK)
    b = np.zeros((n, blocks * BLOCK), np.float32)
    b[:, :k] = w.T
    b = b.reshape(n, blocks, BLOCK)
    scale = (np.maximum(np.abs(b).max(axis=2, keepdims=True), 1e-12) / 127).astype(np.float32)
    q = (np.clip(np.rint(b / scale), -127, 127) + 128).astype(np.uint8)  # 128 is the implied zero point
    return [numpy_helper.from_array(q, name + "_q"), numpy_helper.from_array(scale.reshape(-1), name + "_s")]


def cpu_nodes(node, shape, scaled: dict[str, str]) -> list:
    a, b, y = node.input[0], node.input[1], node.output[0]
    out = []
    if a not in scaled:  # one activation may feed several layers
        scaled[a] = p = f"{y}_in"
        out.append(helper.make_node("DynamicQuantizeLinear", [a], [p + "_q", p + "_s", p + "_z"]))
    p = scaled[a]
    return out + [
        helper.make_node("MatMulInteger", [p + "_q", b + "_q", p + "_z", b + "_z"], [y + "_int"]),
        helper.make_node("Cast", [y + "_int"], [y + "_float"], to=TensorProto.FLOAT),
        helper.make_node("Mul", [p + "_s", b + "_s"], [y + "_scale"]),
        helper.make_node("Mul", [y + "_float", y + "_scale"], [y]),
    ]


def gpu_nodes(node, shape, _scaled) -> list:
    a, b, y = node.input[0], node.input[1], node.output[0]
    return [helper.make_node("MatMulNBits", [a, b + "_q", b + "_s"], [y], domain="com.microsoft",
                             K=shape[0], N=shape[1], bits=8, block_size=BLOCK)]


VERSIONS = {"cpu": (cpu_weights, cpu_nodes), "gpu": (gpu_weights, gpu_nodes)}


def convert(model: onnx.ModelProto, version: str) -> onnx.ModelProto:
    weights, nodes_for = VERSIONS[version]
    g = model.graph
    init = {i.name: i for i in g.initializer}
    targets = {n.input[1] for n in g.node if n.op_type == "MatMul" and n.input[1] in init and len(init[n.input[1]].dims) == 2}
    if any(set(n.input) & targets for n in g.node if n.op_type != "MatMul"):
        raise SystemExit("a weight is shared with another kind of layer; the export has changed")
    nodes, scaled = [], {}
    for n in g.node:
        if n.op_type == "MatMul" and n.input[1] in targets:
            nodes += nodes_for(n, list(init[n.input[1]].dims), scaled)
        else:
            nodes.append(n)
    new = [t for name in sorted(targets) for t in weights(name, numpy_helper.to_array(init[name]))]
    rest = [i for i in g.initializer if i.name not in targets]
    opsets = [*model.opset_import, *([helper.make_opsetid("com.microsoft", 1)] if version == "gpu" else [])]
    graph = helper.make_graph(nodes, f"aloud_{version}", g.input, g.output, rest + new)
    return helper.make_model(graph, opset_imports=opsets, ir_version=model.ir_version)


def main(versions: list[str]) -> None:
    from transformers import Wav2Vec2PhonemeCTCTokenizer

    from aloud.config import setup_espeak

    OUT.mkdir(parents=True, exist_ok=True)
    model = export()
    for v in versions:
        path = OUT / f"q8_{v}.onnx"
        part = path.with_suffix(".part")  # a full disk must not leave a broken model behind
        try:
            part.write_bytes(convert(model, v).SerializeToString())
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
        print(f"{path}  {path.stat().st_size / 1e6:.0f} MB", flush=True)
    setup_espeak()
    vocab = Wav2Vec2PhonemeCTCTokenizer.from_pretrained(ACOUSTIC_MODEL).get_vocab()
    (OUT / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    chosen = sys.argv[1:] or list(VERSIONS)
    if set(chosen) - set(VERSIONS):
        raise SystemExit(f"choose from: {', '.join(VERSIONS)}")
    main(chosen)
