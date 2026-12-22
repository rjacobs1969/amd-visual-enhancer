"""Read, edit and write ncnn .param graphs, and build the SRVGG network."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC = "7767517"


@dataclass
class Layer:
    type: str
    name: str
    inputs: list[str]
    outputs: list[str]
    params: list[str] = field(default_factory=list)


class Graph:
    def __init__(self, layers: list[Layer] | None = None):
        self.layers = layers or []

    @classmethod
    def parse(cls, text: str) -> "Graph":
        lines = [line.split() for line in text.splitlines() if line.strip()]
        if lines[0] != [MAGIC]:
            raise ValueError("not an ncnn param file")
        layers = []
        for row in lines[2:]:
            n_in, n_out = int(row[2]), int(row[3])
            blobs = row[4 : 4 + n_in + n_out]
            layers.append(Layer(row[0], row[1], blobs[:n_in], blobs[n_in:], row[4 + n_in + n_out :]))
        return cls(layers)

    def add(self, type_: str, inputs: list[str], output: str, *params: str) -> str:
        self.layers.append(Layer(type_, f"ave_{output}", list(inputs), [output], list(params)))
        return output

    def rename_blob(self, old: str, new: str) -> None:
        for layer in self.layers:
            layer.inputs = [new if b == old else b for b in layer.inputs]
            layer.outputs = [new if b == old else b for b in layer.outputs]

    def dump(self) -> str:
        """Serialise. ncnn blobs have one consumer, so shared ones get a Split layer."""
        uses: dict[str, int] = {}
        for layer in self.layers:
            for blob in layer.inputs:
                uses[blob] = uses.get(blob, 0) + 1
        taken = {blob for layer in self.layers for blob in layer.outputs}
        copies: dict[str, list[str]] = {}
        out: list[Layer] = []
        for layer in self.layers:
            inputs = [copies[b].pop(0) if b in copies else b for b in layer.inputs]
            out.append(Layer(layer.type, layer.name, inputs, layer.outputs, layer.params))
            for blob in layer.outputs:
                if uses.get(blob, 0) > 1:
                    prefix = f"{blob}_ave"
                    while f"{prefix}0" in taken:  # the graph was edited and written before
                        prefix += "x"
                    names = [f"{prefix}{i}" for i in range(uses[blob])]
                    out.append(Layer("Split", f"split_{prefix}", [blob], names))
                    copies[blob] = list(names)
        blob_count = sum(len(layer.outputs) for layer in out)
        rows = [MAGIC, f"{len(out)} {blob_count}"]
        for x in out:
            rows.append(
                " ".join([x.type, x.name, str(len(x.inputs)), str(len(x.outputs)), *x.inputs, *x.outputs, *x.params])
            )
        return "\n".join(rows) + "\n"


def finish_upscaler(text: str, native: int, scale: int, strength: float) -> str:
    """Append GPU-side resizing and blending to an upscaling network.

    The network enlarges by `native`; the result is averaged down to `scale` and mixed with a
    plain bicubic enlargement of the input, so only the final pixels travel back to the CPU.
    """
    graph = Graph.parse(text)
    graph.rename_blob("output", "ave_net")
    result = "ave_net"
    if native != scale:
        if native % scale == 0:
            k = native // scale
            result = graph.add("Pooling", [result], "ave_sized", "0=1", f"1={k}", f"2={k}")
        else:
            ratio = scale / native
            result = graph.add("Interp", [result], "ave_sized", "0=2", f"1={ratio:.6f}", f"2={ratio:.6f}")
    if strength < 1.0:
        base = "data"
        if scale > 1:
            base = graph.add("Interp", ["data"], "ave_base", "0=3", f"1={scale}.0", f"2={scale}.0")
        a = graph.add("BinaryOp", [result], "ave_ai", "0=2", "1=1", f"2={strength:.4f}")
        b = graph.add("BinaryOp", [base], "ave_plain", "0=2", "1=1", f"2={1 - strength:.4f}")
        result = graph.add("BinaryOp", [a, b], "ave_mix", "0=0")
    graph.rename_blob(result, "out")
    return graph.dump()


def build_srvgg(state: dict[str, np.ndarray]) -> tuple[str, bytes]:
    """Turn SRVGGNetCompact weights (conv/PReLU stack + pixel shuffle) into an ncnn model."""
    graph = Graph([Layer("Input", "data", [], ["data"])])
    blob, weights = "data", bytearray()
    indices = sorted({int(key.split(".")[1]) for key in state})
    out_channels = 0
    for i in indices:
        weight = state[f"body.{i}.weight"].astype("<f4")
        if weight.ndim == 4:
            out_channels, _, k, _ = weight.shape
            blob = graph.add(
                "Convolution", [blob], f"c{i}", f"0={out_channels}", f"1={k}", f"4={k // 2}", "5=1", f"6={weight.size}"
            )
            weights += struct.pack("<I", 0) + weight.tobytes()
            weights += state[f"body.{i}.bias"].astype("<f4").tobytes()
        else:
            blob = graph.add("PReLU", [blob], f"p{i}", f"0={weight.size}")
            weights += weight.tobytes()
    factor = round((out_channels / 3) ** 0.5)
    shuffled = graph.add("PixelShuffle", [blob], "shuffled", f"0={factor}")
    nearest = graph.add("Interp", ["data"], "nearest", "0=1", f"1={factor}.0", f"2={factor}.0")
    graph.add("BinaryOp", [shuffled, nearest], "output", "0=0")
    return graph.dump(), bytes(weights)


def portable_rife(text: str) -> str:
    """Replace RIFE's custom `rife.Warp` layer with ncnn's built-in GridSample."""
    graph = Graph.parse(text)
    layers = [Layer("Input", "grid", [], ["grid"]), Layer("Input", "grid_scale", [], ["grid_scale"])]
    for layer in graph.layers:
        if layer.type != "rife.Warp":
            layers.append(layer)
            continue
        image, flow = layer.inputs
        n = layer.name
        layers += [
            Layer("BinaryOp", f"{n}_mul", [flow, "grid_scale"], [f"{n}_m"], ["0=2"]),
            Layer("BinaryOp", f"{n}_add", [f"{n}_m", "grid"], [f"{n}_g"], ["0=0"]),
            Layer("GridSample", n, [image, f"{n}_g"], layer.outputs, ["0=1", "1=2", "2=1", "3=1"]),
        ]
    return Graph(layers).dump()
