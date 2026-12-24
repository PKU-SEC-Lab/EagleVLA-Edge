#!/usr/bin/env python3
"""Generate the CANN 9.3 static operator inputs for the Ascend950DT_9574 preset."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def tensor(name, shape, dtype="float", index=0, flatten=False, **overrides):
    strides = [math.prod(shape[i + 1:]) for i in range(len(shape))] if flatten else []
    return {
        "name": name, "dtype": dtype, "index": index, "shape": [math.prod(shape)] if flatten else shape,
        "origin_shape": shape, "stride": strides, "offset": 0, "format": "ND", "origin_format": "ND",
        "is_view": True, "value_depend": False, "param_type": "required", **overrides,
    }


def spec(op, inputs, shape, attrs=(), dtype="float"):
    return {
        "op_type": op, "inputs": inputs, "outputs": [tensor("y", shape, dtype)],
        "attrs": [{"index": i, "name": key, "dtype": kind, "value": value}
                  for i, (key, kind, value) in enumerate(attrs)],
        "impl_mode": "high_precision" if op == "SoftmaxV2" else "high_performance",
        "platform_info": {"cube_core_cnt": 28, "vector_core_cnt": 56, "pcie_through_flag": False},
        "deterministic": "false", "deterministic_level": 0, "tune_mode": "all",
    }


def operator_specs():
    # Fixed observation: 570 prefix tokens plus 10 action tokens.
    prefix = 570
    total = prefix + 10
    for width, rows in [(1024, 1), (32, 1), (32, 10)]:
        shape = [1, 1, 10, width]
        yield spec("Add", [tensor("x1", shape, flatten=True),
                           tensor("x2", [1, 1, rows, width], index=1, flatten=True)], shape)

    for shape in [[1, 1, 10, 32], [1, 10, 8, 256], [1, 1, 80, total]]:
        yield spec("Mul", [tensor("x1", shape, flatten=True), tensor("x2", [], index=1)], shape)

    for m, n in [(32, 1024), (1024, 32), (10, 1024), (10, 2048), (10, 32)]:
        yield spec("Cast", [tensor("x", [m, n])], [m, n], [("dst_type", "int", 1)], "float16")
    for n in (256, 2048, 1024, 32):
        yield spec("Cast", [tensor("x", [10, n], "float16")], [10, n], [("dst_type", "int", 0)])

    projections = [(2048, 1024), (1024, 256), (4096, 1024), (1024, 2048),
                   (32, 1024), (1024, 32), (1024, 4096)]
    products = [(10, k, n, True, "float16") for k, n in projections]
    products.extend([(80, 256, total, True, "float"), (80, total, 256, False, "float")])
    for m, k, n, transposed, dtype in products:
        inputs = [tensor("x1", [m, k], dtype), tensor("x2", [n, k] if transposed else [k, n], dtype, 1),
                  None, None]
        attrs = [("transpose_x1", "bool", False), ("transpose_x2", "bool", transposed),
                 ("offset_x", "int", 0), ("opImplMode", "int", 1 if dtype == "float16" else 64)]
        yield spec("MatMulV3", inputs, [m, n], attrs, dtype)

    kv = tensor("x", [1, 1, 1, total * 256], param_type="dynamic")
    yield spec("ConcatD", [[kv, kv]], [1, 1, 1, 2 * total * 256], [("concat_dim", "int", 3)])
    pad = tensor("paddings", [8], "int32", 1, value_depend=True, const_data=[0, 0, 0, 0, 0, 10, 0, 0])
    yield spec("PadV3", [tensor("x", [1, 1, prefix, 256]), pad,
                         tensor("constant_values", [], index=2, param_type="optional")],
               [1, 1, total, 256], [("mode", "string", "constant"), ("paddings_contiguous", "bool", True)])
    for heads in (1, 8):
        shape = [1, 10, heads, 256]
        inputs = [tensor("x", shape), tensor("cos", [1, 10, 1, 256], index=1),
                  tensor("sin", [1, 10, 1, 256], index=2), None]
        yield spec("RotaryPositionEmbedding", inputs, shape, [("mode", "int", 0)])
    shape = [1, 1, 80, total]
    yield spec("SoftmaxV2", [tensor("x", shape)], shape,
               [("axes", "list_int", [3]), ("half_to_float", "bool", False)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the compiler inputs")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    for op in operator_specs():
        data = json.dumps(op, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(data.encode()).hexdigest()
        filename = f"{op['op_type']}_{digest[:20]}.json"
        (output / filename).write_text(json.dumps(op, indent=2, sort_keys=True), encoding="utf-8")
