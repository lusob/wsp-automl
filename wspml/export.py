"""ONNX export (requires `onnx`). Input: the raw numeric matrix in the original column order when every column is
numeric (z-scoring is baked into the graph); otherwise the already-preprocessed matrix (``est.prep_.transform``)."""

from __future__ import annotations

import numpy as np


def to_onnx(est, path) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    net, feats = est.net_, est.prep_.features
    all_numeric = all(f["kind"] == "numeric" for f in feats)
    nodes, inits = [], []
    n_in = len(est.prep_.columns) if all_numeric else len(feats)
    x = "input"
    if all_numeric:
        mean = np.array([f["mean"] for f in feats], dtype=np.float32)
        std = np.array([f["std"] for f in feats], dtype=np.float32)
        inits += [numpy_helper.from_array(mean, "mean"), numpy_helper.from_array(std, "std")]
        nodes += [helper.make_node("Sub", [x, "mean"], ["xc"]), helper.make_node("Div", ["xc", "std"], ["xz"])]
        x = "xz"
    act_op = {"relu": "Relu", "tanh": "Tanh", "sigmoid": "Sigmoid"}[net.act]
    for i, (w, b) in enumerate(zip(net.W, net.b)):
        inits += [numpy_helper.from_array(w.T.astype(np.float32), f"W{i}"), numpy_helper.from_array(b.astype(np.float32), f"b{i}")]
        nodes += [helper.make_node("MatMul", [x, f"W{i}"], [f"m{i}"]), helper.make_node("Add", [f"m{i}", f"b{i}"], [f"z{i}"])]
        x = f"z{i}"
        if i < len(net.W) - 1:
            nodes.append(helper.make_node(act_op, [x], [f"h{i}"]))
            x = f"h{i}"
    outputs = []
    if est._task == "classification":
        nodes.append(helper.make_node("Softmax", [x], ["probabilities"], axis=1))
        outputs.append(helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, net.W[-1].shape[0]]))
    else:
        nodes.append(helper.make_node("Identity", [x], ["prediction"]))
        outputs.append(helper.make_tensor_value_info("prediction", TensorProto.FLOAT, [None, 1]))
    graph = helper.make_graph(nodes, "wspml", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, n_in])],
                              outputs, inits)
    model = helper.make_model(graph, producer_name="wspml", opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
