#!/usr/bin/env python3
"""
Export BlockAds HistGradientBoostingClassifier (.joblib or .onnx) to compact
BTRE v1 binary format for zero-dependency on-device inference in Go and Kotlin.

Binary format (little-endian):
  Header (16 bytes):
    magic:      4 bytes  "BTRE"
    version:    uint16   1
    n_features: uint16   number of float features (16 for v4, 24 for v5)
    n_trees:    uint16   number of trees
    reserved:   uint16   0
    base_value: float32  initial raw score (baseline prediction)
  Tree offsets: n_trees * uint32 (starting node index of each tree in nodes array)
  Node count:   uint32 (total nodes)
  Nodes:        n_nodes * 10 bytes:
    feature_id:  int8    (-1 for LEAF, 0..n_features-1 for BRANCH_LEQ)
    flags:       uint8   bit 0 = missing_tracks_true
    true_child:  uint16  relative node offset within the tree (0 for LEAF)
    false_child: uint16  relative node offset within the tree (0 for LEAF)
    value:       float32 threshold for BRANCH_LEQ, leaf weight for LEAF
"""

import math
import struct
import sys
from collections import defaultdict
import numpy as np


def export_joblib_to_btre(joblib_path: str, out_path: str) -> None:
    import joblib
    clf = joblib.load(joblib_path)
    n_features = int(clf.n_features_in_)
    base_value = float(np.ravel(clf._baseline_prediction)[0])
    predictors = [row[0] for row in clf._predictors]

    flat_nodes: list[tuple] = []
    tree_offsets: list[int] = []

    for pred in predictors:
        nodes = pred.nodes
        tree_offsets.append(len(flat_nodes))
        for node in nodes:
            if node["is_leaf"]:
                flat_nodes.append((-1, 0, 0, 0, float(node["value"])))
            else:
                fid = int(node["feature_idx"])
                flags = 1 if node["missing_go_to_left"] else 0
                tc = int(node["left"])
                fc = int(node["right"])
                thresh = float(node["num_threshold"])
                flat_nodes.append((fid, flags, tc, fc, thresh))

    write_btre(out_path, n_features, base_value, tree_offsets, flat_nodes)
    verify_joblib(clf, out_path)


def export_onnx_to_btre(onnx_path: str, out_path: str) -> None:
    import onnx
    model = onnx.load(onnx_path)
    te_node = next(n for n in model.graph.node if n.op_type == "TreeEnsembleClassifier")
    attrs = {a.name: a for a in te_node.attribute}

    base_value = float(attrs["base_values"].floats[0]) if "base_values" in attrs else 0.0
    n_features = model.graph.input[0].type.tensor_type.shape.dim[1].dim_value

    tree_ids = list(attrs["nodes_treeids"].ints)
    node_ids = list(attrs["nodes_nodeids"].ints)
    feat_ids = list(attrs["nodes_featureids"].ints)
    true_ids = list(attrs["nodes_truenodeids"].ints)
    false_ids = list(attrs["nodes_falsenodeids"].ints)
    values = list(attrs["nodes_values"].floats)
    modes = [m.decode("ascii") for m in attrs["nodes_modes"].strings]
    missing_true = list(attrs["nodes_missing_value_tracks_true"].ints)

    leaf_weights = {
        (tid, nid): float(w)
        for tid, nid, w in zip(
            attrs["class_treeids"].ints,
            attrs["class_nodeids"].ints,
            attrs["class_weights"].floats,
        )
    }

    trees: dict[int, dict[int, tuple]] = defaultdict(dict)
    for tid, nid, fid, tc, fc, val, mode, mtt in zip(
        tree_ids, node_ids, feat_ids, true_ids, false_ids, values, modes, missing_true
    ):
        if mode == "LEAF":
            trees[tid][nid] = (-1, 0, 0, 0, leaf_weights[(tid, nid)])
        elif mode == "BRANCH_LEQ":
            trees[tid][nid] = (fid, 1 if mtt else 0, tc, fc, float(val))
        else:
            raise ValueError(f"Unsupported node mode: {mode}")

    flat_nodes: list[tuple] = []
    tree_offsets: list[int] = []
    for tid in sorted(trees.keys()):
        tmap = trees[tid]
        sorted_nids = sorted(tmap.keys())
        id_to_idx = {nid: idx for idx, nid in enumerate(sorted_nids)}
        tree_offsets.append(len(flat_nodes))
        for nid in sorted_nids:
            fid, flags, tc, fc, val = tmap[nid]
            if fid == -1:
                flat_nodes.append((-1, 0, 0, 0, val))
            else:
                flat_nodes.append((fid, flags, id_to_idx[tc], id_to_idx[fc], val))

    write_btre(out_path, n_features, base_value, tree_offsets, flat_nodes)
    verify_onnx(onnx_path, out_path)


def write_btre(
    out_path: str,
    n_features: int,
    base_value: float,
    tree_offsets: list[int],
    flat_nodes: list[tuple],
) -> None:
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sHHHHf", b"BTRE", 1, n_features, len(tree_offsets), 0, base_value))
        for off in tree_offsets:
            f.write(struct.pack("<I", off))
        f.write(struct.pack("<I", len(flat_nodes)))
        for fid, flags, tc, fc, val in flat_nodes:
            f.write(struct.pack("<bBHHf", fid, flags, tc, fc, val))
    size_bytes = len(flat_nodes) * 10 + 20 + len(tree_offsets) * 4
    print(f"Exported {len(tree_offsets)} trees, {len(flat_nodes)} nodes, {n_features} features -> {out_path} ({size_bytes} bytes)")


def eval_btre(data: bytes, features: list[float]) -> float:
    magic, version, n_features, n_trees, _, base_value = struct.unpack_from("<4sHHHHf", data, 0)
    assert magic == b"BTRE" and version == 1 and len(features) == n_features
    pos = 16
    offsets = struct.unpack_from(f"<{n_trees}I", data, pos)
    pos += 4 * n_trees
    (n_nodes,) = struct.unpack_from("<I", data, pos)
    pos += 4
    nodes_start = pos

    score = base_value
    for t in range(n_trees):
        base_idx = offsets[t]
        rel = 0
        while True:
            off = nodes_start + (base_idx + rel) * 10
            fid, flags, tc, fc, val = struct.unpack_from("<bBHHf", data, off)
            if fid == -1:
                score += val
                break
            fv = features[fid]
            if math.isnan(fv):
                rel = tc if (flags & 1) else fc
            elif fv <= val:
                rel = tc
            else:
                rel = fc
    return 1.0 / (1.0 + math.exp(-score))


def verify_joblib(clf, btre_path: str) -> None:
    with open(btre_path, "rb") as f:
        data = f.read()
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 30, size=(200, clf.n_features_in_)).astype(np.float32)
    sk_probs = clf.predict_proba(X)[:, 1]
    btre_probs = [eval_btre(data, row.tolist()) for row in X]
    max_diff = max(abs(float(a) - float(b)) for a, b in zip(sk_probs, btre_probs))
    print(f"Verification vs scikit-learn on 200 random vectors: max_abs_diff = {max_diff:.2e}")
    assert max_diff < 1e-5, f"Mismatch too large: {max_diff}"


def verify_onnx(onnx_path: str, btre_path: str) -> None:
    import onnxruntime as ort
    with open(btre_path, "rb") as f:
        data = f.read()
    sess = ort.InferenceSession(onnx_path)
    n_feat = sess.get_inputs()[0].shape[1]
    rng = np.random.default_rng(42)
    X = rng.uniform(0, 30, size=(100, n_feat)).astype(np.float32)
    ort_out = sess.run(None, {sess.get_inputs()[0].name: X})[1]
    max_diff = 0.0
    for row, o in zip(X, ort_out):
        btre_p = eval_btre(data, row.tolist())
        max_diff = max(max_diff, abs(btre_p - o[1]))
    print(f"Verification vs ONNX Runtime on 100 random vectors: max_abs_diff = {max_diff:.2e}")
    assert max_diff < 1e-5, f"Mismatch too large: {max_diff}"


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <model.joblib|model.onnx> <output.bin>")
        sys.exit(1)
    src, dst = sys.argv[1], sys.argv[2]
    if src.endswith(".joblib"):
        export_joblib_to_btre(src, dst)
    else:
        export_onnx_to_btre(src, dst)
