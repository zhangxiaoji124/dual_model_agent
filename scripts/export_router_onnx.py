#!/usr/bin/env python3
"""
將 sklearn LogisticRegression 路由分類器匯出為 ONNX（批次 9）。

用法（專案根目錄）：
  pip install skl2onnx onnx onnxruntime
  python scripts/export_router_onnx.py --out ./data/router_cloud_logreg.onnx

之後於 .env 設定：
  ROUTER_ONNX_PATH=./data/router_cloud_logreg.onnx
  ROUTER_MODE=onnx
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)

    parser = argparse.ArgumentParser(description="Export dual-model router LogReg to ONNX")
    parser.add_argument("--out", default=os.path.join(root, "data", "router_cloud_logreg.onnx"), help="輸出 .onnx 路徑")
    parser.add_argument("--cloud-threshold", type=float, default=4.2, help="與 DualModelRouter 門檻對齊（訓練標籤用）")
    args = parser.parse_args()

    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError:
        print("請先安裝：pip install skl2onnx onnx", file=sys.stderr)
        return 1

    from core.router_ml import train_router_classifier

    clf = train_router_classifier(args.cloud_threshold)
    n_features = len(clf.coef_[0]) if hasattr(clf, "coef_") and clf.coef_ is not None else 8
    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    onnx_model = convert_sklearn(
        clf,
        initial_types=initial_type,
        options={id(clf): {"zipmap": False}},
    )

    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"已寫入：{out_path}（特徵維度={n_features}，cloud_threshold={args.cloud_threshold}）")
    print("請在 .env 設定 ROUTER_ONNX_PATH 與 ROUTER_MODE=onnx（或 hybrid_onnx）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
