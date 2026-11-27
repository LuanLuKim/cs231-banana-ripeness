"""Chạy tiền xử lý từ dòng lệnh.

    python scripts/preprocess.py --bananaid /kaggle/input/bananaid --bananaimagebd /kaggle/input/bananaimagebd         --github /kaggle/input/bananaripeness-github --output-dir /kaggle/working/banana_preprocessed

Các tham số khác (ngưỡng, cách chia, mask...) lấy giá trị mặc định trong ``src/config.py``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # thư mục gốc repo -> import src.*
if hasattr(sys.stdout, "reconfigure"):          # console Windows (cp1252) không in được tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.config import load_config  # noqa: E402
from src.preprocessing import run_preprocessing  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Tiền xử lý dữ liệu độ chín chuối")
    ap.add_argument("--bananaid", required=True, help="thư mục dataset BananaID")
    ap.add_argument("--bananaimagebd", required=True, help="thư mục dataset BananaImageBD")
    ap.add_argument("--github", required=True, help="thư mục dataset BananaRipeness_GitHub")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--num-workers", type=int)
    a = ap.parse_args()
    dataset_dirs = {"BananaID": a.bananaid, "BananaImageBD": a.bananaimagebd, "BananaRipeness_GitHub": a.github}
    cfg = load_config(dataset_dirs=dataset_dirs, output_dir=a.output_dir, num_workers=a.num_workers)
    res = run_preprocessing(cfg)
    return 1 if res.warnings else 0


if __name__ == "__main__":
    raise SystemExit(main())
