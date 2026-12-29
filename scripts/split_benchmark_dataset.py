"""Split the combined 410-run benchmark dataset into separate Article 1 (text-only)
and Article 2 (multimodal) JSONL.GZ files while preserving the original archive.

Outputs:
  - dataset_new/som_navigation_benchmark_text_250.jsonl.gz
      24 text SOMs + 1 heuristic baseline x 5 runs x 2 domains = 250 runs
  - dataset_new/som_navigation_benchmark_multimodal_170.jsonl.gz
      16 multimodal SOMs + 1 heuristic baseline x 5 runs x 2 domains = 170 runs
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset_new"
SRC_PATH = DATA_DIR / "som_navigation_benchmark_410.jsonl.gz"
TEXT_OUT = DATA_DIR / "som_navigation_benchmark_text_250.jsonl.gz"
MM_OUT = DATA_DIR / "som_navigation_benchmark_multimodal_170.jsonl.gz"


def record_mode(rec: dict) -> str:
    mode = rec.get("mode")
    if mode in ("text", "multimodal", "heuristic"):
        return mode
    m = rec.get("metrics", {})
    if m.get("model") == "heuristic":
        return "heuristic"
    return "multimodal" if bool(m.get("vision", False)) else "text"


def split_dataset(
    src: Path = SRC_PATH,
    text_out: Path = TEXT_OUT,
    mm_out: Path = MM_OUT,
) -> None:
    text_counts: Counter[tuple[str, str]] = Counter()
    mm_counts: Counter[tuple[str, str]] = Counter()
    text_cfgs: set[tuple[str, str]] = set()
    mm_cfgs: set[tuple[str, str]] = set()
    total_src = 0

    with (
        gzip.open(src, "rt", encoding="utf-8") as fin,
        gzip.open(text_out, "wt", encoding="utf-8", compresslevel=6) as ftxt,
        gzip.open(mm_out, "wt", encoding="utf-8", compresslevel=6) as fmm,
    ):
        for line in fin:
            if not line.strip():
                continue
            total_src += 1
            rec = json.loads(line)
            dom = rec["domain"]
            cfg = rec["config"]
            mode = record_mode(rec)

            if mode in ("text", "heuristic"):
                ftxt.write(line if line.endswith("\n") else line + "\n")
                text_counts[(dom, mode)] += 1
                text_cfgs.add((dom, cfg))
            if mode in ("multimodal", "heuristic"):
                fmm.write(line if line.endswith("\n") else line + "\n")
                mm_counts[(dom, mode)] += 1
                mm_cfgs.add((dom, cfg))

    n_text = sum(text_counts.values())
    n_mm = sum(mm_counts.values())
    assert total_src == 410, f"Expected 410 source runs, got {total_src}"
    assert n_text == 250, f"Expected 250 text+heuristic runs, got {n_text}"
    assert n_mm == 170, f"Expected 170 multimodal+heuristic runs, got {n_mm}"

    print(f"Source: {src.name} ({total_src} runs, {src.stat().st_size:,} bytes)")
    print(
        f"Article 1 (text): {text_out.name} ({n_text} runs, "
        f"{len(text_cfgs)} domain-configs, {text_out.stat().st_size:,} bytes)"
    )
    for (dom, mode), cnt in sorted(text_counts.items()):
        print(f"  {dom:6s} / {mode:10s}: {cnt}")
    print(
        f"Article 2 (multimodal): {mm_out.name} ({n_mm} runs, "
        f"{len(mm_cfgs)} domain-configs, {mm_out.stat().st_size:,} bytes)"
    )
    for (dom, mode), cnt in sorted(mm_counts.items()):
        print(f"  {dom:6s} / {mode:10s}: {cnt}")


if __name__ == "__main__":
    split_dataset()
