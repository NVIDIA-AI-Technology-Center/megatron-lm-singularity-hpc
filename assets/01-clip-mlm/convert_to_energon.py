#!/usr/bin/env python3
"""
Convert ROCO and Flickr30k datasets to energon WebDataset format.

Output structure per dataset:
  <dataset_dir>/
    shard-000000.tar
    shard-000001.tar
    ...
    .nv-meta/
      dataset.yaml

Each tar shard contains pairs:
  <key>.jpg
  <key>.txt   (caption)

Usage:
  python3 convert_to_energon.py --scratch /path/to/scratch --datasets all
"""

import argparse
import ast
import csv
import glob
import io
import os
import tarfile
import zipfile
from pathlib import Path

SAMPLES_PER_SHARD = 1000


def write_shard(shard_path, samples):
    """Write a list of (key, image_bytes, caption) to a tar shard."""
    with tarfile.open(shard_path, "w") as tar:
        for key, img_bytes, caption in samples:
            # image
            img_info = tarfile.TarInfo(name=f"{key}.jpg")
            img_info.size = len(img_bytes)
            tar.addfile(img_info, io.BytesIO(img_bytes))
            # caption
            cap_bytes = caption.encode("utf-8")
            cap_info = tarfile.TarInfo(name=f"{key}.txt")
            cap_info.size = len(cap_bytes)
            tar.addfile(cap_info, io.BytesIO(cap_bytes))


def write_energon_meta(out_dir, shard_counts, sample_type="CaptioningSample"):
    """Write the three metadata files required by energon v7+:
      .nv-meta/dataset.yaml  — sample type and field mapping
      .nv-meta/.info.json    — shard names → sample count
      .nv-meta/split.yaml    — which shards belong to which split
    """
    import json

    meta_dir = out_dir / ".nv-meta"
    meta_dir.mkdir(exist_ok=True)

    # 1. dataset.yaml — energon v7 format: sample_type as a nested key
    # (top-level __module__/__class__ is deprecated in v7; use sample_type: block instead)
    dataset_yaml = meta_dir / "dataset.yaml"
    dataset_yaml.write_text(
        f"""# energon WebDataset metadata (v7 format)
sample_type:
  __module__: megatron.energon
  __class__: {sample_type}
field_map:
  image: jpg
  caption: txt
"""
    )
    print(f"  Written {dataset_yaml}")

    # 2. .info.json — shard counts (required by energon v7 get_dataset_type check)
    info_json = meta_dir / ".info.json"
    info_json.write_text(json.dumps({"shard_counts": shard_counts}, indent=2))
    print(f"  Written {info_json}")

    # 3. split.yaml — all shards in the 'train' split
    split_yaml = meta_dir / "split.yaml"
    shard_list = list(shard_counts.keys())
    lines = ["split_parts:", "  train:"]
    for s in shard_list:
        lines.append(f"    - {s}")
    split_yaml.write_text("\n".join(lines) + "\n")
    print(f"  Written {split_yaml}")


def convert_roco(roco_hf_dir, out_dir, splits=("train",)):
    """
    Load ROCO from HuggingFace parquet files via the datasets library.
    Each example has: image (PIL.Image), image_id (str), caption (str).
    The datasets library handles parquet+image decoding automatically.
    """
    from datasets import load_dataset
    import PIL.Image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Converting ROCO ({splits}) -> {out_dir} ===")

    total = 0
    shard_idx = 0
    buffer = []
    shard_counts = {}  # shard filename -> number of samples

    try:
        for split in splits:
            pattern = str(roco_hf_dir / "data" / f"{split}-*.parquet")
            parquet_files = sorted(glob.glob(pattern))
            if not parquet_files:
                print(f"  WARNING: no parquet files found for split={split} at {pattern}")
                continue
            print(f"  split={split}: {len(parquet_files)} parquet files")

            ds = load_dataset(
                "parquet",
                data_files={"split": parquet_files},
                split="split",
            )
            n = len(ds)
            print(f"  {n} examples loaded")

            for i, example in enumerate(ds):
                img_pil = example["image"]  # PIL.Image decoded by datasets
                caption = str(example["caption"]).strip()

                # encode as JPEG bytes
                try:
                    buf = io.BytesIO()
                    img_pil.convert("RGB").save(buf, format="JPEG", quality=90)
                    img_bytes = buf.getvalue()
                except Exception as e:
                    print(f"    WARNING: image encode error at {split}:{i}: {e}")
                    continue

                key = f"{split}_{total:07d}"
                buffer.append((key, img_bytes, caption))

                if len(buffer) >= SAMPLES_PER_SHARD:
                    shard_name = f"shard-{shard_idx:06d}.tar"
                    write_shard(str(out_dir / shard_name), buffer)
                    shard_counts[shard_name] = len(buffer)
                    print(f"  Written shard {shard_idx} ({len(buffer)} samples)")
                    shard_idx += 1
                    total += len(buffer)
                    buffer = []

                if i % 5000 == 0 and i > 0:
                    print(f"    {i}/{n} processed...")
    finally:
        # Always flush remainder and write metadata, even if a split fails mid-way
        if buffer:
            shard_name = f"shard-{shard_idx:06d}.tar"
            write_shard(str(out_dir / shard_name), buffer)
            shard_counts[shard_name] = len(buffer)
            print(f"  Written shard {shard_idx} ({len(buffer)} samples, final)")
            total += len(buffer)

    if shard_counts:
        write_energon_meta(out_dir, shard_counts)
        print(f"  ROCO done: {total} samples in {len(shard_counts)} shards")
    else:
        print("  WARNING: no shards written for ROCO")
    return total


def convert_flickr30k(flickr_dir, out_dir, split="train"):
    """
    Load Flickr30k from zip (images) + CSV (captions).
    CSV columns: raw (list of 5 captions), sentids, split, filename, img_id
    We use the first caption for each image.
    """
    flickr_dir = Path(flickr_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Converting Flickr30k (split={split}) -> {out_dir} ===")

    csv_path = flickr_dir / "flickr_annotations_30k.csv"
    zip_path = flickr_dir / "flickr30k-images.zip"

    # read CSV and filter by split
    rows = []
    with open(csv_path) as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            if row["split"] == split or split == "all":
                rows.append(row)
    print(f"  {len(rows)} examples for split={split}")

    shard_idx = 0
    total = 0
    buffer = []
    skipped = 0
    shard_counts = {}  # shard filename -> number of samples

    with zipfile.ZipFile(str(zip_path), "r") as zf:
        # build index of all files in zip
        zip_names = set(zf.namelist())

        for i, row in enumerate(rows):
            filename = row["filename"]  # e.g. "1000092795.jpg"
            # try different path prefixes
            found = None
            for candidate in [filename, f"flickr30k-images/{filename}", f"images/{filename}"]:
                if candidate in zip_names:
                    found = candidate
                    break

            if found is None:
                skipped += 1
                if skipped <= 5:
                    print(f"  WARNING: {filename} not in zip, skipping")
                continue

            img_bytes = zf.read(found)

            # parse caption list, take the first one
            captions = ast.literal_eval(row["raw"])
            caption = captions[0].strip()

            key = f"{split}_{i:07d}"
            buffer.append((key, img_bytes, caption))

            if len(buffer) >= SAMPLES_PER_SHARD:
                shard_name = f"shard-{shard_idx:06d}.tar"
                write_shard(str(out_dir / shard_name), buffer)
                shard_counts[shard_name] = len(buffer)
                print(f"  Written shard {shard_idx} ({len(buffer)} samples)")
                shard_idx += 1
                total += len(buffer)
                buffer = []

            if i % 5000 == 0 and i > 0:
                print(f"    {i}/{len(rows)} processed...")

    if buffer:
        shard_name = f"shard-{shard_idx:06d}.tar"
        write_shard(str(out_dir / shard_name), buffer)
        shard_counts[shard_name] = len(buffer)
        print(f"  Written shard {shard_idx} ({len(buffer)} samples, final)")
        total += len(buffer)

    if skipped:
        print(f"  WARNING: {skipped} images not found in zip")
    write_energon_meta(out_dir, shard_counts)
    print(f"  Flickr30k done: {total} samples in {len(shard_counts)} shards")
    return total


def index_energon_dataset(dataset_path, workers=8):
    """Build energon tar indexes (.tar.idx) and SQLite sample index.

    Energon v7 requires per-shard .tar.idx files (byte offsets for random access)
    plus a .nv-meta/index.sqlite database. Call this after writing all shards.

    Args:
        dataset_path: Path to the dataset directory (contains *.tar and .nv-meta/).
        workers: Parallel workers for tar indexing.
    """
    from megatron.energon.flavors.webdataset.prepare import WebdatasetPreparator

    dataset_path = Path(dataset_path)
    shards = sorted(f for f in os.listdir(dataset_path) if f.endswith(".tar"))
    if not shards:
        print(f"  WARNING: no shards found at {dataset_path}")
        return

    print(f"\n  Indexing {len(shards)} shards (building .tar.idx + SQLite index)...")
    WebdatasetPreparator.prepare_dataset(
        dataset_path,
        shards,
        split_parts_ratio=[("train", 1.0)],  # all shards go to 'train' split
        workers=workers,
    )
    print(f"  Indexing done.")


def main():
    parser = argparse.ArgumentParser(description="Convert ROCO and Flickr30k to energon WebDataset")
    parser.add_argument("--scratch", required=True, help="Path to your scratch directory, e.g. /leonardo_scratch/large/userexternal/<username>")
    parser.add_argument("--datasets", nargs="+", choices=["roco", "flickr30k", "all"], default=["all"])
    parser.add_argument("--index-only", action="store_true", help="Only run energon indexing (skip conversion)")
    args = parser.parse_args()

    scratch = args.scratch
    datasets_root = f"{scratch}/clip_datasets"
    do_all = "all" in args.datasets

    if do_all or "roco" in args.datasets:
        if not args.index_only:
            convert_roco(
                roco_hf_dir=Path(f"{datasets_root}/roco_hf"),
                out_dir=Path(f"{datasets_root}/roco_energon"),
            )
        index_energon_dataset(f"{datasets_root}/roco_energon")

    if do_all or "flickr30k" in args.datasets:
        if not args.index_only:
            convert_flickr30k(
                flickr_dir=Path(f"{datasets_root}/flickr30k_hf"),
                out_dir=Path(f"{datasets_root}/flickr30k_energon"),
                split="train",
            )
        index_energon_dataset(f"{datasets_root}/flickr30k_energon")

    print("\n=== All conversions done ===")


if __name__ == "__main__":
    main()
