#!/usr/bin/env python3
"""把 public/chars/*.livliv 里的贴图等比缩小，用来减小首屏下载体积。

.livliv 就是一个 zip：model.json 里的 layers 用画布坐标给出目标矩形 (x, y, w, h)，
贴图只是被采样到这块矩形上，所以只缩位图、不改 model.json 的 w/h，画面尺寸不变，
只是采样精度降低。桌面上立绘是 224x336 CSS px（dpr 2 时 448x672 设备像素），
1024x1536 的画布缩到 0.5 仍然够用。

用法：
    python tools/optimize_chars.py --scale 0.5 --quality 90            # 原地覆盖
    python tools/optimize_chars.py --scale 0.5 --quality 90 --dry-run  # 只看体积变化
"""
from __future__ import annotations

import argparse
import io
import os
import zipfile

from PIL import Image

CHARS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "front", "public", "chars")
# 小图（表情、眉毛、嘴型帧）本身就不大，缩了收益低还容易糊，跳过
MIN_PIXELS = 400 * 400


def optimize(path: str, scale: float, quality: int, dry_run: bool) -> tuple[int, int]:
    with zipfile.ZipFile(path) as zin:
        infos = zin.infolist()
        blobs = {i.filename: zin.read(i.filename) for i in infos}

    new_blobs: dict[str, bytes] = {}
    changed = 0
    for name, data in blobs.items():
        if not name.startswith("textures/") or not name.endswith(".webp"):
            new_blobs[name] = data
            continue
        im = Image.open(io.BytesIO(data))
        if im.width * im.height < MIN_PIXELS:
            new_blobs[name] = data
            continue
        im = im.convert("RGBA")
        size = (max(1, round(im.width * scale)), max(1, round(im.height * scale)))
        small = im.resize(size, Image.LANCZOS)
        buf = io.BytesIO()
        small.save(buf, "WEBP", quality=quality, method=6, alpha_quality=95)
        out = buf.getvalue()
        if len(out) < len(data):
            new_blobs[name] = out
            changed += 1
        else:
            new_blobs[name] = data

    before = os.path.getsize(path)
    if dry_run:
        after = sum(len(v) for v in new_blobs.values())
        print(f"{os.path.basename(path)}: {before/1024:.0f} KB -> {after/1024:.0f} KB（{changed} 张贴图重压）")
        return before, after

    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zout:
        for info in infos:
            zout.writestr(info.filename, new_blobs[info.filename])
    os.replace(tmp, path)
    after = os.path.getsize(path)
    print(f"{os.path.basename(path)}: {before/1024:.0f} KB -> {after/1024:.0f} KB（{changed} 张贴图重压）")
    return before, after


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    total_before = total_after = 0
    for fn in sorted(os.listdir(CHARS_DIR)):
        if not fn.endswith(".livliv"):
            continue
        b, a = optimize(os.path.join(CHARS_DIR, fn), args.scale, args.quality, args.dry_run)
        total_before += b
        total_after += a
    print(f"合计: {total_before/1024:.0f} KB -> {total_after/1024:.0f} KB")


if __name__ == "__main__":
    main()
