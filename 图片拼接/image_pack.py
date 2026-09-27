#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
image_pack.py — 多张图片尽量紧密排列成一张图

用法示例:
  # 把某个文件夹下所有图片拼成紧密瀑布流 (默认 masonry, 列间无缝)
  python image_pack.py "文件夹路径" -o out.png

  # 指定列数 / 间距 / 背景色
  python image_pack.py a.png b.png c.png --mode masonry --cols 3 --gap 4 --bg white -o out.png

  # 零空隙纵向拼接 (强制统一宽度, 适合长图/截图流)
  python image_pack.py "文件夹" --mode strip --strip vertical --unit 800 -o long.png

  # 规整网格 + 每张图下方标注文件名
  python image_pack.py "文件夹" --mode grid --cols 4 --label -o grid.png

参数:
  sources            图片路径 / 文件夹 / 通配符(*.png 等)，可多个
  -o, --out         输出文件路径 (默认 packed.png)
  --mode            masonry | grid | strip  (默认 masonry)
  --cols            网格/瀑布流的列数；auto=按数量接近方形(默认 auto)
  --gap             图片间距像素 (默认 0 = 最紧密)
  --bg              背景色 white/black/#RRGGBB (默认 white)
  --max-width       masonry 画布最大宽度 (默认 1600)
  --strip           vertical | horizontal (strip 模式专用)
  --unit            strip 模式统一边尺寸 (默认取图片均值)
  --label           在每张图下方标注文件名
  --border          每张图描边像素 (默认 0)
  --recursive       文件夹递归搜索子目录
"""

import os
import sys
import math
import glob
import argparse
from PIL import Image, ImageDraw, ImageFont


def resolve_inputs(sources, recursive=False):
    exts = ('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.gif', '.tif', '.tiff')
    paths = []
    for s in sources:
        if os.path.isdir(s):
            if recursive:
                for dp, _dn, fns in os.walk(s):
                    for n in sorted(fns):
                        if n.lower().endswith(exts):
                            paths.append(os.path.join(dp, n))
            else:
                for n in sorted(os.listdir(s)):
                    if n.lower().endswith(exts):
                        paths.append(os.path.join(s, n))
        elif any(c in s for c in '*?['):
            paths.extend(sorted(glob.glob(s)))
        else:
            paths.append(s)
    seen, out = set(), []
    for p in paths:
        ap = os.path.abspath(p)
        if ap not in seen and os.path.exists(p):
            seen.add(ap)
            out.append(p)
    return out


def open_img(p):
    im = Image.open(p)
    if im.mode in ('RGBA', 'P', 'LA'):
        return im.convert('RGBA')
    return im.convert('RGB')


def thumb(im, w=None, h=None):
    iw, ih = im.size
    if w and h:
        scale = min(w / iw, h / ih)
    elif w:
        scale = w / iw
    elif h:
        scale = h / ih
    else:
        return im
    return im.resize((max(1, round(iw * scale)), max(1, round(ih * scale))), Image.LANCZOS)


def parse_bg(bg):
    if bg.startswith('#'):
        return bg
    return {'white': '#FFFFFF', 'black': '#000000', 'gray': '#888888'}.get(bg.lower(), '#FFFFFF')


def get_font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


# positions 元素: (im, x, y, w, h, name, border)  —— h 为纯图片高度, label 区域单独算
def pack_masonry(imgs, names, cols, gap, max_width, label_h, border):
    n = len(imgs)
    if cols in (None, 0, 'auto'):
        cols = max(1, round(math.sqrt(n)))
    col_w = max(1, int(round((max_width - (cols - 1) * gap) / cols)))
    thumbs = [thumb(im, w=col_w) for im in imgs]
    col_h = [0] * cols
    positions = []
    for im, t, nm in zip(imgs, thumbs, names):
        c = col_h.index(min(col_h))
        w, h = t.size
        x = c * (col_w + gap)
        y = col_h[c]
        positions.append((t, x, y, w, h, nm, border))
        col_h[c] += h + gap + label_h
    canvas_w = cols * col_w + (cols - 1) * gap
    canvas_h = max(col_h) - gap  # 去掉末尾多余 gap, 保留 label
    return positions, canvas_w, canvas_h


def pack_grid(imgs, names, cols, gap, label_h, border):
    n = len(imgs)
    if cols in (None, 0, 'auto'):
        cols = max(1, round(math.sqrt(n)))
    col_w = 400
    thumbs = [thumb(im, w=col_w) for im in imgs]
    rows = math.ceil(n / cols)
    row_heights = []
    idx = 0
    for r in range(rows):
        rh = 0
        for c in range(cols):
            if idx >= n:
                break
            rh = max(rh, thumbs[idx].size[1])
            idx += 1
        row_heights.append(rh)
    canvas_w = cols * col_w + (cols - 1) * gap
    canvas_h = sum(row_heights) + (rows - 1) * gap + rows * label_h
    positions = []
    idx = 0
    y = 0
    for r in range(rows):
        x = 0
        for c in range(cols):
            if idx >= n:
                break
            t = thumbs[idx]
            w, h = t.size
            px = x + (col_w - w) // 2
            py = y + (row_heights[r] - h) // 2
            positions.append((t, px, py, w, h, names[idx], border))
            x += col_w + gap
            idx += 1
        y += row_heights[r] + gap + label_h
    return positions, canvas_w, canvas_h


def pack_strip(imgs, names, direction, unit, gap, label_h, border):
    if direction == 'horizontal':
        H = int(unit) if unit else max(1, round(sum(im.size[1] for im in imgs) / len(imgs)))
        thumbs = [thumb(im, h=H) for im in imgs]
        canvas_h = H + label_h
        positions = []
        x = 0
        for t, nm in zip(thumbs, names):
            positions.append((t, x, 0, t.size[0], t.size[1], nm, border))
            x += t.size[0] + gap
        return positions, x - gap, canvas_h
    else:
        W = int(unit) if unit else max(1, round(sum(im.size[0] for im in imgs) / len(imgs)))
        thumbs = [thumb(im, w=W) for im in imgs]
        canvas_w = W
        positions = []
        y = 0
        for t, nm in zip(thumbs, names):
            positions.append((t, 0, y, t.size[0], t.size[1], nm, border))
            y += t.size[1] + gap + label_h
        return positions, canvas_w, y - gap


def render(images, positions, canvas_w, canvas_h, bg, label_h):
    canvas = Image.new('RGB', (int(round(canvas_w)), int(round(canvas_h))), bg)
    for im, x, y, w, h, name, border in positions:
        x, y = int(round(x)), int(round(y))
        if im.mode == 'RGBA':
            canvas.paste(im, (x, y))
        else:
            canvas.paste(im, (x, y))
        if border and border > 0:
            ImageDraw.Draw(canvas).rectangle(
                [x, y, x + w - 1, y + h - 1], outline='#CCCCCC', width=border)
        if label_h and name:
            d = ImageDraw.Draw(canvas)
            d.rectangle([x, y + h, x + w, y + h + label_h], fill=bg)
            f = get_font(max(11, label_h - 6))
            try:
                bbox = d.textbbox((0, 0), name, font=f)
                tw = bbox[2] - bbox[0]
            except Exception:
                tw = len(name) * (label_h - 6)
            tx = x + max(2, (w - tw) // 2)
            d.text((tx, y + h + 3), name, fill='#333333', font=f)
    return canvas


def build(imgs, names, mode='masonry', cols='auto', gap=0, max_width=1600,
          strip_dir='vertical', unit=None, label=False, border=0, bg='white'):
    """统一入口：返回拼好的 PIL.Image（CLI 与 Web 共用）"""
    label_h = 18 if label else 0
    bgc = parse_bg(bg)
    cols_v = cols if cols == 'auto' else int(cols)
    if mode == 'masonry':
        positions, cw, ch = pack_masonry(imgs, names, cols_v, gap, max_width, label_h, border)
    elif mode == 'grid':
        positions, cw, ch = pack_grid(imgs, names, cols_v, gap, label_h, border)
    else:
        positions, cw, ch = pack_strip(imgs, names, strip_dir, unit, gap, label_h, border)
    return render(imgs, positions, cw, ch, bgc, label_h)


def main():
    ap = argparse.ArgumentParser(description='多图紧密拼接工具')
    ap.add_argument('sources', nargs='+', help='图片/文件夹/通配符')
    ap.add_argument('-o', '--out', default='packed.png')
    ap.add_argument('--mode', default='masonry', choices=['masonry', 'grid', 'strip'])
    ap.add_argument('--cols', default='auto')
    ap.add_argument('--gap', type=int, default=0)
    ap.add_argument('--bg', default='white')
    ap.add_argument('--max-width', type=int, default=1600)
    ap.add_argument('--strip', dest='strip_dir', default='vertical', choices=['vertical', 'horizontal'])
    ap.add_argument('--unit', type=int, default=None)
    ap.add_argument('--label', action='store_true')
    ap.add_argument('--border', type=int, default=0)
    ap.add_argument('--recursive', action='store_true')
    args = ap.parse_args()

    paths = resolve_inputs(args.sources, recursive=args.recursive)
    if not paths:
        print('未找到任何图片，退出。')
        sys.exit(1)
    imgs = [open_img(p) for p in paths]
    names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    label_h = 18 if args.label else 0
    bg = parse_bg(args.bg)
    cols = args.cols if args.cols == 'auto' else int(args.cols)

    canvas = build(imgs, names, mode=args.mode, cols=cols, gap=args.gap,
                   max_width=args.max_width, strip_dir=args.strip_dir,
                   unit=args.unit, label=args.label, border=args.border, bg=bg)
    out = args.out
    ext = os.path.splitext(out)[1].lower()
    if ext not in ('.png', '.jpg', '.jpeg', '.webp', '.bmp'):
        out = out + '.png'
    canvas.save(out)
    print('已生成: %s  (%dx%dpx, 共%d张图, 模式=%s)' % (out, canvas.size[0], canvas.size[1], len(imgs), args.mode))


if __name__ == '__main__':
    main()
