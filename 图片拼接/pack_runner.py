#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""拖拽拼接的幕后执行器：接收 模式(token) + 输出路径 + 图片路径，调用 image_pack.py。
模式: v=纵向长图  g=网格  m=瀑布流
"""
import sys
import os
import subprocess
from PIL import Image

PY = r'C:\Users\Administrator\.workbuddy\binaries\python\envs\default\Scripts\python.exe'
IMGPACK = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'image_pack.py')


def main():
    if len(sys.argv) < 4:
        print('用法: pack_runner.py <v|g|m> <out.png> <图片1> [图片2 ...]')
        sys.exit(1)
    mode, out = sys.argv[1], sys.argv[2]
    imgs = sys.argv[3:]

    if mode == 'v':
        # 纵向长图：统一到所有图的最大宽度，避免小图被放大模糊
        files = [p for p in imgs if os.path.isfile(p)]
        if files and all(os.path.isfile(p) for p in imgs):
            maxw = max(Image.open(p).size[0] for p in files)
            cmd = [PY, IMGPACK] + imgs + [
                '--mode', 'strip', '--strip', 'vertical',
                '--unit', str(maxw), '--gap', '0', '-o', out]
        else:
            cmd = [PY, IMGPACK] + imgs + [
                '--mode', 'strip', '--strip', 'vertical',
                '--gap', '0', '-o', out]
    elif mode == 'g':
        cmd = [PY, IMGPACK] + imgs + [
            '--mode', 'grid', '--cols', '3', '--gap', '0', '-o', out]
    else:  # m
        cmd = [PY, IMGPACK] + imgs + [
            '--mode', 'masonry', '--max-width', '1600', '--gap', '0', '-o', out]

    print('执行:', ' '.join(cmd[:6]), '... 共', len(imgs), '张')
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print('出错:\n' + r.stderr)
        sys.exit(r.returncode)


if __name__ == '__main__':
    main()
