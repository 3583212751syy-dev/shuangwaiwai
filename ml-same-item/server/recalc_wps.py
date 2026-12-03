#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""recalc_wps.py — 用 WPS(ET) 后台重算公式并保存，把计算值烤进文件。

背景（2026-12-03 用户反馈"公式没有数据"）：openpyxl 写的公式只有公式字符串、
没有缓存值；Excel/WPS 打开会自动重算，但**腾讯文档在线预览只显示缓存值、
不算公式** → 预览里公式列全空，用户没法判断合格与否。

解法：build_profit_sheet 生成后调用本脚本：
    python server/recalc_wps.py <xlsx路径>
WPS 后台打开 → 全表重算 → 保存。公式保留，缓存值写入，预览可见。
"""
from __future__ import annotations

import os
import sys


def recalc(path: str) -> dict:
    import win32com.client
    import pythoncom
    pythoncom.CoInitialize()
    et = win32com.client.DispatchEx("Ket.Application")
    et.Visible = False
    et.DisplayAlerts = False
    try:
        wb = et.Workbooks.Open(os.path.abspath(path))
        wb.Worksheets(1).UsedRange.Calculate() if False else None
        et.CalculateFullRebuild()
        imgs_before = wb.Worksheets(1).Shapes.Count
        wb.Save()
        imgs_after = wb.Worksheets(1).Shapes.Count
        wb.Close(False)
        return {"ok": True, "shapes": imgs_after,
                "shapes_kept": imgs_before == imgs_after}
    finally:
        et.Quit()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python recalc_wps.py <xlsx>")
        sys.exit(1)
    import json
    print(json.dumps(recalc(sys.argv[1]), ensure_ascii=False))
