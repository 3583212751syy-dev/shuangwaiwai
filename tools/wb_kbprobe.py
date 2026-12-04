# -*- coding: utf-8 -*-
"""键盘焦点诊断：验证 ^l / F6 / UIA SetFocus 哪个能真正落到 Edge 地址栏。"""
import ctypes
import ctypes.wintypes as wt
import sys
import time

import uiautomation as auto

PID = 6172
user32 = ctypes.windll.user32
EnumWindowsProc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)


def find():
    r = []

    def cb(h, _):
        if not user32.IsWindowVisible(h):
            return True
        p = wt.DWORD()
        user32.GetWindowThreadProcessId(h, ctypes.byref(p))
        if p.value != PID:
            return True
        n = user32.GetWindowTextLengthW(h)
        if n < 1:
            return True
        b = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(h, b, n + 1)
        if "MercadoLibre" in b.value:
            r.append((h, b.value))
        return True

    user32.EnumWindows(EnumWindowsProc(cb), 0)
    return r


def fi():
    try:
        f = auto.GetFocusedControl()
        return f, f"{f.ControlTypeName} | {(f.Name or '')[:70]!r} | aid={f.AutomationId}"
    except Exception as e:
        return None, "ERR " + str(e)[:80]


wins = find()
print("WINS", [(hex(h), t[:80]) for h, t in wins], flush=True)
h, t = wins[0]
user32.ShowWindow(h, 9)
print("FGSET", user32.SetForegroundWindow(h), "FGNOW", hex(user32.GetForegroundWindow()), flush=True)
time.sleep(1.0)
print("F0", fi()[1], flush=True)

win = auto.ControlFromHandle(h)
print("WINCTRL", win.ControlTypeName, (win.Name or "")[:60], flush=True)
bar = win.EditControl(Name="地址和搜索栏", searchDepth=12)
print("BAR_EXISTS", bar.Exists(2.0), flush=True)

for key in ["^l", "{F6}"]:
    auto.SendKeys(key)
    time.sleep(0.25)
    print("AFTER", key, fi()[1], flush=True)

if bar.Exists(1.0):
    print("SETFOCUS_BAR", bar.SetFocus(), flush=True)
    time.sleep(0.4)
    print("AFTER_SETFOCUS", fi()[1], flush=True)
