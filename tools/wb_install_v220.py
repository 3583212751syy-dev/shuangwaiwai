# -*- coding: utf-8 -*-
"""WorkBuddy 排重插件 v2.2.0 真机安装：动态找窗口 + UIA 控件树/焦点链（不按坐标）。
用法:
  python wb_install_v220.py probe   # 置前窗口、打开扩展页、只读探测
  python wb_install_v220.py install # 开启开发者模式 + 加载解压扩展
"""
import ctypes
import ctypes.wintypes as wt
import sys
import time

import uiautomation as auto

PID = 6172
PATH = r"D:\GPT\2026-11-21\new-chat-2\work\git-handoff\projects\product-image-compare\edge-extension"
user32 = ctypes.windll.user32
EnumWindowsProc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)


def find_windows():
    found = []

    def cb(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        pid = wt.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value != PID:
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        if "用户配置 1" in buf.value and any(k in buf.value for k in ("MercadoLibre", "历史记录", "扩展")):
            found.append((hwnd, buf.value))
        return True

    user32.EnumWindows(EnumWindowsProc(cb), 0)
    return found


def foreground(hwnd):
    user32.ShowWindow(hwnd, 9)
    ok = user32.SetForegroundWindow(hwnd)
    time.sleep(0.7)
    return ok, user32.GetForegroundWindow()


def fi():
    try:
        f = auto.GetFocusedControl()
        if f is None:
            return None, "NONE"
        toggle = ""
        try:
            tp = f.GetTogglePattern()
            if tp is not None:
                toggle = " toggle=" + str(tp.ToggleState)
        except Exception:
            pass
        return f, f"{f.ControlTypeName} | {(f.Name or '')[:85]!r} | aid={f.AutomationId}{toggle}"
    except Exception as e:
        return None, "ERR:" + str(e)[:60]


def goto_extensions(win):
    """地址栏：^l 在本机会把 l 字面写进输入框，故改用 UIA ValuePattern 精确赋值。"""
    bar = win.EditControl(Name="地址和搜索栏", searchDepth=14)
    if not bar.Exists(2.0):
        print("NO_ADDRESS_BAR", flush=True)
        return False
    bar.SetFocus()
    time.sleep(0.3)
    try:
        bar.GetValuePattern().SetValue("edge://extensions")
    except Exception as e:
        print("SETVALUE_FAIL", str(e)[:80], flush=True)
        auto.SendKeys("^a")
        auto.SendKeys("edge://extensions")
    time.sleep(0.3)
    try:
        print("BAR_VALUE", bar.GetValuePattern().Value, flush=True)
    except Exception:
        pass
    auto.SendKeys("{ENTER}")
    time.sleep(5.0)
    print("AFTER_URL", fi()[1], flush=True)
    return True


def find_button(win, name):
    b = win.ButtonControl(Name=name, searchDepth=16)
    if b.Exists(2.5):
        return b
    return None


def walk(max_steps=90):
    """只读焦点链探测，找到两个目标按钮即止。"""
    hits = {}
    seen = []
    for i in range(max_steps):
        f, info = fi()
        seen.append(f"{i:02d} {info}")
        if "开发人员模式" in info and "dev" not in hits:
            hits["dev"] = (i, info, f)
        if "加载解压缩的扩展" in info and "load" not in hits:
            hits["load"] = (i, info, f)
        if len(hits) == 2:
            break
        auto.SendKeys("{TAB}")
        time.sleep(0.18)
    return hits, seen


def state(btn):
    out = ""
    try:
        tp = btn.GetTogglePattern()
        out += " toggle=" + str(tp.ToggleState) if tp else " toggle=NONE"
    except Exception as e:
        out += " toggle=ERR:" + str(e)[:30]
    try:
        ip = btn.GetInvokePattern()
        out += " invoke=" + ("YES" if ip else "NO")
    except Exception:
        out += " invoke=ERR"
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "probe"
    wins = find_windows()
    print("WINDOWS", [(hex(h), t[:90]) for h, t in wins], flush=True)
    if not wins:
        print("NO_TARGET_WINDOW", flush=True)
        return 2
    hwnd, title = wins[0]
    ok, fg = foreground(hwnd)
    print("SETFG", ok, hex(fg), "target", hex(hwnd), flush=True)
    if fg != hwnd:
        print("FOREGROUND_MISMATCH", flush=True)
        return 3
    win = auto.ControlFromHandle(hwnd)

    if not goto_extensions(win):
        return 4

    dev = find_button(win, "开发人员模式")
    load = find_button(win, "加载解压缩的扩展")
    print("DIRECT_DEV", bool(dev), state(dev) if dev else "", flush=True)
    print("DIRECT_LOAD", bool(load), state(load) if load else "", flush=True)

    if mode == "probe":
        hits, seen = walk()
        print("\n".join(seen), flush=True)
        print("HITS", {k: v[:2] for k, v in hits.items()}, flush=True)
        return 0

    if mode == "install":
        if dev is None or load is None:
            print("BUTTONS_NOT_FOUND", flush=True)
            return 5
        # 开发者模式：toggle=1(On) 才不需要点；否则 Invoke/Enter
        need_dev = True
        try:
            tp = dev.GetTogglePattern()
            if tp is not None and str(tp.ToggleState) == "ToggleState_On":
                need_dev = False
        except Exception:
            pass
        if need_dev:
            dev.SetFocus()
            time.sleep(0.4)
            print("DEV_FOCUS", fi()[1], flush=True)
            try:
                ip = dev.GetInvokePattern()
                if ip:
                    ip.Invoke()
                else:
                    auto.SendKeys("{ENTER}")
            except Exception:
                auto.SendKeys("{ENTER}")
            time.sleep(2.0)
            print("DEV_AFTER", state(dev), flush=True)
        else:
            print("DEV_ALREADY_ON", flush=True)

        load.SetFocus()
        time.sleep(0.5)
        print("LOAD_FOCUS", fi()[1], flush=True)
        try:
            ip = load.GetInvokePattern()
            if ip:
                ip.Invoke()
            else:
                auto.SendKeys("{ENTER}")
        except Exception:
            auto.SendKeys("{ENTER}")
        time.sleep(3.0)
        print("AFTER_LOAD_CLICK", fi()[1], flush=True)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
