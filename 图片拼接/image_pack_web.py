#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地拼图网站：浏览器打开 -> 拖图 -> 选模式 -> 拼接下载。
启动后访问 http://127.0.0.1:8765/
依赖：Pillow（托管 Python 已装）。无需额外框架，纯标准库 http.server。
"""
import os
import io
import json
import base64
import importlib.util
from http.server import BaseHTTPRequestHandler, HTTPServer
from PIL import Image

IMG_PACK = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'image_pack.py')
PORT = 8765

spec = importlib.util.spec_from_file_location('image_pack', IMG_PACK)
ip = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ip)

HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>多图拼接工具</title>
<style>
  * { box-sizing: border-box; }
  body { margin:0; font-family:-apple-system,"Microsoft YaHei",sans-serif;
         background:#f4f6f9; color:#1f2733; }
  .wrap { max-width:860px; margin:0 auto; padding:24px 16px 60px; }
  h1 { font-size:22px; margin:0 0 4px; }
  .sub { color:#6b7684; font-size:13px; margin-bottom:18px; }
  .card { background:#fff; border:1px solid #e6eaf0; border-radius:12px;
          padding:18px; margin-bottom:16px; box-shadow:0 1px 3px rgba(0,0,0,.04); }
  .drop { border:2px dashed #c2ccd8; border-radius:10px; padding:26px; text-align:center;
          color:#6b7684; cursor:pointer; transition:.15s; }
  .drop.hot { border-color:#3b82f6; background:#eef4ff; color:#1d4ed8; }
  .drop b { color:#1f2733; }
  #fileInput { display:none; }
  .thumbs { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }
  .thumbs img { width:84px; height:84px; object-fit:cover; border-radius:6px;
                border:1px solid #e6eaf0; }
  .thumbs .t { position:relative; }
  .thumbs .x { position:absolute; top:-6px; right:-6px; background:#ef4444; color:#fff;
               width:18px; height:18px; border-radius:50%; font-size:12px; line-height:18px;
               text-align:center; cursor:pointer; }
  .row { display:flex; flex-wrap:wrap; gap:18px; align-items:center; }
  .modes button { border:1px solid #c2ccd8; background:#fff; color:#1f2733;
                  padding:9px 16px; border-radius:8px; cursor:pointer; font-size:14px; }
  .modes button.on { background:#3b82f6; border-color:#3b82f6; color:#fff; }
  label.f { font-size:13px; color:#46505d; }
  input[type=number]{ width:64px; padding:6px; border:1px solid #c2ccd8; border-radius:6px; }
  .go { display:block; width:100%; margin-top:6px; background:#1f2733; color:#fff;
        border:0; padding:13px; border-radius:10px; font-size:15px; cursor:pointer; }
  .go:disabled { opacity:.5; cursor:default; }
  #status { font-size:13px; color:#3b82f6; margin:10px 0; min-height:18px; }
  #preview { max-width:100%; border-radius:10px; border:1px solid #e6eaf0; display:none; }
  .dl { display:none; margin-top:12px; background:#16a34a; color:#fff; text-align:center;
        padding:12px; border-radius:10px; text-decoration:none; font-size:15px; }
  .hint { font-size:12px; color:#9aa4b1; margin-top:8px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>多图拼接工具</h1>
  <div class="sub">本地运行 · 图片不上传任何外部服务器 · 选图 → 选拼法 → 一键下载</div>

  <div class="card">
    <div class="drop" id="drop">把图片拖到这里，或 <b>点击选择</b>（可多选）</div>
    <input type="file" id="fileInput" accept="image/*" multiple>
    <div class="thumbs" id="thumbs"></div>
  </div>

  <div class="card">
    <div class="row">
      <div class="modes" id="modes">
        <button data-mode="v" class="on">纵向长图</button>
        <button data-mode="g">网格</button>
        <button data-mode="m">瀑布流</button>
      </div>
      <div><label class="f">网格列数</label>
           <input type="number" id="cols" value="3" min="1" max="8"></div>
      <div><label class="f">间距(px)</label>
           <input type="number" id="gap" value="0" min="0" max="40"></div>
    </div>
    <div class="hint">纵向长图=零空隙长条，自动取最大图宽避免小图放大模糊；瀑布流=紧凑错落保持原比例。</div>
  </div>

  <button class="go" id="go" disabled>拼接</button>
  <div id="status"></div>
  <img id="preview">
  <a class="dl" id="dl" download="合并.png">下载拼接结果</a>
</div>

<script>
let files = [];
let mode = 'v';
const drop = document.getElementById('drop');
const input = document.getElementById('fileInput');
const thumbs = document.getElementById('thumbs');
const go = document.getElementById('go');
const status = document.getElementById('status');
const preview = document.getElementById('preview');
const dl = document.getElementById('dl');

drop.onclick = () => input.click();
input.onchange = e => addFiles(e.target.files);
['dragover','dragenter'].forEach(ev => drop.addEventListener(ev, e=>{e.preventDefault();drop.classList.add('hot');}));
['dragleave','drop'].forEach(ev => drop.addEventListener(ev, e=>{e.preventDefault();drop.classList.remove('hot');}));
drop.addEventListener('drop', e => addFiles(e.dataTransfer.files));

document.getElementById('modes').onclick = e => {
  if (e.target.tagName !== 'BUTTON') return;
  [...document.querySelectorAll('#modes button')].forEach(b=>b.classList.remove('on'));
  e.target.classList.add('on'); mode = e.target.dataset.mode;
};

function addFiles(list){
  for (const f of list) if (f.type.startsWith('image/')) files.push(f);
  renderThumbs(); go.disabled = files.length === 0;
}
function renderThumbs(){
  thumbs.innerHTML = '';
  files.forEach((f,i)=>{
    const r = new FileReader();
    r.onload = ev => {
      const d = document.createElement('div'); d.className='t';
      d.innerHTML = `<div class="x" data-i="${i}">&times;</div><img src="${ev.target.result}">`;
      thumbs.appendChild(d);
      d.querySelector('.x').onclick = () => { files.splice(i,1); renderThumbs(); go.disabled=files.length===0; };
    };
    r.readAsDataURL(f);
  });
}

go.onclick = async () => {
  if (!files.length) return;
  go.disabled = true; status.textContent = '处理中…';
  const imgs = [];
  for (const f of files) imgs.push({ name:f.name, data: await f.text ? '' : '' });
  // 用 FileReader 取 base64
  const payload = { mode, cols:+document.getElementById('cols').value,
                   gap:+document.getElementById('gap').value, images:[] };
  for (const f of files){
    const b64 = await new Promise(res => { const r=new FileReader();
      r.onload=()=>res(r.result); r.readAsDataURL(f); });
    payload.images.push({ name:f.name, data:b64 });
  }
  try {
    const resp = await fetch('/process', { method:'POST',
      headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) });
    const j = await resp.json();
    preview.src = 'data:image/png;base64,' + j.image;
    preview.style.display = 'block';
    dl.href = preview.src; dl.download = '合并_' + mode + '_' + j.size[0] + 'x' + j.size[1] + '.png';
    dl.style.display = 'block';
    status.textContent = '完成：' + j.size[0] + '×' + j.size[1] + 'px，共 ' + files.length + ' 张';
  } catch(err){ status.textContent = '出错：' + err; }
  go.disabled = false;
};
</script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype='application/json'):
        if isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith('/') and ('process' not in self.path):
            self._send(200, HTML, 'text/html; charset=utf-8')
        else:
            self._send(404, 'not found')

    def do_POST(self):
        if self.path != '/process':
            self._send(404, 'not found'); return
        try:
            length = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(length))
            mode = data.get('mode', 'v')
            cols = int(data.get('cols', 3))
            gap = int(data.get('gap', 0))
            imgs, names = [], []
            for it in data.get('images', []):
                raw = it['data']
                if ',' in raw:
                    raw = raw.split(',', 1)[1]
                b = base64.b64decode(raw)
                imgs.append(Image.open(io.BytesIO(b)).convert('RGB'))
                names.append(it.get('name', 'img'))
            unit = max(im.size[0] for im in imgs) if (mode == 'v' and imgs) else None
            canvas = ip.build(imgs, names, mode='strip' if mode == 'v' else mode,
                             cols=cols, gap=gap, strip_dir='vertical', unit=unit,
                             label=False, border=0, bg='white')
            buf = io.BytesIO()
            canvas.save(buf, 'PNG')
            b64 = base64.b64encode(buf.getvalue()).decode('ascii')
            self._send(200, json.dumps({'image': b64, 'size': list(canvas.size)}))
        except Exception as e:
            self._send(500, json.dumps({'error': str(e)}))

    def log_message(self, *a):
        pass


def main():
    try:
        srv = HTTPServer(('127.0.0.1', PORT), Handler)
    except OSError as e:
        print('启动失败（端口可能被占用）：', e)
        input('按回车退出')
        return
    url = 'http://127.0.0.1:%d/' % PORT
    print('拼图网站已启动 ->', url)
    print('关闭此窗口即可停止服务器。')
    # 服务器已就绪（HTTPServer 构造即监听端口），此时打开浏览器必定能连上
    try:
        import webbrowser
        webbrowser.open(url)
        print('已尝试自动打开浏览器。')
    except Exception as e:
        print('自动打开浏览器失败，请手动访问', url, '（错误：', e, '）')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
