/* 验证 content.js 的 WB_SHOW_VERDICT 在当前页渲染对比浮层：
 * 有同款列出「网页图↔图库图」成对图片；无同款弹明确提示；可关闭。
 * 用无头 Edge 加载空白页，注入 content.js，模拟 chrome.runtime.onMessage 触发。 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const EXT = path.join(ROOT, 'edge-extension');
const PORT = 9371;
const EXE = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const PROFILE = path.join(ROOT, 'work', 'probe-overlay-profile');
const src = fs.readFileSync(path.join(EXT, 'content.js'), 'utf8');
// 在页面里提供最小 chrome stub 捕获监听器，再注入真实 content.js
const testHtml = `<!doctype html><meta charset="utf-8"><body><h1>商品页</h1><script>
window.__handlers=[];
window.chrome={runtime:{onMessage:{addListener:fn=>window.__handlers.push(fn),removeListener:()=>{}}}};
</script></body>`;
const testFile = path.join(ROOT, 'work', 'MLM12345678-overlay-test.html');   // v2.1.1 门卫要求 URL 带商品ID
fs.writeFileSync(testFile, testHtml);
const child = spawn(EXE, ['--headless=new','--disable-gpu','--no-first-run','--user-data-dir='+PROFILE,'--remote-debugging-port='+PORT,'--window-size=1200,900','file:///'+testFile.replace(/\\/g,'/')], { stdio:'ignore' });
const sleep = ms => new Promise(r=>setTimeout(r,ms));
async function waitPort(){for(let i=0;i<80;i++){try{const r=await fetch(`http://127.0.0.1:${PORT}/json/version`);if(r.ok)return;}catch{}await sleep(400);}throw new Error('no devtools');}
class CDP{constructor(ws){this.ws=ws;this.id=0;this.pending=new Map();ws.addEventListener('message',e=>{let m;try{m=JSON.parse(e.data)}catch{return}if(m.id&&this.pending.has(m.id)){const p=this.pending.get(m.id);this.pending.delete(m.id);m.error?p.reject(new Error(m.error.message)):p.resolve(m.result)}});}static async connect(u){const w=new WebSocket(u);await new Promise((r,j)=>{w.addEventListener('open',r,{once:true});w.addEventListener('error',j,{once:true})});return new CDP(w)}send(method,params={}){return new Promise((resolve,reject)=>{const id=++this.id;this.pending.set(id,{resolve,reject});this.ws.send(JSON.stringify({id,method,params}))})}async eval(expr){const r=await this.send('Runtime.evaluate',{expression:expr,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)return{__error:r.exceptionDetails.exception?.description||r.exceptionDetails.text};return r.result?.value}}
let pass=0; const ok=(n,f)=>{f();console.log('PASS',n);pass++};
try{
  await waitPort(); await sleep(1500);
  const list=await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
  const page=list.find(t=>t.type==='page'&&t.url.startsWith('file:'));
  const c=await CDP.connect(page.webSocketDebuggerUrl);
  await c.send('Runtime.enable');
  // 注入 content.js（真实源码；lib-same.js 先注入供 MLX 解析商品ID/配送）
  const libSrc = fs.readFileSync(path.join(ROOT, 'edge-extension', 'lib-same.js'), 'utf8');
  const inj = await c.eval(`(function(){ try { ${libSrc} ${src} return 'OK'; } catch(e){ return 'ERR:'+e.message } })()`);
  if(inj!=='OK') throw new Error('注入 content.js 失败: '+inj);
  // Shadow DOM 面板读取助手（v2.1.0 起浮窗面板 = #__wb_host__ shadowRoot .wrap）
  const panelRead = `!function(){ window.__wbPanel = function(){ const h=document.getElementById('__wb_host__'); if(!h||!h.shadowRoot) return null; const w=h.shadowRoot.querySelector('.wrap'); if(!w) return null; return { exists:true, text:w.innerText.slice(0,300), imgs:w.querySelectorAll('img').length, folded:w.classList.contains('folded') }; }; }()`;
  await c.eval(panelRead);
  // 触发有同款浮层
  const r1=await c.eval(`(function(){
    let out=null;
    const msg={type:'WB_SHOW_VERDICT',title:'疑似同款 · 底图库命中 2 组',message:'测试商品',state:'done',error:'',
      setVerdict:{level:'dup',summary:'疑似同款 · 底图库命中 2 组'},skuVerdict:null,sameVerdict:{available:true,stage1:{duplicate:false},stage2:{duplicate:false}},matches:[
      {index:0,kind:'商品多角度图',query:'http://x/q1.jpg',src:'http://x/g1.jpg',title:'图库候选1'},
      {index:1,kind:'买家评论实拍图',query:'http://x/q2.jpg',src:'http://x/g2.jpg',title:'图库候选2'}
    ]};
    window.__handlers.forEach(fn=>fn(msg,{},r=>{out=r}));
    const p=window.__wbPanel();
    return {reply:out,exists:p?.exists,text:p?.text,imgs:p?.imgs};
  })()`);
  ok('① 有同款：Shadow DOM 浮窗自动浮现，简易三色结论卡即时可见',()=>{
    assert.equal(r1.reply?.ok,true);
    assert.equal(r1.exists,true);
    assert.match(r1.text,/疑似同款|命中 2 组/);   // v2.2.0 简易版：详情默认折叠，配对图需点「详情」展开
  });
  // v2.2.0：点「详情」展开后才渲染配对图（简易版默认只显示 ID/判定/进程）
  const r1d=await c.eval(`(function(){ const h=document.getElementById('__wb_host__'); h.shadowRoot.querySelector('[data-act="fold"]').click(); const p=window.__wbPanel(); return {imgs:p.imgs,text:p.text} })()`);
  ok('①b 展开详情：网页图↔图库图成对出现',()=>{
    assert.equal(r1d.imgs,4,'展开后配对图数不对');   // 2 组配对 × 左右各 1 张 = 4
    assert.match(r1d.text,/商品多角度图|买家评论实拍图/);
  });
  // 触发无同款浮层
  const r2=await c.eval(`(function(){
    let out=null;
    window.__handlers.forEach(fn=>fn({type:'WB_SHOW_VERDICT',title:'未发现重复',message:'测试商品',state:'done',error:'',
      setVerdict:{level:'ok',summary:'未发现重复 · 底图库无同款/相似'},skuVerdict:null,sameVerdict:{available:true,stage1:{duplicate:false},stage2:{duplicate:false}},matches:[]},{},r=>{out=r}));
    const p=window.__wbPanel();
    return {reply:out,exists:p?.exists,text:p?.text,imgs:p?.imgs};
  })()`);
  ok('② 无同款：也弹明确结论卡，不静默',()=>{
    assert.equal(r2.reply?.ok,true);
    assert.equal(r2.exists,true);
    assert.match(r2.text,/未发现重复|没有找到/);
    assert.equal(r2.imgs,0,'无同款时应无配对图');
  });
  // 详情按钮（v2.2.0 简易版：点「详情」展开后再点收起）
  const r3=await c.eval(`(function(){ const h=document.getElementById('__wb_host__'); const b=h.shadowRoot.querySelector('[data-act="fold"]'); b.click(); return h.shadowRoot.querySelector('.wrap').innerText.slice(0,120) })()`);
  ok('③ 详情可随时收起（简易版默认只显示判定）',()=>{ assert.ok(r3 && !/商品多角度图/.test(r3)); });
  // iframe 承载
  const r4=await c.eval(`(function(){
    let out=null;
    window.__handlers.forEach(fn=>fn({type:'WB_EMBED_GALLERY',url:'https://example.com/gallery?wbAuto=1',wbFor:'http://x/p'},{},r=>{out=r}));
    const f=document.getElementById('__wbGalleryFrame');
    return {reply:out,exists:!!f,src:f?.src||''};
  })()`);
  ok('④ iframe 模式：当前页嵌入图库 iframe，不新开标签',()=>{
    assert.equal(r4.reply?.ok,true);
    assert.equal(r4.exists,true);
    assert.match(r4.src,/wbAuto=1/);
  });
  console.log('RESULT ALL PASS',pass);
}catch(e){console.log('PROBE ERROR',e.stack||e.message);process.exitCode=1}
finally{try{child.kill('SIGKILL')}catch{}}
