const $=id=>document.getElementById(id);
const DEFAULTS={
  autoProcess:true,ttlHours:24,notifyMode:'both',
  autoSites:'mercadolibre.com,mercadolibre.com.mx,mercadolibre.com.ar,mercadolibre.com.co,mercadolivre.com.br'
};
chrome.storage.local.get({...DEFAULTS,customSKUs:[]},cfg=>{
  $('autoProcess').checked=cfg.autoProcess!==false;
  $('ttlHours').value=cfg.ttlHours??24;
  const nMode=cfg.notifyMode||'both';
  const r2=document.querySelector(`input[name=notifyMode][value=${nMode}]`); (r2||document.querySelector('input[name=notifyMode][value=both]')).checked=true;
  $('autoSites').value=cfg.autoSites||'';
  $('skus').value=(cfg.customSKUs||[]).join('\n');
});
$('save').onclick=()=>{
  const list=$('skus').value.split(/[\r\n,;]+/).map(s=>s.trim()).filter(Boolean);
  const patch={
    customSKUs:list,
    autoProcess:$('autoProcess').checked,
    notifyMode:document.querySelector('input[name=notifyMode]:checked')?.value||'both',
    ttlHours:Math.max(1,Number($('ttlHours').value)||24),
    autoSites:$('autoSites').value.trim()
  };
  chrome.storage.local.set(patch,()=>{$('status').textContent='已保存（'+list.length+' 条手动 SKU，配置即时生效）';});
};
