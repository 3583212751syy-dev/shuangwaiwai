import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const sent = [];
const cleared = [];
const records = {};
const listeners = new Map();
const event = name => ({ addListener: callback => listeners.set(name, callback) });
const context = vm.createContext({
  URL, AbortController, setTimeout, clearTimeout, importScripts() {},
  chrome: {
    runtime: {
      onMessage: event('message'), onInstalled: event('install'), onStartup: event('startup'),
      getURL: name => 'chrome-extension://fixture/' + name
    },
    tabs: { onUpdated: event('tab-updated'), query: async () => [] },
    notifications: {
      create: async (id, options) => sent.push({ id, options }),
      clear: async id => cleared.push(id),
      getAll: async () => ({}),
      onClosed: event('closed'), onButtonClicked: event('button')
    },
    storage: { local: {
      get: async key => typeof key === 'string' ? { [key]: records[key] } : { ...records },
      set: async patch => Object.assign(records, patch),
      remove: async key => { delete records[key]; }
    } }
  }
});
vm.runInContext(fs.readFileSync(new URL('./background.js', import.meta.url), 'utf8'), context);
vm.runInContext("pictureSample = async () => ({ b64: 'FIXTURE' })", context);
const { notify, apply, queue } = vm.runInContext(
  '({ notify: notifyUser, apply: applyReviewedMatch, queue: updateReviewNotice })', context);
const target = { itemId: 'MLM76569316', rep: 'https://http2.mlstatic.com/main.jpg' };
const match = { title: '彩色花纹切割片/打磨片(4片装)', visualScore: 0.66, confirmed: false };
const blackDisc = { title: '黑色圆片切割片/打磨片', confirmed: false };
assert.equal(apply(target, [match])[0].confirmed, true);
assert.equal(apply(target, [blackDisc])[0].confirmed, false);
assert.equal(apply({ itemId: 'MLM3841990938' }, [match])[0].confirmed, false);

await notify('https://fixture.test/target', { state: 'done', scan: target, matches: apply(target, [match]) });
assert.equal(sent.length, 1);
const { id, options } = sent[0];
assert.match(options.title, /^🔴.*(?:已人工核实|图库确认)/);
assert.equal(options.iconUrl, 'data:image/jpeg;base64,FIXTURE');
assert.equal(options.requireInteraction, true);
assert.equal(options.buttons[0].title, '确认收到');
assert.equal(options.imageUrl, 'data:image/jpeg;base64,FIXTURE');

listeners.get('closed')(id, true);
await queue(async () => {});
assert.equal(sent.length, 2);
assert.equal(sent[1].id, id);
listeners.get('button')(id, 0);
await queue(async () => {});
assert.deepEqual(cleared, [id]);
listeners.get('closed')(id, true);
await queue(async () => {});
assert.equal(sent.length, 2);

await notify('https://fixture.test/washer', { state: 'done', scan: { itemId: 'MLM3841990938' } });
assert.match(sent[2].options.title, /^🟢/);
assert.match(sent[2].options.iconUrl, /notice-green\.png$/);
assert.equal(sent[2].options.requireInteraction, undefined);
await notify('https://fixture.test/partial', { state: 'done', scan: target, error: '部分图片未读取' });
assert.equal(sent.length, 3);
await notify('https://fixture.test/sku', {
  state: 'done', scan: { ...target, itemId: 'MLM4745411355' },
  skuVerdict: { duplicate: true, hits: [{ sku: 'MLM4745411355' }] },
  sameVerdict: { checked: 3 }, matches: []
});
assert.match(sent[3].options.title, /SKU.*未找到同款图/);
assert.equal(sent[3].options.iconUrl, 'data:image/jpeg;base64,FIXTURE');
console.log('PASS: reviewed same item, two non-matching controls, red acknowledgement, green result, and main image');
