# 选品排重助手 · Edge 插件（v1.0.6）

打开商品链接后**先在当前界面识别**（多角度图 / 买家评论图 / 名称 / 规格 / SKU），
再**在当前页内嵌底图库比对**（默认不开新标签页），结果固定保存；有同款/相似或没有都主动通知你。
打开插件面板只读缓存，不再每点一下就重新加载模型、重新扫描、重新比对。

- 抓取**多角度产品图、买家评论实拍图、名称、规格描述、SKU**；
- 自有 SKU 集合判定**产品重复**（与视觉疑似同款分开显示）；
- 两类图片一起送底图库比对，**网页图 / 图库匹配图按组固定并列**。

## 安装（Edge）

1. 打开 `edge://extensions/`，开启「开发人员模式」。
2. 点「加载已解压的扩展程序」，选择本目录 `edge-extension`。
3. 打开任意商品详情页（例：美客多墨西哥商品页），**无需点任何按钮**，后台自动处理；
   点插件图标直接查看已固定的结果。
4. **升级已有安装：无需手动操作。** 改动了 `background.js`（service worker）后，旧 SW 仍是旧代码；但 `popup.js` 每次打开面板都读盘，会发 `WB_STATUS` 探测后台引擎版本——发现是旧 SW 就显示中文提示「后台引擎版本过旧，正在自动升级」，自动写升级标记并调用 `chrome.runtime.reload()`；新 SW 启动读到标记后，会自动给已打开的图库标签补注入观察器、把已打开的商品页补扫一遍，然后删除标记（只补一次，不会循环）。**全程不需要去 `edge://extensions/` 手点「重新加载」。** 首次升级重载后重开一次面板即可看到结果。

## v1.0.6：默认当前页识别与比对，不开新标签；有无同款都通知

- **全程当前界面**：新版本默认 `galleryMode='iframe'`——打开商品链接就在当前页识别、当前页内嵌底图库比对，**不再新开后台标签页**；老用户升级后首次启动一次性自动迁移到 iframe（标记 `wbIframeDefaultMigrated`，之后尊重你在设置里手动切换）。
- **不清不楚不静默**：不管识别结果有没有同款都通知你——有同款弹对比浮层 + 桌面通知「发现 N 组同款/相似」；无同款弹「未找到同款」；比对失败如实报失败原因，绝不假报成无同款。
- 复测：`tools/probe-iframe-e2e.mjs`（7 项：默认 iframe、老用户迁移、当前页嵌 iframe 不开新标签、有/无同款都通知、不误关商品页），其余 7 组回归共 66 项全绿。

## v1.0.5：结果主动告知 + 可切当前页 iframe + 卡住如实重试

- **不管有没有同款都告诉你**：结果一固定（有同款 / 无同款 / 比对失败）就双通道通知——① 在当前商品页弹**对比浮层**（有同款直接列出「网页图 ↔ 图库图」成对图片，无同款弹明确「未找到同款」提示，随时可关闭，不抢焦点）；② **Windows 桌面通知**发结果摘要。设置里可选「仅浮层 / 仅桌面 / 都不要」。每次通知都写 `wbNoticeLog` 审计，便于确认确实通知过。
- **图库比对在哪跑（设置可切）**：默认**后台静默标签**（标签栏会多一个，但绝不弹前台、不拖慢商品页）；可选**当前商品页内嵌 iframe**（标签栏不多开，但 461MB 识图模型会在商品页里加载，可能变卡）。两种承载都由 `gallery-observer.js` 回传结果，标签模式下只关图库标签、绝不误关商品页。
- **模型卡住如实告知 + 自动重试**：线上模型偶发卡在 2% / 断流时，扩展**不把失败伪装成"完成无同款"**：先如实标注「模型加载失败 · 正在自动重试 n/N」，在额度内（默认 2 次）换新 URL 重跑；重试耗尽就固定为「未完成 + 错误原因」并照常通知。观察器新增对「模型加载失败 / 网络断流 / 加载失败」等文案的即时识别，不必干等 120 秒兜底。
- **修复漏抓角度图**：美客多部分图库格的 `-O` 原图只挂在外层 `<a href>`、`<img>` 是缩略图；getImages 补抓图库锚点 href，真实页回归从 3 张恢复到 5 张（11/11）。
- 复测：`tools/probe-notify.mjs`（通知/重试/不假报/不误关，6 项）、`tools/probe-overlay.mjs`（浮层渲染/关闭/iframe，4 项），其余 5 组回归全过。

## v1.0.4：后台引擎自动自愈（修复 "Receiving end does not exist"）

- **根因**：unpacked 扩展改了 `background.js` 后 Edge 不会自动换掉旧的 service worker；旧 SW 没有 `WB_STATUS` / `WB_REFRESH` / `WB_GET_RESULT` handler，popup 发消息过去就报 `Could not establish connection. Receiving end does not exist.`。
- **自愈**：popup 打开/点击时先探测引擎（带 2 次重试，避免把 SW 唤醒误判成旧引擎）；探测失败不再抛英文报错，而是自动标记 + `chrome.runtime.reload()`；新 SW 启动补扫已开页面并广播结果给重开的面板。
- 复测：`tools/probe-selfheal.mjs`（旧 SW 探测/标记/reload + 新 SW 补扫/删除标记/幂等，9 项全绿），其余 5 组回归不破坏。

## v1.0.3：固定处理 + 后台筛选 + 图片位置准确

- **后台自动处理**：`background.js` 监听 `tabs.onUpdated`，商品页（默认美客多各站域名，可在设置里改）加载完成即自动注入扫描并打开图库标签，全程 `active:false`，**不抢前台焦点**。图库标签完成后默认自动关闭。
- **结果固定，不再重做**：结果按商品 URL 写入 `chrome.storage.local`。幂等键 = 商品 URL + 送检图 URL 顺序；同页同图、结果已固定、在有效期内（默认 24 小时）**直接返回缓存**。额外加了「处理中防重」：比对进行中页面重复 complete / SPA 跳转 / 连点也不会从头再来一遍。只有图片集合变化、结果过期，或用户显式点「重新扫描本页」才重新处理。
- **图片位置放准确**：不再由 popup 按线上 `#results > section` 的索引去猜「哪张网页图对应哪张图库图」。后台观察器在标签页内把 `img` 参数顺序与结果分组**显式配对后落盘**，popup 按 `index` 固定排序渲染：每组独立成行，左格恒为网页图、右格恒为图库匹配图，标注「商品多角度图 / 买家评论实拍图」。乱序结果也不会张冠李戴。
- **后台处理筛选**：观察器回传后由后台丢掉「无查询图 / 无候选图 / 越界」的空组，只固定有效配对；面板不再出现破图或错位组。
- **观察器不受 SW 回收影响**：MV3 service worker 空闲 30 秒会被回收，而线上工具加载识图模型约需 45 秒。`gallery-observer.js` 注入到图库标签页内常驻，用 MutationObserver 盯 `#query-status`「查找完成」，配对信息全部编码在图库 URL 上，SW 无需保存内存态，完成后一次性回传唤醒 SW。带 120 秒超时与结果稳定兜底。
- **如实区分两类判定**：采纳评估建议，面板加提示「视觉疑似同款未经真实基准验证，仅供参考；重复判定以 SKU 命中为准」，SKU 命中依据单独成区，避免把视觉候选当重复结论。
- **设置项**（`options.html`）：后台自动处理开关、结果固定有效期、是否保留图库标签、自动处理站点域名、图库工具地址、手动追加 SKU。

### 未采纳的建议（范围说明）
别的 AI 的评估里「换商品域微调嵌入 / VLM 属性抽取 / 训练判别头 / worker 加鉴权与阈值重校准」等属于线上站点与模型链路改造，需重发 461MB 模型发布包，且与本次「固定处理 / 后台筛选 / 图片位置」诉求无关，本次不动线上站点，只改插件端。

## 判定规则

- 自有 SKU 集合内置 `sku-set.json`，共 **1762 条**（2026-11-30 按金山文档表格真值重建）：
  - 「产品排重」A 列「同行SKU」：1727 条 MLM + 6 条 Amazon ASIN。
  - 「通用品」G 列新增：35 条（含 13-14 位长平台 ID，如 `MLM208032364198`）。
  - 旧集合中 96 条已从表格移除的失效 ID 已清理。
- 扫描页面时从 JSON-LD、meta 标签、URL、页面文本提取 `MLM\d{7,14}` 与内部 SKU。
- 任一 SKU 命中集合 → 「产品重复（SKU 命中自有集合）」，列出命中编号与来源行；未命中 → 「SKU 未命中，不判为重复」；扫不到 → 「未识别到 SKU，无法判定」。
- SKU 归一化：`MLM-2850659521` 与 `MLM2850659521` 视为同一个；大小写不敏感。
- 加载时过滤「主管审核备注」表头字段（COUNT/ITEMS/NOTE/SOURCE/VERSION）等脏数据；原始表格真值文件保持不动可追溯。

## 字段提取

- **商品多角度图**：只取平台图库容器（`#gallery` / `.ui-pdp-gallery-container` 等）与左侧竖排缩略图；跳视频格、广告横幅、店铺 logo、相关推荐、第三方选品工具图；同资产多尺寸择优 `-O` 原图；DOM 抓不到才回退 JSON-LD / `og:image`。
- **买家评论实拍图**：只取评论区明确标记「买家分享的产品照片」的 img 与内嵌 JSON 的评论照片清单，不取推荐商品图、不取广告。
- **名称**：JSON-LD `name` → `og:title` → `h1` → `document.title`。
- **规格**：规格区/商品信息的 `li` 与 `tr`（覆盖 Mercado Libre、Shopee、Amazon、1688 常见结构），最多 40 条。
- **SKU**：JSON-LD `sku`/`mpn`/`productID`、meta `product:retailer_item_id`、URL、页面文本。
- **价格**：JSON-LD `offers.price` → `og:price:amount`。

## 与图片对比工具联动

后台自动把**多角度图 + 买家评论图**（最多 12 张 `img` 参数、`autorun=1`、`wbAuto=1`、`wbFor=<商品URL>`）带进图库工具检索；标签内观察器把结果配对回传，插件把每组「网页图 / 图库匹配图」固定回填到面板。默认地址 `https://product-image-match.app.workbuddy.host/?sharecode=MTCP4KDYCY`（可在设置里改）。线上工具本身无需改动，`autoImportFromQuery` 最多收 12 张 `img`，`search()` 逐张出结果。

需要人工复核时才点「打开线上工具复核」（用户主动点击才切前台），不影响后台已固定的结果。

## 重新生成 SKU 集合

```bash
node tools-build-sku.mjs <产品排重A列.json> <通用品G列.json> <MLM_ID.json> sku-set.json
```

## 测试

```bash
# 1) 扩展单元测试：11 项（SKU 归一化/判定、模拟页扫描、多角度原图择优、评论图两路、合并送检）
node --input-type=module -e "const {createRequire}=await import('node:module');const r=createRequire(import.meta.url);globalThis.SKUMatch=r(process.cwd()+'/lib/sku.js');await import('file://'+process.cwd().replace(/\\/g,'/')+'/test-extension.mjs')"

# 2) 真实美客多商品页 DOM 复测：11 项（无头 Edge 注入 content.js）
#    真实页快照属本机抓取数据（work/ 不入库），可传入任意商品页 HTML：
node ../tools/probe-ml-images.mjs ../work/real-product-dom2.html

# 3) popup 只读缓存 / 图片位置固定 / 显式刷新：11 项
node ../tools/probe-popup.mjs

# 4) 后台引擎逻辑：11 项（自动触发、幂等、处理中防重、配对筛选、过期重跑）
node ../tools/probe-background.mjs

# 5) 真机端到端：7 项（headless Edge 加载解压扩展，零点击后台处理、关闭重开不重跑、图片配对固定）
#    自托管商品页 + 模拟图库页，不依赖线上模型；端口可用 WB_CDP_PORT / WB_HTTP_PORT 覆盖
node ../tools/probe-background-e2e.mjs

# 6) 后台引擎自愈：9 项（旧 SW 探测/标记/reload + 新 SW 补扫/删标记/幂等）
node ../tools/probe-selfheal.mjs
```

真实页快照：`../work/real-product-dom2.html`（11-27 抓取，图库 5 角度 + 1 视频 + 1 张买家评论图）。测试脚本已随仓库入库 `tools/`，其他 AI 可直接复跑。

## 数据来源

金山文档「选品定价表.xlsx」：https://www.kdocs.cn/l/ch0h8m4dZ6ho
