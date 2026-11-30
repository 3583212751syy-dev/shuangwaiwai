# 选品排重助手 · Edge 插件（v1.0.2）

网页一键扫描：读取当前商品页的**多角度产品图、买家评论实拍图、名称、规格描述、SKU**，
用自有 SKU 集合判定**产品重复**，并把两类图片一起送底图库做同款比对、回填图库匹配图。

## 安装（Edge）

1. 打开 `edge://extensions/`，开启「开发人员模式」。
2. 点「加载已解压的扩展程序」，选择本目录 `edge-extension`。
3. 工具栏固定插件，打开任意商品详情页（例：美客多墨西哥商品页），点插件图标 → 「一键扫描当前网页」。
4. 升级已有安装：在 `edge://extensions/` 对该插件点「重新加载」，或直接重新加载解压目录。
   `popup.js` / `content.js` 在每次打开面板、每次扫描时都重新读盘，无需重新打包即可用到新逻辑。

## 本次更新（v1.0.2）

- **图库各种角度图**：按 mlstatic 资产 ID 跨尺寸去重，同一资产自动挑 `-O` 原图（不再用浏览器按视口选中的 `-F` 缩略图）；修正视频过滤误伤图库外层 `plugin__clips` 容器、以及 `display` 含 `play` 造成的主图误杀。
- **新增买家评论实拍图**：抓评论区轮播 DOM（`ui-review-capability-carousel-mobile__img`、`Foto del producto compartida por el comprador`）＋ 页面内嵌 hydration JSON 的 `carousel.media[].url`（覆盖轮播未渲染出来的买家照片），西/葡/英三语文案都识别；跳过评论视频缩略图、排除与图库重复的资产。
- **两类图一起比底图库**：合并去重后送图库工具（最多 12 张 `img` 参数、`autorun=1`）。线上工具为每张图各出一组结果，插件按 `#results > section` 顺序把「网页图 / 图库匹配图」并列回填，左侧自动标注「商品多角度图 / 买家评论实拍图」。
- **面板分区展示**：「商品多角度图」「买家评论实拍图」两个区，可缩略图放大；复制结果也带两类图与各自数量。
- **SKU 脏数据过滤**：加载集合时忽略「主管审核备注」里的表头字段（COUNT/ITEMS/NOTE/SOURCE/VERSION），原始表格真值文件保持不动可追溯。

## 判定规则

- 自有 SKU 集合内置 `sku-set.json`，共 **1762 条**（2026-11-30 按金山文档表格真值重建）：
  - 「产品排重」A 列「同行SKU」：1727 条 MLM + 6 条 Amazon ASIN。
  - 「通用品」G 列新增：35 条（含 13-14 位长平台 ID，如 `MLM208032364198`）。
  - 旧集合中 96 条已从表格移除的失效 ID 已清理。
- 扫描页面时从 JSON-LD、meta 标签、URL、页面文本提取 `MLM\d{7,14}` 与内部 SKU。
- 任一 SKU 命中集合 → 「产品重复（SKU 命中自有集合）」，列出命中编号与来源行；未命中 → 「SKU 未命中，不判为重复」；扫不到 → 「未识别到 SKU，无法判定」。
- SKU 归一化：`MLM-2850659521` 与 `MLM2850659521` 视为同一个；大小写不敏感。
- 额外 SKU 可在「SKU 集合设置」里手动追加（每行一个），不用改代码。

## 字段提取

- **商品多角度图**：只取平台图库容器（`#gallery` / `.ui-pdp-gallery-container` 等）与左侧竖排缩略图；跳视频格、广告横幅、店铺 logo、相关推荐、第三方选品工具图；同资产多尺寸择优原图；DOM 抓不到才回退 JSON-LD / `og:image`。
- **买家评论实拍图**：只取评论区明确标记「买家分享的产品照片」的 img 与内嵌 JSON 的评论照片清单，不取推荐商品图、不取广告。
- **名称**：JSON-LD `name` → `og:title` → `h1` → `document.title`。
- **规格**：规格区/商品信息的 `li` 与 `tr`（覆盖 Mercado Libre、Shopee、Amazon、1688 常见结构），最多 40 条。
- **SKU**：JSON-LD `sku`/`mpn`/`productID`、meta `product:retailer_item_id`、URL、页面文本。
- **价格**：JSON-LD `offers.price` → `og:price:amount`。

## 与图片对比工具联动

「一键扫描当前网页」完成后自动在后台打开图库工具（不抢前台焦点），把**多角度图 + 买家评论图**带过去检索，并把每组「网页图 / 图库匹配图」并列回填到插件面板；也可点「图片对比工具」重试。默认地址 `https://product-image-match.app.workbuddy.host/?sharecode=MTCP4KDYCY`（可在设置里改）。线上工具本身无需改动，`autoImportFromQuery` 最多收 12 张 `img`，`search()` 逐张出结果。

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

# 3) popup 合并送检与结果分组映射：5 项
node ../tools/probe-popup.mjs
```

真实页快照：`../work/real-product-dom2.html`（11-27 抓取，图库 5 角度 + 1 视频 + 1 张买家评论图）。测试脚本已随仓库入库 `tools/`，其他 AI 可直接复跑。

## 数据来源

金山文档「选品定价表.xlsx」：https://www.kdocs.cn/l/ch0h8m4dZ6ho
