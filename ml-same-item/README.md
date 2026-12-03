# ML 同款识别 · 美客多选品（Edge 插件 + 本机去重服务）

在 Edge 里正常浏览美客多商品页，插件自动识别当前页、判同款、收图、落数据。
**不开新标签**、**一个网页对应一个商品**、**重复的只识别一次**。

## 结构

```
ext/                      Edge 插件（MV3，加载这个目录）
  lib.js                  纯函数：商品ID / 大图归一化 / 图片资产ID去重 / 型号token
  content.js              当前页识别 + 浮层面板（Shadow DOM，不污染页面样式）
  background.js           请求代理（绕过页面 CSP）+ 服务连通性
  popup.html/js           统计、导出
server/
  same_item_server.py     本机服务 127.0.0.1:8799（SKU去重 + 主图dHash比对 + 存图）
  profit_261117.py        26.11.17 版利润公式精确复刻 + 选品红线判定
tests/
  test_profit.py          用表内 WPS 算好的缓存值做黄金基准（7 行 + 4 边界）
  test_server.py          两级去重、同图异尺寸、误判、人工否决
  test_lib.mjs            前端解析与图片去重
data/                     运行时生成：items.jsonl + images/<商品ID>/
```

## 用法

1. 启动本机服务（常驻）：

```
python D:/ai-tools/ml-same-item/server/same_item_server.py
```

2. Edge → `edge://extensions` → 打开「开发人员模式」→「加载解压缩的扩展」→ 选 `D:/ai-tools/ml-same-item/ext`

3. 打开任意美客多商品页，右上角出现「ML 同款识别」浮层：

- 灰点/红点 = 本机服务未连；绿点 = 已连
- 判定「重复·已识别过」= 同 SKU 已收录，自动不重复收
- 判定「疑似同一产品」= 不同 SKU 但主图指纹命中底图库，可点「不是同一款」记负样本
- 点缩略图可换代表图，再点「确认收录」

## 去重口径（两步）

1. **SKU 级**：链接里的 `MLM/MLMU` 编号相同 → 直接判重复，秒返回，不下载图片。
2. **底图级**：编号不同时，下载代表主图算 64bit dHash（DCT 低频+中位数），
   与底图库比对，汉明距离 ≤ 8/64 判同一产品；8–14 提示复核；>14 视为新品。
   人工否决过的组合写入 `negative.json`，不会再判同款。

图片按**图片资产ID**（`974063-MLM3266931853` 段）去重，
同图不同尺寸（`_1X_/_2X_/_3X_`、`-I/-V/-O`）只留一张；缩略图、Banner、视频、描述区长图被质量分淘汰。

## 选品红线（2026-12-02 用户定死，判定函数已实现）

| 项 | 阈值 | 说明 |
|---|---|---|
| 配重比 AO | **≤ 1000，无例外** | 覆盖旧「轻小件可超 1000」口径 |
| 体积 | **≤ 2000 cm³** | 硬上限 |
| 海运或空运毛利 | 任一 > 15% | 表头 A1「海运或空运」是"或"，空运可为负 |
| 预估投产比 | <400 比索 >0.8；≥400 比索 >0.6 | 表头 A3 |
| 重量 ≥68kg | 表内 X 列直接"超重" | 不可做 |

## 测试

```
python D:/ai-tools/ml-same-item/run_tests.py
```

利润公式不是"按文档写的"，是拿 `墨西哥选品-26.11.17版.xlsx` 里 WPS 已算出的缓存值
（Y/Z/AA/AB/AC/AD/AP/AQ 八列 × 7 行）逐项对，误差 > 5e-4 即失败。
改公式先跑测试，过不了不许落表。

## 已知边界

- 目录聚合页（`/p/MLMxxxx`）会聚合多卖家，页面类型标 `catalog`，建议用具体商品页识别。
- 主图 dHash 对"同款但完全换角度拍摄"会漏判（属视觉检索固有局限），故 8–14 区间只提示复核。
- 落表到 26.11.17 版 xlsx 不走 openpyxl（会丢 DISPIMG 单元格图），走 WPS/editor-sdk 追加。

## 真机自测（2026-12-03 通过 24 项）

```
# 1) 先起服务
python server/same_item_server.py
# 2) 带扩展启动真实 Edge 跑真实美客多商品页（会弹出浏览器窗口）
node tests/test_live_edge.mjs
```

断言覆盖：扩展加载 → 浮层注入 → 绿点连通 → 商品ID/标题/售价/卖家 → 图片资产去重且全为大图 → FULL本土判定 → 收录落库 → 重开判重复 → 异SKU同图二级命中 → 浮层可拖动。

### 字段取数口径（真机校准）
| 字段 | 取法 | 不能用的取法 |
|---|---|---|
| 售价 | JSON-LD `Product.offers.price` | `.ui-pdp-price .andes-money-amount__fraction`（常命中划线原价） |
| FULL | `[class*="fulfillment-info"]` 文本含 `Almacenado y enviado por Full` | 全页 grep "Full" |
| 跨境 | 配送/购买区出现 `Internacional` | 全页 grep（分类导航也有该词） |
| 卖家 | `[class*="seller"]` 文本 `Vendido por <名> MercadoLíder` | `.ui-pdp-seller__*`（新版已废） |
| 图片 | 资产ID `<hash>-<CODE><id>_<批次>`，同 key 取 `-F` 大图 | 按完整 URL 去重（-R/-F/-O 会重复） |

### 无购买区的页面
商品下架/缺货时页面没有价格块和 fulfillment 节点，此时配送判为「未知(页面无购买区)」，不会误报 FULL本土。

## 利润分析表（按《墨西哥选品-26.11.17版》格式，插件采集结果 → 利润表）

```
python server/build_profit_sheet.py                # 生成到桌面：墨西哥选品-插件落表-MMDD.xlsx
python server/build_profit_sheet.py --out D:/x.xlsx
python server/build_profit_sheet.py --dry          # 只打印，不写文件
```

**为什么是副本而不是直接写主表**：主表 27MB、图片以 `DISPIMG` 存在单元格里，openpyxl 只要保存一次就丢图。
所以脚本只**读**主表一次抽取样式（`server/template_style.json`，已固化），在新工作簿里 1:1 复原：列/表头文字/表头配色/列宽/第1-4行红线说明/12 列公式/常量 S5=4500、T5=107、Y4=0.03、Z4=AA4=AB4=AC4=0.34。
你核完再自己合主表。

**数据来源**
| 文件 | 内容 |
|---|---|
| `data/items.jsonl` | 插件采集的美客多侧数据（SKU/标题/售价/卖家/FULL/图片），脚本自动产出 |
| `data/procurement.json` | 采购侧数据（采购价/长宽高/重量/1688链接/中文名/材质），字段说明见 `procurement.example.json` |

缺 `purchase/length/width/height/weight` 任一项 → 该行**不写公式**（避免 #DIV/0!），AE 备注标「待补：…」，绝不估算充数。
数据齐全后重跑，12 列公式自动填上。

**AE 备注列固定写法**：`【WorkBuddy采集】；<待补项 或 采购价临界点>；<非FULL提示>`
- 采购价临界点 = 反解 U 上限（同时满足海运毛利率>15% 与投产比红线），拿到 1688 报价一对比就知道能不能做
  `AB = C0 - 1.05U`，`U_max = min((C0-thr*S)/(1.05+thr), (C0-0.051V)/1.05)`，`thr = 0.8(V<400) / 0.6(V>=400)`

**格式回归**：`tests/test_build_sheet.py`（43 项）逐列比对表头文字/配色/字体/对齐/边框、列宽、常量、12 个公式（仅换行号，绝对引用不动）、超链接重绑、图片来源标识。
