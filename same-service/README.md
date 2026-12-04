# ML 同款识别本机服务

WorkBuddy 的选品流程使用同仓库的 Edge 扩展（`../edge-extension/`）和 Windows 本机服务（`127.0.0.1:8799`）。服务运行需要 Python、NumPy 和 Pillow。

## 安装与迁移

在仓库根目录运行：

```powershell
.\same-service\install_edge.ps1 -DataDir 'X:\path\to\existing\data'
```

有旧采集数据时，`-DataDir` 指向旧服务的 `data` 目录。新版会沿用其中的 `items.jsonl`、`images/` 和 `negative.json`。全新安装可省略该参数，默认使用 `same-service/data/`。可用 `-PythonPath` 指定装有依赖的解释器。脚本确认 8799 健康检查通过后更新当前用户的登录启动快捷方式。旧快捷方式备份到 `same-service/data/startup-backup/`。仅启动本次服务时加 `-SkipStartup`。

在实际选品使用的 Edge 用户配置中打开 `edge://extensions/`，加载仓库的 `edge-extension/`。同名旧版仍启用时，在扩展页停用旧版，保留其设置。旧服务目录和旧扩展目录可用于回退。

```powershell
Invoke-RestMethod http://127.0.0.1:8799/api/health
python same-service/tests/test_server.py
Push-Location edge-extension
node test-extension.mjs
Pop-Location
```

真机验证需要确认商品详情页出现识别浮窗、收录过的 SKU 命中、异 SKU 同图进入候选，以及搜索和列表页保持静默。

## 本机底图库

扩展 v2.3.1 使用 8799 服务对比图片。使用保留的图库归档生成本机索引，源目录需要包含元数据和原图：

```powershell
python same-service/server/same_item_server.py --data-dir X:/existing/data --index-library X:/gallery/archive
```

索引生成后重启本机服务。健康检查中的 `gallery` 是索引图片数。原图保持在归档中，索引位于服务数据目录，不进入 Git。网页图按商品角度图、详情图和评论图收集，每轮分批比较最多 36 张有效的美客多图片。请求超时或覆盖不足时，结果明确标注范围。图片指纹只用于提供相似候选，精确 SKU 可以直接确认重复。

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

## 已知边界

- 目录聚合页（`/p/MLMxxxx`）会聚合多卖家，页面类型标 `catalog`，建议用具体商品页识别。
- 主图 dHash 对"同款但完全换角度拍摄"会漏判（属视觉检索固有局限），故 8–14 区间只提示复核。
- 落表到 26.11.17 版 xlsx 不走 openpyxl（会丢 DISPIMG 单元格图），走 WPS/editor-sdk 追加。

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

## 1688 价格抓取（2026-12-03 实测：本机 IP 被风控，改走服务端）

| 通道 | 关键词搜索页 | 图搜 | 详情页(件重尺) | Amazon/Alibaba |
|---|---|---|---|---|
| 本机 curl / playwright / edge-profile-1688 | ❌ 前几次通，之后 x5sec 滑块 | ❌ 必拦 | ❌ | ❌ |
| **WebFetch（服务端出网）** | ✅ **可读**（标题/价格/销量/供应商/offer链接） | ❌ 也拦 | ✅ **可读「商品件重尺」** | ❌ checkpoint |

- 结论：**价格与件重尺都走 WebFetch 抓 1688**，本机浏览器只用于看登录后的东西。
- 图搜（`s.1688.com/youyuan/index.htm?tab=imageSearch`）本机和服务端都被拦，别依赖；改用**关键词精确搜索 + 主图人工比对**。
- 详情页 `detail.1688.com/offer/<id>.html` 的「商品属性」给净重/外形尺寸，「商品件重尺」给包装长宽高/体积/重量 —— 这是 N/O/P/R 的可靠来源，不用去外地网站猜。
- 频率：单次请求间隔 ≥10s，连续 3 次以上必触发滑块。
- AiPrice / 1688官方采购助手 等插件同样是「本机浏览器打开 1688」，受同一 IP 风控，不能当绕行方案。

## 已发现的选品结构问题（2026-12-03）

长杆类手动工具（拉铆枪 300mm、铆钉枪、扳手等）包装盒最小 40×20×5cm = **4000cm³**，
天然突破「体积 ≤2000」红线，即使采购价临界点内（本例 48.9 < 73.61）也会被毙。
这类品要么改判口径（按产品本体体积），要么直接排除。
