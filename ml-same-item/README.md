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
