# ⚠️ 本分支已归档（2026-12-04）

**不要再在这里改插件代码。** 用户已拍板（选 A）：同款识别只保留一套实现。

## 结论

| 能力 | 现在的归属 |
|---|---|
| Edge 插件（识别 / 判重 / 浮层 / 通知） | 分支 `product-image-match` 的 `edge-extension/`（v2.1.1，已合并本分支的识别逻辑，含本分支的 FULL 判定 `MLX.shipJudge`） |
| 本机 8799 去重服务（SKU + 主图 dHash） | 同分支 `edge-extension/` 已内置（manifest 描述含「本机服务两级去重（SKU+主图dHash）」） |
| 46 列利润表落表管线 | 同分支 `profit-sheet/`（2026-12-04 并入，commit `5365fd6`，回归 55 项全绿） |

## 为什么归档

同一件事曾有两套并行实现：

- 本分支 `ml-same-item/ext`：商品页浮层 + 本机 8799 服务，SKU 去重 + 主图 dHash
- `product-image-match` 的 `edge-extension`：SKU 集合级判定（1762 条自有库）+ 图库集合比对 + 通知

两套判定口径不同，同一商品可能得出不同结论。已按仓库 `.ai-sync/board.json` 的约定**以 `product-image-match` 为准**，
本分支只把对方没有的部分（利润表落表管线）搬过去，识别逻辑不再重复维护。

本地 `ext/` 目录已由协作方重命名为 `ext_disabled_20261203/` 停用。

## 历史价值

本分支保留了 2026-11/12 的原始实现与踩坑记录，需要追溯时看这里：

- `ext/lib.js` 的 `shipJudge()`：FULL 判定必须按原话短语「Almacenado y enviado por Full」，
  且新版 PDP 把它放在 `.ui-pdp-stock-and-full`（不在 `shipping-section` / `fulfillment-info` 里）——
  只按 `fulfillment-info` 找会把 FULL 商品全判成非 FULL。该修复已并入主分支。
- `ext/content.js`：图片按资产 ID 去重（`D_Q_NP_` 缩略图与 `D_NQ_NP_` 大图同 key）。
