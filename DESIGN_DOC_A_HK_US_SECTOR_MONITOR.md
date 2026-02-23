# A/HK/US 板块监控与选股系统设计文档（v0.1）

## 1. 目标与范围

### 1.1 目标
- 每天输出 A 股、港股、美股各市场 **Top5 板块**（若休市则取最近一个交易日）。
- 在每个入选板块中输出 **Top5 个股**。
- 对每只入选个股输出买卖点评估：`短线买点` / `中长线买点` / `观察` / `减仓` / `卖点`。
- 目标导向：在可交易约束下争取持续获取超额收益，并控制回撤。

### 1.2 非目标（当前版本）
- 不直接下单。
- 不做分钟级超高频策略。
- 不依赖单一消息源驱动交易（新闻因子仅作为多因子中的一部分，且可降级关闭）。

---

## 2. 研究结论（数据源可行性）

## 2.1 Tushare（主数据源）

### 交易日历
- A 股：`trade_cal`
- 港股：`hk_tradecal`
- 美股：`us_tradecal`

### 板块与成分（核心）
- 跨市场板块定义：`ths_index`（支持 `exchange=A/HK/US`）
- 板块行情：`ths_daily`
- 板块成分：`ths_member`

### A 股增强（行业体系更稳定）
- 申万行业分类：`index_classify`（SW2021）
- 申万行业成分：`index_member_all`
- 申万行业日线：`sw_daily`

### 个股行情/估值/财务
- A 股：`daily_basic`、`fina_indicator`
- 港股：`hk_daily`、`hk_fina_indicator`
- 美股：`us_daily`、`us_fina_indicator`

### 消息/事件（可用于景气度因子）
- 当前权限状态：无 Tushare 资讯接口权限，不作为当前实现路径。
- 可选增强（后续若开通权限）：`news`、`major_news`、`anns_d`、`research_report`、`irm_qa_sh`、`irm_qa_sz`、`cctv_news`。

### 权限与限制（设计必须考虑）
- THS 板块相关接口通常需较高积分（6000+）。
- 港美行情和港美财务指标接口可能需要单独权限。
- 财务接口多为单股票拉取，需批量调度和缓存。

## 2.2 LongPort（补充与校验）
- 交易日：`trading_days`
- K 线：`history_candlesticks_by_offset`
- 计算指标：`calc_indexes`（含 `change_rate`、`turnover_rate`、`volume_ratio`、`pe_ttm_ratio`、`pb_ratio`、`capital_flow`）
- 分钟级资金流：`capital_flow`
- 当前文档体系下主要提供行情与资金流能力，不作为新闻主数据源。

用途定位：
- 补充盘后/盘中强弱与资金流。
- 对 Tushare 行情进行交叉校验。

## 2.3 无 Tushare 资讯权限的替代消息链路（主方案）

### A 股
- 公告主链路：
  - `stock_zh_a_disclosure_report_cninfo`
  - `stock_notice_report`
- 调研与互动补充：
  - `stock_zh_a_disclosure_relation_cninfo`
- 研报与新闻补充：
  - `stock_research_report_em`
  - `stock_news_em`

### 港股
- 交易所公告主链路：
  - HKEXnews `LISTED COMPANY INFORMATION`（按代码、标题、正文检索）。
- 快讯补充：
  - `stock_info_global_futu`
  - `stock_info_global_em`

### 美股
- 监管披露主链路：
  - SEC EDGAR `data.sec.gov/submissions/CIK##########.json`
  - 重点表单：`8-K`、`10-Q`、`10-K`、`6-K`、`20-F`。
- 快讯补充：
  - `stock_info_global_futu`
  - `stock_info_global_em`
  - `stock_info_global_sina`
  - `stock_info_global_cls`

## 2.4 策略研究依据（用于约束因子设计）
- 行业/板块动量在中期（约 3-12 个月）存在可利用延续性，因此板块评分中保留 20/60 日趋势与相对强弱因子。
- 质量因子（盈利能力、稳健财务）长期具有风险调整后收益贡献，因此在板块与个股模型中引入 ROE、利润率、负债相关约束。
- 时序动量与横截面动量在不同市场普遍有效，但会出现“动量崩塌”阶段，因此模型必须内置波动/回撤惩罚与风险状态切换。
- 仅靠估值因子短期容易失效，估值应作为约束项而非唯一选股主轴，因此采用“质量+趋势为主，估值为辅助”的结构。
- 消息与事件对短中期定价有显著影响，但噪声较大，因此采用“来源可信度 + 相关性 + 新颖性 + 时效衰减”的量化框架，并配合反谣言惩罚。

---

## 3. 统一口径与市场抽象

## 3.1 交易日处理
- 每日运行时，先查三市场交易日历，得到每个市场 `latest_trade_date <= run_date`。
- 输出中每个市场可对应不同 `trade_date`（例如周一中国开市、美股因假日休市）。

## 3.2 板块体系
- A 股：
  - 主体系：申万行业（L1/L2）用于稳健行业轮动。
  - 辅体系：同花顺概念（THS）用于主题景气捕捉。
- 港股/美股：
  - 采用 THS 的 HK/US 板块体系（`ths_index + ths_member + ths_daily`）。

## 3.3 可投资标的过滤
- 剔除停牌/无成交/退市状态。
- 流动性门槛（按市场分别设定）：
  - A 股：近 20 日 `amount` 或 `circ_mv` 低分位剔除。
  - 港股：近 20 日成交额过低剔除。
  - 美股：近 20 日成交额过低剔除。

---

## 4. 板块评分体系（Top5 板块）

## 4.1 设计原则
- 只用“可稳定日更”的信号。
- 融合短中期趋势 + 资金活跃度 + 结构广度 + 基本面景气 + 消息景气。
- 明确惩罚高波动和回撤，避免“纯追涨”。
- 所有消息信号必须按发布时间对齐，严格避免未来函数。

## 4.2 因子定义（板块级）
- `F1 趋势强度`：
  - 采用多指标融合，核心由 `T1~T5` 构成（可用于板块指数与个股）：

```text
T1 = Z((MA20_t - MA20_(t-5)) / 5)
T2 = Z( sum_{k=0..9} I(MA20_(t-k) > MA60_(t-k) > MA120_(t-k)) / 10 )
T3 = Z(ADX14_t) * sign(+DI14_t - -DI14_t)
BBWidth_t = (Upper20_t - Lower20_t) / MA20_t
T4 = Z( (BBWidth_t - BBWidth_(t-20)) / max(BBWidth_(t-20), eps) )
Cross_t = I(Close_t 上穿 MA20_t 且 MA20_t > MA60_t)
T5 = Z( sum_{k=0..4} Cross_(t-k) * 0.8^k )
```

  - 趋势子分数：

```text
F1 = 0.25*T1 + 0.20*T2 + 0.20*T3 + 0.20*T4 + 0.15*T5
```

  - 方向门控（防止技术形态和收益方向冲突）：

```text
TrendGate = 1.0 (ret_20d_excess >= 0) else 0.7
F1_final = F1 * TrendGate
```

- `F2 资金活跃`：
  - 板块换手率分位、成交额增速、LongPort 聚合资金流（可用时）。
- `F3 结构广度`：
  - 板块内上涨家数占比、站上 MA20/MA60 占比、创新高占比。
- `F4 基本面景气`：
  - 成分股财务指标聚合：营收同比、净利同比、ROE、毛利率。
- `F5 风险惩罚`：
  - 板块近 20 日波动率、最大回撤、下行偏度。
- `F6 消息景气`：
  - 基于新闻/公告/研报/互动问答的情绪、事件、热度与分歧度综合评分。

## 4.3 消息景气因子（F6）实现细则

### 4.3.1 消息获取与增量抓取
- 采集源（优先级从高到低）：
  - A 股公告/调研：`stock_zh_a_disclosure_report_cninfo`、`stock_notice_report`、`stock_zh_a_disclosure_relation_cninfo`
  - A 股新闻/研报：`stock_news_em`、`stock_research_report_em`
  - 港美新闻/快讯：`stock_info_global_futu`、`stock_info_global_em`、`stock_info_global_sina`、`stock_info_global_cls`
  - 港股公告：HKEXnews（上市公司公告检索页抓取）
  - 美股监管披露：SEC EDGAR `submissions` API（`8-K/10-Q/10-K/6-K/20-F`）
  - （可选）若后续开通 Tushare 权限，再并入 `news/major_news/anns_d/research_report`
- 采集频率：交易时段每 30 分钟增量拉取，收盘后做当日补齐。
- 去重规则：`hash(title + pub_time + source + url_or_content_digest)`。

### 4.3.2 检索与归因（消息映射到板块）
- `ticker-level`：通过股票代码、简称、别名词典（A/HK/US）做实体识别。
- `sector-level`：通过行业关键词词典 + 向量检索（embedding）计算与板块主题相似度。
- 归因权重：

```text
Rel = 0.6 * EntityMatchScore + 0.4 * SemanticSimilarity
```

- 多板块命中时，按 `Rel` 归一分摊消息影响。

### 4.3.3 情绪与事件量化
- 情绪分数 `Sent ∈ [-1, 1]`：金融语料微调模型输出。
- 事件分数 `EventAlpha ∈ [-1, 1]`：事件分类后映射分值。
  - 正向事件：业绩超预期、上调指引、政策扶持、订单高增。
  - 负向事件：业绩爆雷、监管处罚、下调指引、诉讼/信用风险。
- 来源可信度 `SrcWeight`（建议）：
  - 交易所公告 `1.00`
  - 头部券商研报 `0.85`
  - 主流媒体长文 `0.75`
  - 快讯/转述 `0.55`
- 新颖性 `Novelty = 1 - max(similarity with last 7d messages)`。
- 时效衰减 `Decay = exp(-Δt / τ)`，`τ` 可设 24h（短线）或 72h（中线）。

### 4.3.4 板块新闻得分聚合
对任一消息 `m`：

```text
Impact_m = Rel_m * SrcWeight_m * Novelty_m * Decay_m * (0.6*Sent_m + 0.4*EventAlpha_m)
```

板块层聚合：

```text
Impact_1d = sum(Impact_m, window=1d)
Impact_3d = sum(Impact_m, window=3d)
Impact_7d = sum(Impact_m, window=7d)
Buzz = Z(log(1 + message_count_1d))
Disagreement = Z(std(Sent_m, window=1d))
RumorPenalty = Z(unverified_ratio_1d)
F6 = Z(0.55*Impact_1d + 0.25*Impact_3d + 0.10*Impact_7d + 0.10*Buzz - 0.10*Disagreement - 0.10*RumorPenalty)
```

## 4.4 标准化与合成
- 所有因子做横截面去极值（MAD）+ z-score 标准化。
- 合成分数：

```text
SectorScore =
  0.24 * F1_final(趋势强度)
  + 0.16 * F2(资金活跃)
  + 0.15 * F3(结构广度)
  + 0.20 * F4(基本面景气)
  + 0.15 * F6(消息景气)
  - 0.10 * F5(风险惩罚)
```

## 4.5 市场状态自适应权重
- `Risk-On`（基准指数 > MA60 且波动中低）：提升趋势与资金权重。
- `Risk-Off`（基准指数 < MA60 或波动抬升）：提升质量与风险惩罚权重。
- `Event-Driven`（消息冲击高且扩散快）：短期提高 `F6` 权重，但设置单日上限，防止情绪过热。

---

## 5. 个股评分体系（板块内 Top5）

## 5.1 因子定义（个股级）
- `S1 相对强弱`：
  - 个股对所属板块的 5/20/60 日超额收益（alpha momentum）。
- `S2 交易活跃`：
  - `turnover_rate`、`volume_ratio`、成交额趋势、资金净流（可得时）。
- `S3 基本面质量`：
  - ROE、净利率、营收/净利同比、资产负债率改善。
- `S4 估值性价比`：
  - PE/PB/PS 相对本板块分位（避免极端高估）。
- `S5 稳定性`：
  - 波动率、回撤、跳空风险。

## 5.2 合成公式

```text
StockScore =
  0.30 * S1(相对强弱)
  + 0.20 * S2(交易活跃)
  + 0.25 * S3(基本面质量)
  + 0.15 * S4(估值性价比)
  - 0.10 * S5(稳定性风险)
```

板块内按 `StockScore` 排序，取 Top5。

---

## 6. 买卖点评估（短线 + 中长线）

## 6.1 短线买点（T+1~2周视角）
触发条件（建议满足 4/5）：
- 所属板块 `SectorScore` 位于市场前 20% 且上升。
- 个股趋势结构强（`T1/T2/T3` 中至少 2 项为正）。
- 近 5 日相对板块超额收益为正。
- 成交量放大（`volume_ratio > 1.2` 或换手率显著提升）。
- 所属板块 `F6` 为正，且 `RumorPenalty` 不高于市场中位数。

短线卖点/减仓：
- 跌破 MA20 且放量。
- 或 5-10 日快速冲高后出现放量长上影/反转信号。
- 或所属板块从前 20% 快速跌出前 50%。

## 6.2 中长线买点（1~6月视角）
触发条件（建议满足 4/5）：
- 价格 > MA60 > MA120（趋势多头）。
- 所属板块连续多期处于前 30%。
- 最近 2-4 个财务报告期中：营收/净利同比为正且有改善。
- ROE/ROA 位于板块中上分位。
- 估值不在历史和同业极端高位（如分位 < 90%）。
- `F6` 的 20 日均值为正（避免基本面改善但消息持续负反馈的标的）。

中长线卖点：
- 连续两个报告期景气恶化（增长转负或显著下滑）。
- 价格跌破 MA120 且相对板块弱势持续。
- 估值极端高位 + 趋势破坏（先减仓，后确认卖点）。

## 6.3 离散标签映射
- `短线买点`：`StockScore >= 80` 且短线条件满足。
- `中长线买点`：`StockScore >= 75` 且中长线条件满足。
- `观察`：`60 <= StockScore < 75`。
- `减仓`：`45 <= StockScore < 60` 或风险信号触发。
- `卖点`：`StockScore < 45` 且趋势/基本面恶化确认。

---

## 7. 系统架构

## 7.1 分层
- `ingest`：Tushare/LongPort 采集（重试、限流、审计日志）。
- `warehouse`：原始层（raw）/标准层（clean）/特征层（feature）。
- `news-intel`：消息清洗、实体识别、情绪与事件分类、归因打分。
- `factor-engine`：板块与个股因子计算。
- `ranking-engine`：打分、排序、标签生成。
- `serving`：API + 报表 + 可视化看板。

## 7.2 建议数据表
- `dim_market(market, timezone, currency)`
- `dim_sector(sector_id, market, source, sector_name, level)`
- `map_sector_constituent(sector_id, ts_code, in_date, out_date, is_new)`
- `fact_price_daily(ts_code, trade_date, open, high, low, close, vol, amount, ...)`
- `fact_sector_daily(sector_id, trade_date, close, pct_change, vol, turnover_rate, ...)`
- `fact_financial(ts_code, period, roe, revenue_yoy, netprofit_yoy, debt_ratio, ...)`
- `fact_news_raw(news_id, pub_time, source, title, content, url, lang, raw_json)`
- `fact_news_entity(news_id, ts_code, sector_id, rel_score, sentiment, event_type, event_alpha, novelty, src_weight)`
- `fact_sector_news_daily(sector_id, trade_date, impact_1d, impact_3d, buzz, disagreement, rumor_penalty, f6)`
- `fact_signal(trade_date, market, sector_rank_json, stock_rank_json, label_json)`

## 7.3 调度
- 日内增量：每 30 分钟拉取一次消息并更新 `F6` 快照。
- 每日固定跑批（建议 UTC 01:00 + UTC 13:00 双批次）：
  - 批次 1：覆盖 A/HK 收盘后更新。
  - 批次 2：覆盖 US 收盘后更新。
- 对外展示时统一取“各市场最近交易日”快照。

---

## 8. 输出接口（面向前端/看板）

### 8.1 Snapshot API
- `GET /v1/market/snapshot?date=YYYY-MM-DD`
- 返回结构：
  - `market`
  - `effective_trade_date`
  - `top_sectors[5]`：分数、因子分解、趋势状态
  - `top_stocks_per_sector[5x5]`：分数、买卖点标签、关键指标

### 8.2 解释性字段（必须）
- 板块入选原因 Top3（例如：`20日超额收益高`、`广度扩张`、`资金净流入`）。
- 板块消息解释 Top3（例如：`政策催化`、`业绩上修`、`高可信度公告密集`）。
- 个股标签依据 Top3（例如：`站上MA20`、`ROE改善`、`相对板块强势`）。

---

## 9. 回测与验收标准

## 9.1 回测框架
- 频率：日频，周调仓（可对比日调仓）。
- 组合：
  - 先选各市场 Top5 板块；
  - 每板块选 Top5 个股；
  - 等权或风险平价权重。
- 基准：
  - A 股：沪深 300 / 中证全指
  - 港股：恒生指数
  - 美股：标普 500

## 9.2 交易成本与约束
- 显式加入手续费、滑点、印花税（按市场差异化）。
- 个股权重上限、行业集中度上限、单日换手上限。

## 9.3 指标
- 年化收益、超额收益、Sharpe、Sortino、最大回撤、Calmar、胜率。
- 稳健性：滚动窗口、牛熊分段、参数敏感性分析。

## 9.4 最低验收线（建议）
- 三市场聚合组合：长期超额收益为正。
- 相对基准：Sharpe 改善，且最大回撤不显著恶化。

## 9.5 新闻因子专项验收
- 预测有效性：`F6` 对未来 1/5/20 日收益的 IC 为正，且在多市场中方向一致。
- 事件研究：高 `F6` 分位板块在事件窗内（T+1~T+5）平均超额收益显著高于低分位。
- 稳健性：剔除单一来源后（如仅去掉研报）表现不应崩塌，避免来源依赖。
- 时效性：按“发布时间晚于收盘则计入下一交易日”进行回测，杜绝未来函数。

---

## 10. 风险与待确认项

- THS 港美板块成分覆盖度需做一次完整抽样验证。
- 港美财务指标接口权限成本较高，需预算确认。
- 港美个股新闻覆盖可能不均衡，需引入补充源（如交易所公告/公司 IR/RSS）以降低样本偏差。
- 爬虫类消息源存在页面结构变更风险，需要监控失败率和自动回退源。
- 非官方媒体快讯噪声高，必须通过 `SrcWeight` 和 `RumorPenalty` 做抑制。
- 不同市场财务口径差异大，需统一标准化映射字典。
- 策略存在风格失效风险，需要在线监控并做权重自适应。

---

## 11. 分阶段实施计划

- `P0（1周）`：权限核验 + 数据联通 + 交易日历与板块字典落库。
- `P1（1-2周）`：板块/个股因子引擎 + 每日 Top5 结果产出。
- `P2（1周）`：替代消息链路接入（AKShare/HKEX/SEC/LongPort）+ `F6` 因子引擎。
- `P3（1周）`：买卖点标签引擎 + 消息解释性输出。
- `P4（1-2周）`：回测、参数校准、风险控制上线。
- `P5（持续）`：扩展多语言消息源并迭代事件分类器。

---

## 12. 本版建议结论

- 行情与板块先以 **Tushare 为主、LongPort 为辅**；消息因子在无权限阶段走 **AKShare + 交易所公告 + SEC** 替代链路。
- 板块选择升级为“趋势 + 景气 + 资金 + 消息 + 风险”五维综合评分。
- 个股选择强调“相对强弱 + 基本面质量 + 估值约束”，避免纯题材追涨。
- 买卖点分为短线与中长线两条逻辑，输出标签必须可解释、可回测、可迭代。

---

## 13. 参考资料（Research Sources）

### 数据接口
- Tushare 文档总览：<https://tushare.pro/document/2?doc_id=14>
- LongPort OpenAPI（Quote 包）：<https://open.longportapp.com/zh-CN/docs/quote/pull/quote-package/>
- LongPort 个股资讯：<https://open.longportapp.com/zh-CN/docs/quote/pull/news/>
- LongPort 个股公告：<https://open.longportapp.com/zh-CN/docs/quote/pull/announcements/>
- SEC EDGAR APIs：<https://www.sec.gov/search-filings/edgar-application-programming-interfaces>
- AKShare 股票数据接口总览：<https://akshare.akfamily.xyz/data/stock/stock.html>
- 巨潮资讯（A 股公告检索入口）：<http://www.cninfo.com.cn/new/index>
- HKEXnews（港股公告检索入口）：<https://www.hkexnews.hk/index.htm>

### 因子与策略研究
- Jegadeesh, Narasimhan; Titman, Sheridan (1993), *Returns to Buying Winners and Selling Losers*: <https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1993.tb04702.x>
- Moskowitz, Tobias J.; Grinblatt, Mark (1999), *Do Industries Explain Momentum?*: <https://onlinelibrary.wiley.com/doi/10.1111/0022-1082.00146>
- Novy-Marx, Robert (2013), *The Other Side of Value: The Gross Profitability Premium*: <https://www.nber.org/papers/w15940>
- Asness, Clifford S. et al. (2018), *Quality Minus Junk*: <https://www.nber.org/papers/w24419>
- Moskowitz, Tobias J.; Ooi, Yao Hua; Pedersen, Lasse H. (2010), *Time Series Momentum*: <https://www.nber.org/papers/w16448>
