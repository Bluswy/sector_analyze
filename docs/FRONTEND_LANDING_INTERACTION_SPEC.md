# 投资平台落地页前端交互设计文档

## 1. 目标与范围

### 1.1 目标
- 构建一个专业深色模式投资平台落地页，展示 A/HK/US 三市场板块与个股机会。
- 默认展示每个市场最近交易日（休市自动回退）的 Top5 板块与板块内 Top5 个股。
- 展示板块选择原因、相关新闻、个股信号与评分解释。
- 对接当前已实现后端 API，形成可直接开发的前端实现规范。

### 1.2 非目标
- 不在前端展示后台配置态信息（如 config hash、fundamental mode）。
- 不包含交易下单能力。
- 不包含用户权限系统设计。

## 2. 页面信息架构（IA）

1. 顶部导航区
- 品牌 Logo / 产品名
- 市场切换 Tab：A / HK / US
- 日期选择器（默认今天）
- 刷新按钮：刷新最新交易日数据

2. 市场总览区（首屏）
- 当前市场 Top5 板块卡片
- 卡片显示：综合分、短期分、长期分、短长期趋势状态

3. 核心分析区（三栏）
- 左栏：Top5 板块列表（支持综合/短期/长期排序切换）
- 中栏：板块详情（F1~F6、选择原因、新闻原因）
- 右栏：板块 Top5 个股（stock_score、信号标签、S1~S5、信号原因）

4. 新闻情报区
- 展示当前板块相关新闻（最多 10 条）
- 按 relevance_score + quality_score 排序
- 展示标题、来源、发布时间、情绪、why_related、摘要

5. 底部区
- 数据说明与风险提示
- 更新时间与错误信息（非配置信息）

## 3. 视觉与交互原则

### 3.1 深色主题
- 背景：`#0B1020`
- 容器：`#111A2E`
- 主文本：`#E6EDF7`
- 次文本：`#9FB0C7`
- 正向：`#25C685`
- 负向：`#FF6B6B`
- 中性：`#F5C04A`
- 边框：`#22314F`

### 3.2 交互原则
- 单击板块即刷新“个股 + 新闻 + 板块详情”。
- 切市场后自动选中该市场第一板块。
- 刷新按钮期间禁用重复点击，展示 loading。
- 接口失败显示局部错误态，不阻断整个页面。

## 4. 组件清单与职责

| 组件 | 职责 | 关键输入 | 关键输出 |
|---|---|---|---|
| `TopNav` | 市场切换、日期选择、触发刷新 | 当前市场、日期 | 市场变更事件、刷新事件 |
| `MarketSnapshotCards` | 展示 Top5 板块摘要卡 | sectors list | 选中 sector_id |
| `SectorRankingPanel` | 板块榜单与排序维度切换 | sectors list | 排序模式、选中 sector_id |
| `SectorDetailPanel` | 展示 F1~F6 + 选择原因 | sector detail | 无 |
| `StockTopPanel` | 展示板块 Top5 个股 | stocks list | 选中 symbol（后续扩展） |
| `SectorNewsPanel` | 展示板块新闻列表 | news list | 点击新闻跳转 |
| `GlobalToast` | 错误/成功提示 | message | 无 |

## 5. API 对接映射（全量）

| API | 方法 | 用途 | 前端触发时机 |
|---|---|---|---|
| `/api/v1/snapshot` | GET | 首屏三市场快照与默认数据 | 首次加载、刷新后 |
| `/api/v1/markets/{market}/sectors/top` | GET | 当前市场板块榜 | 切市场、切日期 |
| `/api/v1/markets/{market}/sectors/hot` | GET | 热点榜（可选视图） | 用户切换到“热点”模式 |
| `/api/v1/markets/{market}/sectors/{sector_id}/stocks/top` | GET | 板块 Top5 个股 | 选中板块时 |
| `/api/v1/markets/{market}/sectors/{sector_id}/news` | GET | 板块新闻 TopN | 选中板块时 |
| `/api/v1/refresh/daily` | POST | 手动刷新最新交易日 | 点击刷新按钮 |
| `/api/v1/meta/trading-date` | GET | 交易日兜底校验 | 切市场/日期时可选调用 |
| `/api/v1/meta/config-version` | GET | 内部调试与健康检查，不展示 | 启动时可调用，不渲染 |
| `/api/v1/openapi.json` | GET | 前端类型生成/契约校验 | 构建阶段或开发阶段 |

## 6. 关键数据字段（UI 绑定）

### 6.1 板块
- `sector_id`
- `sector_name`
- `rank`
- `sector_score`
- `short_term_score`
- `long_term_score`
- `short_term_rank`
- `long_term_rank`
- `trend_state`
- `short_term_trend_state`
- `long_term_trend_state`
- `factor_breakdown.f1~f6`
- `selection_reasons[]`
- `news_reasons[]`

### 6.2 个股
- `symbol`
- `name`
- `stock_score`
- `signal_label`
- `score_breakdown.s1~s5`
- `signal_reasons[]`

### 6.3 新闻
- `news_id`
- `title`
- `summary`
- `source`
- `published_at`
- `sentiment`
- `relevance_score`
- `quality_score`
- `why_related`
- `url`

## 7. 状态管理与请求编排

### 7.1 页面状态
- `activeMarket`: A/HK/US
- `activeDate`: YYYY-MM-DD
- `activeSectorId`
- `sectorSortMode`: `composite | short | long | hot`
- `snapshotData`
- `marketSectors`
- `sectorStocks`
- `sectorNews`
- `loading`: 页面级与模块级
- `error`: 页面级与模块级

### 7.2 请求顺序
1. 初始化
- 并发请求：`snapshot`
- 按当前市场取默认第一板块，再并发请求：`stocks/top` + `news`

2. 切市场
- 请求：`markets/{market}/sectors/top`
- 选第一板块，请求：`stocks/top` + `news`

3. 切板块
- 并发请求：`stocks/top` + `news`

4. 点击刷新
- 请求：`refresh/daily`
- 成功后重新执行初始化流程

## 8. 异常态与空态

1. 市场休市
- 展示 `effective_trade_date`，并在标题下提示“当前为最近交易日数据”。

2. 无板块数据
- 展示空态文案：“当前日期暂无可用板块数据”。

3. 新闻为空
- 展示空态文案：“当前窗口无高相关新闻”。

4. 接口失败
- 保留上一次成功数据，局部区域提示错误，支持重试按钮。

## 9. 性能与体验要求

1. 请求
- 切板块时个股与新闻并发请求。
- 对同一 `market + date + sector_id` 做前端缓存（建议 TTL 60 秒）。

2. 渲染
- 板块卡片与新闻列表可做骨架屏。
- 首屏目标：接口返回后 1 秒内完成可交互渲染。

3. 容错
- 所有时间字段统一格式化。
- 对缺失字段显示 `-`，不抛前端异常。

## 10. 开发里程碑

1. M1：页面框架与主题
- 完成布局、深色主题、基础组件壳

2. M2：核心接口联通
- 打通 snapshot / sectors / stocks / news / refresh

3. M3：交互打磨
- 排序切换、加载态、错误态、空态

4. M4：验收与发布
- 契约测试、回归测试、性能检查

## 11. 验收标准

1. 功能验收
- 三市场可切换并展示 Top5 板块与 Top5 个股。
- 板块原因、新闻原因、个股信号原因完整渲染。
- 刷新按钮可触发后端刷新并自动重载页面数据。

2. 接口验收
- 文档列出的 API 均已接入。
- 参数错误与接口失败时页面可恢复、可重试。

3. 视觉验收
- 全局深色主题一致，无高亮冲突。
- 移动端（<=768px）可用，无关键信息丢失。
