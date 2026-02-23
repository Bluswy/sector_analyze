# Sector Backtest Framework

独立回测与超参优化框架（不修改 `app/strategy_engine.py` 等现有策略实现）。

## 目录
- `configs/search_space.yaml`: 参数搜索空间、约束、成本模型、walk-forward 设置。
- `configs/optimized_params.yaml`: 运行后输出的最优参数。
- `reports/backtest_report.json`: 结构化回测报告。
- `reports/backtest_report.md`: 可读版回测报告。
- `reports/signal_panel_A.csv.gz`: 逐日策略信号缓存。
- `scripts/run_sector_hyperopt_backtest.py`: 主入口。

## 运行
```bash
python backtest_framework/scripts/run_sector_hyperopt_backtest.py
```

首次运行会逐日调用现有 `StrategyEngine` 生成信号面板；之后默认复用缓存，加速迭代。强制重算信号：

```bash
python backtest_framework/scripts/run_sector_hyperopt_backtest.py --force-refresh-signals
```

## 策略线
- `short_weekly`: 短期周频
- `long_biweekly`: 长期双周
- `long_monthly`: 长期月频

并对 long 线输出频率扰动对比（双周 <-> 月频）结果，选择鲁棒性更高者。

