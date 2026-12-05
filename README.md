# CreditBond AI

每日发布一份多模型版日报，包含基线模型、近期拟合模型、公式估计＋模型纠错和精选低频旁路。邮件附 2 页 A4 PDF，启用 `--attach-html` 时另附同版 HTML。服务商受理后登记实发预测，同日重跑会检查已有回执。

## 生产日报的交易日口径

北京时间发报当天算第1个交易日。日报使用前一个银行间现券交易日的真实日终估值，结果取第5个交易日日终。无论邮件何时发出，起点都相同。以2026年11月17日为例，起点是16日日终，第1至5天是17、18、19、20、23日，结果取23日日终。

多模型版基线使用原有的 12 个成员。近期拟合模型将同版基线的三项概率与三个年度模型的平均概率各取一半。多模型版新增的公式先用信用和国债曲线估计五日收益率变化，再由三个网络分别修正并合成概率；当前已登记的纠错权重适用于2026年。所有模型组共用当期标准输入。[基线成员](configs/production_models.json) · [近期拟合推理](creditbond_ai/period_fit.py) · [公式估计＋模型纠错](creditbond_ai/formula_residual.py)

北京时间20:35计划核对第五个交易日的DM日终原值。后续日报列出每组最新到期成绩与累计方向正确率，多模型版另列三组共同实发期间的正确率。收益率恰好持平的期限从方向分母扣除。收盘任务通过服务商回执恢复原预测，缺少当期原值时保留待结算，之后补算。[实发结算](creditbond_ai/paired_delivery.py) · [日终原值采集](creditbond_ai/closeout.py)

两组共用同一份前收盘输入。系统核验实际开市日、13条曲线的估值及收件记录、连续60个开市日的特征和模型实际读取的文件。前收盘不齐时停止发报。定时任务按北京日期识别周末开市，早间数据未齐时下午再检查。[交易日历](configs/interbank_trading_calendar.csv)

宏观指标取估值日北京时间17:30已公布且已收到的版本。两次定时运行也查询七项宏观序列到运行当天，已发过当天邮件时仍可留下新收件时间。经独立入口保留的DM原始响应与回执按登记哈希逐件验证，再合入同一观察库。生产工作流通过 `CREDITBOND_VERIFIED_EDB_RECEIPTS` 读取私有原件。相同载荷保留有证据的最早实收时间，数值或发布时间变动分别入账。[已登记回执](configs/verified_edb_receipts.json)

目前已核日历到2027年12月31日（2027年依据国务院办公厅《关于2027年部分节假日安排的通知》国办发明电〔2026〕10号及银行间现券调休开市口径编入，待外汇交易中心发布2027年正式本币市场节假日通知后复核确认）。下一次跨年五日终点在2027年12月下旬跨入2028年。若任一端点超出已核范围，生产任务会停止。

本项目是基于此前 `AIMODEL.zip` 构想形成的本地神经网络 v2：用 DM API 自动拉取宏观、利率、信用债和资金面数据，训练本地时序模型，预测未来 X 天信用债收益率方向。

## 它是不是真 AI？

是。当前版本的预测器是本地神经网络：

- 输入是过去 `window` 天的多因子时间序列。
- 模型通过反向传播学习权重，不使用手写的择时规则。
- 输出是 `看空 / 看多 / 震荡` 三类概率。
- 保存的 `model.pt` 是真实神经网络权重。

项目里仍然会有“量化研究”组件，例如标签定义、时间切分、标准化、回测 proxy。这些不是预测规则，而是让神经网络知道训练目标、并验证它有没有用的实验框架。

标签定义沿用此前约定：

- `看空`: 未来 X 天目标信用债收益率上行超过阈值，债券价格承压。
- `看多`: 未来 X 天目标信用债收益率下行超过阈值，债券价格受益。
- `震荡`: 未来变化落在阈值以内。

阈值默认用历史 `abs(未来收益率变化)` 的 60% 分位数，可用 `--theta-quantile` 调整。

## 快速自检

```powershell
python -m creditbond_ai.cli make-demo --out data/demo_creditbond.csv
python -m creditbond_ai.cli compare --data data/demo_creditbond.csv --target-col credit_aaa_1y_yield --out-dir models/demo_compare --horizon 5 --window 60 --epochs 5 --models lstm,gru,tcn,transformer
python -m creditbond_ai.cli train --data data/demo_creditbond.csv --target-col credit_aaa_1y_yield --model tcn --out-dir models/demo --horizon 5 --window 60 --epochs 5
python -m creditbond_ai.cli predict --model-dir models/demo --data data/demo_creditbond.csv --out reports/demo_prediction.json
```

比较输出在 `models/demo_compare/comparison.csv`。单个模型训练输出在 `models/demo`：

- `model.pt`: PyTorch 模型
- `scaler.joblib`: 训练集拟合的标准化器
- `metrics.json`: 分类指标和方向回测 proxy
- `test_predictions.csv`: 测试集逐日预测
- `backtest_proxy.png`: 简化方向回测曲线

## 可选神经网络

当前可直接比较四类模型：

- `lstm`: 长短记忆网络，稳健基线，适合小样本。
- `gru`: 门控循环网络，参数更少，常常比长短记忆网络更快。
- `tcn`: 时序卷积网络，并行度高，更适合 4090 这类显卡。
- `transformer`: 注意力模型，并行度高，但更吃数据，样本少时更容易过拟合。

建议先运行 `compare`，再选综合表现最稳的模型进入正式研究。

## 每日生产模型

多模型版在四个期限各运行 GRU、TCN、Transformer 三个基线成员。每日金本核验与近期拟合计算均按本期版本选择成员。冻结清单 `configs/production_models.json` 继续登记两个架构的历史资产。单模型多种子版的权重与原始实发记录保留，已发预测继续按其原到期日结算。

## 主线数据流程：DM API 全接管

后续日常使用不再依赖 Wind 手工导出 CSV。标准流程是：

1. 用 DM API 按配置表批量拉取指标原始数据，并把每次观察写入 SQLite 版本台账。
2. 按中国时区、07:56 截止时间、`publish_time` 或缺失时20日保守滞后生成防穿越宽表；只向前填充。
3. 生成业务日增强特征，再按四条核心曲线共同估值日形成唯一标准特征表，并检查全部12条入模曲线日历完整。
4. 多模型版从标准特征文件计算当期预测，前收盘验收通过后接入精选旁路并生成日报。

标准链版本为 `dm-canonical-pit-v1`。过滤前中间表是 `dm_features_business_latest.csv`，实际预测文件是 `dm_features_latest.csv`。当前checkpoint兼容发布台账为 `configs/dm_checkpoint_release_ledger.csv`；它用于复现训练口径，不代表真实历史 first-seen。

已接入的 DM EDB 示例：

```powershell
python -m creditbond_ai.cli dm-fetch-data-batch --config configs/dm_edb_minimal_real.csv --out-dir data/dm_raw/edb_minimal_real
python -m creditbond_ai.cli dm-edb-to-wide --input data/dm_raw/edb_minimal_real --out data/dm_processed/edb_minimal_wide.csv --dictionary-out data/dm_processed/edb_minimal_dictionary.csv --model-ready-out data/dm_processed/edb_minimal_model_ready.csv
```

自动研究流水线示例：

```powershell
python -m creditbond_ai.cli auto-research --data data\dm_processed\creditbond_plus_edb_minimal_features.csv --target-col "中债中短期票据到期收益率(AAA):3年" --out-dir models\auto_research_AAA3Y_h5_formal --horizon 5 --window 60 --epochs 40 --models gru,tcn,transformer --importance-repeats 5 --device cuda
```

每日 DM 更新和预测：

```powershell
.\scripts\run_daily_dm_update.ps1
```

运行后优先打开 `data\dm_daily\reports\daily_dm_update_report.html`，这是面向普通读者的一页式可视化报告。

首次验证可只抓最近一段：

```powershell
.\scripts\run_daily_dm_update.ps1 -StartDate "2025-01-01"
```

说明：`prepare-wide`、`merge-exports` 等 CSV 命令仍保留，用于历史文件导入、临时补数和调试，不作为后续主线。

## 历史 CSV 兼容入口

如果只有历史 CSV，仍可先用清洗工具转成模型表；但新增和日常数据应优先进入 DM API 配置表。

## RTX 4090

代码会自动使用显卡：`--device auto` 会在 `torch.cuda.is_available()` 为真时走显卡。当前环境已切换到 `torch 2.9.0+cu128`，可以识别 RTX 4090；正式训练建议显式传入 `--device cuda`。

## 风控提醒

这不是交易建议生成器，而是一个研究和决策辅助框架。`backtest_proxy` 是基于收益率方向和久期近似的 proxy，不等于真实组合收益；正式使用前需要加入交易成本、久期、评级/期限分层、流动性和人工风控规则。
