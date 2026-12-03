# 信用债 AI 日报云端化方案

## 为什么不直接放进 Cloudflare Worker

隔壁 `ALL` 里的网页项目主要是这套结构：

- Cloudflare Pages：展示网页。
- Cloudflare Worker / Pages Functions：做轻量 API、定时触发、发邮件。
- Resend：负责邮件发送，API Key 放在 Secret 中。

这套结构适合“展示”和“发送”，但不适合直接运行我们当前的信用债 AI 主流程。原因是主流程依赖 Python、PyTorch、DM 的 wheel 包、模型权重和本地文件流水线；这些更适合跑在 GitHub Actions、云服务器或你本机，而不是塞进 Worker。

## 推荐架构

1. GitHub Actions 每个自然日北京时间07:56检查，14:15检查是否需要补报。
2. 按银行间现券日历判断是否开市，计入周末开市场次。
3. 在开市日调用 DM API，逐项核对前一个开市日日终估值与收件记录。
4. 跑 3年、5年、10年、20年各期限模型。
5. 生成 HTML 日报、PDF 日报、网页发布目录。
6. 通过 Resend 发邮件：正文可直接阅读，同时附带 PDF。
7. 如果配置了 Cloudflare Secret，再把 `output/site` 直接部署到 Cloudflare Pages。

## 已新增的脚本

- `scripts/run_cloud_daily_report.py`：云端友好的总入口。
- `scripts/build_daily_report_pdf.py`：从日报 JSON 生成 PDF。
- `scripts/publish_daily_site.py`：生成 Cloudflare Pages 可发布目录。
- `scripts/daily_report_utils.py`：日报展示、格式化和汇总工具。
- `.github/workflows/daily-creditbond-ai.yml`：GitHub Actions 定时任务。

## 需要在 GitHub Secrets 里配置

必需：

- `INNO_APP_KEY`
- `INNO_APP_SECRET`
- `RESEND_API_KEY`
- `RESEND_FROM`

可选：

- `RESEND_TO` 是自动日报的完整收件人名单。在[仓库 Actions Secrets 设置](https://github.com/Tempest07/CreditBond-AI-Daily/settings/secrets/actions)中维护，每行一个邮箱，也可用英文逗号分隔。每封邮件最多 50 个不同地址；所有收件人可看到 To 名单。
- `CLOUDFLARE_API_TOKEN`
- `CLOUDFLARE_ACCOUNT_ID`

如果要自动上 Cloudflare Pages，需要先创建一个 Pages 项目，建议项目名：

```text
creditbond-ai-daily
```

## 和 ALL 网页入口的衔接

如果希望以后通过 `tempest07.com/creditbond-ai/` 访问，可以在：

```text
C:\Users\weiqi\Documents\ALL\tempest07-home\gateway-worker.js
```

的 `ROUTES` 里追加：

```js
{
  prefix: "/creditbond-ai",
  origin: "https://creditbond-ai-daily.pages.dev",
}
```

这一步属于已有线上入口的生产路由变更，建议等 Pages 项目先部署成功后再改。

## 本地验证命令

```powershell
python scripts\build_daily_report_pdf.py --json-report data\dm_daily_master_curve_2020\reports\daily_dm_update_report.json
python scripts\publish_daily_site.py --json-report data\dm_daily_master_curve_2020\reports\daily_dm_update_report.json --html-report data\dm_daily_master_curve_2020\reports\daily_dm_update_report.html --pdf output\daily_reports\creditbond_ai_daily_2026-06-29.pdf
python scripts\send_daily_report_resend.py --dry-run --json-report data\dm_daily_master_curve_2020\reports\daily_dm_update_report.json --report data\dm_daily_master_curve_2020\reports\daily_dm_update_report.html --pdf output\daily_reports\creditbond_ai_daily_2026-06-29.pdf
```

## 运行口径

自动任务的起点为发报日前一个银行间交易日日终。发报日算第1天，第5个开市日日终验收。比如11月17日的日报，起点是16日日终，终点是23日日终。两个定时检查共用同日送达记录。手动运行默认仅验证并生成报告；对已送达日手动执行正式流程只刷新网站。

正式发送要求仓库 Actions Secret `RESEND_TO` 含有非空收件地址。`--skip-email` 可用于本地双版演练。

### 精选旁路的冷启动与账本

两版共用一个旁路。云端在两版模型、标准输入和当期收盘门禁全部通过后计算一次，再把相同决策写入两版日报。完整输入快照在私有账本中，公开报告只展示状态、阈值、方向和统计。

| Actions Secret | 用途 |
|---|---|
| `CREDITBOND_SHADOW_CURVES_1`、`CREDITBOND_SHADOW_CURVES_2`、`CREDITBOND_SHADOW_CURVES_3` | 按序拼接八列曲线预热种子的标准 Base64 字符串，解码为 `curves_8.csv.gz` |
| `CREDITBOND_SHADOW_NCD` | 经逐批收件回执核验的 `ncd_aaa_1y.csv.gz`，标准 Base64 |
| `CREDITBOND_SHADOW_KEY` | 单独生成的 32 字节随机密钥，标准 Base64，用于 AES-256-GCM 账本交接 |

首个 runner 把两份种子解到临时私有目录，逐项校验模块内固定的 SHA-256。本地可用 `CREDITBOND_SELECTIVE_SEED_DIR` 指向同一只读目录，也可放在 `{out_dir}/selective_shadow/seed/`。国债、信用收益率的预热只补标准表以前的日期。当日存单使用既有 DM 鉴权查询数据源 18、AAA 存单曲线、1 年、曲线类型 1，真实收件后入账。缺少当日原值时报告显示纯曲线放行。

实盘 SQLite 位于 `selective_shadow/ledger/`，存单镜像位于 `selective_shadow/raw_sidecar/`。工作流在默认分支为每次正式任务保留唯一的加密检查点，包括已登记信号但后续发件失败的情形。下一次从同仓库、同工作流、默认分支的最新检查点恢复。远端保留期为 90 日，每个新检查点都含完整前瞻历史。需长期停运时请先归档最近的密文，密钥轮换须同步迁移账本。恢复或验签失败只影响旁路。回放和验证任务均不上传旁路检查点。
