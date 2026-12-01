from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any

from .forecast_comparison_view import tenor_comparison_tables
from .model_editions import edition_identity
from .daily_reflection import PREVIOUS_CLOSE_SPEC, h5_review_lines, previous_close_window_text


PROBABILITY_LABELS = ("看空", "看多", "震荡")


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _pct(value: Any) -> str:
    number = _number(value)
    return "-" if number is None else f"{number * 100:.1f}%"


def _bp(value: Any) -> str:
    number = _number(value)
    if number is None:
        return "-"
    sign = "+" if number > 0 else ""
    return f"{sign}{number:.1f} bp"


def _yield(value: Any) -> str:
    number = _number(value)
    return "-" if number is None else f"{number:.4f}%"


def _tone(value: Any) -> str:
    text = str(value or "")
    if "看多" in text or "偏多" in text:
        return "bullish"
    if "看空" in text or "偏空" in text:
        return "bearish"
    return "range"


def _change_tone(value: Any) -> str:
    number = _number(value)
    if number is None or abs(number) < 1e-12:
        return "flat"
    return "yield-up" if number > 0 else "yield-down"


def _probabilities(value: Any) -> dict[str, float]:
    source = value if isinstance(value, dict) else {}
    cleaned: dict[str, float] = {}
    for label in PROBABILITY_LABELS:
        number = _number(source.get(label))
        cleaned[label] = min(1.0, max(0.0, number or 0.0))
    return cleaned


def _valid_predictions(report: dict) -> list[dict]:
    return [
        item
        for item in report.get("predictions", [])
        if item.get("ok") and isinstance(item.get("result"), dict)
    ]


def _report_identity(report: dict) -> tuple[str, str]:
    paths = [str(item.get("model_dir", "")).lower() for item in _valid_predictions(report)]
    explicit = report.get("model_edition") or {}
    edition_key = explicit.get("key") if isinstance(explicit, dict) else ""
    _, display_name, detail = edition_identity(paths, edition_key=edition_key)
    return display_name, detail


def _strict_signal(report: dict) -> str:
    active: list[str] = []
    tenors = (report.get("market_snapshot") or {}).get("tenors") or []
    for tenor in tenors:
        ensemble = tenor.get("ensemble_prediction") or {}
        direction = str(ensemble.get("threshold_prediction") or "")
        if ensemble.get("is_active") and direction in {"看多", "看空"}:
            active.append(direction)
    if not active:
        return "无有效方向"
    return active[0] if len(set(active)) == 1 else "期限分化"


def _signal_tape(report: dict) -> str:
    tenors = (report.get("market_snapshot") or {}).get("tenors") or []
    model_name = "基线模型" if report.get("forecast_groups") else ""
    cells: list[str] = []
    for tenor in tenors:
        ensemble = tenor.get("ensemble_prediction") or {}
        probabilities = _probabilities(ensemble.get("probabilities"))
        display = str(ensemble.get("display_prediction") or ensemble.get("threshold_prediction") or "暂无")
        strict = str(ensemble.get("threshold_prediction") or "暂无")
        if not ensemble.get("is_active") and strict in {"看多", "看空"}:
            strict = "震荡"
        leading_label = max(probabilities, key=probabilities.get) if probabilities else "震荡"
        leading_probability = probabilities.get(leading_label, 0.0)
        cells.append(
            f"""
            <article class="signal-cell">
              <div class="signal-cell-top"><h3>{_e(tenor.get('label') or '期限')}</h3><span class="signal-word {_tone(display)}">{_e(display)}</span></div>
              <div class="signal-number">{_yield(tenor.get('latest_yield'))}</div>
              <div class="signal-caption">最新收益率 · 数据日 {_e(tenor.get('latest_date') or '-')}</div>
              <dl class="signal-facts">
                <div><dt>{model_name}严格信号</dt><dd>{_e(strict)}</dd></div>
                <div><dt>{model_name}最高概率</dt><dd>{_e(leading_label)} {_pct(leading_probability)}</dd></div>
                <div><dt>1日变化</dt><dd class="{_change_tone(tenor.get('change_1d_bp'))}">{_bp(tenor.get('change_1d_bp'))}</dd></div>
              </dl>
            </article>
            """
        )
    return "\n".join(cells) or '<p class="empty">暂无期限信号。</p>'


def _line_chart(tenor: dict, chart_id: str) -> str:
    raw_points = tenor.get("yield_points") or []
    points: list[tuple[str, float]] = []
    for item in raw_points:
        value = _number(item.get("value")) if isinstance(item, dict) else None
        if value is not None:
            points.append((str(item.get("date") or ""), value))
    if len(points) < 2:
        return '<div class="chart-empty">暂无足够数据绘图</div>'

    width, height = 560.0, 250.0
    left, right, top, bottom = 58.0, 16.0, 20.0, 46.0
    plot_w = width - left - right
    plot_h = height - top - bottom
    values = [value for _, value in points]
    low, high = min(values), max(values)
    spread = high - low
    padding = max(spread * 0.15, 0.008)
    y_min, y_max = low - padding, high + padding

    def x_at(index: int) -> float:
        return left + index * plot_w / max(1, len(points) - 1)

    def y_at(value: float) -> float:
        return top + (y_max - value) * plot_h / max(1e-9, y_max - y_min)

    polyline = " ".join(f"{x_at(index):.1f},{y_at(value):.1f}" for index, (_, value) in enumerate(points))
    grid: list[str] = []
    for index in range(5):
        ratio = index / 4
        y = top + ratio * plot_h
        value = y_max - ratio * (y_max - y_min)
        grid.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{width-right:.1f}" y2="{y:.1f}" class="chart-grid" />'
            f'<text x="{left-9:.1f}" y="{y+4:.1f}" text-anchor="end" class="axis-label">{value:.4f}%</text>'
        )
    label_indexes = sorted({0, len(points) // 2, len(points) - 1})
    date_labels = "".join(
        f'<text x="{x_at(index):.1f}" y="{height-15:.1f}" text-anchor="{("start" if index == 0 else "end" if index == len(points)-1 else "middle")}" class="axis-label">{_e(points[index][0])}</text>'
        for index in label_indexes
    )
    last_x, last_y = x_at(len(points) - 1), y_at(points[-1][1])
    description = f"{tenor.get('label', '该期限')}收益率从{points[0][1]:.4f}%变至{points[-1][1]:.4f}%"
    return f"""
    <svg viewBox="0 0 {width:.0f} {height:.0f}" role="img" aria-labelledby="{chart_id}-title {chart_id}-desc">
      <title id="{chart_id}-title">{_e(tenor.get('label'))}信用债收益率近20个交易日走势</title>
      <desc id="{chart_id}-desc">{_e(description)}</desc>
      {''.join(grid)}
      <line x1="{left:.1f}" y1="{top:.1f}" x2="{left:.1f}" y2="{top+plot_h:.1f}" class="chart-axis" />
      <line x1="{left:.1f}" y1="{top+plot_h:.1f}" x2="{width-right:.1f}" y2="{top+plot_h:.1f}" class="chart-axis" />
      <polyline points="{polyline}" class="chart-line" />
      <circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="4.5" class="chart-last" />
      {date_labels}
      <text x="12" y="15" class="axis-unit">收益率</text>
    </svg>
    """


def _probability_strip(probabilities: dict[str, float]) -> str:
    parts: list[str] = []
    for label in PROBABILITY_LABELS:
        value = probabilities.get(label, 0.0)
        parts.append(
            f"""
            <div class="prob-item">
              <div class="prob-head"><span>{_e(label)}</span><strong>{_pct(value)}</strong></div>
              <div class="prob-track" role="progressbar" aria-label="{_e(label)}概率" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{value*100:.1f}">
                <span class="prob-fill {_tone(label)}" style="width:{value*100:.1f}%"></span>
              </div>
            </div>
            """
        )
    return "".join(parts)


def _term_exhibits(report: dict) -> str:
    tenors = (report.get("market_snapshot") or {}).get("tenors") or []
    tables = tenor_comparison_tables(report) if report.get("forecast_groups") else {}
    exhibits: list[str] = []
    for index, tenor in enumerate(tenors, 1):
        ensemble = tenor.get("ensemble_prediction") or {}
        display = str(ensemble.get("display_prediction") or ensemble.get("threshold_prediction") or "暂无")
        strict = str(ensemble.get("threshold_prediction") or "暂无")
        if not ensemble.get("is_active") and strict in {"看多", "看空"}:
            strict = "震荡"
        probabilities = _probabilities(ensemble.get("probabilities"))
        probability_html = tables[tenor["label"]] if tables else f'<div class="prob-grid">{_probability_strip(probabilities)}</div>'
        exhibits.append(
            f"""
            <article class="exhibit">
              <div class="exhibit-heading">
                <div><span>展图 {index}</span><h3>{_e(tenor.get('label'))}信用债收益率：近20个交易日</h3></div>
                <div class="exhibit-signal {_tone(display)}"><small>{'基线模型判断' if tables else '模型判断'}</small><strong>{_e(display)}</strong></div>
              </div>
              <p class="chart-subtitle">{_e(tenor.get('note') or tenor.get('credit_col'))}，单位：%</p>
              <div class="chart-shell">{_line_chart(tenor, f'exhibit-{index}')}</div>
              <div class="metric-line">
                <div><span>最新</span><strong>{_yield(tenor.get('latest_yield'))}</strong></div>
                <div><span>1日</span><strong class="{_change_tone(tenor.get('change_1d_bp'))}">{_bp(tenor.get('change_1d_bp'))}</strong></div>
                <div><span>5日</span><strong class="{_change_tone(tenor.get('change_5d_bp'))}">{_bp(tenor.get('change_5d_bp'))}</strong></div>
                <div><span>20日</span><strong class="{_change_tone(tenor.get('change_20d_bp'))}">{_bp(tenor.get('change_20d_bp'))}</strong></div>
                <div><span>{'AAA+信用利差20年' if tenor.get('label') == '20年' else '信用利差'}</span><strong>{_bp(tenor.get('spread_latest_bp'))}</strong></div>
                <div><span>利差20日</span><strong class="{_change_tone(tenor.get('spread_change_20d_bp'))}">{_bp(tenor.get('spread_change_20d_bp'))}</strong></div>
              </div>
              {probability_html}
              <div class="exhibit-note"><strong>{'基线模型严格口径' if tables else '严格口径'}：</strong>{_e(strict)}；概率门槛 {_pct(ensemble.get('prob_threshold'))}，方向相对震荡优势门槛 {_pct(ensemble.get('margin_threshold'))}。</div>
              <p class="source">资料来源：DM 经济数据库，信用债 AI 研究框架；数据截至 {_e(tenor.get('latest_date') or report.get('data_end'))}。</p>
            </article>
            """
        )
    return "\n".join(exhibits)


def _reflection_table(report: dict) -> str:
    reflection = report.get("daily_reflection") or {}
    previous_close = report.get("feature_spec_version") == PREVIOUS_CLOSE_SPEC
    h5 = ""
    if previous_close:
        details = "".join(f"<li>{_e(line)}</li>" for line in h5_review_lines(report))
        h5 = f"<h3>H5模型三类复盘</h3><ul>{details}</ul><h3>H1启发式短期复盘</h3>"
    rows: list[str] = []
    for item in reflection.get("latest_evaluations") or []:
        result = str(item.get("reflection_result") or "待复盘")
        rows.append(
            f"""
            <tr>
              <th scope="row">{_e(item.get('tenor_label') or item.get('target_col'))}</th>
              <td>{_e(item.get('display_prediction') or '-')}</td>
              <td>{_e(item.get('actual_direction') or '-')}</td>
              <td class="number {_change_tone(item.get('realized_change_bp'))}">{_bp(item.get('realized_change_bp'))}</td>
              <td><span class="result-mark {_tone(result)}">{_e(result)}</span></td>
              <td>{_e(item.get('reflection_reason') or '-')}</td>
            </tr>
            """
        )
    if not rows:
        rows.append('<tr><td colspan="6" class="empty">暂无到期信号可复盘。</td></tr>')
    summary = reflection.get("summary") or {}
    return f"""
    {h5}
    <div class="section-lead">
      <strong>{_e(summary.get('plain') or '暂无可复盘样本。')}</strong>
      <span>待复盘 {_e(summary.get('pending_count', 0))} 条 · 本次新增信号 {_e(reflection.get('today_signal_count', 0))} 条</span>
    </div>
    <div class="table-scroll">
      <table>
        <thead><tr><th>期限</th><th>{'当期展示' if previous_close else '昨日判断'}</th><th>实际方向</th><th>收益率变化</th><th>复盘结果</th><th>原因解释</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
    <p class="source">复盘规则：次日收益率变化绝对值不超过 {_e(reflection.get('neutral_bp', 1.0))} bp 记为震荡；“震荡偏多/偏空”若主判断兑现而偏向未兑现，记为基本对。</p>
    """


def _governance_section(report: dict) -> str:
    governance = report.get("model_governance") or {}
    performance = governance.get("performance") or {}
    data_drift = governance.get("data_drift") or {}
    prediction_drift = governance.get("prediction_drift") or {}
    retrain = governance.get("retrain_decision") or {}
    replay = governance.get("historical_replay") or {}
    robustness = governance.get("historical_replay_robustness") or {}
    features = (data_drift.get("top_features") or [])[:5]
    feature_rows = "".join(
        f"<tr><th scope=\"row\">{_e(item.get('feature'))}</th><td class=\"number\">{(_number(item.get('mean_shift_z')) or 0):+.2f}</td><td class=\"number\">{(_number(item.get('recent_mean')) or 0):.4f}</td><td class=\"number\">{(_number(item.get('baseline_mean')) or 0):.4f}</td></tr>"
        for item in features
    ) or '<tr><td colspan="4" class="empty">暂无漂移特征。</td></tr>'
    trigger_text = "；".join(str(item.get("detail") or item.get("name") or "") for item in retrain.get("triggers") or []) or "当前无新增触发项。"
    return f"""
    <div class="governance-brief">
      <div><span>近期表现</span><strong>{_e(performance.get('plain') or '样本不足')}</strong></div>
      <div><span>数据漂移</span><strong>{_e(data_drift.get('status') or '未判断')}</strong><p>{_e(data_drift.get('plain') or '')}</p></div>
      <div><span>模型动作</span><strong>{_e(retrain.get('status') or '维持')}</strong><p>{_e(retrain.get('action') or '')}</p></div>
    </div>
    <div class="governance-columns">
      <div>
        <h3>重点漂移特征</h3>
        <div class="table-scroll compact"><table><thead><tr><th>特征</th><th>偏移标准差</th><th>近期均值</th><th>历史均值</th></tr></thead><tbody>{feature_rows}</tbody></table></div>
      </div>
      <div class="research-notes">
        <h3>研究判断</h3>
        <dl>
          <div><dt>预测分布</dt><dd>{_e(prediction_drift.get('plain') or '暂无判断')}</dd></div>
          <div><dt>历史回放</dt><dd>{_e(replay.get('plain') or '暂无结果')}</dd></div>
          <div><dt>稳健性</dt><dd>{_e(robustness.get('plain') or '暂无结果')}</dd></div>
          <div><dt>当前触发</dt><dd>{_e(trigger_text)}</dd></div>
        </dl>
      </div>
    </div>
    """


def _model_name(model_dir: Any) -> str:
    path = str(model_dir or "").lower()
    if "gru" in path:
        return "GRU（门控循环网络）"
    if "transformer" in path:
        return "Transformer（注意力网络）"
    if "tcn" in path:
        if "seed2024" in path:
            return "TCN（种子 2024）"
        if "seed2025" in path:
            return "TCN（种子 2025）"
        if "seed2026" in path:
            return "TCN（种子 2026）"
        return "TCN（时序卷积网络）"
    return "神经网络模型"


def _tenor_from_target(target: Any) -> str:
    text = str(target or "")
    for tenor in ("20年", "10年", "5年", "3年"):
        if tenor in text:
            return tenor
    return "-"


def _model_table(report: dict) -> str:
    rows: list[str] = []
    for item in _valid_predictions(report):
        result = item.get("result") or {}
        history = item.get("history_stats") or {}
        probabilities = _probabilities(result.get("probabilities"))
        rows.append(
            f"""
            <tr>
              <th scope="row">{_e(_tenor_from_target(result.get('target_col')))}</th>
              <td>{_e(_model_name(item.get('model_dir')))}</td>
              <td><span class="result-mark {_tone(result.get('prediction'))}">{_e(result.get('prediction') or '-')}</span></td>
              <td class="number">{_pct(probabilities.get('看空'))}</td>
              <td class="number">{_pct(probabilities.get('看多'))}</td>
              <td class="number">{_pct(probabilities.get('震荡'))}</td>
              <td class="number">{_pct(history.get('accuracy'))}</td>
              <td class="number">{_pct(history.get('macro_f1'))}</td>
              <td>{_e(history.get('test_start') or '-')} 至 {_e(history.get('test_end') or '-')}</td>
            </tr>
            """
        )
    return f"""
    <div class="table-scroll">
      <table class="model-table">
        <thead><tr><th>期限</th><th>模型</th><th>本期判断</th><th>看空</th><th>看多</th><th>震荡</th><th>历史准确率</th><th>宏观 F1</th><th>检验区间</th></tr></thead>
        <tbody>{''.join(rows) if rows else '<tr><td colspan="9" class="empty">暂无模型结果。</td></tr>'}</tbody>
      </table>
    </div>
    <p class="source">历史指标来自各模型保存的独立检验集；不同模型的样本与训练设置可能不同，不应仅凭单一指标横向排名。</p>
    """


def write_institutional_daily_html(
    report: dict,
    path: str | Path,
    summary: dict,
    divergence_text: str,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    edition, model_family = _report_identity(report)
    prediction_items = _valid_predictions(report)
    first_result = prediction_items[0].get("result", {}) if prediction_items else {}
    prediction_date = str(first_result.get("prediction_date") or report.get("data_end") or "")
    horizon = str(first_result.get("horizon_days") or "-")
    previous_close = report.get("feature_spec_version") == PREVIOUS_CLOSE_SPEC
    issue_title_date = report["signal_date"] if previous_close else prediction_date
    model_name = "基线模型" if report.get("forecast_groups") else ""
    window_caption = (previous_close_window_text(report) if previous_close
                      else f"预测未来 {horizon} 个交易日 · 数据截至 {prediction_date}")
    strict_signal = _strict_signal(report)
    avg = _probabilities(summary.get("avg_probabilities"))
    display_direction = str(summary.get("direction") or "-")
    display_strength = str(summary.get("strength") or "-")
    if display_strength in {"倾向", "偏弱"} and display_direction in {"看多", "看空"}:
        display_direction = "震荡偏多" if display_direction == "看多" else "震荡偏空"
    display_title = str(summary.get("title") or "信用债市场每日判断")
    if display_direction in {"震荡偏多", "震荡偏空"}:
        display_title = f"综合{display_direction}，严格信号仍待确认"
    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>信用债 AI 每日策略观察｜{_e(issue_title_date)}｜{_e(edition)}</title>
  <style>
    :root {{ --navy:#0a3458; --navy-dark:#072944; --blue:#006bb6; --ink:#111820; --muted:#566575; --line:#cfd7df; --line-dark:#8795a3; --soft:#f2f5f7; --bull:#b4232f; --bear:#087a4f; --range:#8b6a22; --paper:#fff; }}
    * {{ box-sizing:border-box; }}
    html {{ background:#e9edf1; scroll-behavior:smooth; }}
    body {{ margin:0; color:var(--ink); background:#e9edf1; font-family:"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",Arial,sans-serif; line-height:1.55; letter-spacing:0; }}
    .page {{ width:min(1180px,100%); margin:0 auto; background:var(--paper); min-height:100vh; }}
    .masthead {{ border-top:8px solid #f0b90b; }}
    .masthead-line {{ display:flex; justify-content:space-between; gap:20px; padding:15px 48px; border-bottom:1px solid var(--line-dark); color:var(--navy); font-size:13px; font-weight:700; }}
    .masthead-line span:last-child {{ text-align:right; font-weight:500; }}
    .title-band {{ padding:34px 48px 38px; background:var(--navy); color:#fff; }}
    .title-band .kicker {{ margin:0 0 8px; font-size:14px; font-weight:700; }}
    .title-band h1 {{ margin:0; max-width:900px; font-size:40px; line-height:1.18; font-weight:500; }}
    .title-band p {{ margin:14px 0 0; color:#dce8f1; font-size:16px; }}
    .executive {{ display:grid; grid-template-columns:minmax(0,1.6fr) minmax(260px,.7fr); gap:38px; padding:30px 48px 28px; border-bottom:1px solid var(--line-dark); }}
    .executive h2 {{ margin:0 0 12px; color:var(--navy); font-size:22px; }}
    .executive-summary {{ margin:0; font-size:16px; }}
    .square-list {{ margin:18px 0 0; padding:0; list-style:none; display:grid; gap:8px; }}
    .square-list li {{ position:relative; padding-left:20px; color:#2e3a45; }}
    .square-list li::before {{ content:""; position:absolute; left:2px; top:.65em; width:7px; height:7px; background:#70777f; }}
    .summary-side {{ border-left:1px solid var(--line); padding-left:30px; }}
    .summary-side > span {{ color:var(--muted); font-size:12px; }}
    .summary-side > strong {{ display:block; margin:4px 0 13px; font-size:30px; line-height:1.2; }}
    .summary-side dl {{ margin:0; display:grid; gap:7px; font-size:13px; }}
    .summary-side dl div {{ display:flex; justify-content:space-between; gap:12px; padding-top:7px; border-top:1px solid var(--line); }}
    .summary-side dt {{ color:var(--muted); }} .summary-side dd {{ margin:0; font-weight:700; }}
    .signal-tape {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); border-bottom:1px solid var(--line-dark); }}
    .signal-cell {{ min-width:0; padding:22px 22px 20px; border-right:1px solid var(--line); }} .signal-cell:last-child {{ border-right:0; }}
    .signal-cell-top {{ display:flex; justify-content:space-between; align-items:baseline; gap:10px; }}
    .signal-cell h3 {{ margin:0; color:var(--navy); font-size:22px; }}
    .signal-word {{ font-size:14px; font-weight:800; }}
    .signal-number {{ margin-top:12px; font-size:28px; font-weight:600; font-variant-numeric:tabular-nums; }}
    .signal-caption {{ color:var(--muted); font-size:11px; }}
    .signal-facts {{ margin:15px 0 0; display:grid; gap:5px; font-size:12px; }}
    .signal-facts div {{ display:flex; justify-content:space-between; gap:10px; }} .signal-facts dt {{ color:var(--muted); }} .signal-facts dd {{ margin:0; font-weight:700; text-align:right; }}
    .bullish {{ color:var(--bull)!important; }} .bearish {{ color:var(--bear)!important; }} .range {{ color:var(--range)!important; }}
    .yield-up {{ color:var(--bull)!important; }} .yield-down {{ color:var(--bear)!important; }} .flat {{ color:var(--muted)!important; }}
    main {{ padding:0 48px 36px; }}
    .report-section {{ padding:34px 0 30px; border-bottom:1px solid var(--line-dark); }}
    .section-title {{ display:flex; justify-content:space-between; gap:30px; align-items:flex-end; margin-bottom:22px; }}
    .section-title span {{ display:block; color:var(--blue); font-size:12px; font-weight:800; }}
    .section-title h2 {{ margin:3px 0 0; font-size:27px; line-height:1.25; }}
    .section-title p {{ margin:0; max-width:500px; color:var(--muted); font-size:13px; text-align:right; }}
    .exhibit-grid {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:34px 28px; }}
    .exhibit {{ min-width:0; break-inside:avoid; }}
    .exhibit-heading {{ display:flex; justify-content:space-between; align-items:flex-end; gap:16px; padding-top:8px; border-top:2px solid var(--ink); }}
    .exhibit-heading span {{ font-size:11px; font-weight:800; color:var(--navy); }}
    .exhibit-heading h3 {{ margin:3px 0 0; font-size:16px; line-height:1.35; }}
    .exhibit-signal {{ flex:none; text-align:right; }} .exhibit-signal small {{ display:block; color:var(--muted); font-size:10px; }} .exhibit-signal strong {{ font-size:18px; }}
    .chart-subtitle {{ margin:5px 0 9px; color:var(--muted); font-size:11px; }}
    .chart-shell svg {{ display:block; width:100%; height:auto; }}
    .chart-grid {{ stroke:#d8dde2; stroke-width:1; }} .chart-axis {{ stroke:#687582; stroke-width:1; }} .chart-line {{ fill:none; stroke:var(--blue); stroke-width:3; stroke-linejoin:round; stroke-linecap:round; }} .chart-last {{ fill:var(--blue); stroke:#fff; stroke-width:2; }}
    .axis-label,.axis-unit {{ fill:#53616d; font-family:Arial,sans-serif; font-size:11px; }} .axis-unit {{ font-weight:700; }}
    .chart-empty,.empty {{ padding:25px; color:var(--muted); text-align:center; }}
    .metric-line {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); border-top:1px solid var(--line); border-bottom:1px solid var(--line); }}
    .metric-line div {{ padding:8px 6px; border-right:1px solid var(--line); }} .metric-line div:nth-child(3n) {{ border-right:0; }} .metric-line div:nth-child(-n+3) {{ border-bottom:1px solid var(--line); }}
    .metric-line span {{ display:block; color:var(--muted); font-size:10px; }} .metric-line strong {{ display:block; margin-top:1px; font-size:13px; font-variant-numeric:tabular-nums; }}
    .prob-grid {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; margin:12px 0; }}
    .prob-head {{ display:flex; justify-content:space-between; gap:8px; font-size:11px; }} .prob-head strong {{ font-variant-numeric:tabular-nums; }}
    .prob-track {{ display:block; height:5px; margin-top:5px; background:#e2e7eb; overflow:hidden; }} .prob-fill {{ display:block; height:100%; background:var(--range); }} .prob-fill.bullish {{ background:var(--bull); }} .prob-fill.bearish {{ background:var(--bear); }}
    .exhibit-note {{ padding:8px 10px; background:var(--soft); font-size:11px; }}
    .source {{ margin:8px 0 0; color:#697681; font-size:9.5px; line-height:1.45; }}
    .section-lead {{ display:flex; justify-content:space-between; gap:25px; margin-bottom:16px; padding:13px 16px; border-left:5px solid var(--blue); background:var(--soft); }} .section-lead span {{ color:var(--muted); font-size:12px; text-align:right; }}
    .table-scroll {{ width:100%; overflow-x:auto; }}
    table {{ width:100%; border-collapse:collapse; font-size:12px; }}
    th,td {{ padding:9px 9px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
    thead th {{ background:var(--navy); color:#fff; font-weight:700; white-space:nowrap; }} tbody th {{ color:var(--navy-dark); font-weight:800; white-space:nowrap; }}
    tbody tr:nth-child(even) {{ background:#f6f8f9; }} .number {{ text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }}
    .result-mark {{ display:inline-block; min-width:48px; font-weight:800; white-space:nowrap; }}
    .governance-brief {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); border-top:2px solid var(--ink); border-bottom:1px solid var(--line-dark); }}
    .governance-brief > div {{ padding:15px 16px; border-right:1px solid var(--line); }} .governance-brief > div:last-child {{ border-right:0; }}
    .governance-brief span {{ color:var(--muted); font-size:11px; }} .governance-brief strong {{ display:block; margin:4px 0; font-size:16px; }} .governance-brief p {{ margin:0; color:#34414c; font-size:11px; }}
    .governance-columns {{ display:grid; grid-template-columns:1.25fr .75fr; gap:28px; margin-top:24px; }} .governance-columns h3 {{ margin:0 0 10px; font-size:15px; }}
    .compact table {{ font-size:10.5px; }} .compact th,.compact td {{ padding:7px 6px; }}
    .research-notes dl {{ margin:0; border-top:2px solid var(--ink); }} .research-notes dl div {{ padding:10px 0; border-bottom:1px solid var(--line); }} .research-notes dt {{ color:var(--navy); font-size:11px; font-weight:800; }} .research-notes dd {{ margin:3px 0 0; color:#34414c; font-size:11px; }}
    .model-table {{ min-width:980px; }}
    .divergence-note {{ margin:0 0 15px; padding:12px 14px; border-left:5px solid #f0b90b; background:#faf7eb; font-size:13px; }}
    .method-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:28px; }} .method-grid h3 {{ margin:0 0 8px; font-size:15px; }} .method-grid p {{ margin:0; color:#34414c; font-size:12px; }}
    footer {{ padding:22px 48px 28px; background:var(--soft); border-top:1px solid var(--line-dark); color:#4d5b67; font-size:10px; }} footer strong {{ color:var(--navy); }}
    @media (max-width:880px) {{ .masthead-line,.title-band,.executive,main,footer {{ padding-left:24px; padding-right:24px; }} .executive,.exhibit-grid,.governance-columns,.method-grid {{ grid-template-columns:1fr; }} .summary-side {{ border-left:0; border-top:1px solid var(--line); padding:18px 0 0; }} .signal-tape {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} .signal-cell:nth-child(2) {{ border-right:0; }} .signal-cell:nth-child(-n+2) {{ border-bottom:1px solid var(--line); }} .section-title {{ align-items:flex-start; flex-direction:column; gap:8px; }} .section-title p {{ text-align:left; }} .governance-brief {{ grid-template-columns:1fr; }} .governance-brief > div {{ border-right:0; border-bottom:1px solid var(--line); }} }}
    @media (max-width:560px) {{ .masthead-line {{ display:block; }} .masthead-line span {{ display:block; text-align:left!important; }} .title-band h1 {{ font-size:31px; }} .signal-tape {{ grid-template-columns:1fr; }} .signal-cell {{ border-right:0; border-bottom:1px solid var(--line); }} .prob-grid {{ grid-template-columns:1fr; }} .section-lead {{ display:block; }} .section-lead span {{ display:block; margin-top:6px; text-align:left; }} }}
    @page {{ size:A4; margin:12mm; }}
    @media print {{ html,body {{ background:#fff; }} .page {{ width:100%; }} .masthead-line,.title-band,.executive,main,footer {{ padding-left:0; padding-right:0; }} .title-band {{ padding-left:12mm; padding-right:12mm; -webkit-print-color-adjust:exact; print-color-adjust:exact; }} .signal-tape {{ grid-template-columns:repeat(4,1fr); }} .exhibit-grid {{ gap:20px 16px; }} .report-section,.exhibit,.governance-brief,table {{ break-inside:avoid; }} thead {{ display:table-header-group; }} .table-scroll {{ overflow:visible; }} body {{ font-size:10pt; }} }}
  </style>
</head>
<body>
<div class="page">
  <header class="masthead">
    <div class="masthead-line"><span>信用债策略研究｜每日观察</span><span>{_e(edition)} · {_e(model_family)} · 发布日 {_e(report.get('run_date') or prediction_date)}</span></div>
    <div class="title-band"><p class="kicker">中国信用债 · 人工智能研究框架</p><h1>{_e(display_title)}</h1><p>{_e(window_caption)} · 四个期限独立建模、等权观察</p></div>
    <div class="executive">
      <div><h2>核心结论</h2><p class="executive-summary">{_e(summary.get('plain') or '暂无综合结论。')}</p><ul class="square-list"><li>综合方向：<strong class="{_tone(display_direction)}">{_e(display_direction)}</strong>，信号强度：{_e(display_strength)}。</li><li>严格信号：<strong>{_e(strict_signal)}</strong>；倾向展示与严格交易口径分开呈现。</li><li>本报告用于研究与决策辅助，不构成自动交易指令。</li></ul></div>
      <aside class="summary-side"><span>综合方向</span><strong class="{_tone(display_direction)}">{_e(display_direction)}</strong><dl><div><dt>看空概率</dt><dd>{_pct(avg.get('看空'))}</dd></div><div><dt>看多概率</dt><dd>{_pct(avg.get('看多'))}</dd></div><div><dt>震荡概率</dt><dd>{_pct(avg.get('震荡'))}</dd></div><div><dt>输入表列数（含日期）</dt><dd>{_e((report.get('features_shape') or ['-', '-'])[1])}</dd></div><div><dt>历史数据</dt><dd>{_e(report.get('data_start'))} 至 {_e(report.get('data_end'))}</dd></div></dl></aside>
    </div>
    <div class="signal-tape">{_signal_tape(report)}</div>
  </header>
  <main>
    <section class="report-section"><div class="section-title"><div><span>期限观察</span><h2>四个期限的市场走势与模型判断</h2></div><p>纵轴明确标注收益率水平；红色表示对债券价格偏多，绿色表示对债券价格偏空，方向同时以文字和数值呈现。</p></div><div class="exhibit-grid">{_term_exhibits(report)}</div></section>
    <section class="report-section"><div class="section-title"><div><span>{model_name}信号复盘</span><h2>{'五日模型复盘与一日短期观察' if previous_close else '昨日信号是否兑现，以及为什么'}</h2></div></div>{_reflection_table(report)}</section>
    <section class="report-section"><div class="section-title"><div><span>模型治理</span><h2>{model_name}表现、漂移与重训监控</h2></div><p>主模型不会因单日结果自动替换；候选模型先旁路观察，积累足够样本后再人工批准。</p></div>{_governance_section(report)}</section>
    <section class="report-section"><div class="section-title"><div><span>模型附录</span><h2>{model_name}成员的概率与历史检验</h2></div><p>{_e(model_family)}，每个期限由三个成员形成集成判断。表中历史准确率来自成员训练档案的三类检验。</p></div><p class="divergence-note"><strong>模型一致性：</strong>{_e(divergence_text)}</p>{_model_table(report)}</section>
    <section class="report-section"><div class="section-title"><div><span>方法与边界</span><h2>如何阅读这份报告</h2></div></div><div class="method-grid"><div><h3>方向口径</h3><p>“看多”表示模型倾向收益率下行、债券价格受益；“看空”表示模型担心收益率上行、债券价格承压；“震荡”表示当前方向优势不足。展示口径允许出现“震荡偏多/偏空”，严格口径仍按概率与相对优势门槛过滤。</p></div><div><h3>数据口径</h3><p>信用债曲线、国债曲线及宏观金融指标来自 DM 数据库。3年、5年、10年的预测对象为 AAA 中短期票据曲线；20年的预测对象为 AAA+ 中短期票据20年曲线。</p></div></div></section>
  </main>
  <footer><strong>重要说明：</strong>本报告由信用债 AI 研究框架自动生成，仅供研究与决策辅助，不构成投资建议或交易指令。模型结果存在误差、数据修订、市场制度变化及突发事件风险，实际决策仍需结合资金面、供给、信用事件、流动性和组合约束。</footer>
</div>
</body>
</html>"""
    path.write_text(html_text, encoding="utf-8")
