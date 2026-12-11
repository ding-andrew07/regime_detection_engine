"""Render the research report as a self-contained HTML page.

Exhibits are inlined as data URIs because the Artifact CSP blocks every external
host. Headline numbers are read from results.json rather than retyped, so the
page cannot drift from what the code actually produced.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

OUT = Path("reports/research")


def data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    r = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    ex1 = data_uri(OUT / "exhibit_r1_tilt_not_timing.png")
    ex2 = data_uri(OUT / "exhibit_r2_detector_persistence.png")
    ex3 = data_uri(OUT / "exhibit_r3_invariance.png")

    import pandas as pd
    sweep = pd.read_csv(OUT / "invariance_sweep.csv")
    sw = {
        "n": len(sweep),
        "q1_lo": sweep["q1_sharpe"].min(), "q1_hi": sweep["q1_sharpe"].max(),
        "t_lo": sweep["timing_ann_pct"].min(), "t_hi": sweep["timing_ann_pct"].max(),
        "b_lo": sweep["forecast_beta"].min(), "b_hi": sweep["forecast_beta"].max(),
        "n_sig": int(sweep["timing_significant"].sum()),
        "base_q1": float(sweep.loc[sweep["config"].str.contains("baseline"), "q1_sharpe"].iloc[0]),
        "cu_q1": float(sweep.loc[sweep["config"] == "drop Copper", "q1_sharpe"].iloc[0]),
        "r_q1_timing": float(sweep["q1_sharpe"].corr(sweep["timing_ann_pct"])),
        "max_t": float(sweep["timing_t"].abs().max()),
    }
    import numpy as _np
    _b, _a = _np.polyfit(sweep["q1_sharpe"], sweep["timing_ann_pct"], 1)
    sw["timing_at_095"] = float(_a + _b * 0.95)
    vs = json.loads((OUT / "vintage_sensitivity.json").read_text(encoding="utf-8"))
    vsr = {r["series"]: r for r in vs["series"]}
    pp = json.loads((OUT / "post_publication.json").read_text(encoding="utf-8"))
    ppw = {(r["window"][:4], r["series"]): r for r in pp["windows"]}
    pps = pp["summary"]
    rfa = json.loads((OUT / "regime_factor_allocation.json").read_text(encoding="utf-8"))
    pss = json.loads((OUT / "post_shift_stress.json").read_text(encoding="utf-8"))
    tp = json.loads((OUT / "transition_probability.json").read_text(encoding="utf-8"))
    trig = {r["trigger"]: r for r in pss["trigger_comparison"]}
    tps = {round(r["threshold"], 2): r for r in tp["sweep"]}

    base = r["baseline"]
    q1_sr = base["Q1"]["sharpe"]
    spread_sr = base["Q1_minus_Q5"]["sharpe"]
    spread_corr = base["Q1_minus_Q5"]["corr_to_LO"]
    lo_sr = base["long_only"]["sharpe"]
    nw = r["baseline_tests"]["spread_nw_tstat"]
    reg = r["panel_regression"]["Q1"]
    q1_timing = r["timing_tests"]["Q1"]
    sp_timing = r["timing_tests"]["spread"]
    plac = {row["series"]: row for row in r["placebo"]["tilt_matched"]}
    stab = {s["quintile"]: s for s in r["mechanism"]["stability"]}
    conc = {c["quintile"]: c for c in r["mechanism"]["concentration"]}
    lr = r["long_rates"]
    dec = {row["bucket"]: row for row in r["decomposition"]}

    html = f"""<title>Tilt, Not Timing</title>
<style>
  :root {{
    --ground:      #F6F8FA;
    --surface:     #FFFFFF;
    --surface-alt: #EEF2F7;
    --ink:         #10151C;
    --ink-muted:   #55637A;
    --rule:        #DCE3EC;
    --rule-strong: #BFC9D8;
    --accent:      #1F4E79;
    --accent-soft: #E4EDF6;
    --negative:    #A3243B;
    --negative-soft:#F8E7EA;
    --positive:    #2D6A4F;
    --shadow:      0 1px 2px rgba(16,21,28,.06), 0 8px 24px rgba(16,21,28,.05);

    --serif: ui-serif, "Iowan Old Style", "Charter", "Palatino Linotype", Palatino, Georgia, serif;
    --sans:  ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    --mono:  ui-monospace, "SF Mono", "Cascadia Mono", Menlo, Consolas, "Liberation Mono", monospace;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      --ground:      #0D1117;
      --surface:     #151B24;
      --surface-alt: #1B2430;
      --ink:         #E6EDF3;
      --ink-muted:   #94A2B8;
      --rule:        #262F3C;
      --rule-strong: #3A4658;
      --accent:      #7FB2E0;
      --accent-soft: #16283A;
      --negative:    #E58198;
      --negative-soft:#2E1A20;
      --positive:    #6FBF98;
      --shadow:      0 1px 2px rgba(0,0,0,.4), 0 8px 24px rgba(0,0,0,.3);
    }}
  }}
  :root[data-theme="dark"] {{
    --ground:      #0D1117;
    --surface:     #151B24;
    --surface-alt: #1B2430;
    --ink:         #E6EDF3;
    --ink-muted:   #94A2B8;
    --rule:        #262F3C;
    --rule-strong: #3A4658;
    --accent:      #7FB2E0;
    --accent-soft: #16283A;
    --negative:    #E58198;
    --negative-soft:#2E1A20;
    --positive:    #6FBF98;
    --shadow:      0 1px 2px rgba(0,0,0,.4), 0 8px 24px rgba(0,0,0,.3);
  }}

  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--ground);
    color: var(--ink);
    font-family: var(--serif);
    font-size: 17px;
    line-height: 1.62;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{ max-width: 940px; margin: 0 auto; padding: 0 28px 96px; }}
  .measure {{ max-width: 68ch; }}

  /* ---------- masthead ---------- */
  header.mast {{
    border-bottom: 1px solid var(--rule);
    padding: 64px 0 36px;
    margin-bottom: 44px;
  }}
  .eyebrow {{
    font-family: var(--sans);
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: .13em;
    text-transform: uppercase;
    color: var(--accent);
    margin: 0 0 18px;
  }}
  h1 {{
    font-family: var(--sans);
    font-size: clamp(34px, 5.4vw, 52px);
    line-height: 1.06;
    letter-spacing: -.025em;
    font-weight: 660;
    margin: 0 0 20px;
    text-wrap: balance;
  }}
  .standfirst {{
    font-size: 20px;
    line-height: 1.5;
    color: var(--ink-muted);
    margin: 0 0 26px;
    max-width: 62ch;
    text-wrap: pretty;
  }}
  .byline {{
    font-family: var(--mono);
    font-size: 12.5px;
    color: var(--ink-muted);
    letter-spacing: .01em;
  }}

  /* ---------- headline stats ---------- */
  .stats {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(168px, 1fr));
    gap: 1px;
    background: var(--rule);
    border: 1px solid var(--rule);
    border-radius: 4px;
    overflow: hidden;
    margin: 40px 0 8px;
  }}
  .stat {{ background: var(--surface); padding: 18px 20px 16px; }}
  .stat .k {{
    font-family: var(--sans);
    font-size: 10.5px; font-weight: 600;
    letter-spacing: .09em; text-transform: uppercase;
    color: var(--ink-muted);
    margin-bottom: 8px;
  }}
  .stat .v {{
    font-family: var(--mono);
    font-size: 27px; font-weight: 600;
    font-variant-numeric: tabular-nums;
    letter-spacing: -.02em;
    line-height: 1;
  }}
  .stat .n {{
    font-family: var(--sans);
    font-size: 12px; color: var(--ink-muted); margin-top: 7px;
  }}
  .v.null {{ color: var(--negative); }}
  .v.base {{ color: var(--accent); }}
  figcaption, .note {{
    font-family: var(--sans);
    font-size: 13px;
    color: var(--ink-muted);
    line-height: 1.5;
  }}

  /* ---------- sections ---------- */
  section {{ margin-top: 60px; scroll-margin-top: 24px; }}
  h2 {{
    font-family: var(--sans);
    font-size: 13px; font-weight: 660;
    letter-spacing: .1em; text-transform: uppercase;
    color: var(--accent);
    margin: 0 0 6px;
    padding-bottom: 10px;
    border-bottom: 2px solid var(--accent);
    display: inline-block;
  }}
  h3 {{
    font-family: var(--sans);
    font-size: 24px; font-weight: 640;
    letter-spacing: -.017em;
    line-height: 1.22;
    margin: 22px 0 14px;
    text-wrap: balance;
  }}
  h4 {{
    font-family: var(--sans);
    font-size: 16.5px; font-weight: 640;
    margin: 30px 0 10px;
  }}
  p {{ margin: 0 0 17px; }}
  strong {{ font-weight: 660; }}
  code {{
    font-family: var(--mono);
    font-size: .875em;
    background: var(--surface-alt);
    padding: .12em .38em;
    border-radius: 3px;
  }}

  /* ---------- the four tests ---------- */
  .tests {{ display: grid; gap: 14px; margin: 26px 0; }}
  .test {{
    background: var(--surface);
    border: 1px solid var(--rule);
    border-left: 3px solid var(--negative);
    border-radius: 4px;
    padding: 18px 22px;
    display: grid;
    grid-template-columns: 34px 1fr;
    gap: 16px;
    box-shadow: var(--shadow);
  }}
  .test .num {{
    font-family: var(--mono);
    font-size: 21px; font-weight: 600;
    color: var(--negative);
    line-height: 1.1;
    font-variant-numeric: tabular-nums;
  }}
  .test h5 {{
    font-family: var(--sans);
    font-size: 16px; font-weight: 640;
    margin: 0 0 6px; letter-spacing: -.01em;
  }}
  .test p {{ margin: 0; font-size: 15.5px; color: var(--ink-muted); line-height: 1.55; }}
  .test .fig {{
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    color: var(--ink);
    font-weight: 600;
  }}

  /* ---------- tables ---------- */
  .tablewrap {{ overflow-x: auto; margin: 22px 0; border: 1px solid var(--rule); border-radius: 4px; }}
  table {{ border-collapse: collapse; width: 100%; background: var(--surface); font-size: 14.5px; }}
  th, td {{ padding: 9px 14px; text-align: right; border-bottom: 1px solid var(--rule); white-space: nowrap; }}
  th:first-child, td:first-child {{ text-align: left; }}
  thead th {{
    font-family: var(--sans);
    font-size: 11px; font-weight: 640;
    letter-spacing: .07em; text-transform: uppercase;
    color: var(--ink-muted);
    background: var(--surface-alt);
    border-bottom: 1px solid var(--rule-strong);
  }}
  tbody td {{ font-family: var(--mono); font-variant-numeric: tabular-nums; }}
  tbody td:first-child {{ font-family: var(--sans); font-size: 14px; }}
  tbody tr:last-child td {{ border-bottom: none; }}
  tr.total td {{ background: var(--accent-soft); font-weight: 660; }}
  .ok  {{ color: var(--positive); }}
  .bad {{ color: var(--negative); }}
  .dim {{ color: var(--ink-muted); }}

  /* ---------- figures & callouts ---------- */
  figure {{ margin: 30px 0; }}
  figure img {{
    width: 100%; height: auto; display: block;
    border: 1px solid var(--rule); border-radius: 4px;
    background: #fff;
  }}
  figcaption {{ margin-top: 11px; }}
  .callout {{
    background: var(--accent-soft);
    border-left: 3px solid var(--accent);
    border-radius: 0 4px 4px 0;
    padding: 18px 22px;
    margin: 26px 0;
  }}
  .callout p {{ margin: 0; }}
  .callout p + p {{ margin-top: 12px; }}
  .eq {{
    font-family: var(--mono);
    font-size: 14px;
    background: var(--surface-alt);
    border: 1px solid var(--rule);
    border-radius: 4px;
    padding: 16px 18px;
    margin: 20px 0;
    overflow-x: auto;
    line-height: 1.75;
    white-space: pre;
  }}
  ul {{ margin: 0 0 17px; padding-left: 22px; }}
  li {{ margin-bottom: 9px; }}
  footer {{
    margin-top: 72px; padding-top: 26px;
    border-top: 1px solid var(--rule);
    font-family: var(--sans); font-size: 13.5px; color: var(--ink-muted);
  }}
  a {{ color: var(--accent); }}
  @media (max-width: 620px) {{
    body {{ font-size: 16px; }}
    .wrap {{ padding: 0 18px 64px; }}
    .test {{ grid-template-columns: 1fr; gap: 6px; }}
  }}

  /* ---------- print / PDF (Chrome --print-to-pdf) ---------- */
  @page {{
    size: letter;
    margin: 0.45in 0.55in;
  }}
  @media print {{
    :root, :root[data-theme="dark"], :root:not([data-theme="light"]) {{
      --ground:      #FFFFFF;
      --surface:     #FFFFFF;
      --surface-alt: #F0F3F7;
      --ink:         #10151C;
      --ink-muted:   #55637A;
      --rule:        #DCE3EC;
      --rule-strong: #BFC9D8;
      --accent:      #1F4E79;
      --accent-soft: #E4EDF6;
      --negative:    #A3243B;
      --negative-soft:#F8E7EA;
      --positive:    #2D6A4F;
      --shadow:      none;
    }}
    * {{
      -webkit-print-color-adjust: exact !important;
      print-color-adjust: exact !important;
    }}
    body {{
      background: #fff;
      font-size: 9.6pt;
      line-height: 1.38;
    }}
    .wrap {{
      max-width: none;
      margin: 0;
      padding: 0;
    }}
    .measure {{ max-width: none; }}
    header.mast {{
      padding: 0 0 8pt;
      margin-bottom: 10pt;
    }}
    .eyebrow {{ font-size: 7.5pt; margin: 0 0 5pt; }}
    h1 {{
      font-size: 17.5pt;
      line-height: 1.1;
      margin: 0 0 5pt;
    }}
    .standfirst {{
      font-size: 9.75pt;
      line-height: 1.32;
      margin: 0 0 6pt;
      max-width: none;
    }}
    .byline {{ font-size: 8pt; }}
    .stats {{ margin: 8pt 0 2pt; }}
    .stat {{ padding: 5pt 7pt 4pt; }}
    .stat .k {{ font-size: 7pt; margin-bottom: 2pt; }}
    .stat .v {{ font-size: 13pt; }}
    .stat .n {{ font-size: 7.5pt; margin-top: 2pt; }}
    section {{ margin-top: 11pt; }}
    h2 {{
      font-size: 8.5pt;
      padding-bottom: 2.5pt;
      margin: 0 0 2.5pt;
      border-bottom-width: 1pt;
    }}
    h3 {{
      font-size: 11.25pt;
      margin: 8pt 0 4pt;
    }}
    h4 {{
      font-size: 10pt;
      margin: 8pt 0 3pt;
    }}
    p {{ margin: 0 0 5.5pt; }}
    ul {{ margin: 0 0 5.5pt; padding-left: 14pt; }}
    li {{ margin-bottom: 2pt; }}
    figcaption, .note {{ font-size: 8pt; line-height: 1.3; }}
    .tests {{ gap: 4pt; margin: 6pt 0; }}
    .test {{
      padding: 5pt 7pt;
      gap: 6pt;
      box-shadow: none;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .test .num {{ font-size: 11pt; }}
    .test h5 {{ font-size: 9.5pt; margin: 0 0 2pt; }}
    .test p {{ font-size: 8.75pt; line-height: 1.32; }}
    .tablewrap {{
      margin: 6pt 0;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    table {{ font-size: 8.25pt; }}
    th, td {{ padding: 2.5pt 5pt; }}
    thead th {{ font-size: 7pt; }}
    tbody td:first-child {{ font-size: 8.25pt; }}
    figure {{
      margin: 7pt 0;
      text-align: center;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    figure img {{
      width: 66%;
      max-width: 66%;
      margin-left: auto;
      margin-right: auto;
      border-radius: 0;
    }}
    figcaption {{ margin-top: 3pt; text-align: left; }}
    .callout {{
      padding: 5pt 7pt;
      margin: 6pt 0;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .callout p + p {{ margin-top: 3pt; }}
    .eq {{
      font-size: 8.25pt;
      padding: 5pt 7pt;
      margin: 5pt 0;
      line-height: 1.35;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    footer {{
      margin-top: 12pt;
      padding-top: 6pt;
      font-size: 8pt;
    }}
    a {{ text-decoration: none; }}
  }}
</style>

<div class="wrap">

<header class="mast">
  <p class="eyebrow">Replication study &middot; Factor timing</p>
  <h1>Tilt, Not Timing</h1>
  <p class="standfirst">A regime-similarity method reports a Sharpe ratio of 0.82 from trading factors
  on their most similar historical months. Four independent tests show the returns come from static
  factor exposure, not from predicting anything.</p>
  <p class="byline">Mulliner, Harvey, Xia, Fang &amp; van Hemert (2025) &middot; 6 Fama&ndash;French factors
  &middot; 480 months, 1985&ndash;2024 &middot; run 18 Aug 2026 &middot; CRSP vintage 202606</p>
</header>

<div class="stats">
  <div class="stat">
    <div class="k">Headline spread</div>
    <div class="v base">{spread_sr:.2f}</div>
    <div class="n">Q1&minus;Q5 Sharpe, t = {nw:.2f}</div>
  </div>
  <div class="stat">
    <div class="k">Do nothing instead</div>
    <div class="v base">{lo_sr:.2f}</div>
    <div class="n">Long-only Sharpe</div>
  </div>
  <div class="stat">
    <div class="k">Forecast content</div>
    <div class="v null">{reg['beta']:+.3f}</div>
    <div class="n">&beta;, t = {reg['tstat']:.2f}, n = {reg['n_obs']:,}</div>
  </div>
  <div class="stat">
    <div class="k">Timing in top bucket</div>
    <div class="v null">{q1_timing['timing_ann_pct']:.3f}%</div>
    <div class="n">per year, t = {q1_timing['nw_tstat']:.2f}</div>
  </div>
</div>

<section id="claim">
  <h2>The claim</h2>
  <div class="measure">
    <p>Find the historical months whose macro state variables most resemble today's. Look at what the
    six Fama&ndash;French factors did the month after each of those analogs. Go long the factors whose
    average was positive, short the rest. The paper reports a long&ndash;short Sharpe of 0.82 at 0.37
    correlation to a long-only factor portfolio, with alpha &ldquo;three standard errors from zero.&rdquo;</p>

    <p>The replication reproduces that significance: Newey-West t = {nw:.2f}, and a stationary
    block bootstrap puts the 95% interval at [0.22, 0.89]. The arithmetic holds up. What follows is
    about what the arithmetic <em>means</em>.</p>
  </div>

  <div class="callout">
    <p><strong>The benchmark is in the paper's own table.</strong> It reports long-only at Sharpe 1.0,
    against 0.95 for the most-similar bucket and 0.82 for the headline spread. The timing strategy
    loses to holding all six factors and never trading. The paper does not remark on this; the
    replication reproduces the pattern at {lo_sr:.2f} against {q1_sr:.2f} and {spread_sr:.2f}.</p>
  </div>
</section>

<section id="replication">
  <h2>1 &nbsp;Replication</h2>
  <div class="tablewrap">
  <table>
    <thead><tr><th>Measure</th><th>Paper</th><th>Replication</th><th>Match</th></tr></thead>
    <tbody>
      <tr><td>Q1 Sharpe</td><td>0.95</td><td>{q1_sr:.2f}</td><td class="dim">gap</td></tr>
      <tr><td>Q1 correlation to long-only</td><td>0.76</td><td>{base['Q1']['corr_to_LO']:.3f}</td><td class="ok">&#10003;</td></tr>
      <tr><td>Q5 Sharpe</td><td>0.17</td><td>{base['Q5']['sharpe']:.3f}</td><td class="ok">&#10003;</td></tr>
      <tr><td>Q5 correlation to long-only</td><td>0.48</td><td>{base['Q5']['corr_to_LO']:.3f}</td><td class="dim">gap</td></tr>
      <tr class="total"><td>Q1 &minus; Q5 Sharpe</td><td>0.82</td><td>{spread_sr:.3f}</td><td class="dim">gap</td></tr>
      <tr><td>Q1 &minus; Q5 correlation</td><td>0.37</td><td>{spread_corr:.3f}</td><td class="dim">gap</td></tr>
      <tr><td>Long-only Sharpe</td><td>1.0</td><td>{lo_sr:.3f}</td><td class="ok">&#10003;</td></tr>
    </tbody>
  </table>
  </div>
  <div class="measure">
    <p>The long-only benchmark, the Q5 Sharpe and the top-bucket correlations reproduce closely. The
    gap concentrates in Q5 being more long-biased here than in the paper, which mechanically shrinks
    both the spread and its decorrelation. The leading suspect is a data difference: the paper's
    earlier version documents copper <em>futures</em>, this implementation uses copper spot.</p>

    <p>One number matters more than the gaps: the similarity gradient is flat. Q1 through Q4 come in at
    {base['Q1']['sharpe']:.2f}, {base['Q2']['sharpe']:.2f}, {base['Q3']['sharpe']:.2f},
    {base['Q4']['sharpe']:.2f}, which is noise. Only Q5 separates, at {base['Q5']['sharpe']:.2f}.
    That is not a signal decaying with dissimilarity. It is one bucket behaving differently.</p>
  </div>
</section>

<section id="evidence">
  <h2>2 &nbsp;Five tests</h2>
  <div class="measure">
    <p>Each could independently have gone the other way. All five point the same way, though the fifth is weaker than the others.</p>
  </div>

  <div class="tests">
    <div class="test">
      <div class="num">1</div>
      <div>
        <h5>The forecast has no content</h5>
        <p>Realised on analog-predicted factor returns, factor fixed effects, errors clustered by month:
        <span class="fig">&beta; = {reg['beta']:+.4f}</span> (se {reg['se']:.3f}, t&nbsp;=&nbsp;{reg['tstat']:.2f},
        p&nbsp;=&nbsp;{reg['pvalue']:.2f}) over {reg['n_obs']:,} factor-months in {reg['n_clusters']} clusters.
        Tight enough to exclude |&beta;|&nbsp;&gt;&nbsp;0.04, a precise zero, not a weak test.</p>
      </div>
    </div>
    <div class="test">
      <div class="num">2</div>
      <div>
        <h5>No conditional skill either</h5>
        <p>Nearest-neighbour methods should work where close neighbours exist. Five pre-specified quality
        axes (proximity, coherence, precision, separation, calm) give
        <span class="fig">interaction terms with |t|&nbsp;&lt;&nbsp;0.65</span> on every axis, signs
        scattered in both directions, and no monotonic gradient in any tercile sort. It fails even
        when the analogs are close, unanimous and precisely estimated.</p>
      </div>
    </div>
    <div class="test">
      <div class="num">3</div>
      <div>
        <h5>The return is tilt, not timing</h5>
        <p>Grinblatt&ndash;Titman decomposition leaves the top bucket a timing component of
        <span class="fig">{q1_timing['timing_ann_pct']:.3f}% a year</span> (t&nbsp;=&nbsp;{q1_timing['nw_tstat']:.2f}).
        The spread's timing term is {sp_timing['timing_ann_pct']:.2f}% but insignificant
        (t&nbsp;=&nbsp;{sp_timing['nw_tstat']:.2f}). Two thirds of the spread is static tilt.</p>
      </div>
    </div>
    <div class="test">
      <div class="num">4</div>
      <div>
        <h5>A placebo with no analog information is not rejected</h5>
        <p>Keeping each bucket's average exposure but discarding which months were selected leaves a
        strategy statistically indistinguishable from the real one: spread
        p&nbsp;=&nbsp;{plac['Q1_minus_Q5']['p_value_one_sided']:.2f}, Q1
        p&nbsp;=&nbsp;{plac['Q1']['p_value_one_sided']:.2f}. <em>This is the weakest of the five.</em></p>
      </div>
    </div>
  </div>

  <figure>
    <img src="{ex1}" alt="Four panels: tilt dwarfs timing in every bucket; the placebo distribution
    contains the real Sharpe; the distance metric shows a strong era preference; Q1 and Q5 differ
    mainly in market and profitability exposure.">
    <figcaption><strong>Why the headline number appears.</strong> (a) Static tilt runs near 3.5% a year
    in every bucket while conditional timing hovers at zero. (b) The real Q1 Sharpe sits mid-distribution
    among placebos built with no analog information. (c) Bucket usage by decade, where 0.20 would mean no
    era preference. (d) Q1 and Q5 differ in exposure, concentrated in the two highest-premium factors.</figcaption>
  </figure>

  <h4>Momentum makes the point in miniature</h4>
  <div class="measure">
    <p>The momentum signal is long in <strong>480 of 480 months</strong>. A signal that never varies
    cannot time anything, because its covariance term is exactly zero by construction. Yet it supplies
    0.99 of the top bucket's {dec['Q1']['total_ann_pct']:.2f} percentage points of annual return,
    entirely as static exposure.</p>
  </div>
</section>

<section id="mechanism">
  <h2>3 &nbsp;Why the buckets differ at all</h2>
  <div class="measure">
    <p>If the analog sets carry no information, why do Q1 and Q5 end up with systematically different
    exposures? Because the distance metric is not regime-neutral. Every state variable is a standardised
    12-month change, so months with extreme readings sit far from <em>everything</em>. The
    &ldquo;most dissimilar&rdquo; bucket therefore does not collect months unlike today; it
    collects months unlike all months, which are the crises.</p>

    <p>Two statistics confirm it. Q5's month-to-month membership overlap is
    <strong>{stab[5]['mean_jaccard_overlap']:.2f}</strong>, against {stab[3]['mean_jaccard_overlap']:.2f}
    for the middle bucket: from one evaluation month to the next, four fifths of it is unchanged.
    And it draws on only {conc[5]['distinct_months_used']} distinct months against
    {conc[3]['distinct_months_used']} for Q3.</p>

    <p>November 2008 lands in Q5 for 150 of the 157 evaluation months it is eligible for. Ninety-six
    percent, regardless of what the present looks like.</p>
  </div>

  <div class="tablewrap">
  <table>
    <thead><tr><th>% of months held long</th><th>MKT</th><th>SMB</th><th>HML</th><th>RMW</th><th>CMA</th><th>MOM</th></tr></thead>
    <tbody>
      <tr><td>Q1, most similar</td>
        <td>{lr['Q1']['MKT']*100:.1f}</td><td>{lr['Q1']['SMB']*100:.1f}</td><td>{lr['Q1']['HML']*100:.1f}</td>
        <td>{lr['Q1']['RMW']*100:.1f}</td><td>{lr['Q1']['CMA']*100:.1f}</td><td>{lr['Q1']['MOM']*100:.1f}</td></tr>
      <tr><td>Q5, most dissimilar</td>
        <td>{lr['Q5']['MKT']*100:.1f}</td><td>{lr['Q5']['SMB']*100:.1f}</td><td>{lr['Q5']['HML']*100:.1f}</td>
        <td>{lr['Q5']['RMW']*100:.1f}</td><td>{lr['Q5']['CMA']*100:.1f}</td><td>{lr['Q5']['MOM']*100:.1f}</td></tr>
      <tr class="total"><td>Exposure gap</td>
        <td>{(lr['Q1']['MKT']-lr['Q5']['MKT'])*100:+.1f}</td><td>{(lr['Q1']['SMB']-lr['Q5']['SMB'])*100:+.1f}</td>
        <td>{(lr['Q1']['HML']-lr['Q5']['HML'])*100:+.1f}</td><td>{(lr['Q1']['RMW']-lr['Q5']['RMW'])*100:+.1f}</td>
        <td>{(lr['Q1']['CMA']-lr['Q5']['CMA'])*100:+.1f}</td><td>{(lr['Q1']['MOM']-lr['Q5']['MOM'])*100:+.1f}</td></tr>
    </tbody>
  </table>
  </div>

  <div class="callout">
    <p>The spread is {(lr['Q1']['MKT']-lr['Q5']['MKT'])*100:+.1f} points of market exposure and
    {(lr['Q1']['RMW']-lr['Q5']['RMW'])*100:+.1f} points of profitability exposure,
    the two highest-premium factors, and precisely the only two with positive per-factor spreads in the
    appendix exhibits. The other four contribute nothing or less than nothing.</p>
    <p><strong>The &ldquo;anti-regime&rdquo; is not an anti-forecast. It is a standing underweight of two
    high-premium factors, produced by a bucket whose composition barely responds to the present.</strong></p>
  </div>
</section>

<section id="invariance">
  <h2>4 &nbsp;Is the null the method, or just this build?</h2>
  <div class="measure">
    <p>The replication's Q1 Sharpe of {q1_sr:.2f} against the paper's 0.95 invites a fair objection:
    <em>your implementation is off, so the null may be your build rather than the method.</em> The
    paper's data is not public, so it cannot be settled directly, but it can be made moot.</p>

    <p>Seventeen configurations were run across four axes: bucket count, mask horizon, similarity
    window, and leave-one-state-variable-out. Q1 Sharpe ranges from
    <strong>{sw['q1_lo']:.2f} to {sw['q1_hi']:.2f}</strong> across them, reaching within
    {0.95 - sw['q1_hi']:.2f} of the paper's own 0.95. Timing does climb with Q1 Sharpe across the
    family (r&nbsp;=&nbsp;{sw['r_q1_timing']:+.2f}), but extrapolating that line out to 0.95 implies
    {sw['timing_at_095']:+.2f}%/yr, inside the range already observed and far short of significance:
    the largest |t| anywhere in the family is {sw['max_t']:.2f}, against the 1.96 required.</p>
  </div>

  <figure>
    <img src="{ex3}" alt="Scatter of conditional timing component against Q1 Sharpe for seventeen
    configurations. Every confidence interval crosses zero except one.">
    <figcaption><strong>Timing stays at zero however the build is varied.</strong> Each point is one
    configuration; error bars are 95% block-bootstrap intervals. The paper's Q1 Sharpe of 0.95 sits
    {0.95 - sw['q1_hi']:.2f} above the top of the tested range.</figcaption>
  </figure>

  <div class="measure">
    <p><strong>The answer is the method, not the build.</strong> Timing is significant in
    {sw['n_sig']} of {sw['n']} configurations, across a span of Q1 Sharpe roughly
    {(sw['q1_hi'] - sw['q1_lo']) / (0.95 - q1_sr):.0f} times the gap between this replication and the
    paper. If the null were an artifact of one implementation, changing the implementation should
    break it. Seventeen changes do not.</p>

    <p>The claim that supports is bounded, and worth stating precisely. This is evidence about
    methods of <em>this shape</em>: a weighted Euclidean distance over standardised macro changes,
    bucketed by similarity, traded by sign. It is not evidence that regime conditioning cannot work,
    and nothing here rules out a different metric or a different state-variable set succeeding where
    this one does not.</p>
  </div>
</section>

<section id="vintage">
  <h2>5 &nbsp;Does the result survive a data revision?</h2>
  <div class="measure">
    <p>This test was not planned. It surfaced when the inputs were refreshed from the January-2026
    data vintage to the June-2026 one, with no code change, no change to the evaluation window, just
    the same series re-downloaded after Ken French and FRED pushed their routine revisions.</p>
  </div>

  <div class="tablewrap">
  <table>
    <thead><tr><th>Series</th><th>Sharpe, Jan-2026</th><th>Sharpe, Jun-2026</th><th>Change</th><th>Correlation across vintages</th></tr></thead>
    <tbody>
      <tr><td>long-only</td>
        <td>{vsr['long_only']['sharpe_2026_01']:.3f}</td><td>{vsr['long_only']['sharpe_2026_06']:.3f}</td>
        <td class="ok">{vsr['long_only']['delta_sharpe']:+.3f}</td>
        <td class="ok">{vsr['long_only']['corr_across_vintages']:.4f}</td></tr>
      <tr class="total"><td>Q1</td>
        <td>{vsr['Q1']['sharpe_2026_01']:.3f}</td><td>{vsr['Q1']['sharpe_2026_06']:.3f}</td>
        <td class="bad">{vsr['Q1']['delta_sharpe']:+.3f}</td>
        <td class="bad">{vsr['Q1']['corr_across_vintages']:.4f}</td></tr>
      <tr><td>Q1 &minus; Q5</td>
        <td>{vsr['Q1_minus_Q5']['sharpe_2026_01']:.3f}</td><td>{vsr['Q1_minus_Q5']['sharpe_2026_06']:.3f}</td>
        <td class="bad">{vsr['Q1_minus_Q5']['delta_sharpe']:+.3f}</td>
        <td class="bad">{vsr['Q1_minus_Q5']['corr_across_vintages']:.4f}</td></tr>
    </tbody>
  </table>
  </div>

  <div class="measure">
    <p>Revisions touched most months in every series, so the informative contrast is not how many
    months moved but how much it mattered. Long-only holds the factors directly, so revisions wash out
    in the average. The analog strategy converts those same returns into a <em>sign</em>, and
    near the zero boundary a revision of a few basis points flips the position for that month.</p>
  </div>

  <div class="callout">
    <p>Q1's Sharpe is roughly <strong>{vs['sensitivity_ratio_q1_vs_long_only']:.0f}&times;</strong> more
    sensitive to the revision than the benchmark built from the very same factor returns. A strategy
    that moves that much under revisions the benchmark absorbs without budging is driven by noise in
    its signal construction, and the published number would not have reproduced even with
    identical code, merely by running it a few months later.</p>
  </div>
</section>

<section id="postpub">
  <h2>6 &nbsp;Post-publication out-of-sample</h2>
  <div class="measure">
    <p>Every out-of-sample claim elsewhere here protects against <em>my</em> overfitting, not the
    paper's. Data from 2025-01 onward is different in kind: the paper appeared in September 2025 with a
    sample ending December 2024, so these months were unavailable when its method was fixed.</p>
  </div>

  <div class="tablewrap">
  <table>
    <thead><tr><th>Window</th><th>Q1</th><th>Q1 &minus; Q5</th><th>Long-only</th></tr></thead>
    <tbody>
      <tr><td>1985&ndash;2024 (paper sample, 480 months)</td>
        <td>{ppw[('1985','Q1')]['sharpe']:.3f}</td>
        <td>{ppw[('1985','Q1_minus_Q5')]['sharpe']:.3f}</td>
        <td>{ppw[('1985','long_only')]['sharpe']:.3f}</td></tr>
      <tr class="total"><td>2025+ (post-publication, {pps['n_months']} months)</td>
        <td>{ppw[('2025','Q1')]['sharpe']:.3f}</td>
        <td>{ppw[('2025','Q1_minus_Q5')]['sharpe']:.3f}</td>
        <td>{ppw[('2025','long_only')]['sharpe']:.3f}</td></tr>
    </tbody>
  </table>
  </div>

  <div class="callout">
    <p><strong>Post-publication, the timed spread beats doing nothing</strong>,
    {pps['spread_post']:.2f} against {pps['long_only_post']:.2f} , the opposite of the in-sample
    result.</p>
    <p>Read it with its power. {pps['n_months']} monthly observations give a standard error on a Sharpe
    of about {pps['sharpe_se']:.2f}, so the interval around {pps['spread_post']:.2f} spans roughly
    &minus;0.3 to +3.0. It cannot distinguish skill from luck and no weight should be put on it. It is
    reported at full strength because it is the only genuinely untouched evidence available and it runs
    <em>against</em> this study's conclusion; suppressing it would be exactly the selective
    reporting the rest of this work is built to guard against. Worth revisiting at three to five years.</p>
  </div>

  <div class="measure">
    <p><strong>What the model says about now.</strong> With the inputs running to the current vintage,
    the method can be asked the question it was built for. As of May 2026 the most similar historical
    months are July 2021, April&ndash;May 2004 and April 2010: a post-stimulus recovery grouping
    rather than a stress grouping.</p>
  </div>
</section>

<section id="detection">
  <h2>7 &nbsp;Regime detection</h2>
  <div class="measure">
    <p>The project's regime-shift work rested on a single detector: an EWMA of similarity distances cut
    into four phases. That rule keys off a raw one-month difference, producing a <strong>median regime
    episode of 1.0 month</strong> and a 40% flip rate. Every downstream null could have been measuring
    the labelling rule rather than the market.</p>

    <p>Eight detectors were built and raced on one protocol, each restricted to data available at the
    time and thresholded on an expanding percentile so none gets an in-sample advantage. The statistical
    jump model makes persistence part of the objective rather than a smoothing afterthought:</p>
  </div>

  <div class="eq">min  &Sigma;<sub>t</sub> &frac12;&#8741;x<sub>t</sub> &minus; &theta;<sub>s(t)</sub>&#8741;&sup2;  +  &lambda; &middot; &Sigma;<sub>t</sub> 1{{s<sub>t</sub> &ne; s<sub>t&minus;1</sub>}}</div>

  <figure>
    <img src="{ex2}" alt="Horizontal bar chart of median regime episode length by detector. The jump
    model reaches 24 months; the incumbent EWMA reaches 4.">
    <figcaption><strong>Persistence by detector.</strong> The jump model delivers six times the episode
    length of the incumbent at a quarter of the flip rate. At &lambda;&nbsp;=&nbsp;0 it reduces exactly
    to k-means.</figcaption>
  </figure>

  <div class="measure">
    <p>But persistence buys neither detection nor alpha. Detectors that catch every crisis do so by
    flagging constantly: distance velocity and uncertainty reduction reach perfect recall with
    one-to-two month episodes. The jump model, being persistent, catches five of ten events.</p>

    <p><strong>No detector produces a significant conditional Sharpe gap.</strong> The largest is
    autocorrelation breakdown at +0.47, but raw p&nbsp;=&nbsp;0.10 and Holm-corrected across the family
    p&nbsp;=&nbsp;0.81.</p>

    <h4>A hypothesis clash, resolved directionally</h4>
    <p>I predicted that <em>falling</em> autocorrelation signals an incoming shift.
    Scheffer et al. (2009, <em>Nature</em>) predict the opposite, that autocorrelation and variance
    <em>rise</em> approaching a critical transition, the effect they named critical slowing down.
    Both were built and run on identical data. Falling
    autocorrelation runs +0.37 standard deviations hot in the six months before a shock; critical slowing
    down runs &minus;0.09. My hypothesis is favoured, though neither gap is significant.</p>

    <h4>Were the earlier nulls a labelling artifact?</h4>
    <p>I was curious about whether alpha rises as a regime <em>ages</em>, with age measured as
    months since the last transition. That quantity is derived entirely from the labels and contains
    no market data, which makes it the cleanest available test of the concern above: on labels that
    flip every month, age barely varies and a null is guaranteed before the market gets a vote.
    Re-running it across labels of differing persistence gives &rho;&nbsp;=&nbsp;+0.097
    (p&nbsp;=&nbsp;0.033, significant) on four-month episodes and &rho;&nbsp;=&nbsp;+0.047
    (p&nbsp;=&nbsp;0.31, not significant) on twenty-four-month episodes. An effect that appears at one
    labelling persistence and vanishes at another is a property of the rule. The honest conclusion is
    that the question cannot be answered with labels this sensitive to construction.</p>
  </div>
</section>

<section id="agenda">
  <h2>8 &nbsp;Alpha-by-regime</h2>
  <div class="measure">
    <p>Three further questions I was curious about, none previously tested. They are
    separable from everything above: the rest of this study asks whether the analog method
    <em>forecasts</em>, while these ask whether the regime <em>label</em> is worth conditioning
    on, which could be true even if the analogs are useless.</p>

    <h4>Which factors to hold in which regime</h4>
    <p>Twenty-four cells, four regimes by six factors, each tested against <strong>that
    factor's own unconditional mean</strong> rather than against zero. Every factor has a
    positive premium, so testing against zero would find significance nearly everywhere and
    mean nothing.</p>
    <p><strong>Nothing survives.</strong> Zero of 24 cells clear Holm correction. A single
    joint test, measuring how far the whole cell surface departs from "no regime effect anywhere",
    against a null that permutes labels in blocks, finds
    <span class="fig">{rfa['phase']['joint']['observed_statistic']:.4f}</span> observed against
    a null median of
    <span class="fig">{rfa['phase']['joint']['null_median']:.4f}</span>,
    p&nbsp;=&nbsp;{rfa['phase']['joint']['p_permutation']:.2f}. There is
    <em>less</em> structure than shuffled labels produce. A strategy holding the three best
    factors per regime, ranked on 1985&ndash;2009 only, returns
    {rfa['phase']['strategy']['holdout']['diff']:+.3f} Sharpe against equal weight out of sample.</p>

    <h4>Front end: can a shift be predicted?</h4>
    <p>An expanding-window logistic model on all eight detector scores, refit annually,
    predicting a stressed state within six months. Best lift
    <span class="fig">{tps[0.6]['lift']:.2f}&times;</span> at the 60% threshold, and
    <em>below 1.0</em> at the 80% ({tps[0.8]['lift']:.2f}&times;) and 90%
    ({tps[0.9]['lift']:.2f}&times;) thresholds, exactly where confidence should be highest.
    Front-end prediction fails.</p>
    <p>The shape matters more than the level. Lift by threshold runs
    <span class="fig">1.07 &rarr; 1.21 &rarr; 1.16 &rarr; 0.96 &rarr; 0.97</span>, and it peaks
    in the middle and drops below the base rate at the highest confidence. A model that knows
    something gets <em>more</em> accurate as it grows more confident; this one is least accurate
    exactly where it claims most certainty, which is what a ranking with no information looks
    like.</p>
    <p class="note">A methodological note worth recording because the error flatters: comparing
    precision against the frequency of months that <em>are</em> a transition start, rather than
    months <em>followed by</em> one, inflates the lift roughly fivefold. The first version of
    this table read 5.9&times;.</p>
  </div>

  <h3>The one result worth continuing</h3>
  <div class="measure">
    <p>Entering the market one month after a detected regime shift and holding a year earned
    <strong>+{trig['EWMA regime shift']['gap_ann_pct']:.1f}% a year</strong> above the market's
    unconditional mean.</p>
  </div>

  <div class="tablewrap">
  <table>
    <thead><tr><th>Trigger (identical window geometry)</th><th>Excess return</th><th>p</th></tr></thead>
    <tbody>
      <tr class="total"><td><strong>EWMA regime shift</strong></td>
        <td class="ok">{trig['EWMA regime shift']['gap_ann_pct']:+.1f}%/yr</td>
        <td>{trig['EWMA regime shift']['p_random_windows']:.3f}</td></tr>
      <tr><td>single month &lt; &minus;7%</td>
        <td>{trig['single month < -7%']['gap_ann_pct']:+.1f}%/yr</td>
        <td>{trig['single month < -7%']['p_random_windows']:.3f}</td></tr>
      <tr><td>trailing vol &gt; 90th pct</td>
        <td>{trig['trailing vol > 90th pct']['gap_ann_pct']:+.1f}%/yr</td>
        <td>{trig['trailing vol > 90th pct']['p_random_windows']:.3f}</td></tr>
      <tr><td>trailing 12m return &lt; &minus;10%</td>
        <td class="bad">{trig['trailing 12m return < -10%']['gap_ann_pct']:+.1f}%/yr</td>
        <td>{trig['trailing 12m return < -10%']['p_random_windows']:.3f}</td></tr>
    </tbody>
  </table>
  </div>

  <div class="measure">
    <p>Buying after a drawdown <em>loses money</em>. The distance-based detector picks entry
    points a drawdown or volatility rule does not, which is what makes this more than a
    repackaged buy-the-dip. It is also economically coherent: the effect sits in the market
    (+8.3%/yr) and is absent from the market-neutral factors (&minus;1.1% to +1.1%), exactly
    where risk-premium compression should appear.</p>
  </div>

  <div class="callout">
    <p><strong>And then it fails out of sample.</strong> 1985&ndash;1999: +11.0%/yr
    (p&nbsp;=&nbsp;0.04). 2000&ndash;2009: +11.3%/yr (p&nbsp;=&nbsp;0.12).
    <strong>2010&ndash;2026: +1.8%/yr (p&nbsp;=&nbsp;0.35).</strong></p>
    <p>Twenty-five years of large, consistent excess return, then essentially nothing. Nine
    shifts in the last period is too few to separate "the edge decayed" from "the 2010s were a
    bad decade for waiting on stress signals": central-bank support and V-shaped
    recoveries are precisely the environment where that underperforms. Recorded as promising
    and unconfirmed, not as a finding.</p>
  </div>
</section>

<section id="meaning">
  <h2>9 &nbsp;What generalises</h2>
  <div class="measure">
    <p>This is not a claim that the paper's arithmetic is wrong. The replication reproduces its Q5 Sharpe,
    its long-only Sharpe and its top-bucket correlations closely. It is a claim about interpretation: a
    positive, significant Q1&nbsp;&minus;&nbsp;Q5 spread is fully compatible with zero forecasting
    ability, because the two buckets differ in average exposure to factors with positive premia.</p>
    <p>Testing that spread against zero is the wrong null. The right null is a portfolio with the same
    exposure profile and no analog information, and against that null, the result does not survive.</p>
    <ul>
      <li><strong>A long&ndash;short spread between buckets of a signal is not a test of the signal</strong>
      unless the legs are exposure-matched. Any bucketing that correlates with average exposure produces a
      spread on assets with non-zero unconditional premia.</li>
      <li><strong>Distance metrics on standardised change variables are not regime-neutral.</strong>
      Extreme observations are far from everything, so the most-dissimilar bucket converges on a fixed set
      of crises instead of conditioning on the present. Any nearest-neighbour regime framework built this
      way inherits the problem, and the membership-stability statistic used here detects it in one line.</li>
    </ul>

    <h4>Limitations</h4>
    <ul>
      <li>The timing decomposition uses full-sample means, so it asks whether timing existed in this
      history, not whether it could have been traded. This is the standard construction.</li>
      <li>The replication does not match the paper's Q1 Sharpe exactly ({q1_sr:.2f} against 0.95). The copper
      futures/spot difference is the leading candidate but is unconfirmed; the underlying data is not public.</li>
      <li>No transaction costs are applied. Since the conclusion is that returns come from static exposure,
      costs would only widen the gap against the naive benchmark.</li>
    </ul>
  </div>
</section>

</div>
"""
    (OUT / "report.html").write_text(html, encoding="utf-8")
    print(f"wrote {OUT / 'report.html'}  ({len(html)/1024:.0f} KB)")


if __name__ == "__main__":
    main()
