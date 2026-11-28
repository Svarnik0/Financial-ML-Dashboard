"""
dashboard.py — Streamlit front-end (dark "fintech terminal" theme).

Run it with:   streamlit run dashboard.py   (or: py -3.10 -m streamlit run dashboard.py)

The look is driven by two things:
  * .streamlit/config.toml  — Streamlit's native dark theme (colors/font)
  * the CSS injected below   — Google fonts, glassy KPI cards, gradient header,
                               styled tabs / tables / sidebar

Pages
-----
Overview            — findings (works / mixed / doesn't), workflow, feature tour
Verdict             — Overweight / Neutral / Avoid call + vol-targeted size + news context
Advisor Backtest    — replays the Verdict through history vs buy-and-hold
Strategy            — the cross-sectional momentum strategy: equity curves,
                      leaderboard, current top picks, feature importances
Volatility Forecast — forward volatility curve + predicted vs realized
Real-Time Data      — price history and realized return / risk
Predictions         — the CNN-LSTM hybrid: forward price path + validation
News                — multi-feed news search with FinBERT sentiment and daily log
"""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import streamlit as st

import utils
import verdict as V   # crypto detection + peer universe (lightweight import)

# --------------------------------------------------------------------------- #
# Page setup
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Quant Research Dashboard", page_icon="📈",
                   layout="wide", initial_sidebar_state="expanded")

# Palette — keep in sync with .streamlit/config.toml
BG      = "#080610"   # near-black, purple undertone
SURFACE = "#140f22"
SURF_2  = "#1d1533"
BORDER  = "#2c2142"
TEXT    = "#ece8f4"
MUTED   = "#9a90ad"
ACCENT  = "#a855f7"   # violet
ACCENT2 = "#f472b6"   # soft pink (secondary)
UP      = "#34d399"   # green  (semantic — up)
DOWN    = "#f87171"   # red    (semantic — down)

# --------------------------------------------------------------------------- #
# Global styling
# --------------------------------------------------------------------------- #
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

  :root {
    --bg:#080610; --surface:#140f22; --surf2:#1d1533; --border:#2c2142;
    --text:#ece8f4; --muted:#9a90ad; --accent:#a855f7; --accent2:#f472b6;
    --up:#34d399; --down:#f87171;
  }

  /* base canvas ---------------------------------------------------------- */
  .stApp { background:
      radial-gradient(1200px 600px at 12% -5%, rgba(168,85,247,.12), transparent 55%),
      radial-gradient(1000px 520px at 100% 0%, rgba(244,114,182,.08), transparent 50%),
      var(--bg);
  }
  html, body, [class*="css"] { font-family:'Inter',system-ui,sans-serif;
         font-variant-emoji:text; }          /* prefer monochrome emoji glyphs */
  .block-container { padding-top:1.4rem; padding-bottom:3rem; max-width:1280px; }

  /* headings ------------------------------------------------------------- */
  h1,h2,h3 { font-family:'Space Grotesk','Inter',sans-serif; letter-spacing:-.02em;
             color:var(--text); }
  h1 { font-weight:700; } h2,h3 { font-weight:600; }

  /* hero header ---------------------------------------------------------- */
  .hero { position:relative; border:1px solid var(--border); border-radius:18px;
          padding:26px 30px; margin-bottom:22px; overflow:hidden;
          background:linear-gradient(135deg, rgba(168,85,247,.20), rgba(244,114,182,.12) 55%, rgba(20,15,34,.5));
          box-shadow:0 10px 40px -18px rgba(0,0,0,.85); }
  .hero::after { content:''; position:absolute; inset:0;
          background:radial-gradient(600px 180px at 85% -40%, rgba(168,85,247,.30), transparent 60%);
          pointer-events:none; }
  .hero h1 { margin:0 0 6px 0; font-size:2.0rem; }
  .hero p  { margin:0; color:var(--muted); font-size:.98rem; max-width:70ch; }
  .hero .eyebrow { display:inline-block; font-family:'JetBrains Mono',monospace;
          font-size:.72rem; letter-spacing:.18em; text-transform:uppercase;
          color:var(--accent); margin-bottom:12px;
          padding:4px 10px; border:1px solid rgba(168,85,247,.40); border-radius:999px;
          background:rgba(168,85,247,.10); }

  /* KPI cards ------------------------------------------------------------ */
  .kpi-grid { display:grid; gap:14px; margin:2px 0 6px 0; }
  .kpi { border:1px solid var(--border); border-radius:14px; padding:16px 18px;
         background:linear-gradient(180deg, rgba(24,34,56,.9), rgba(18,26,42,.9));
         backdrop-filter:blur(6px); position:relative; overflow:hidden;
         transition:transform .15s ease, border-color .15s ease; }
  .kpi:hover { transform:translateY(-2px); border-color:rgba(168,85,247,.50); }
  .kpi::before { content:''; position:absolute; left:0; top:0; bottom:0; width:3px;
         background:linear-gradient(var(--accent),var(--accent2)); opacity:.95; }
  .kpi .label { color:var(--muted); font-size:.72rem; letter-spacing:.09em;
         text-transform:uppercase; font-weight:600; }
  .kpi .value { font-family:'Space Grotesk',sans-serif; font-weight:700;
         font-size:1.7rem; color:var(--text); margin-top:7px; line-height:1.1;
         font-variant-numeric:tabular-nums; }
  .kpi .delta { font-family:'JetBrains Mono',monospace; font-size:.8rem;
         margin-top:8px; display:inline-flex; align-items:center; gap:5px; }
  .delta.up   { color:var(--up); }  .delta.down { color:var(--down); }
  .delta.flat { color:var(--muted); }

  /* native st.metric (used on a couple of pages) ------------------------- */
  [data-testid="stMetric"] { background:var(--surface); border:1px solid var(--border);
         border-radius:14px; padding:14px 16px; }
  [data-testid="stMetricValue"] { font-family:'Space Grotesk',sans-serif;
         font-size:1.5rem; font-variant-numeric:tabular-nums; }
  [data-testid="stMetricLabel"] { color:var(--muted); }

  /* sidebar -------------------------------------------------------------- */
  section[data-testid="stSidebar"] { background:#0c111c;
         border-right:1px solid var(--border); }
  section[data-testid="stSidebar"] .brand { font-family:'Space Grotesk',sans-serif;
         font-weight:700; font-size:1.15rem; color:var(--text);
         display:flex; align-items:center; gap:9px; margin:4px 0 2px 0; }
  section[data-testid="stSidebar"] .brand .dot { width:9px; height:9px; border-radius:50%;
         background:var(--accent); box-shadow:0 0 12px var(--accent); }
  /* radio -> nav pills */
  /* sidebar nav (styled at LABEL level, which works across Streamlit versions):
     - letters: platinum gradient (clipped to the text)
     - emoji: silver on inactive items (grayscale), FULL COLOUR on the active one
     - active item: purple-gradient bar on ::before
     The platinum gradient is near-colourless, so it survives the grayscale that
     desaturates the inactive emoji; the active item drops the filter so its
     emoji shows true colour and the ::before bar keeps its purple. */
  /* inactive items: platinum-gradient letters (clip), emoji as platinum
     silhouettes (the clip desaturates them). */
  section[data-testid="stSidebar"] div[role="radiogroup"] label {
         position:relative; border-radius:10px; padding:8px 12px 8px 16px;
         margin-bottom:3px; font-weight:600;
         background:linear-gradient(135deg,#f4f6fb 0%,#aeb3c2 50%,#e9ebf2 100%);
         -webkit-background-clip:text; background-clip:text;
         -webkit-text-fill-color:transparent; color:#c9cdd8;
         transition:box-shadow .12s; }
  section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
         box-shadow:inset 0 0 0 999px rgba(255,255,255,.04); }
  /* active item: DROP the clip so the emoji shows its real colour again; letters
     fall back to a solid platinum; add the purple bar. */
  section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
  section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
         background:none; -webkit-background-clip:border-box; background-clip:border-box;
         -webkit-text-fill-color:initial; color:#e6e8f0;
         /* force COLOUR emoji here: the global text-presentation setting made
            Windows pick monochrome Segoe UI Symbol glyphs (only 🧠 escaped it) */
         font-variant-emoji:emoji;
         font-family:'Inter','Segoe UI Emoji','Apple Color Emoji','Noto Color Emoji',sans-serif; }
  section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) *,
  section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] * {
         font-variant-emoji:emoji;
         font-family:'Inter','Segoe UI Emoji','Apple Color Emoji','Noto Color Emoji',sans-serif; }
  section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"]::before,
  section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked)::before {
         content:''; position:absolute; left:3px; top:7px; bottom:7px; width:3px;
         border-radius:2px;
         background:linear-gradient(180deg,#a855f7,#f472b6);
         box-shadow:0 0 8px rgba(168,85,247,.55); }
  /* force the selected radio dot purple (theme isn't loading, so it defaults red) */
  section[data-testid="stSidebar"] input { accent-color:#a855f7; }
  section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) > div:first-child,
  section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) > div:first-child > div {
         background:linear-gradient(135deg,#a855f7,#f472b6) !important;
         border-color:#a855f7 !important; }
  /* sidebar nav buttons (Material-icon menu) */
  section[data-testid="stSidebar"] .stButton>button {
         background:transparent; border:1px solid transparent; color:var(--muted);
         justify-content:flex-start; font-weight:600; box-shadow:none;
         border-radius:10px; padding:8px 12px; }
  section[data-testid="stSidebar"] .stButton>button:hover {
         background:var(--surf2); color:var(--text); border-color:transparent;
         box-shadow:none; transform:none; }
  section[data-testid="stSidebar"] .stButton>button[kind="primary"],
  section[data-testid="stSidebar"] .stButton>button[data-testid="stBaseButton-primary"] {
         background:linear-gradient(90deg, rgba(168,85,247,.20), rgba(244,114,182,.05));
         border-color:rgba(168,85,247,.45); color:var(--text); }

  /* tabs ----------------------------------------------------------------- */
  .stTabs [data-baseweb="tab-list"] { gap:6px; border-bottom:1px solid var(--border); }
  .stTabs [data-baseweb="tab"] { background:transparent; border-radius:9px 9px 0 0;
         color:var(--muted); font-weight:600; padding:8px 16px; }
  .stTabs [aria-selected="true"] { color:var(--text);
         background:var(--surface); border-bottom:2px solid var(--accent); }

  /* buttons -------------------------------------------------------------- */
  .stButton>button { border-radius:10px; font-weight:600; border:1px solid rgba(168,85,247,.55);
         background:linear-gradient(180deg, rgba(168,85,247,.28), rgba(244,114,182,.10));
         color:var(--text); transition:all .15s; }
  .stButton>button:hover { border-color:var(--accent);
         box-shadow:0 0 0 3px rgba(168,85,247,.18); transform:translateY(-1px); }

  /* sliders: handle ("dot") + filled track -> purple gradient.
     Targeted via data-baseweb (version-independent) rather than a testid wrapper. */
  [data-baseweb="slider"] [role="slider"] {
         background:linear-gradient(135deg,#a855f7,#f472b6) !important;
         border:none !important; box-shadow:0 0 0 4px rgba(168,85,247,.22) !important; }
  [data-baseweb="slider"] [role="slider"]:hover,
  [data-baseweb="slider"] [role="slider"]:focus {
         box-shadow:0 0 0 6px rgba(168,85,247,.30) !important; }
  /* --fill is set per slider by the small script below (handle position %),
     so the purple gradient fills up/down as you drag; the rest stays light. */
  [data-baseweb="slider"] > div:not([data-testid]) > div:first-child,
  [data-testid="stSlider"] [role="group"] > div > div:first-child:not([data-testid]) {
         background:linear-gradient(90deg,
             #a855f7 0%, #f472b6 var(--fill, 0%),
             rgba(226,214,255,.28) var(--fill, 0%), rgba(226,214,255,.28) 100%) !important; }
  /* newer Streamlit: the handle is the absolutely-positioned child */
  [data-testid="stSlider"] [role="group"] > div > div[style*="translate"] > div:not([data-testid]):not([style*="clip"]),
  [data-testid="stSlider"] [role="group"] > div > div[style*="translate"] {
         background:linear-gradient(135deg,#a855f7,#f472b6) !important;
         border:none !important; box-shadow:0 0 0 4px rgba(168,85,247,.22) !important; }
  /* hide the zero-height helper iframe that hosts the script */
  iframe[height="0"] { display:none; }
  div[data-testid="stElementContainer"]:has(> iframe[height="0"]),
  div.element-container:has(> iframe[height="0"]),
  div[data-testid="element-container"]:has(iframe[height="0"]) { display:none; }

  /* tables & charts ------------------------------------------------------ */
  [data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:12px; }
  [data-testid="stElementContainer"] div[data-testid="stVegaLiteChart"],
  .stLineChart, .stBarChart { background:var(--surface); border:1px solid var(--border);
         border-radius:12px; padding:10px; }

  /* misc ----------------------------------------------------------------- */
  hr { border-color:var(--border); }
  .stAlert { border-radius:12px; border:1px solid var(--border); }
  [data-testid="stCaptionContainer"] { color:var(--muted); filter:grayscale(1); }
  /* section eyebrow used before subheaders */
  .sec { font-family:'JetBrains Mono',monospace; font-size:.7rem; letter-spacing:.16em;
         text-transform:uppercase; color:var(--accent); margin:18px 0 -6px 2px; }

  /* news ----------------------------------------------------------------- */
  .news-q { color:var(--muted); margin:2px 0 14px 2px; font-size:.95rem; }
  .news-q b { color:var(--text); }
  .chip { display:inline-block; margin-left:8px; padding:2px 10px; border-radius:999px;
          font-family:'JetBrains Mono',monospace; font-size:.68rem; letter-spacing:.08em;
          text-transform:uppercase; color:#d8b4fe; border:1px solid rgba(168,85,247,.4);
          background:rgba(168,85,247,.10); vertical-align:middle; }
  .nlist { display:flex; flex-direction:column; gap:10px; margin-top:8px; }
  a.ncard { display:block; text-decoration:none !important; border:1px solid var(--border);
          border-radius:14px; padding:14px 18px;
          background:linear-gradient(180deg, rgba(29,21,51,.85), rgba(20,15,34,.85));
          transition:transform .12s ease, border-color .12s ease; }
  a.ncard:hover { transform:translateY(-1px); border-color:rgba(168,85,247,.55); }
  .nmeta { font-family:'JetBrains Mono',monospace; font-size:.72rem; color:var(--muted);
          display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
  .nmeta .npub { color:#d8b4fe; }
  .ntitle { color:var(--text); font-weight:600; font-size:1.02rem; margin-top:6px;
          line-height:1.35; }
  .nsum { color:var(--muted); font-size:.88rem; margin-top:6px; line-height:1.5; }
  .nbadge { color:#f9a8d4; border:1px solid rgba(244,114,182,.45); border-radius:999px;
          padding:0 8px; font-size:.62rem; letter-spacing:.06em; text-transform:uppercase; }
  .sbadge { border:1px solid currentColor; border-radius:999px; padding:0 8px;
          font-size:.62rem; letter-spacing:.06em; text-transform:uppercase; }

  /* sentiment panel ------------------------------------------------------ */
  .sent-wrap { border:1px solid var(--border); border-radius:16px; padding:18px 22px;
          background:linear-gradient(180deg, rgba(29,21,51,.85), rgba(20,15,34,.85)); }
  .sent-head { display:flex; align-items:baseline; gap:14px; flex-wrap:wrap; }
  .sent-label { font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.8rem; }
  .sent-score { font-family:'JetBrains Mono',monospace; font-size:1.1rem; color:var(--text); }
  .sent-sub { color:var(--muted); font-size:.85rem; }
  .sent-track { display:flex; align-items:center; gap:10px; margin-top:16px;
          font-family:'JetBrains Mono',monospace; font-size:.66rem; color:var(--muted);
          text-transform:uppercase; letter-spacing:.08em; }
  .sent-bar { position:relative; flex:1; height:8px; border-radius:999px;
          background:linear-gradient(90deg,#f87171,#5d5577 50%,#34d399); }
  .sent-mark { position:absolute; top:-4px; width:16px; height:16px; border-radius:50%;
          transform:translateX(-50%); border:2px solid #0a0712; }
  .sent-split { display:flex; gap:2px; height:6px; border-radius:999px; overflow:hidden;
          margin-top:14px; }
  .sent-legend { display:flex; gap:18px; flex-wrap:wrap; margin-top:8px; font-size:.8rem;
          color:var(--muted); }

  /* overview ------------------------------------------------------------- */
  .fcard { border:1px solid var(--border); border-radius:16px; padding:18px 20px 8px;
          min-height:450px;
          background:linear-gradient(180deg, rgba(29,21,51,.85), rgba(20,15,34,.85)); }
  .fcard .fhead { font-family:'JetBrains Mono',monospace; font-size:.74rem; font-weight:600;
          letter-spacing:.14em; text-transform:uppercase; margin-bottom:12px; }
  .fcard ul { margin:0; padding-left:18px; }
  .fcard li { color:var(--muted); font-size:.9rem; line-height:1.5; margin-bottom:9px; }
  .fcard li b { color:var(--text); font-weight:600; }
  .feat { border:1px solid var(--border); border-radius:16px; padding:18px 20px;
          min-height:300px; margin-bottom:8px;
          background:linear-gradient(180deg, rgba(29,21,51,.85), rgba(20,15,34,.85));
          transition:border-color .12s ease, transform .12s ease; }
  .feat:hover { border-color:rgba(168,85,247,.5); transform:translateY(-1px); }
  /* icons are filled with one colour by shape (background-clip), so emoji with no
     monochrome form on Windows (e.g. the brain) match the others */
  .feat .ficon { font-size:1.25rem; display:inline-block; background:#d8b4fe;
          -webkit-background-clip:text; background-clip:text;
          -webkit-text-fill-color:transparent; color:transparent; }
  .feat .ftitle { font-family:'Space Grotesk',sans-serif; font-weight:600; font-size:1.08rem;
          color:var(--text); margin:8px 0 6px; }
  .feat .fdesc { color:var(--muted); font-size:.86rem; line-height:1.5; }
  .feat .ftags { margin-top:12px; display:flex; flex-wrap:wrap; gap:6px; }
  .feat .ftags span { font-family:'JetBrains Mono',monospace; font-size:.64rem;
          letter-spacing:.06em; text-transform:uppercase; color:#d8b4fe; padding:1px 8px;
          border:1px solid rgba(168,85,247,.35); border-radius:999px;
          background:rgba(168,85,247,.08); }
  .wflow { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; }
  .wstep { border:1px solid var(--border); border-radius:14px; padding:14px 16px;
          background:rgba(20,15,34,.6); }
  .wstep .wn { display:inline-flex; width:24px; height:24px; border-radius:50%;
          align-items:center; justify-content:center; font-family:'JetBrains Mono',monospace;
          font-size:.75rem; font-weight:600; color:#0a0712;
          background:linear-gradient(135deg,#a855f7,#f472b6); margin-right:8px; }
  .wstep .wt { font-weight:600; color:var(--text); }
  .wstep .wd { color:var(--muted); font-size:.84rem; line-height:1.45; margin-top:6px; }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Slider fill: CSS can't know where a slider's handle is, so this tiny script
# reads each handle's value (aria-valuenow, or its position as a fallback) and
# writes it to a --fill variable that the track gradient uses. It is injected
# once into the main page (not the iframe) so it survives Streamlit reruns.
# --------------------------------------------------------------------------- #
import streamlit.components.v1 as components

_SLIDER_FILL_JS = r"""
<script type="text/plain" id="qd-slider-fill">
(function () {
  function frac(mn, mx, v) {
    return (isFinite(mn) && isFinite(mx) && isFinite(v) && mx !== mn)
      ? (v - mn) / (mx - mn) * 100 : null;
  }
  function pctFor(root) {
    // newer Streamlit (react-aria): hidden <input type="range">
    var inp = root.querySelector('input[type="range"]');
    if (inp) {
      var r = frac(parseFloat(inp.min), parseFloat(inp.max), parseFloat(inp.value));
      if (r !== null) return r;
    }
    // older Streamlit (baseweb): role="slider" with aria values
    var t = root.querySelector('[role="slider"]');
    if (t) {
      var a = frac(parseFloat(t.getAttribute('aria-valuemin')),
                   parseFloat(t.getAttribute('aria-valuemax')),
                   parseFloat(t.getAttribute('aria-valuenow')));
      if (a !== null) return a;
      // last resort: thumb position relative to the track
      var track = root.firstElementChild && root.firstElementChild.firstElementChild;
      if (track) {
        var tr = track.getBoundingClientRect(), th = t.getBoundingClientRect();
        if (tr.width > 0) return ((th.left + th.width / 2) - tr.left) / tr.width * 100;
      }
    }
    return null;
  }
  function upd() {
    document.querySelectorAll('[data-baseweb="slider"], [data-testid="stSlider"]').forEach(function (root) {
      var p = pctFor(root);
      if (p === null) return;
      p = Math.max(0, Math.min(100, p)).toFixed(2) + '%';
      if (root.style.getPropertyValue('--fill') !== p) root.style.setProperty('--fill', p);
    });
  }
  new MutationObserver(upd).observe(document.body, {
    subtree: true, childList: true, attributes: true,
    attributeFilter: ['aria-valuenow', 'style']
  });
  document.addEventListener('pointermove', upd, {passive: true});
  document.addEventListener('pointerup', upd, {passive: true});
  document.addEventListener('input', upd, true);
  document.addEventListener('keyup', upd, true);
  upd();
})();
</script>
<script>
(function () {
  var p = window.parent;
  if (!p || p.__qdSliderFill) return;
  p.__qdSliderFill = true;
  var s = p.document.createElement('script');
  s.textContent = document.getElementById('qd-slider-fill').textContent;
  p.document.head.appendChild(s);
})();
</script>
"""
components.html(_SLIDER_FILL_JS, height=0)

CURATED = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "AVGO", "ORCL", "CRM",
           "ADBE", "JPM", "BAC", "WFC", "GS", "MS", "JNJ", "UNH", "PFE", "MRK",
           "ABBV", "LLY", "PG", "KO", "PEP", "WMT", "COST", "MCD", "NKE", "HD",
           "XOM", "CVX", "CAT", "BA", "GE", "HON", "VZ", "T", "NEE", "DUK", "SO"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_prices(symbol, start, end):
    return utils.download_prices(symbol, start, end)


def _delta_tone(delta):
    """Infer up/down/flat from a delta string's leading sign."""
    if delta is None or str(delta).strip() == "":
        return None, "flat"
    s = str(delta).strip()
    if s[0] == "+" or s.lower().startswith("beats") or s.lower().startswith("positive"):
        return s, "up"
    if s[0] == "-" or s[0] == "−":
        return s, "down"
    return s, "flat"


def hero(title, subtitle, eyebrow="Quant Research"):
    st.markdown(
        f"""<div class="hero"><span class="eyebrow">{eyebrow}</span>
        <h1>{title}</h1><p>{subtitle}</p></div>""",
        unsafe_allow_html=True)


def kpi_row(items):
    """items: list of (label, value, delta). Renders glassy KPI cards."""
    n = len(items)
    cards = []
    for label, value, delta in items:
        dtext, tone = _delta_tone(delta)
        arrow = "▲" if tone == "up" else ("▼" if tone == "down" else "")
        delta_html = (f'<div class="delta {tone}">{arrow} {dtext}</div>'
                      if dtext else "")
        cards.append(
            f'<div class="kpi"><div class="label">{label}</div>'
            f'<div class="value">{value}</div>{delta_html}</div>')
    st.markdown(
        f'<div class="kpi-grid" style="grid-template-columns:repeat({n},1fr);">'
        + "".join(cards) + "</div>",
        unsafe_allow_html=True)


def sec_label(text):
    st.markdown(f'<div class="sec">{text}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# News + sentiment helpers (shared by the News and Verdict pages)
# --------------------------------------------------------------------------- #
SENT_TONE = {"positive": "#34d399", "negative": "#f87171", "neutral": "#a39cb8",
             "filing": "#a39cb8"}
OVERALL_TONE = {"Positive": "#34d399", "Negative": "#f87171", "Mixed": "#fbbf24",
                "Neutral": "#c9cdd8", "No data": "#a39cb8"}


@st.cache_data(ttl=600, show_spinner=False)
def cached_news_search(text, groups, days, limit):
    import news_feeds as NF
    return NF.search(text, list(groups), days, limit)


@st.cache_data(ttl=600, show_spinner=False)
def cached_sentiment(titles, summaries, groups, prefer):
    """Score a set of articles (model loads once per process; results cached)."""
    import news_sentiment as NS
    scorer = NS.get_scorer(prefer)
    base = pd.DataFrame({"title": list(titles), "summary": list(summaries),
                         "group": list(groups)})
    scored = NS.score_articles(base, scorer)
    return scored[["sent_score", "sent_label", "sent_conf"]], scorer.name, scorer.note


def add_sentiment(df, prefer):
    """Return (df + sent_* columns, model name, fallback note)."""
    s, name, note = cached_sentiment(tuple(df["title"]), tuple(df["summary"]),
                                     tuple(df["group"]), prefer)
    out = pd.concat([df.reset_index(drop=True), s.reset_index(drop=True)], axis=1)
    return out, name, note


def maybe_log(q, days, model, agg):
    """Append today's reading to sentiment_log.csv once per session/day/name."""
    import news_sentiment as NS
    if agg["n"] == 0:
        return None
    key = NS.log_key(q.kind, q.symbol, q.raw)
    today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    token = (key, int(days), model, today)
    done = st.session_state.setdefault("sent_logged", set())
    if token not in done:
        try:
            NS.log_snapshot(key, q.label, q.kind, days, model, agg)
            done.add(token)
        except Exception:  # noqa: BLE001  (read-only folder, file open in Excel, ...)
            return None
    return key


def esc(s):
    """HTML-escape untrusted feed text; also neutralise $ (Streamlit math)."""
    import html as _html
    return _html.escape(str(s), quote=True).replace("$", "&#36;")


def time_ago(ts):
    secs = (pd.Timestamp.now(tz="UTC") - ts).total_seconds()
    if secs < 3600:
        return str(max(1, int(secs // 60))) + "m ago"
    if secs < 86400:
        return str(int(secs // 3600)) + "h ago"
    return str(int(secs // 86400)) + "d ago"


def news_cards(d):
    parts = []
    has_sent = "sent_label" in d.columns
    for r in d.itertuples(index=False):
        when = time_ago(r.published) if pd.notna(r.published) else "undated"
        meta = ('<span class="npub">' + esc(r.publisher) + '</span><span>·</span>'
                '<span>' + esc(r.group) + '</span><span>·</span><span>' + when + '</span>')
        if has_sent:
            lab = str(r.sent_label)
            arrow = {"positive": "▲ ", "negative": "▼ ", "neutral": "● "}.get(lab, "")
            conf = (" " + str(int(round(float(r.sent_conf) * 100))) + "%"
                    if lab in SENT_TONE and lab != "filing" and pd.notna(r.sent_conf) else "")
            meta += ('<span class="sbadge" style="color:' + SENT_TONE.get(lab, "#a39cb8")
                     + '">' + arrow + lab + conf + '</span>')
        if bool(r.in_title):
            meta += '<span class="nbadge">headline mention</span>'
        summ = ('<div class="nsum">' + esc(r.summary) + '</div>') if r.summary else ""
        parts.append('<a class="ncard" href="' + esc(r.link) + '" target="_blank" '
                     'rel="noopener noreferrer"><div class="nmeta">' + meta + '</div>'
                     '<div class="ntitle">' + esc(r.title) + '</div>' + summ + '</a>')
    st.markdown('<div class="nlist">' + "".join(parts) + "</div>", unsafe_allow_html=True)


def sentiment_block(agg, model, extra=""):
    """Overall-sentiment panel: label, score marker on a -1..+1 track, split bar."""
    tone = OVERALL_TONE.get(agg["label"], "#c9cdd8")
    if agg["n"] == 0:
        return ('<div class="sent-wrap"><div class="sent-head"><span class="sent-label" '
                'style="color:#a39cb8">No scorable articles</span></div></div>')
    pos, neu, neg = (int(round(agg[k] * 100)) for k in ("pos", "neu", "neg"))
    mark = int(round((agg["score"] + 1) / 2 * 100))
    return ('<div class="sent-wrap">'
            '<div class="sent-head"><span class="sent-label" style="color:' + tone + '">'
            + agg["label"] + '</span><span class="sent-score">' + format(agg["score"], "+.2f")
            + '</span><span class="sent-sub">' + str(agg["n"]) + ' articles · ' + esc(model)
            + esc(extra) + '</span></div>'
            '<div class="sent-track"><span>negative</span><div class="sent-bar">'
            '<div class="sent-mark" style="left:' + str(mark) + '%;background:' + tone
            + ';box-shadow:0 0 10px ' + tone + '"></div></div><span>positive</span></div>'
            '<div class="sent-split"><div style="width:' + str(pos) + '%;background:#34d399">'
            '</div><div style="width:' + str(neu) + '%;background:#5d5577"></div>'
            '<div style="width:' + str(neg) + '%;background:#f87171"></div></div>'
            '<div class="sent-legend"><span style="color:#34d399">▲ ' + str(pos)
            + '% positive</span><span>● ' + str(neu) + '% neutral</span>'
            '<span style="color:#f87171">▼ ' + str(neg) + '% negative</span></div></div>')


# --------------------------------------------------------------------------- #
# Sidebar navigation
# --------------------------------------------------------------------------- #
st.sidebar.markdown(
    '<div class="brand"><span class="dot"></span>Quant Dashboard</div>',
    unsafe_allow_html=True)
st.sidebar.caption("Evidence-first research for stocks & crypto")
st.sidebar.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

# In-page icons as TEXT-presentation symbols. The trailing U+FE0E asks the
# browser for the monochrome glyph (the stylized look), which then takes the
# surrounding text colour. The old emoji strings carried U+FE0F ("force colour"),
# which overrode every CSS attempt to de-colour them.
_SYM = {
    "info": "ℹ︎",          # ℹ
    "chevron_left": "ℹ︎",
    "warning": "⚠︎",       # ⚠
    "settings": "⚙︎",      # ⚙
    "currency_bitcoin": "₿",    # ₿ (always a plain text glyph)
    "trending_up": "↗",         # ↗
}
SP = " "   # en space between icon and text


def mi(name, fallback=""):
    """Monochrome text-symbol icon for in-page captions/alerts/expanders."""
    return _SYM.get(name, fallback)


PAGES = {
    "Overview": "📊  Overview",
    "Verdict": "✅  Verdict",
    "Advisor Backtest": "📜  Advisor Backtest",
    "Strategy": "🎯  Strategy",
    "Volatility Forecast": "📈  Volatility Forecast",
    "Real-Time Data": "⚡  Real-Time Data",
    "Predictions": "🧠  Predictions",
    "News": "📰  News",
}
choice = st.sidebar.radio("Navigate", list(PAGES.values()),
                          label_visibility="collapsed", key="nav")
page = next(k for k, v in PAGES.items() if v == choice)


def go_to(page_name):
    """Button callback: switch the sidebar navigation to another page."""
    st.session_state["nav"] = PAGES[page_name]

st.sidebar.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
st.sidebar.caption("Walk-forward · net of costs · out-of-sample")


# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
if page == "Overview":
    hero("Invest on evidence, not hunches",
         "A research-first advisor for stocks and crypto. Every signal here was tested "
         "out-of-sample and net of trading costs before it earned a place — and the "
         "ideas that failed are reported too.",
         eyebrow="Quant Research Desk · Stocks & Crypto")

    kpi_row([
        ("Cross-sectional strategy", "Sharpe ~1.0", "+0.22 vs benchmark"),
        ("Volatility forecast", "Positive R²", "beats persistence"),
        ("Single-name direction", "~54%", "≈ base rate"),
        ("Coverage", "Stocks + crypto", "S&P 500 · 34 coins"),
    ])

    # ---- findings ----------------------------------------------------------- #
    def _finding(title, tone, symbol, items):
        lis = "".join("<li>" + it + "</li>" for it in items)
        return ('<div class="fcard" style="border-top:3px solid ' + tone + '">'
                '<div class="fhead" style="color:' + tone + '">' + symbol + " " + title
                + '</div><ul>' + lis + '</ul></div>')

    WORKS = [
        "<b>Cross-sectional momentum</b> — ranking stocks and holding the leaders beats "
        "the benchmark net of costs on the S&amp;P 500 (monthly rebalance).",
        "<b>Volatility forecasting</b> — how much a name will move is genuinely "
        "predictable: positive out-of-sample R², beating the persistence baseline.",
        "<b>Risk sizing</b> — volatility targeting and confidence filtering improve "
        "the strategy's risk profile.",
    ]
    MIXED = [
        "<b>Following the advisor</b> — beat buy-and-hold on raw return in the "
        "Curated-40 run, but not on risk-adjusted return (Sharpe ≈ buy-and-hold): "
        "more return, similar risk.",
        "<b>Regime gate</b> — cutting exposure in down-trending markets helped in that "
        "run; one universe and period, so not yet proven.",
        "<b>News sentiment</b> — the pipeline is verified (self-test), but a real-market "
        "edge is unproven. Daily logging and a 12-month headline test will decide.",
        "<b>Crypto</b> — fully supported, but modelled with equity conventions "
        "(252-day year, VIX), so crypto figures are indicative.",
    ]
    FAILS = [
        "<b>Single-name direction</b> — calling one stock's next up/down day is "
        "near-random (~54%, the base rate).",
        "<b>Price-level forecasts</b> — LSTM price predictions look accurate but mostly "
        "echo yesterday's price (persistence); the original project's core flaw.",
        "<b>Small universes</b> — ranking only 40 stocks or 34 coins leaves too few "
        "names to sort, so results are weaker and noisier than on the S&amp;P 500.",
    ]
    sec_label("Findings")
    st.subheader("What the research shows")
    c1, c2, c3 = st.columns(3)
    c1.markdown(_finding("What works", "#34d399", "▲", WORKS), unsafe_allow_html=True)
    c2.markdown(_finding("Mixed or unproven", "#fbbf24", "●", MIXED), unsafe_allow_html=True)
    c3.markdown(_finding("What doesn't", "#f87171", "▼", FAILS), unsafe_allow_html=True)

    # ---- how to use it ------------------------------------------------------ #
    sec_label("Workflow")
    st.subheader("How to use it")
    steps = [("Verdict", "Get an Overweight / Neutral / Avoid call and a position size "
                         "for the name you're considering."),
             ("Advisor Backtest", "Check whether following those calls has actually "
                                  "paid off historically."),
             ("News", "See what's driving the name and whether the coverage is "
                      "positive or negative."),
             ("Volatility Forecast", "Sanity-check the size: higher expected volatility "
                                     "means a smaller position.")]
    st.markdown('<div class="wflow">' + "".join(
        '<div class="wstep"><span class="wn">' + str(i) + '</span><span class="wt">'
        + t + '</span><div class="wd">' + d + '</div></div>'
        for i, (t, d) in enumerate(steps, 1)) + "</div>", unsafe_allow_html=True)

    # ---- features ----------------------------------------------------------- #
    sec_label("Features")
    st.subheader("Everything in the toolkit")
    FEATURES = [
        ("Verdict", "✅", "Verdict",
         "Type a stock or crypto and get Overweight / Neutral / Avoid from momentum, "
         "trend and market regime — plus a volatility-targeted position size, the "
         "reasoning, and news sentiment as context.",
         ["Stocks", "Crypto", "Sizing"]),
        ("Advisor Backtest", "📜", "Advisor Backtest",
         "Replays the Verdict's logic month by month through history as one portfolio, "
         "net of costs, against buy-and-hold. Tune holdings, risk budget and how hard "
         "the regime gate de-risks.",
         ["Backtest", "Net of costs"]),
        ("Strategy", "🎯", "Momentum Strategy",
         "Cross-sectional momentum: rank the universe every month and hold the leaders. "
         "Walk-forward equity curves, a variant leaderboard, today's top picks and what "
         "the model keys on.",
         ["S&P 500", "Curated 40", "Crypto"]),
        ("Volatility Forecast", "📈", "Volatility Forecast",
         "How much a name is likely to move: a forward volatility curve from one week "
         "to one quarter, plus predicted-vs-realized on held-out data.",
         ["Forward curve", "VIX-aware"]),
        ("Predictions", "🧠", "Price Predictions",
         "CNN-LSTM forecast from tomorrow out to a month on real future dates (trading "
         "days for stocks, calendar days for crypto), with a held-out validation check.",
         ["Deep learning", "Stocks", "Crypto"]),
        ("News", "📰", "News & Sentiment",
         "Search any ticker, coin or topic across Google News, ticker feeds, market and "
         "crypto press and SEC filings. Every headline scored by FinBERT, with tone over "
         "time and a daily log.",
         ["FinBERT", "18 feeds", "No API keys"]),
        ("Real-Time Data", "⚡", "Real-Time Data",
         "Price history for any ticker: last price, 52-week range, annualized return "
         "and volatility, and the daily data table.",
         ["Stocks", "Crypto"]),
        (None, "⌨", "Terminal toolkit",
         "Checks without the dashboard. In the test folder: smoke_test.py (offline check "
         "of every module), debug_forecast.py, sentiment_backtest.py (does sentiment "
         "predict returns?) and the research experiments. Plus news_feeds.py and "
         "news_sentiment.py.",
         ["Command line", "Tests"]),
    ]
    for row in (FEATURES[:4], FEATURES[4:]):
        cols = st.columns(4)
        for col, (target, icon, title, desc, tags) in zip(cols, row):
            with col:
                st.markdown('<div class="feat"><div class="ficon">' + icon + '</div>'
                            '<div class="ftitle">' + title + '</div><div class="fdesc">'
                            + esc(desc) + '</div><div class="ftags">'
                            + "".join("<span>" + esc(t) + "</span>" for t in tags)
                            + "</div></div>", unsafe_allow_html=True)
                if target:
                    st.button("Open " + title + " →", key="ov_open_" + target,
                              on_click=go_to, args=(target,), use_container_width=True)

    st.caption("A research tool, not financial advice. Results rest on historical data "
               "that carries survivorship bias, so treat every number as directional.")


# --------------------------------------------------------------------------- #
# Verdict — combine every signal into one call
# --------------------------------------------------------------------------- #
elif page == "Verdict":
    hero("Investment Verdict",
         "Combines momentum rank, trend, market regime and the volatility forecast "
         "into a single stance and a risk-targeted position size — with the reasoning "
         "shown, so you can agree or disagree with each piece.",
         eyebrow="Decision Engine")

    c = st.columns(4)
    ticker = c[0].text_input("Ticker", "AAPL", max_chars=12,
                             help="Stocks (AAPL) or crypto (BTC-USD).")
    account = c[1].number_input("Account size ($)", min_value=0, value=10000, step=1000)
    target_vol = c[2].slider("Risk budget (ann. vol %)", 5, 40, 15,
                             help="Target volatility per position. Size = target ÷ expected vol.")
    start = c[3].date_input("History from", pd.to_datetime("2018-01-01"), key="v_start")
    end = st.date_input("To", datetime.date.today(), key="v_end")

    is_cx = V.is_crypto(ticker)
    st.caption((f"{mi('currency_bitcoin', '🪙')} Crypto detected — peers and benchmark "
                "switch to crypto majors." if is_cx else
                f"{mi('trending_up', '📈')} Equity — peers = curated large-caps, benchmark = SPY."))

    with st.expander(f"{mi('info')}  How to read this page"):
        st.markdown("""
**The stance + score.** The headline is **Overweight / Neutral / Avoid**, with a
marker on an Avoid↔Overweight track and a **composite score from −1 to +1** — how
far the evidence leans toward owning the name. Above **+0.30** → Overweight, below
**−0.20** → Avoid, in between → Neutral. The score is a weighted blend:

- **Momentum rank — 55%.** Where this name's trailing 12-month-minus-last-month
  return sits versus its peer universe (40 curated large-caps, or 12 crypto
  majors). This carries the most weight because cross-sectional momentum is the
  one signal in this project with a real, cost-surviving edge.
- **Trend vs 200-day average — 25%.** How far above/below its 200-day average the
  price is (clipped at ±15%). Above = uptrend confirmation; far below = falling knife.
- **Market regime — 20%.** Whether the benchmark (SPY for stocks, BTC for crypto)
  is itself above or below its 200-day trend: *risk-on / caution / risk-off*.

Single-name **direction is deliberately not** a heavy input — the project showed
up/down is near-random (~54%), so it only shades the edges.

**The sizing cards (volatility targeting).**

- **Expected vol (1m)** — the volatility model's annualized forecast. Higher =
  wilder = hold less.
- **Suggested weight** = risk budget ÷ expected vol, capped at 100% (no leverage),
  scaled by conviction (**Overweight = full, Neutral = half, Avoid = 0**).
- **Suggested size ($)** = that weight × your account input.

**How to act.** Read top-down: stance = *whether* to lean in, rationale bullets =
*why* (disagree with any single one if you like), sizing = *how much*. Built for
**periodic rebalancing** (momentum refreshes monthly), not day-trading.

**Caveats.** Research tool, **not financial advice**. Momentum is ranked against a
small curated peer set for speed. All of it rests on survivorship-prone history —
treat the numbers as directional, not precise.
        """)

    if st.button("Build verdict", type="primary"):
        with st.spinner("Scoring momentum, trend, regime and volatility…"):
            v = V.build_verdict(ticker, start, end, account=float(account),
                                target_vol=float(target_vol))

        tone = {"Overweight": UP, "Neutral": "#fbbf24", "Avoid": DOWN}[v.stance]
        pct = int((v.composite + 1) / 2 * 100)   # -1..1 -> 0..100
        st.markdown(f"""
        <div style="border:1px solid var(--border); border-radius:16px; padding:22px 24px;
             background:linear-gradient(135deg, {tone}22, rgba(20,15,34,.6)); margin-bottom:6px;">
          <div style="display:flex; align-items:baseline; justify-content:space-between; gap:16px; flex-wrap:wrap;">
            <div>
              <div style="font-family:'JetBrains Mono',monospace; font-size:.72rem;
                   letter-spacing:.16em; text-transform:uppercase; color:var(--muted);">{v.ticker} · stance</div>
              <div style="font-family:'Space Grotesk',sans-serif; font-weight:700;
                   font-size:2.1rem; color:{tone};">{v.stance}</div>
            </div>
            <div style="min-width:220px; flex:1;">
              <div style="display:flex; justify-content:space-between; font-size:.75rem; color:var(--muted);">
                <span>Avoid</span><span>Neutral</span><span>Overweight</span></div>
              <div style="height:10px; border-radius:999px; background:#241a38; margin-top:6px; position:relative;">
                <div style="position:absolute; left:{pct}%; top:-3px; width:16px; height:16px;
                     border-radius:50%; background:{tone}; transform:translateX(-50%);
                     box-shadow:0 0 12px {tone};"></div>
              </div>
              <div style="text-align:right; font-family:'JetBrains Mono',monospace;
                   font-size:.78rem; color:var(--text); margin-top:6px;">score {v.composite:+.2f}</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        mom_txt = f"{v.mom_pct*100:.0f}%ile" if np.isfinite(v.mom_pct) else "—"
        trend_txt = (f"{v.trend_dist*100:+.0f}%" if np.isfinite(v.trend_dist) else "—")
        vol_txt = f"{v.exp_vol:.0f}%" if np.isfinite(v.exp_vol) else "—"
        kpi_row([
            ("Momentum rank", mom_txt,
             ("+ strong" if np.isfinite(v.mom_pct) and v.mom_pct > .66
              else "- weak" if np.isfinite(v.mom_pct) and v.mom_pct < .33 else None)),
            ("Trend (vs 200DMA)", trend_txt, None),
            ("Market regime", v.regime["state"].title(), None),
            ("Expected vol (1m)", vol_txt, None),
        ])
        kpi_row([
            ("Suggested weight", f"{v.weight*100:.0f}%", "of risk budget"),
            ("Suggested size", f"${v.dollars:,.0f}" if account else "—", None),
            ("Composite score", f"{v.composite:+.2f}", None),
        ])

        sec_label("Why")
        st.subheader("Rationale")
        for r in v.reasons:
            st.markdown(f"- {r}")

        # ---- news sentiment: shown for context, NOT part of the score ------ #
        sec_label("News context")
        st.subheader("What the news says (not part of the score)")
        try:
            import news_sentiment as NS
            with st.spinner("Reading and scoring the last week of news…"):
                nq, ndf, _ = cached_news_search(ticker, ("Google News", "Ticker feeds"), 7, 30)
                if ndf.empty:
                    raise ValueError("no recent articles found")
                ndf, mname, _ = add_sentiment(ndf, "finbert")
                nagg = NS.aggregate(ndf, 7)
            st.markdown(sentiment_block(nagg, mname, " · last 7 days"),
                        unsafe_allow_html=True)
            maybe_log(nq, 7, mname, nagg)
            st.caption("Shown for context only. News sentiment isn't in the composite "
                       "score because this project hasn't shown it predicts returns yet — "
                       "the daily log builds the history to test that. Every article is "
                       "on the News tab.")
        except Exception as exc:  # noqa: BLE001
            st.caption("News sentiment unavailable right now (" + type(exc).__name__ + ": "
                       + str(exc)[:80] + ").")

        st.info(mi("warning") + SP + "This is a research tool, **not financial advice**. "
                "It makes each signal explicit so you can judge them yourself — direction "
                "is deliberately down-weighted because this project shows single-name "
                "direction is near-random. Momentum and volatility carry the weight.")
    else:
        st.info(mi("settings") + SP + "Enter a ticker and click **Build verdict**. First "
                "run downloads the peer universe (cached afterwards), so give it a minute.")


# --------------------------------------------------------------------------- #
# Advisor Backtest — "what if I had followed the Verdict?"
# --------------------------------------------------------------------------- #
elif page == "Advisor Backtest":
    hero("Follow-the-Advisor Backtest",
         "Replays the Verdict's logic through history as one portfolio — pick the "
         "Overweight names, size by volatility, scale exposure by the market regime, "
         "rebalance monthly, net of costs — and compares it to buy-and-hold.",
         eyebrow="Does it actually work?")

    c = st.columns(4)
    universe = c[0].selectbox("Universe", ["Curated 40", "S&P 500 (slow)", "Crypto (majors)"],
                              key="ab_uni")
    topk = c[1].slider("Max holdings", 5, 30, 15, key="ab_topk")
    tvol = c[2].slider("Risk budget (ann. vol %)", 5, 40, 15, key="ab_tvol")
    cost = c[3].slider("Cost (bps)", 0, 30, 10, key="ab_cost")
    c2 = st.columns(3)
    start = c2[0].date_input("Start", pd.to_datetime("2016-01-01"), key="ab_start")
    end = c2[1].date_input("End", datetime.date.today(), key="ab_end")
    riskoff = c2[2].slider("Risk-off exposure %", 0, 60, 20, key="ab_roff",
                           help="How much to stay invested when the regime is "
                                "risk-off. Lower = a more aggressive gate (de-risks harder).")

    with st.expander(f"{mi('info')}  How to read this page"):
        st.markdown("""
Three equity curves, all starting at **1.0**:

- **Benchmark** — equal-weight buy-and-hold of the whole universe (what you'd get
  doing no work).
- **Advisor** — follows the Verdict each month: holds only the names it rates
  **Overweight**, sized by volatility targeting, with total exposure cut back when
  the market regime turns risk-off.
- **Advisor (no regime gate)** — identical, *minus* the risk-off de-risking, so the
  gap between the two Advisor lines is purely what the regime filter adds (usually
  a smaller drawdown for a little less return).

The table shows annualized return, volatility, **Sharpe** (return per unit of risk —
the number that matters most) and max drawdown. The advisor earning a higher Sharpe
and a shallower drawdown than the benchmark is the win condition, even if its raw
return is lower. Everything is point-in-time (no look-ahead) and net of turnover
costs. Sizing uses trailing realized volatility as the risk estimate for speed.

**It doesn't depend on the Verdict page** — it recomputes the same scoring itself
at each historical date. It holds only names it would rate **Overweight**
(composite ≥ 0.30); **Neutral and Avoid names are not held** (it sits in cash
instead). That conviction filter is what makes it concentrated and more aggressive
than buy-and-hold.

**Tuning — pushing it from "more return, same risk" toward "better risk-adjusted."**
The levers are: raise **Max holdings** (less concentration), lower the **Risk budget**
(smaller positions), or make the regime gate more aggressive by lowering **Risk-off
exposure %** (de-risks harder when the market turns down).
        """)

    if universe.startswith("Curated"):
        st.caption(f"{mi('warning')} Curated 40 is a small universe — treat it as "
                   "a quick read; the S&P 500 run is the trustworthy one.")
    elif universe.startswith("Crypto"):
        st.caption(f"{mi('warning')} Crypto majors is tiny, young and highly "
                   "correlated — illustrative only.")

    if st.button("Run backtest", type="primary"):
        import advisor_backtest as AB
        tickers = CURATED
        if universe.startswith("S&P"):
            import universe as U
            tickers = U.sp500_tickers()
        elif universe.startswith("Crypto"):
            tickers = V.crypto_universe()
        with st.spinner(f"Replaying the advisor across {len(tickers)} names… "
                        "(downloads cached after first run)"):
            try:
                res = AB.backtest_for_ui(tickers, start, end, topk=topk,
                                         target_vol=tvol, cost_bps=cost,
                                         riskoff_gross=riskoff / 100.0)
            except Exception as exc:  # noqa: BLE001
                res = None
                st.error(f"Couldn't run the backtest: {exc}")

        if res is not None:
            adv = res["stats"].loc["Advisor"]
            bm = res["stats"].loc["Benchmark (equal-weight B&H)"]
            kpi_row([
                ("Advisor Sharpe", f"{adv['Sharpe']:.2f}",
                 f"{adv['Sharpe']-bm['Sharpe']:+.2f} vs benchmark"),
                ("Advisor return (ann.)", f"{adv['AnnReturn']*100:.1f}%",
                 f"{(adv['AnnReturn']-bm['AnnReturn'])*100:+.1f}% vs bench"),
                ("Advisor max drawdown", f"{adv['MaxDD']*100:.1f}%",
                 f"{(adv['MaxDD']-bm['MaxDD'])*100:+.1f}% vs bench"),
                ("Current regime", res["regime"].title(), None),
            ])
            sec_label("Equity curves")
            st.subheader("Growth of $1 (out-of-sample, net of costs)")
            st.line_chart(res["equity"])
            c1, c2 = st.columns([3, 2])
            with c1:
                sec_label("Scorecard")
                st.subheader("Risk & return")
                st.dataframe(res["stats"].style.format({
                    "AnnReturn": "{:.1%}", "AnnVol": "{:.1%}",
                    "Sharpe": "{:.2f}", "MaxDD": "{:.1%}"}),
                    use_container_width=True)
            with c2:
                sec_label("Live book")
                st.subheader("What it holds now")
                if len(res["holdings"]):
                    hold_df = (res["holdings"] * 100).round(1).reset_index()
                    hold_df.columns = ["Ticker", "Weight %"]
                    st.dataframe(hold_df, use_container_width=True, hide_index=True)
                else:
                    st.caption("Currently in cash — nothing rated Overweight.")
            st.caption("Momentum is the dominant signal (55%); trend and regime "
                       "confirm. If the Advisor beats the benchmark on **Sharpe** and "
                       "**drawdown**, following it added risk-adjusted value — the "
                       "whole point of an advisor over buy-and-hold.")
    else:
        st.info(mi("settings") + SP + "Pick a universe and click **Run backtest**. "
                "Curated-40 runs quickly; S&P 500 downloads a lot the first time.")


# --------------------------------------------------------------------------- #
# Strategy (cross-sectional)
# --------------------------------------------------------------------------- #
elif page == "Strategy":
    hero("Cross-Sectional Momentum Strategy",
         "Rank stocks by a momentum / volatility / liquidity model, hold the top "
         "names, rebalance monthly. Walk-forward, net of costs.",
         eyebrow="Headline Result")

    c = st.columns(4)
    universe = c[0].selectbox("Universe", ["Curated 40", "S&P 500 (slow)", "Crypto (majors)"])
    topk = c[1].slider("Holdings (top-K)", 5, 50, 30, 5)
    cost = c[2].slider("Cost (bps)", 0, 30, 10, 1)
    start = c[3].date_input("Start", pd.to_datetime("2015-01-01"))
    end = st.date_input("End", datetime.date.today())

    if universe.startswith("Curated"):
        st.caption(f"{mi('warning')} **Curated 40** is a small universe — cross-sectional ranking has "
                   "far fewer names to sort each day, so the edge is weaker and noisier "
                   "than on the full index. Treat it as a quick preview; trust the "
                   "**S&P 500** run for real conclusions.")
    elif universe.startswith("Crypto"):
        st.caption(f"{mi('warning')} **Crypto majors** is a very small, young, highly-correlated "
                   "universe (~12 names) — cross-sectional ranking has little to sort "
                   "and the history is short, so results are illustrative only. "
                   "Costs and volatility are also far higher than equities.")

    if st.button("Run strategy", type="primary"):
        import direction_backtest as D
        tickers = CURATED
        if universe.startswith("S&P"):
            import universe as U
            tickers = U.sp500_tickers()
        elif universe.startswith("Crypto"):
            tickers = V.crypto_universe()
        with st.spinner(f"Training walk-forward on {len(tickers)} tickers… "
                        "(a minute or two)"):
            board, equity, picks, imp = D.backtest_for_ui(
                tickers, start, end, topk=topk, cost_bps=cost)

        lo = board.loc[board.index.str.startswith("Long-only")].iloc[0]
        bm = board.loc["Benchmark"]
        kpi_row([
            ("Long-only return", f"{lo['AnnReturn']*100:.1f}%",
             f"{(lo['AnnReturn']-bm['AnnReturn'])*100:+.1f}% vs bench"),
            ("Sharpe", f"{lo['Sharpe']:.2f}", f"{lo['Sharpe']-bm['Sharpe']:+.2f} vs bench"),
            ("Max drawdown", f"{lo['MaxDD']*100:.1f}%", None),
            ("Volatility", f"{lo['AnnVol']*100:.1f}%", None),
        ])
        sec_label("Equity curve")
        st.subheader("Growth of $1 (out-of-sample)")
        st.line_chart(equity)
        c1, c2 = st.columns([3, 2])
        with c1:
            sec_label("All variants")
            st.subheader("Leaderboard")
            st.dataframe(board.style.format("{:.3f}"), use_container_width=True)
        with c2:
            sec_label("Live book")
            st.subheader("Current top picks")
            if picks is not None:
                st.dataframe(picks, use_container_width=True, hide_index=True)
        sec_label("Attribution")
        st.subheader("What the model keys on (feature importance)")
        st.bar_chart(imp.head(10))
    else:
        st.info(mi("settings") + SP + "Set parameters and click **Run strategy**. "
                "Curated-40 runs in ~1 min; S&P 500 takes several.")


# --------------------------------------------------------------------------- #
# Volatility Forecast
# --------------------------------------------------------------------------- #
elif page == "Volatility Forecast":
    hero("Volatility Forecast",
         "Predicts how much a stock will move (not direction). Unlike direction, "
         "volatility clusters — so this genuinely works. Shown annualized, like VIX.",
         eyebrow="What Actually Forecasts")
    c = st.columns(4)
    stock = c[0].text_input("Ticker", "AAPL", max_chars=10)
    horizon = c[1].slider("Horizon (days)", 2, 21, 5)
    use_vix = c[2].checkbox("Include VIX", True)
    start = c[3].date_input("Start", pd.to_datetime("2010-01-01"))
    end = st.date_input("End", datetime.date.today(), key="vol_end")

    if st.button("Forecast volatility", type="primary"):
        import vol_model
        with st.spinner("Training volatility model…"):
            frame, next_fc, used_vix = vol_model.predict_vol_series(
                stock, start, end, horizon=horizon, use_vix=use_vix)
        from sklearn.metrics import r2_score
        r2m = r2_score(frame["Actual"], frame["Predicted"])
        r2p = r2_score(frame["Actual"], frame["Persistence"])
        kpi_row([
            (f"Next {horizon}-day forecast", f"{next_fc:.1f}%", None),
            ("Most recent realized", f"{frame['Actual'].iloc[-1]:.1f}%", None),
            ("Model R²", f"{r2m:.3f}", f"{r2m-r2p:+.3f} vs persistence"),
        ])
        if use_vix and not used_vix:
            st.warning("VIX could not be fetched; showing technical-only model.")

        # ---- Forward term structure (the actual forecast) ------------------ #
        with st.spinner("Projecting the volatility term structure…"):
            curve, _ = vol_model.forecast_vol_curve(stock, start, end, use_vix=use_vix)
        if not curve.empty:
            sec_label("Forecast")
            st.subheader("Expected volatility ahead (annualized %)")
            names = {5: "Next week (5d)", 21: "Next month (21d)", 63: "Next quarter (63d)"}
            cards = [(label, f"{curve.loc[h, 'Forecast']:.1f}%", None)
                     for h, label in names.items() if h in curve.index]
            if cards:
                kpi_row(cards)
            st.line_chart(curve)
            st.caption("Each point is the model's forecast of realized volatility over "
                       "that many trading days ahead, against the persistence baseline. "
                       "Volatility clusters, so unlike price these forward numbers carry "
                       "real signal — higher = expect bigger swings (size positions down).")

        # ---- Backtest overlay --------------------------------------------- #
        sec_label("Validation")
        st.subheader("Predicted vs actual volatility, test period (annualized %)")
        st.line_chart(frame[["Actual", "Predicted"]])


# --------------------------------------------------------------------------- #
# Real-Time Data
# --------------------------------------------------------------------------- #
elif page == "Real-Time Data":
    hero("Real-Time Data",
         "Live price history and realized return / risk for any stock or crypto.",
         eyebrow="Market Data")
    symbol = st.text_input("Symbol", "AAPL", max_chars=10)
    data = load_prices(symbol, "2021-01-01", datetime.date.today())
    close = data["Close"]
    change = float(close.iloc[-1] - close.iloc[0])
    pct = change / float(close.iloc[0]) * 100
    kpi_row([
        ("Last price", f"${close.iloc[-1]:,.2f}", None),
        ("Change (since 2021)", f"${change:,.2f}", f"{pct:+.1f}%"),
        ("52-wk range", f"${close.tail(252).min():.0f}–{close.tail(252).max():.0f}", None),
    ])
    sec_label("Price history")
    st.line_chart(close)
    d = data.copy()
    d["% Change"] = d["Adj Close"] / d["Adj Close"].shift(1) - 1
    d = d.dropna()
    ann = d["% Change"].mean() * 252 * 100
    sd = np.std(d["% Change"]) * np.sqrt(252) * 100
    sec_label("Return & risk")
    kpi_row([("Annualized return", f"{ann:.1f}%", None),
             ("Annualized vol", f"{sd:.1f}%", None),
             ("Return/risk", f"{ann/sd:.2f}" if sd else "—", None)])
    sec_label("Daily data")
    st.dataframe(d.tail(250), use_container_width=True)


# --------------------------------------------------------------------------- #
# Predictions (CNN-LSTM — the best model from the bake-off)
# --------------------------------------------------------------------------- #
elif page == "Predictions":
    hero("CNN-LSTM Prediction",
         "Next-day forecast from the CNN-LSTM hybrid — the strongest model in the "
         "comparison. Actual vs predicted on the held-out test period.",
         eyebrow="Best Model")
    c = st.columns(4)
    stock = c[0].text_input("Ticker", "AAPL", max_chars=10, key="pred_t")
    start = c[1].date_input("Start", pd.to_datetime("2018-01-01"), key="pred_s")
    end = c[2].date_input("End", datetime.date.today(), key="pred_e")
    HORIZONS = {"Tomorrow": 1, "Next week": 5, "Next 2 weeks": 10, "Next month": 21}
    hlabel = c[3].selectbox("Forecast horizon", list(HORIZONS.keys()), index=3)
    steps = HORIZONS[hlabel]

    is_cx = V.is_crypto(stock)
    st.caption(f"{mi('currency_bitcoin', '🪙')} Crypto ticker — forecast uses 7-day "
               "calendar weeks." if is_cx else
               f"{mi('trending_up', '📈')} Equity ticker — forecast uses trading "
               "(business) days.")

    if st.button("Run CNN-LSTM", type="primary"):
        import model_hybrid
        with st.spinner("Training the CNN-LSTM hybrid and projecting forward…"):
            out = model_hybrid.predict_cnn_lstm(stock, start, end, forecast_steps=steps,
                                                calendar_days=is_cx)
        m = out.attrs.get("metrics", {})

        # ---- Forward forecast (the actual prediction) ---------------------- #
        fc = out.attrs.get("forecast")
        recent = out.attrs.get("recent")
        if fc is not None and len(fc):
            last_price = float(recent.iloc[-1])
            checkpoints = [(1, "Tomorrow"), (5, "Next week"),
                           (10, "In 2 weeks"), (21, "In a month")]
            cards = []
            for n, lbl in checkpoints:
                if len(fc) >= n:
                    val = float(fc.iloc[n - 1])
                    cards.append((f"{lbl} ({fc.index[n-1]:%b %d})",
                                  f"${val:,.2f}", f"{(val/last_price-1)*100:+.1f}%"))
            sec_label("Forecast")
            st.subheader(f"Projected price — next {steps} trading day(s)")
            kpi_row(cards)
            hist = recent.rename("Current")
            bridge = pd.concat([pd.Series([last_price], index=[hist.index[-1]]), fc])
            chart_df = pd.concat([hist, bridge.rename("Forecast")], axis=1)
            st.line_chart(chart_df)
            if out.attrs.get("forecast_method") == "drift":
                st.warning(mi("info") + SP + "The CNN-LSTM couldn't produce a stable "
                           "path for this ticker, so this is a **drift projection** "
                           "(recent trend extrapolated), not the neural model.")
            st.caption("Recursive forecast — each predicted day feeds the next, so the "
                       "first few days are the most reliable and the far end is a "
                       "scenario, not a promise. The **direction/shape** is more "
                       "trustworthy than the exact level.")

        # ---- Backtest overlay (how well it tracked the past) --------------- #
        sec_label("Validation")
        st.subheader("Actual vs predicted (held-out test period)")
        kpi_row([
            ("Directional accuracy", f"{m.get('DirAcc', float('nan'))*100:.1f}%",
             "+ vs 50% coin-flip"),
            ("RMSE", f"{m.get('RMSE', float('nan')):.4f}", None),
            ("R²", f"{m.get('R2', float('nan')):.3f}", None),
        ])
        st.line_chart(out[["Test", "Pred"]])
        st.caption("Next-step price forecasts like this largely track persistence — "
                   "the cross-sectional **Strategy** page is where the real, tradeable "
                   "signal lives.")


# --------------------------------------------------------------------------- #
# News
# --------------------------------------------------------------------------- #
elif page == "News":
    import news_feeds as NF
    import news_sentiment as NS

    hero("Market News",
         "Search any stock, crypto or topic across news sites, ticker feeds, the "
         "crypto press and SEC filings — then score every headline's sentiment with "
         "FinBERT, a model trained on financial news.",
         eyebrow="News & Sentiment")

    _NEWS_WINDOWS = {"Last 24 hours": 1, "Last 3 days": 3, "Last 7 days": 7,
                     "Last 30 days": 30}
    _MODELS = {"FinBERT (recommended)": "finbert", "VADER (fast, lightweight)": "vader"}
    for _k, _v in {"news_kw_in": "", "news_groups_in": list(NF.DEFAULT_GROUPS),
                   "news_win_in": "Last 7 days", "news_lim_in": 50,
                   "news_model_in": "FinBERT (recommended)", "news_log_in": True}.items():
        if _k not in st.session_state:
            st.session_state[_k] = _v

    def _news_params(term):
        return (term,
                tuple(st.session_state["news_groups_in"]) or tuple(NF.DEFAULT_GROUPS),
                _NEWS_WINDOWS[st.session_state["news_win_in"]],
                int(st.session_state["news_lim_in"]))

    def _news_pick(term):
        st.session_state["news_kw_in"] = term
        st.session_state["news_query"] = _news_params(term)

    # ---- search form ------------------------------------------------------ #
    with st.form("news_form"):
        c = st.columns([3, 3.2, 1.5, 1.2])
        c[0].text_input("Keyword", key="news_kw_in",
                        placeholder="AAPL, Tesla, bitcoin, ETH-USD, interest rates…")
        c[1].multiselect("Sources", NF.GROUPS, key="news_groups_in")
        c[2].selectbox("Window", list(_NEWS_WINDOWS), key="news_win_in")
        c[3].number_input("Max articles", min_value=10, max_value=150, step=10,
                          key="news_lim_in")
        c2 = st.columns([3, 3.2, 2.7])
        c2[0].selectbox("Sentiment model", list(_MODELS), key="news_model_in")
        c2[1].checkbox("Log today's reading to sentiment_log.csv", key="news_log_in",
                       help="Builds your own daily sentiment history per name, so the "
                            "signal can be backtested properly once enough days exist.")
        go = st.form_submit_button("Search news", type="primary")
    if go:
        term = st.session_state["news_kw_in"].strip()
        if term:
            st.session_state["news_query"] = _news_params(term)
        else:
            st.warning(mi("warning") + SP + "Type a ticker, crypto or topic first.")

    picks = ["AAPL", "NVDA", "Tesla", "bitcoin", "ETH", "interest rates"]
    pc = st.columns([0.6] + [1] * len(picks) + [2])
    pc[0].caption("Try:")
    for col, term in zip(pc[1:], picks):
        col.button(term, key="news_pick_" + term, on_click=_news_pick, args=(term,))

    with st.expander(mi("info") + "  How to read this page"):
        st.markdown("""
**What it searches.** Type a ticker (`AAPL`), a company name (`Tesla`), a crypto
(`BTC`, `bitcoin`, `ETH-USD`) or any topic (`interest rates`). It figures out which
of those it is and queries the matching free feeds in parallel:

- **Google News** — keyword search across thousands of outlets (the widest net).
- **Ticker feeds** — Yahoo Finance headlines for the symbol, plus Seeking Alpha for stocks.
- **Market press** — CNBC, MarketWatch, Investing.com, Benzinga. These publish
  *everything*, so only items that mention your company/coin are kept.
- **Crypto press** — CoinDesk, Cointelegraph, Decrypt, Bitcoin Magazine, CryptoSlate
  (crypto searches and crypto-related stocks only), filtered the same way.
- **SEC filings** — the company's EDGAR filings (US stocks only). Not scored for sentiment.
- **Reddit** — optional and off by default; social chatter, noisier than the press.

**Sentiment.** Every headline (plus its summary) is scored **positive / neutral /
negative** with a confidence. **FinBERT** is a model trained on financial news, so
it reads phrases like *"cuts guidance"* or *"beats estimates"* correctly; it runs
on your computer (no API key; the first run downloads ~440 MB). **VADER** is a
fast word-list fallback that misreads finance wording more often.

**The overall reading** is a weighted average from −1 (all negative) to +1 (all
positive): newer articles and articles naming the company/coin in the headline count
more. Above +0.15 reads *Positive*, below −0.15 *Negative*; in between it's *Mixed*
when both sides are well represented, otherwise *Neutral*.

**How to use it.** Treat sentiment as **context, not a trade signal** — this
project's own backtest found no proven edge from news sentiment yet, because free
feeds only reach back a few weeks. Ticking **Log today's reading** saves one row per
name per day to `sentiment_log.csv`; after a few months that history lets
`sentiment_backtest.py` test whether it actually predicts returns.

**Other bits.** The same story syndicated across outlets is shown once. **News flow**
counts articles per day — a spike means the name is suddenly being talked about,
which often lines up with volatility. **Feed status** shows which sources answered.
Results are cached for 10 minutes.
        """)

    # ---- results ----------------------------------------------------------- #
    qry = st.session_state.get("news_query")
    if not qry:
        st.info(mi("info") + SP + "Type a keyword and press **Search news**, or pick "
                "one of the examples above.")
    else:
        text, groups, days, limit = qry
        prefer = _MODELS[st.session_state["news_model_in"]]
        with st.spinner("Searching feeds for " + text + "…"):
            q, df, status = cached_news_search(text, groups, days, limit)

        kind_txt = {"equity": "Stock", "crypto": "Crypto", "keyword": "Topic"}[q.kind]
        win_txt = next(k for k, v in _NEWS_WINDOWS.items() if v == days)
        st.markdown('<div class="news-q">Results for <b>' + esc(q.label) + '</b>'
                    '<span class="chip">' + kind_txt + '</span>'
                    '<span class="chip">' + win_txt + '</span></div>',
                    unsafe_allow_html=True)

        ran = status[status["status"] != "skipped"]
        n_ok = int((ran["status"] == "ok").sum())
        latest = df["published"].dropna().max() if len(df) else None
        kpi_row([
            ("Articles", str(len(df)), None),
            ("Outlets", str(df["publisher"].nunique()) if len(df) else "0", None),
            ("Most recent", time_ago(latest) if latest is not None and pd.notna(latest) else "—", None),
            ("Feeds responding", str(n_ok) + "/" + str(len(ran)), None),
        ])

        if df.empty:
            st.warning(mi("warning") + SP + "No articles found for this window. Try a "
                       "longer window, more sources, or check **Feed status** below.")
        else:
            # ---- sentiment ------------------------------------------------ #
            first_load = prefer == "finbert" and not NS.finbert_cached()
            with st.spinner("Loading FinBERT — the first run downloads ~440 MB…"
                            if first_load else "Scoring sentiment…"):
                df, model_name, model_note = add_sentiment(df, prefer)
            agg = NS.aggregate(df, days)

            sec_label("Sentiment")
            st.subheader("What the coverage says")
            st.markdown(sentiment_block(agg, model_name), unsafe_allow_html=True)
            if prefer == "finbert" and model_name != "FinBERT":
                st.warning(mi("info") + SP + "FinBERT isn't available, so these scores use "
                           "**VADER**. " + model_note)

            if st.session_state["news_log_in"]:
                logged_key = maybe_log(q, days, model_name, agg)
                if logged_key:
                    hist = NS.load_history(logged_key, model_name)
                    hist = hist[hist["window_days"] == days]
                    st.caption(mi("info") + SP + "Logged today's reading for " + q.label
                               + " — " + str(len(hist)) + " day(s) of " + model_name
                               + " history in sentiment_log.csv so far.")

            # ---- flow + sentiment over time -------------------------------- #
            dated = df.dropna(subset=["published"])
            if len(dated):
                hourly = days == 1
                freq = "60min" if hourly else "D"
                stamps = dated["published"].dt.tz_convert(None).dt.floor(freq)
                end = pd.Timestamp.now(tz="UTC").tz_convert(None).floor(freq)
                slots = pd.date_range(end=end, periods=24 if hourly else days, freq=freq)
                fmt = "%m-%d %H:00" if hourly else "%m-%d"
                flow = stamps.value_counts().reindex(slots, fill_value=0)
                flow.index = flow.index.strftime(fmt)
                flow = flow.rename("Articles")
                scored = dated["sent_label"].isin(NS.LABELS)
                tl = (dated[scored].groupby(stamps[scored])["sent_score"].mean()
                      .reindex(slots))
                tl.index = tl.index.strftime(fmt)
                tl = tl.rename("Avg sentiment")
                unit = "hour" if hourly else "day"
                cl, cr = st.columns(2)
                with cl:
                    if flow.sum() > 0 and len(flow) > 1:
                        sec_label("Coverage")
                        st.subheader("News flow — articles per " + unit)
                        try:
                            st.bar_chart(flow, color="#a855f7")
                        except TypeError:
                            st.bar_chart(flow)
                with cr:
                    if tl.notna().sum() >= 2:
                        sec_label("Tone")
                        st.subheader("Average sentiment per " + unit)
                        try:
                            st.line_chart(tl, color="#f472b6")
                        except TypeError:
                            st.line_chart(tl)
                        st.caption("−1 = all negative · 0 = neutral · +1 = all positive. "
                                   "Gaps are " + unit + "s with no articles.")

            # ---- extremes -------------------------------------------------- #
            sc = df[df["sent_label"].isin(NS.LABELS)]
            best = sc[sc["sent_score"] > 0.05].nlargest(3, "sent_score")
            worst = sc[sc["sent_score"] < -0.05].nsmallest(3, "sent_score")
            if len(best) or len(worst):
                ce, cn = st.columns(2)
                with ce:
                    sec_label("Most positive")
                    if len(best):
                        news_cards(best)
                    else:
                        st.caption("No clearly positive headlines.")
                with cn:
                    sec_label("Most negative")
                    if len(worst):
                        news_cards(worst)
                    else:
                        st.caption("No clearly negative headlines.")

            # ---- all headlines --------------------------------------------- #
            sec_label("Headlines")
            present = [g for g in NF.GROUPS if (df["group"] == g).any()]
            tabs = st.tabs(["All (" + str(len(df)) + ")"]
                           + [g + " (" + str(int((df["group"] == g).sum())) + ")" for g in present])
            with tabs[0]:
                news_cards(df)
            for tab, g in zip(tabs[1:], present):
                with tab:
                    news_cards(df[df["group"] == g])

        with st.expander(mi("settings") + "  Feed status — which sources answered"):
            show = status.rename(columns={"group": "Group", "feed": "Feed", "status": "Status",
                                          "fetched": "Items read", "kept": "Kept",
                                          "detail": "Detail"})
            st.dataframe(show, use_container_width=True, hide_index=True)
            if (status["status"] == "failed").any():
                st.caption("Failed feeds are usually temporary — rate limits, or a site "
                           "refusing automated readers. Everything else still works.")
