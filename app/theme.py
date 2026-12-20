import html

import altair as alt
import streamlit as st

DARK = dict(SURFACE="#121212", CARD="#1b1b1b", LINE="#2a2a2a", INK="#efefef", INK_SOFT="#a8a8a8", INK_FAINT="#6f6f6f",
            ACCENT="#1DB954", SERIES=["#338ced", "#e76624", "#00a888", "#d28e05"], MUTED="#4a4f57", DOT="#4a4f57")
LIGHT = dict(SURFACE="#ffffff", CARD="#f6f7f8", LINE="#e4e6ea", INK="#191919", INK_SOFT="#5f6368", INK_FAINT="#9aa0a6",
             ACCENT="#0b8a3e", SERIES=["#257de0", "#f47230", "#00b894", "#f2a600"], MUTED="#c5cad2", DOT="#c5cad2")

# the active palette; setup() refreshes these names, so always read them as theme.NAME at call time
SURFACE, CARD, LINE, INK, INK_SOFT, INK_FAINT, ACCENT, SERIES, MUTED = (LIGHT[k] for k in
    ["SURFACE", "CARD", "LINE", "INK", "INK_SOFT", "INK_FAINT", "ACCENT", "SERIES", "MUTED"])


def _is_dark():
    try:
        return st.context.theme.type == "dark"
    except Exception:                                    # old Streamlit or no browser session
        return False


def css():
    return f"""
<style>
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
h1, h2, h3 {{ font-family: "Iowan Old Style", "Palatino Linotype", Georgia, serif; letter-spacing: -0.01em; }}
h1 {{ font-weight: 600; }}
.eyebrow {{ color: {ACCENT}; font-size: .78rem; font-weight: 600; letter-spacing: .14em; text-transform: uppercase; margin-bottom: .2rem; }}
.lede {{ color: {INK_SOFT}; font-size: 1.05rem; max-width: 46rem; margin: -.4rem 0 1.4rem; line-height: 1.5; }}
.stat {{ min-height: 7.6rem; background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; padding: 1rem 1.15rem; height: 100%; }}
.stat .label {{ color: {INK_SOFT}; font-size: .8rem; }}
.stat .value {{ font-family: "Iowan Old Style", Georgia, serif; font-size: 2.1rem; line-height: 1.15; }}
.stat .note {{ color: {INK_FAINT}; font-size: .78rem; margin-top: .15rem; }}
.rec {{ display: grid; grid-template-columns: 2rem 1fr 7rem; align-items: center; gap: .8rem; padding: .62rem .2rem; border-bottom: 1px solid {LINE}; }}
.rec:last-child {{ border-bottom: 0; }}
.rec .rank {{ color: {INK_FAINT}; font-variant-numeric: tabular-nums; text-align: right; }}
.rec .name {{ font-weight: 500; }}
.rec .meta {{ color: {INK_SOFT}; font-size: .8rem; margin-top: .1rem; }}
.rec .bar {{ height: 6px; border-radius: 3px; background: {LINE}; overflow: hidden; }}
.rec .bar > span {{ display: block; height: 100%; border-radius: 3px; background: {SERIES[0]}; }}
.tag {{ display: inline-block; font-size: .72rem; padding: .05rem .5rem; border-radius: 99px; border: 1px solid {LINE}; color: {INK_SOFT}; margin-right: .3rem; }}
.tag.hit {{ border-color: {ACCENT}; color: {ACCENT}; }}
.chip {{ display: inline-block; background: {CARD}; border: 1px solid {LINE}; border-radius: 99px; padding: .2rem .75rem; margin: 0 .35rem .4rem 0; font-size: .85rem; }}
.callout {{ border-left: 3px solid {ACCENT}; background: {CARD}; padding: .8rem 1rem; border-radius: 0 10px 10px 0; color: {INK_SOFT}; margin: .6rem 0 1rem; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
</style>
"""


NAMES = ["SURFACE", "CARD", "LINE", "INK", "INK_SOFT", "INK_FAINT", "ACCENT", "SERIES", "MUTED"]


def setup():
    """Call once per page: picks the light or dark palette and injects the CSS."""
    palette = DARK if _is_dark() else LIGHT
    globals().update({name: palette[name] for name in NAMES})
    st.markdown(css(), unsafe_allow_html=True)


def header(eyebrow, title, lede=""):
    st.markdown(f'<div class="eyebrow">{html.escape(eyebrow)}</div>', unsafe_allow_html=True)
    st.title(title)
    if lede:
        st.markdown(f'<p class="lede">{html.escape(lede)}</p>', unsafe_allow_html=True)


def stat(label, value, note=""):
    return (f'<div class="stat"><div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(str(value))}</div><div class="note">{html.escape(note)}</div></div>')


def stat_row(items):
    """items: list of (label, value, note)."""
    for column, (label, value, note) in zip(st.columns(len(items)), items):
        column.markdown(stat(label, value, note), unsafe_allow_html=True)


def callout(text):
    st.markdown(f'<div class="callout">{html.escape(text)}</div>', unsafe_allow_html=True)


def chips(names):
    st.markdown("".join(f'<span class="chip">{html.escape(str(n))}</span>' for n in names), unsafe_allow_html=True)


def recommendation_list(rows):
    """rows: dicts with name, score (0-1 for the bar), meta (text) and hit (True / False / None)."""
    top = max((r["score"] for r in rows), default=1) or 1      # bars are relative to the best suggestion
    out = []
    for i, r in enumerate(rows, 1):
        tag = ""
        if r.get("hit") is True:
            tag = '<span class="tag hit">✓ really played next</span>'
        elif r.get("known"):
            tag = '<span class="tag">already in your history</span>'
        out.append(f'<div class="rec"><div class="rank">{i}</div>'
                   f'<div><div class="name">{html.escape(str(r["name"]))}</div>'
                   f'<div class="meta">{tag}{html.escape(r.get("meta", ""))}</div></div>'
                   f'<div class="bar"><span style="width:{max(4, 100 * r["score"] / top):.0f}%"></span></div></div>')
    st.markdown("".join(out), unsafe_allow_html=True)


# ---------------------------------------------------------------- charts
def axis_style(chart, height=260):
    chart = chart.properties(background="transparent") if height is None else chart.properties(height=height, background="transparent")
    return (chart
                 .configure_view(stroke=None)
                 .configure_axis(gridColor=LINE, domainColor=LINE, tickColor=LINE, labelColor=INK_SOFT,
                                 titleColor=INK_SOFT, labelFontSize=11, titleFontSize=11)
                 .configure_legend(labelColor=INK_SOFT, titleColor=INK_SOFT, orient="top", title=None, symbolType="square"))


def show(chart, height=260):
    st.altair_chart(axis_style(chart, height), width="stretch")


def lines(frame, x, y, color=None, height=240, title="", points=True, x_title=None, y_title=None, marks=None):
    """A line chart with hover tooltips. color: column name (categorical series, fixed colour order)."""
    base = alt.Chart(frame).encode(x=alt.X(x, title=x_title or x, scale=alt.Scale(zero=False)),
                                   y=alt.Y(y, title=y_title or y, scale=alt.Scale(zero=False)))
    encoding = {}
    if color:
        names = list(dict.fromkeys(frame[color]))
        encoding["color"] = alt.Color(color, scale=alt.Scale(domain=names, range=SERIES[:len(names)]))
        encoding["strokeDash"] = alt.StrokeDash(color, scale=alt.Scale(domain=names, range=[[1, 0], [6, 3], [2, 2], [8, 2, 2, 2]][:len(names)]), legend=None)
    layer = base.mark_line(strokeWidth=2, color=None if color else SERIES[0]).encode(**encoding)
    layer += base.mark_point(size=60, filled=True, color=None if color else SERIES[0], stroke=SURFACE, strokeWidth=2).encode(
        tooltip=list(frame.columns), **{k: v for k, v in encoding.items() if k == "color"})
    if marks is not None:                                   # vertical rule at the chosen k
        layer += alt.Chart(marks).mark_rule(color=INK_FAINT, strokeDash=[4, 4]).encode(x=x)
    return layer.properties(title=title)
