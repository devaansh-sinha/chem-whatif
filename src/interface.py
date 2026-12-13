"""Presentation styles and shared layout for the laboratory."""

from html import escape

import streamlit as st


def apply_lab_theme() -> None:
    from pathlib import Path

    css = Path(__file__).with_name("lab.css").read_text()
    if st.session_state.get("lab_dark"):
        css = css.replace(":root.dark", ":root")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_workspace_header(page: str) -> None:
    title, description = {
        "analysis": ("Molecular structure & properties", "Search for a compound or select a structure below to begin your analysis."),
        "modifications": ("Structural modifications", "Compare a structural change with the starting molecule."),
        "optimization": ("Molecular optimization", "Find modifications that improve a calculated property within your constraints."),
    }[page]
    st.markdown(
        f'<header class="page-heading"><h1>{title}</h1><p>{description}</p></header>',
        unsafe_allow_html=True,
    )


def render_lab_table(frame) -> None:
    """Display an escaped, readable table with semantic column headings."""
    head = "".join(f'<th scope="col">{escape(str(column))}</th>' for column in frame.columns)
    rows = []
    for row in frame.itertuples(index=False, name=None):
        cells = ""
        for column, value in zip(frame.columns, row):
            marker = ""
            if column == "Change":
                delta = float(value)
                marker = "up" if delta > 0 else "down" if delta < 0 else "equal"
            cells += f'<td class="{marker}">{escape(str(value))}</td>' 
        rows.append(f"<tr>{cells}</tr>")
    st.markdown(
        f'<div class="table-shell"><table class="lab-table">'
        f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def render_ranking(result, original):
    """Share ranks at equal objective values and combine equivalent edits."""
    from collections import Counter

    baseline = original[result.property_key]
    groups = Counter((item.objective_score, item.candidate.transformation)
                     for item in result.improving_candidates)
    maximum = max(abs(score - baseline) for score, _ in groups)
    # Use a shared zero baseline even for negative LogP values.
    entries = [("Original", baseline)] + [
        (name, score) for score, name in list(groups)[:3]
    ]
    low = min(0, *(value for _, value in entries))
    high = max(0, *(value for _, value in entries))
    scale = 100 / (high - low)
    bars = []
    for name, value in entries:
        offset = (min(value, 0) - low) * scale
        bars.append(f'<div class="bar-row"><span>{escape(name)}</span>'
                    f'<section><i style="left:{offset}%;width:{abs(value)*scale}%"></i></section>'
                    f'<b>{value:g}</b></div>')
    st.html('<div class="comparison-bars">' + "".join(bars) + '</div>')
    rows = []
    ranks = {}
    for (score, name), count in groups.items():
        rank = ranks.setdefault(round(score, 8), len(ranks) + 1)
        delta = score - baseline
        width = 100 * abs(delta) / maximum
        suffix = f" × {count}" if count > 1 else ""
        rows.append(f'<tr><td>{rank:02}</td><td>{escape(name)}{suffix}</td>'
                    f'<td>{score:g}</td><td>{delta:+.2f}<i style="width:{width:.2f}%"></i></td></tr>')
    st.html('<table class="lab-table ranks"><thead><tr><th>Rank</th><th>Modification</th>'
            '<th>Value</th><th>Change</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table>')
