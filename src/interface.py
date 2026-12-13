"""Presentation styles and shared layout for the laboratory."""

from html import escape

import streamlit as st


def apply_lab_theme() -> None:
    """Keep the workspace white with high contrast for projection."""
    st.markdown("""
    <style>
    :root { color-scheme: light; }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background: #fff; color: #192b3b;
    }
    [data-testid="stMainBlockContainer"] { max-width: 1280px; padding-top: 3.1rem; }
    [data-testid="stSidebar"] { background: #f7f9fb; border-right: 1px solid #d9e1e8; }
    [data-testid="stSidebarUserContent"] { padding-top: 1.6rem; }
    .lab-brand { font-size: 1.22rem; font-weight: 700; letter-spacing: -.025em; }
    .brand-description { margin: .25rem 0 1.15rem; color: #475969; font-size: .9rem; }
    [data-testid="stPageLink"] a { min-height: 42px; }
    [data-testid="stPageLink"] a:hover { background: #eaf0f5; }
    .rail-molecule { border-top: 1px solid #d9e1e8; margin-top: 1.2rem; padding-top: 1rem; }
    .rail-molecule strong { display: block; margin-top: .2rem; }
    .rail-molecule small, .page-heading p, .metric-name, .metric-unit { color: #475969; }
    .page-heading { border-bottom: 1px solid #d9e1e8; padding-bottom: 1rem; margin-bottom: .4rem; }
    .page-heading h1 { font-size: clamp(1.8rem, 3vw, 2.45rem); line-height: 1.2; margin: 0 0 .35rem; padding: 0; }
    .page-heading p { font-size: 1rem; margin: 0; }
    .specimen-strip { display: flex; justify-content: space-between; align-items: baseline;
        flex-wrap: wrap; gap: .5rem 1.5rem; margin: .6rem 0; }
    .specimen-strip strong { font-size: 1.5rem; }
    .specimen-strip span { color: #475969; }
    .section-tag { font-size: 1.05rem; font-weight: 600; margin: .3rem 0 .5rem; }
    .descriptor-grid { display: grid; grid-template-columns: repeat(2,minmax(0,1fr));
        border-top: 1px solid #d9e1e8; }
    .descriptor-cell { padding: .75rem .5rem .75rem 0; border-bottom: 1px solid #d9e1e8; }
    .metric-name, .metric-unit { font-size: .92rem; }
    .metric-value { font-size: 1.6rem; line-height: 1.4; font-weight: 600; font-variant-numeric: tabular-nums; }
    .metric-unit { margin-left: .35rem; font-weight: 400; }
    .metric-card { border-bottom: 1px solid #d9e1e8; padding: .25rem 0 .65rem; }
    .pill { display: inline-flex; align-items: center; gap: .4rem; background: #f3f6f9;
        border: 1px solid #d9e1e8; border-radius: 4px; padding: .3rem .6rem; margin: 0 .35rem .4rem 0; font-size: .94rem; }
    .lab-card { background: #f4f7fa; border-radius: 4px; padding: .8rem 1rem; line-height: 1.55; }
    .structure-frame { border: 1px solid #d9e1e8; border-radius: 4px; background: white; margin: 0; }
    .structure-frame img { display: block; width: 100%; max-width: 430px; max-height: 265px;
        object-fit: contain; margin: auto; }
    .structure-caption { color: #475969; padding: .6rem .8rem; border-top: 1px solid #e4e9ee; font-size: .9rem; }
    .table-shell { overflow-x: auto; border-block: 1px solid #d9e1e8; }
    .lab-table { width: 100%; border-collapse: collapse; text-align: left; font-size: .97rem; }
    .lab-table th { padding: .65rem .85rem; background: #f3f6f9; font-weight: 600; white-space: nowrap; }
    .lab-table td { padding: .58rem .85rem; border-top: 1px solid #e4e9ee; line-height: 1.4; }
    .lab-table td:not(:first-child) { font-variant-numeric: tabular-nums; }
    .status-success,.status-warning,.status-danger { border-left: 3px solid; padding: .65rem .8rem; }
    .status-success { border-color: #28724a; background: #f0f8f3; }
    .status-warning { border-color: #976316; background: #fff9ec; }
    .status-danger { border-color: #a93633; background: #fff3f2; }
    [data-testid="stCaptionContainer"] p { color: #475969; font-size: .9rem; }
    @media (max-width: 800px) {
        [data-testid="stMainBlockContainer"] { padding-inline: 1.25rem; }
        .lab-table { font-size: .9rem; }
        .lab-table td, .lab-table th { padding-inline: .6rem; }
    }
    </style>
    """, unsafe_allow_html=True)


def render_workspace_header(page: str) -> None:
    title, description = {
        "analysis": ("Molecule analysis", "Inspect a molecule’s structure, functional groups, and calculated properties."),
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
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in row)
        rows.append(f"<tr>{cells}</tr>")
    st.markdown(
        f'<div class="table-shell"><table class="lab-table">'
        f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>',
        unsafe_allow_html=True,
    )
