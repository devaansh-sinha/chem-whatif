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
    [data-testid="stMainBlockContainer"] { max-width: 1140px; padding: 3.6rem 2.5rem; }
    .st-key-masthead { border-bottom: 1px solid #d6dfea; padding-bottom: 15px; margin-bottom: 12px; }
    .wordmark { display:flex; align-items:center; font-size:1.24rem; letter-spacing:-.045em;
        font-weight:800; margin-right:clamp(1rem,8vw,8rem); color:#132947; }
    .wordmark span { color:#2056bc; }
    .wordmark .ring { font: 2.3rem/1 Arial; margin-right:8px; }
    [data-testid="stPageLink"] a { padding: 8px 14px; border-radius: 6px; }
    .st-key-active_nav [data-testid="stPageLink"] a { background:#eaf1ff; color:#16499f; }
    .st-key-active_nav p { font-weight:650; }
    .library-title { font-size:1.2rem; padding:0; margin:10px 0 0; }
    .sample { display:block; margin:auto; width:100%; height:128px; object-fit:contain; }
    [class*="st-key-sample_"] { border-color:#d7e0eb; border-radius:12px; }
    [class*="st-key-sample_"]:hover { border-color:#7297d6; box-shadow:0 5px 18px #193f7610; }
    [class*="st-key-sample_"] button { background:#f3f7fc; border:none; color:#153761; }
    [class*="st-key-sample_"] button:hover { background:#e4edff; color:#154daf; }
    [data-testid="stForm"] input { font-size:1.05rem; }
    [data-testid="stForm"] button, [data-testid="stForm"] input { min-height:48px; }
    .metric-name, .metric-unit { color:#40546c; }
    .page-heading { padding: 1.1rem 0 .6rem; }
    .page-heading h1 { font-size: clamp(2rem, 4vw, 3rem); line-height: 1.2; margin: 0 0 .35rem; padding: 0; }
    .page-heading p { color:#465c73; font-size: 1.1rem; margin: 0; }
    .specimen-strip { display: flex; justify-content: space-between; align-items: baseline;
        flex-wrap: wrap; gap: .5rem 1.5rem; margin: .6rem 0; }
    .specimen-strip strong { font-size: 2.2rem; letter-spacing:-.03em; }
    .specimen-strip span { color: #475969; }
    .section-tag { font-size: 1.05rem; font-weight: 600; margin: .3rem 0 .5rem; }
    .descriptor-grid { display: grid; grid-template-columns: repeat(2,minmax(0,1fr));
        border-top: 1px solid #d9e1e8; }
    .descriptor-cell { padding: 1.15rem .5rem 1.15rem 0; border-bottom: 1px solid #d9e1e8; }
    .metric-name, .metric-unit { font-size: .92rem; }
    .metric-value { font-size: 1.6rem; line-height: 1.4; font-weight: 600; font-variant-numeric: tabular-nums; }
    .metric-unit { margin-left: .35rem; font-weight: 400; }
    .metric-card { border-bottom: 1px solid #d9e1e8; padding: .25rem 0 .65rem; }
    .pill { display: inline-flex; align-items: center; gap: .4rem; background: #eff5ff;
        border: 1px solid #d9e1e8; border-radius: 4px; padding: .3rem .6rem; margin: 0 .35rem .4rem 0; font-size: .94rem; }
    .lab-card { background: #f4f7fa; border-radius: 4px; padding: .8rem 1rem; line-height: 1.55; }
    .structure-frame { border: 1px solid #d9e1e8; border-radius: 4px; background: white; margin: 0; }
    .structure-frame img { display: block; width: 100%; max-width: 430px; max-height: 265px;
        object-fit: contain; margin: auto; }
    .structure-caption { color: #475969; padding: .6rem .8rem; border-top: 1px solid #e4e9ee; font-size: .9rem; }
    .table-shell { overflow-x: auto; border-block: 1px solid #d9e1e8; }
    .lab-table { width: 100%; border-collapse: collapse; text-align: left; font-size: .97rem; }
    .lab-table th { padding: .65rem .85rem; background: #eff5ff; font-weight: 600; white-space: nowrap; }
    .lab-table td { padding: .58rem .85rem; border-top: 1px solid #e4e9ee; line-height: 1.4; }
    .lab-table td:not(:first-child) { font-variant-numeric: tabular-nums; }
    .status-success,.status-warning,.status-danger { border-left: 3px solid; padding: .65rem .8rem; }
    .status-success { border-color: #28724a; background: #f0f8f3; }
    .status-warning { border-color: #976316; background: #fff9ec; }
    .status-danger { border-color: #a93633; background: #fff3f2; }
    [data-testid="stCaptionContainer"] p { color: #475969; font-size: .9rem; }
    @media (max-width: 800px) {
        [data-testid="stMainBlockContainer"] { padding-inline: 1.25rem; }
        .st-key-masthead [data-testid="stElementContainer"]:has(.wordmark) {
            flex: 1 0 100% !important; width:100% !important;
        }
        .st-key-masthead { gap: .4rem !important; }
        .wordmark { margin-right:0; width:100%; }
        .page-heading { padding-top:0; }
        [data-testid="stPageLink"] a { padding:6px; }
        .lab-table { font-size: .9rem; }
        .lab-table td, .lab-table th { padding-inline: .6rem; }
    }
    .intro h1 { font: 650 clamp(2.4rem,4.7vw,4rem)/1.02 "Helvetica Neue",Arial,sans-serif;
        color:#102941; letter-spacing:-.064em; padding:0; margin: 0 0 22px; }
    .intro em { font:italic 1.12em/1 Georgia,serif; color:#2056bc; letter-spacing:-.055em; }
    .intro p { max-width:410px; font-size:1.12rem; line-height:1.55; color:#41566a; margin-bottom:12px; }
    .library-title { border-top:1px solid #d5dfea; padding:24px 0 4px; letter-spacing:-.035em; }
    .st-key-library [class*="st-key-sample_"] { flex:1 1 220px; max-width:100%; }
    @media(max-width:650px) {
        .intro h1 { font-size:clamp(2rem,9vw,3rem); }
        .intro p {font-size:1rem;}
    }
    </style>
    """, unsafe_allow_html=True)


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
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in row)
        rows.append(f"<tr>{cells}</tr>")
    st.markdown(
        f'<div class="table-shell"><table class="lab-table">'
        f'<thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>',
        unsafe_allow_html=True,
    )
