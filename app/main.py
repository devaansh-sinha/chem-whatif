"""CHEM-WHATIF Streamlit application.

Run with: streamlit run app/main.py
"""
from __future__ import annotations

from html import escape
from base64 import b64encode
from pathlib import Path
from importlib import reload
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chemistry import (  # noqa: E402
    MoleculeError,
    MoleculeRecord,
    calculate_descriptors,
    canonical_smiles,
    descriptor_label,
    descriptor_value_text,
    parse_smiles,
    resolve_molecule,
)
from src.functional_groups import available_group_labels, detect_functional_groups  # noqa: E402
from src.modifications import Candidate, CandidateGeneration, generate_candidates  # noqa: E402
from src.optimization import (  # noqa: E402
    NumericalConstraint,
    OptimizationResult,
    ScreenedCandidate,
    optimize,
)
from src.reasoning import descriptor_change_sentences  # noqa: E402
import src.visualization as visualization  # noqa: E402

# Streamlit Cloud can rerun this entry point without restarting Python after a
# deployment. Refresh the drawing module so updated renderers are picked up.
import src.interface as interface

if not hasattr(visualization, "DARK_COLORS"):
    reload(visualization)
if not hasattr(interface, "render_ranking"):
    reload(interface)
from src.visualization import atom_colour_key, generate_conformer, interactive_3d_html, molecule_png  # noqa: E402
from src.preview import preview_html
from src.interface import apply_lab_theme, render_workspace_header, render_lab_table  # noqa: E402


st.set_page_config(page_title="CHEM-WHATIF | Computational Laboratory", page_icon=str(Path(__file__).resolve().parents[1] / "src/ring.png"), layout="wide", initial_sidebar_state="auto")

# Example structures are local so the compound library also works offline.
EXAMPLES = {
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "Paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "Ibuprofen": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "Ethanol": "CCO",
    "Acetone": "CC(=O)C",
    "Phenol": "Oc1ccccc1",
    "Benzaldehyde": "O=Cc1ccccc1",
}
NUMERIC_PROPERTIES = ("molecular_weight", "logp", "tpsa", "hbd", "hba", "rotatable_bonds")


def initialise_state() -> None:
    """Set only non-widget defaults before widgets are instantiated."""
    st.session_state.setdefault("analysis", None)
    st.session_state.setdefault("candidate_generation", None)
    st.session_state.setdefault("optimization_result", None)
    # Streamlit cleans up widget state when its page is hidden. Re-register
    # workspace settings before rendering to retain selections across pages.
    workspace_prefixes = ("whatif_candidate_", "objective_", "constraint_", "retain_groups_")
    for key in list(st.session_state):
        if key.startswith(workspace_prefixes):
            st.session_state[key] = st.session_state[key]




@st.cache_data(ttl=86_400, show_spinner=False)
def cached_name_resolution(name: str) -> tuple[str, str, str]:
    record = resolve_molecule(name)
    return record.name, record.canonical_smiles, record.source


@st.cache_data(show_spinner=False)
def cached_2d(smiles: str, dark: bool) -> bytes:
    return molecule_png(parse_smiles(smiles).mol, dark=dark)


@st.cache_data(show_spinner=False)
def cached_3d(smiles: str) -> tuple[str, str, str]:
    result = generate_conformer(parse_smiles(smiles).mol)
    return result.molblock, result.force_field, result.optimization_status


def record_from_state() -> MoleculeRecord | None:
    state = st.session_state.analysis
    if not state:
        return None
    return parse_smiles(state["smiles"], name=state["name"], source=state["source"])


def save_analysis(record: MoleculeRecord) -> None:
    """Store a compact, safe session representation and reset dependent outputs."""
    st.session_state.analysis = {
        "name": record.name,
        "smiles": record.canonical_smiles,
        "source": record.source,
    }
    st.session_state.candidate_generation = None
    st.session_state.optimization_result = None


def render_metric_grid(descriptors: dict[str, object], keys: tuple[str, ...] = NUMERIC_PROPERTIES) -> None:
    cells = []
    for key in keys:
        unit = {"molecular_weight": "g/mol", "tpsa": "Å²"}.get(key, "")
        value = descriptor_value_text(key, descriptors[key])
        if unit:
            value = value.removesuffix(unit).strip()
        cells.append(
            f'<div class="descriptor-cell">'
            f'<div class="metric-name">{escape(descriptor_label(key))}</div>'
            f'<div class="metric-value">{escape(value)}<span class="metric-unit">{unit}</span></div></div>'
        )
    st.markdown(f'<div class="descriptor-grid">{"".join(cells)}</div>', unsafe_allow_html=True)


def display_molecule_image(mol, caption: str, highlight_atoms: tuple[int, ...] = ()) -> None:
    """Render a readable molecule without enlarging it to the page width."""
    try:
        image = molecule_png(mol, highlight_atoms=highlight_atoms, dark=st.session_state.lab_dark) if highlight_atoms else cached_2d(canonical_smiles(mol), st.session_state.lab_dark)
        encoded = b64encode(image).decode("ascii")
        st.markdown(f'<figure class="structure-frame"><img src="data:image/png;base64,{encoded}" alt="{escape(caption)}"/><figcaption class="structure-caption">{escape(caption)}</figcaption></figure>', unsafe_allow_html=True)
    except Exception:
        st.warning("The structure is valid, but a 2D image could not be generated in this browser session.")


def display_3d(mol) -> None:
    try:
        smiles = canonical_smiles(mol)
        molblock, force_field, status = cached_3d(smiles)
        from src.visualization import ConformerResult

        swatches = "".join(
            f'<span class="pill" style="display:inline-flex;align-items:center;gap:8px;">'
            f'<span aria-hidden="true" style="display:inline-block;width:11px;height:11px;'
            f'border-radius:50%;background:{colour};border:1px solid #64748b;"></span>'
            f'{escape(name)} ({escape(symbol)})</span>'
            for symbol, name, colour, colour_name in atom_colour_key(mol, st.session_state.lab_dark)
        )
        theme = "dark" if st.session_state.lab_dark else "light"
        html = interactive_3d_html(ConformerResult(molblock, force_field, status), theme, height=340)
        st.iframe(html, width="stretch", height=420)
        st.html(f'<div class="key">{swatches}<br>{escape(force_field)} · {escape(status)}</div>')
    except Exception:
        st.info("A 3D conformer could not be generated for this molecule in the current environment.")


def comparison_table(original: dict[str, object], modified: dict[str, object]) -> pd.DataFrame:
    rows = []
    for key in NUMERIC_PROPERTIES:
        before = original[key]
        after = modified[key]
        delta = after - before
        if key in {"molecular_weight", "logp", "tpsa"}:
            delta_text = f"{delta:+.2f}"
        else:
            delta_text = f"{delta:+.0f}"
        rows.append(
            {
                "Descriptor": descriptor_label(key),
                "Original": descriptor_value_text(key, before),
                "Modified": descriptor_value_text(key, after),
                "Change": delta_text,
            }
        )
    return pd.DataFrame(rows)


def functional_group_change_text(original_mol, modified_mol) -> tuple[list[str], list[str], list[str]]:
    """Summarize group additions/losses/retentions in professor-facing words."""
    before = {item.key: item for item in detect_functional_groups(original_mol)}
    after = {item.key: item for item in detect_functional_groups(modified_mol)}
    added: list[str] = []
    lost: list[str] = []
    retained: list[str] = []
    for key in sorted(set(before) | set(after)):
        old, new = before.get(key), after.get(key)
        label = (new or old).label
        old_count, new_count = old.count if old else 0, new.count if new else 0
        if new_count > old_count:
            added.append(f"{label} +{new_count - old_count}")
        elif new_count < old_count:
            lost.append(f"{label} −{old_count - new_count}")
        elif new_count:
            retained.append(f"{label} ({new_count})")
    return added, lost, retained


def display_candidate_comparison(
    original_mol,
    candidate: Candidate,
    original_descriptors: dict[str, object],
) -> None:
    original_column, modified_column = st.columns(2, gap="large")
    with original_column:
        display_molecule_image(original_mol, "Original — edited site highlighted", candidate.starting_highlight_atoms)
    with modified_column:
        display_molecule_image(candidate.mol, "Modified molecule — changed site highlighted", candidate.modified_highlight_atoms)
    st.markdown(f"### {candidate.transformation}")
    st.write(candidate.description)
    st.markdown(f"<div class='lab-card'><b>Why this is chemically interesting</b><br>{escape(candidate.reason)}</div>", unsafe_allow_html=True)
    render_lab_table(comparison_table(original_descriptors, candidate.descriptors))
    with st.expander("Functional-group changes"):
        added, lost, retained = functional_group_change_text(original_mol, candidate.mol)
        st.write(f"+ Added · {', '.join(added) or 'None detected'}")
        st.write(f"− Lost · {', '.join(lost) or 'None detected'}")
        st.write(f"= Retained · {', '.join(retained) or 'None detected'}")
    st.caption("All values are computationally calculated molecular descriptors; they are not experimental measurements.")
    with st.expander("Descriptor-based interpretation", expanded=False):
        for sentence in descriptor_change_sentences(original_descriptors, candidate.descriptors):
            st.write(f"• {sentence}")


def candidate_label(candidate: Candidate, candidates: tuple[Candidate, ...]) -> str:
    """Provide a clean selector label without exposing internal identifiers."""
    matching = tuple(item for item in candidates if item.transformation == candidate.transformation)
    if len(matching) == 1:
        return candidate.transformation
    ordered = tuple(sorted(matching, key=lambda item: item.canonical_smiles))
    number = ordered.index(candidate) + 1
    suffix = f"positional isomer {number}" if candidate.structural_family == "Aromatic substitution" else f"site {number}"
    return f"{candidate.transformation} — {suffix}"


def show_screened_candidate(item: ScreenedCandidate, original: dict[str, object]) -> None:
    candidate = item.candidate
    structure_column, details_column = st.columns((1, 1.4), gap="large")
    with structure_column:
        display_molecule_image(candidate.mol, "Changed site highlighted", candidate.modified_highlight_atoms)
        st.caption(f"Computational sanity-screen score: {item.quality.score}/100")
    with details_column:
        st.markdown(f"#### {candidate.transformation}")
        st.write(candidate.description)
        if item.classification == "rejected":
            st.markdown('<div class="status-danger"><b>Rejected after screening</b></div>', unsafe_allow_html=True)
            for reason in item.rejection_reasons:
                st.write(f"• {reason}")
        elif item.classification == "improving":
            st.markdown('<div class="status-success"><b>Improving candidate</b></div>', unsafe_allow_html=True)
            st.write(item.objective_message)
        else:
            st.markdown('<div class="status-warning"><b>Feasible but not preferred</b></div>', unsafe_allow_html=True)
            st.write(item.objective_message)
        render_lab_table(comparison_table(original, candidate.descriptors))
    with st.expander("Screening and chemical reasoning", expanded=False):
        st.markdown("**Quality checks**")
        for check in item.quality.checks:
            st.write(f"{'✓' if check.passed else '✕'} {check.label} — {check.explanation}")
        if item.constraints:
            st.markdown("**Numerical constraints**")
            for check in item.constraints:
                st.write(f"{'✓' if check.passed else '✕'} {check.explanation}")
        if item.retention:
            st.markdown("**Functional-group retention**")
            for check in item.retention:
                st.write(f"{'✓' if check.passed else '✕'} {check.explanation}")
        st.markdown("**Chemical reasoning**")
        st.write(item.chemical_reasoning)


def display_category(title: str, candidates: tuple[ScreenedCandidate, ...], css: str, original: dict[str, object], empty: str) -> None:
    st.markdown(f'<div class="{css}"><b>{title}</b> · {len(candidates)} candidate(s)</div>', unsafe_allow_html=True)
    if not candidates:
        st.caption(empty)
        return
    with st.expander(f"Inspect {title.lower()}"):
        structures = tuple(item.candidate for item in candidates)
        selected = st.selectbox(
            "Structure to inspect",
            options=range(len(candidates)),
            format_func=lambda index: candidate_label(structures[index], structures),
            key=f"optimization_category_{css}",
        )
        show_screened_candidate(candidates[selected], original)


def render_navigation(current_page) -> None:
    with st.container(key="masthead", horizontal=True, vertical_alignment="center"):
        st.html('<div class="wordmark"><img width="28" alt="" src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIzMiIgaGVpZ2h0PSIzMiIgdmlld0JveD0iMCAwIDMyIDMyIiBmaWxsPSJub25lIiBzdHJva2U9IiMxNTU2NDAiIHN0cm9rZS13aWR0aD0iMS44Ij48cGF0aCBkPSJNMTYgMiAyOCA5djE0bC0xMiA3TDQgMjNWOVoiLz48Y2lyY2xlIGN4PSIxNiIgY3k9IjE2IiByPSI3Ii8+PC9zdmc+">CHEM-WHATIF</div>', width="content")
        for page, label in zip(LABORATORY_PAGES, ("01 Analyze", "02 Modify", "03 Optimize")):
            active = page.url_path == current_page.url_path
            with st.container(key="active_nav" if active else f"nav_{label}", width="content"):
                st.page_link(page, label=label, width="content")


        st.toggle("Dark mode", key="lab_dark", width="content")


def render_library() -> None:
    st.html('<div class="intro"><h1>Explore molecular structure<br>and properties.</h1></div>')
    render_input_area()
    st.markdown('<h3 class="library-title">Compound library</h3>', unsafe_allow_html=True)
    with st.container(horizontal=True, gap="medium", key="library"):
        for name, smiles in EXAMPLES.items():
            record = parse_smiles(smiles, name=name, source="Built-in example")
            formula = calculate_descriptors(record.mol)["formula"]
            with st.container(key=f"sample_{name}", width="stretch", border=False):
                try:
                    data = b64encode(cached_2d(record.canonical_smiles, st.session_state.lab_dark)).decode("ascii")
                    st.markdown(
                        f'<img class="sample" style="display:block;width:100%;max-width:260px;height:130px;object-fit:contain;margin:auto" src="data:image/png;base64,{data}" alt="{name} structure">',
                        unsafe_allow_html=True,
                    )
                except MoleculeError:
                    st.caption("Preview unavailable")
                st.button(f"{name}  ·  {formula}", key=f"open_{name}", width="stretch",
                          on_click=save_analysis, args=(record,))


    with st.expander("Interactive 3D preview"):
        name = st.session_state.get("preview_name", "Caffeine")
        record = parse_smiles(EXAMPLES[name], name=name, source="Built-in example")
        try:
            block, _, _ = cached_3d(record.canonical_smiles)
            preview = preview_html(name, block)
            if st.session_state.lab_dark:
                preview = preview.replace("<style>", "<style>:root{--stage:#222d27;--text:#f6f4ef}")
            st.iframe(preview, height=396, width="stretch")
        except MoleculeError:
            display_molecule_image(record.mol, name)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.selectbox("Preview compound", list(EXAMPLES), index=1, key="preview_name",
                         label_visibility="collapsed", width=200)
            st.button("Open analysis", icon=":material/arrow_forward:", on_click=save_analysis,
                      args=(record,), key="open_preview")


def render_input_area() -> None:
    with st.form("molecule_name_form", border=False):
        field, action = st.columns((3, 1), vertical_alignment="bottom")
        with field:
            name = st.text_input("Molecule name", placeholder="Search by molecule name",
                                 icon=":material/search:", label_visibility="collapsed")
        with action:
            submitted = st.form_submit_button("Analyze", width="stretch", type="primary")
    if submitted:
        try:
            with st.spinner("Resolving the structure and calculating its molecular profile…"):
                resolved_name, smiles, source = cached_name_resolution(name)
                save_analysis(parse_smiles(smiles, name=resolved_name, source=source))
                st.rerun()
        except MoleculeError as error:
            st.error(str(error))
        except Exception:
            st.error("The molecule could not be analyzed. Please check its spelling and try again.")
    with st.container(horizontal=True):
        if st.session_state.analysis:
            with st.popover("Example molecules", icon=":material/grid_view:"):
                for name, smiles in EXAMPLES.items():
                    example = parse_smiles(smiles, name=name, source="Built-in example")
                    st.button(name, key=f"switch_{name}", on_click=save_analysis,
                              args=(example,), width="stretch")
        with st.popover("Enter SMILES", type="tertiary"):
            technical_smiles = st.text_input("SMILES structure", key="technical_smiles", placeholder="Optional technical structure input")
            if st.button("Analyze technical structure", key="analyze_technical"):
                try:
                    save_analysis(parse_smiles(technical_smiles, name="Technical structure", source="Technical SMILES input"))
                    st.rerun()
                except MoleculeError as error:
                    st.error(str(error))


def render_analysis(record: MoleculeRecord) -> None:
    """A compact molecular workspace: visual inspection beside calculated data."""
    descriptors = calculate_descriptors(record.mol)
    groups = detect_functional_groups(record.mol)
    st.markdown(
        f'<div class="specimen-strip"><strong>{escape(record.name)}</strong>'
        f'<span>{escape(str(descriptors["formula"]))} · {descriptors["atom_count"]} atoms · {descriptors["bond_count"]} bonds</span></div>',
        unsafe_allow_html=True,
    )
    visual, properties = st.columns((1.2, 1), gap="large")
    with visual:

        drawing, conformer = st.tabs(("2D structure", "3D conformer"))
        with drawing:
            display_molecule_image(record.mol, "Calculated 2D structure · atom connectivity")
        with conformer:
            display_3d(record.mol)
            st.caption("Computationally generated conformer; not a unique experimental geometry.")
    with properties:
        st.markdown('<div class="section-tag">Calculated properties</div>', unsafe_allow_html=True)
        render_metric_grid(descriptors)
        st.caption("Estimated from the structure using RDKit.")
    st.markdown('<div class="section-tag">Functional groups</div>', unsafe_allow_html=True)
    if groups:
        pills = "".join(
            f'<span class="pill">{escape(group.label)} · {group.count}</span>'
            for group in groups
        )
        st.markdown(pills, unsafe_allow_html=True)
        with st.expander("Functional-group definitions & structure source", expanded=False):
            for group in groups:
                st.write(f"**{group.label}** — {group.count} occurrence(s). {group.explanation}")
            st.caption(f"Structure source: {record.source}. Detection uses structural SMARTS rules.")
    else:
        st.info("No supported functional groups were detected in this structure.")


def render_modifications_page(record: MoleculeRecord) -> None:
    descriptors = calculate_descriptors(record.mol)
    analysis_key = record.canonical_smiles
    if st.session_state.candidate_generation is None:
        with st.spinner("Scanning structural sites and validating candidate molecules…"):
            st.session_state.candidate_generation = generate_candidates(record.mol)
    generation: CandidateGeneration | None = st.session_state.candidate_generation
    if generation is not None:
        st.caption(
            f"{generation.unique_count} distinct structures from {generation.generated_count} valid products. "
            f"{generation.invalid_or_unchanged_count} invalid or unchanged attempts."
        )
        if not generation.candidates:
            st.info("No supported, valid structural modifications were found for this molecule. Its analysis and 3D structure remain available on the Molecule Analysis page.")
        else:
            candidate_lookup = {candidate.identifier: candidate for candidate in generation.candidates}
            selected_id = st.selectbox(
                "Modification to compare",
                options=list(candidate_lookup),
                format_func=lambda identifier: candidate_label(candidate_lookup[identifier], generation.candidates),
                key=f"whatif_candidate_{analysis_key}",
            )
            selected = candidate_lookup[selected_id]
            display_candidate_comparison(record.mol, selected, descriptors)
            with st.expander("Modified molecule in 3D"):
                display_3d(selected.mol)

    with st.expander("Technical details and computational limitations", expanded=False):
        st.markdown(
            "CHEM-WHATIF uses PubChem PUG REST for name-to-structure resolution, RDKit for validation, descriptors, "
            "functional-group SMARTS matching, 2D depictions, candidate sanitization, and ETKDG/MMFF or UFF conformers. "
            "It is an RDKit-based structure–property exploration prototype—not quantum chemistry, molecular dynamics, docking, "
            "synthesis planning, experimental measurement, toxicity prediction, or clinical prediction."
        )


def render_optimization_lab(record: MoleculeRecord, original: dict[str, object], generation: CandidateGeneration) -> None:
    labels_to_keys = {descriptor_label(key): key for key in NUMERIC_PROPERTIES}
    control_a, control_b, control_c = st.columns((1.2, 1, 1.1))
    with control_a:
        chosen_label = st.selectbox("Property to optimize", list(labels_to_keys), key=f"objective_property_{record.canonical_smiles}")
    with control_b:
        direction_label = st.radio("Direction", ("Increase", "Decrease"), horizontal=True, key=f"objective_direction_{record.canonical_smiles}")
    with control_c:
        st.markdown("<br>", unsafe_allow_html=True)
        constraint_enabled = st.checkbox("Apply a numerical constraint", key=f"constraint_enabled_{record.canonical_smiles}")
    constraint: NumericalConstraint | None = None
    if constraint_enabled:
        constraint_a, constraint_b, constraint_c = st.columns(3)
        with constraint_a:
            constraint_label = st.selectbox("Constrain descriptor", list(labels_to_keys), index=0, key=f"constraint_property_{record.canonical_smiles}")
        with constraint_b:
            operator = st.selectbox("Condition", ("<", "<=", ">", ">=", "=="), key=f"constraint_operator_{record.canonical_smiles}")
        with constraint_c:
            value_key = f"constraint_value_{record.canonical_smiles}"
            default_value = None if value_key in st.session_state else (500.0 if constraint_label == "Molecular weight" else 0.0)
            value = st.number_input("Value", value=default_value, key=value_key)
        if value is None:
            st.info("Enter a numerical constraint value to run optimization.")
            return
        constraint = NumericalConstraint(labels_to_keys[constraint_label], operator, float(value))
    retention_options = available_group_labels(record.mol)
    retained_keys: list[str] = []
    if retention_options:
        retained_keys = st.multiselect(
            "Require these starting functional groups to be retained (optional)",
            options=[key for key, _ in retention_options],
            format_func=lambda key: dict(retention_options)[key],
            key=f"retain_groups_{record.canonical_smiles}",
        )
    retained_groups = tuple((key, dict(retention_options)[key]) for key in retained_keys)
    if st.button("Run optimization", key=f"run_optimization_{record.canonical_smiles}", type="primary"):
        try:
            with st.spinner("Screening candidates, applying constraints, and evaluating the selected objective…"):
                st.session_state.optimization_result = optimize(
                    record.mol,
                    labels_to_keys[chosen_label],
                    direction_label.lower(),
                    (constraint,) if constraint else (),
                    retained_groups,
                    generation,
                )
        except Exception:
            st.error("Optimization could not be completed for the selected settings. Try a different objective or analyze the molecule again.")
    result: OptimizationResult | None = st.session_state.optimization_result
    if result is not None:
        display_optimization_result(result, original)


def display_optimization_result(result: OptimizationResult, original: dict[str, object]) -> None:
    property_name = descriptor_label(result.property_key)
    st.subheader(f"Optimization results — {property_name} to {result.direction}")
    audit_values = (
        ("Generated", result.generation.generated_count), ("Unique", result.generation.unique_count),
        ("Evaluated", result.evaluated_count), ("Feasible", result.feasible_count),
        ("Improving", result.improving_count), ("Rejected", result.rejected_count),
    )
    metrics = "".join(
        f'<div class="metric-card"><div class="metric-name">{label}</div>'
        f'<div class="metric-value">{value}</div></div>' for label, value in audit_values
    )
    st.html(f'<div class="audit-grid">{metrics}</div>')
    if result.best_candidate:
        from src.interface import render_ranking

        render_ranking(result, original)
        best = result.best_candidate
        tied_family = next(
            (family for family in result.positional_isomer_families if any(member.candidate.identifier == best.candidate.identifier for member in family.members)),
            None,
        )
        st.markdown("### Best candidate" if tied_family is None else "### Top positional-isomer family")
        if tied_family:
            st.caption("One representative is shown here. Open the tied family below to compare all positions.")
        show_screened_candidate(best, original)
    else:
        st.markdown('<div class="status-warning"><b>No candidate passed all selected requirements and improved the requested calculated descriptor.</b></div>', unsafe_allow_html=True)

    if result.positional_isomer_families:
        st.markdown("### Positional-isomer families")
        st.caption("These are distinct ring-substitution positions. Their selected calculated objective is identical, so CHEM-WHATIF treats them as tied families rather than falsely ranking individual isomers.")
        for family in result.positional_isomer_families:
            with st.expander(f"{family.transformation} · {len(family.members)} tied positional isomers", expanded=False):
                st.markdown(
                    f'<div class="lab-card"><b>Positional isomers · family rank {family.rank}</b><br>{escape(family.transformation)} · '
                    f'{escape(descriptor_label(result.property_key))}: {escape(descriptor_value_text(result.property_key, family.objective_value))}<br>'
                    'The substituent occurs at different positions on the aromatic ring; the current calculated objective is tied.</div>',
                    unsafe_allow_html=True,
                )
                # Create a fresh row after every three structures so visual and
                # reading order stay aligned (1, 2, 3, then 4) for a family.
                for start in range(0, len(family.members), 3):
                    row_members = family.members[start : start + 3]
                    columns = st.columns(len(row_members))
                    for offset, member in enumerate(row_members):
                        with columns[offset]:
                            member_number = start + offset + 1
                            display_molecule_image(member.candidate.mol, f"Positional isomer {member_number}", member.candidate.modified_highlight_atoms)
                            st.caption(member.candidate.description)

    st.markdown("### Candidate classifications")
    display_category("Improving Candidates", result.improving_candidates, "status-success", original, "No candidates improved this objective under the selected requirements.")
    display_category("Feasible but Not Preferred", result.feasible_not_preferred, "status-warning", original, "No feasible candidates were neutral or opposite to the requested objective.")
    display_category("Rejected Candidates", result.rejected_candidates, "status-danger", original, "No candidates were rejected by the current structural quality and constraint screening.")

    audit_frame = pd.DataFrame(
        [
            ("Starting molecule", "1", "Original structure and descriptors calculated"),
            ("Candidate generation", str(result.generation.generated_count), "Structure-aware transformations at actual sites"),
            ("Unique structures", str(result.generation.unique_count), "Canonical-SMILES deduplication"),
            ("Quality and constraint screening", str(result.evaluated_count), "Validity, scope, size, difference, numerical and retention checks"),
            ("Objective evaluation", str(result.feasible_count), f"Calculated {property_name} evaluated for requested {result.direction}"),
            ("Final classification", str(result.improving_count + len(result.feasible_not_preferred) + result.rejected_count), "Improving / feasible but not preferred / rejected"),
        ],
        columns=["Pipeline stage", "Count", "What happened"],
    )
    with st.expander("Optimization audit trail", expanded=False):
        render_lab_table(audit_frame)

    st.caption("The quality screen is a transparent computational sanity screen. Passing it does not prove experimental synthesizability, stability, safety, efficacy, or clinical usefulness.")


def render_page(page: str) -> None:
    """Render only the selected laboratory workspace, sharing molecular state."""
    if page != "analysis":
        render_workspace_header(page)
    if page == "analysis" and st.session_state.analysis:
        with st.expander("Change molecule", icon=":material/search:"):
            render_input_area()
    record = record_from_state()
    if record is None:
        if page == "analysis":
            render_library()
        else:
            st.html('<div class="empty-molecule" aria-hidden="true"></div>')
            st.info("Choose and analyze a molecule on the Molecule Analysis page to begin.")
            st.page_link(ANALYSIS_PAGE, label="Go to Molecule Analysis")
        return
    if page != "analysis":
        st.caption(f"Starting molecule: {record.name}")
    try:
        if page == "analysis":
            render_analysis(record)
        elif page == "modifications":
            render_modifications_page(record)
        else:
            # Optimization is independently usable; candidates need not be
            # manually generated on another page first.
            if st.session_state.candidate_generation is None:
                with st.spinner("Preparing structural modifications…"):
                    st.session_state.candidate_generation = generate_candidates(record.mol)
            generation = st.session_state.candidate_generation
            if not generation.candidates:
                st.info("No supported structural modifications were found for this molecule.")
                return
            render_optimization_lab(record, calculate_descriptors(record.mol), generation)
    except MoleculeError as error:
        st.error(str(error))
    except Exception:
        st.error("This workspace could not be loaded. Please analyze the molecule again.")


ANALYSIS_PAGE = st.Page(lambda: render_page("analysis"), title="Molecule Analysis", default=True)
LABORATORY_PAGES = (
    ANALYSIS_PAGE,
    st.Page(lambda: render_page("modifications"), title="What-If Modifications", url_path="modifications"),
    st.Page(lambda: render_page("optimization"), title="Optimization", url_path="optimization"),
)


def render_page_navigation(current_page) -> None:
    """Provide sequential navigation at the end of every workspace."""
    index = next(i for i, page in enumerate(LABORATORY_PAGES) if page.url_path == current_page.url_path)
    st.divider()
    with st.container(horizontal=True, horizontal_alignment="right", gap="small"):
        if index and st.button("Back", icon=":material/arrow_back:", key=f"back_{index}"):
            st.switch_page(LABORATORY_PAGES[index - 1])
        if index < 2:
            if st.button(("Next · Modify", "Next · Optimize")[index], icon=":material/arrow_forward:",
                         icon_position="right", key=f"next_{index}", type="primary"):
                st.switch_page(LABORATORY_PAGES[index + 1])
        elif st.button("Analyze", icon=":material/restart_alt:", key="return_to_analysis"):
            st.switch_page(ANALYSIS_PAGE)



def main() -> None:
    initialise_state()
    apply_lab_theme()
    navigation = st.navigation(list(LABORATORY_PAGES), position="hidden")
    render_navigation(navigation)
    navigation.run()
    if st.session_state.analysis:
        from src.report import build_report

        record = record_from_state()
        if record:
            st.download_button("Download report (PDF)",
                               build_report(record, st.session_state.optimization_result),
                               "CHEM-WHATIF.pdf", "application/pdf", on_click="ignore")
        render_page_navigation(navigation)
    st.html('<footer class="foot">CHEM-WHATIF &nbsp; / &nbsp; Descriptor values are computational estimates, not experimental measurements.</footer>')


if __name__ == "__main__":
    main()
