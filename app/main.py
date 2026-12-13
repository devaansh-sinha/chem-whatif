"""CHEM-WHATIF Streamlit application.

Run with: streamlit run app/main.py
"""
from __future__ import annotations

from html import escape
from base64 import b64encode
from pathlib import Path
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
from src.visualization import atom_colour_key, generate_conformer, interactive_3d_html, molecule_png  # noqa: E402
from src.interface import apply_lab_theme, render_workspace_header, render_lab_table  # noqa: E402


st.set_page_config(page_title="CHEM-WHATIF | Computational Laboratory", page_icon="⚗", layout="wide", initial_sidebar_state="auto")

EXAMPLES = ("Aspirin", "Caffeine", "Paracetamol", "Ibuprofen", "Ethanol", "Acetone", "Phenol", "Benzaldehyde")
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
def cached_2d(smiles: str) -> bytes:
    return molecule_png(parse_smiles(smiles).mol)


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
        image = molecule_png(mol, highlight_atoms=highlight_atoms) if highlight_atoms else cached_2d(canonical_smiles(mol))
        encoded = b64encode(image).decode("ascii")
        st.markdown(f'<figure class="structure-frame"><img src="data:image/png;base64,{encoded}" alt="{escape(caption)}"/><figcaption class="structure-caption">{escape(caption)}</figcaption></figure>', unsafe_allow_html=True)
    except Exception:
        st.warning("The structure is valid, but a 2D image could not be generated in this browser session.")


def display_3d(mol) -> None:
    try:
        smiles = canonical_smiles(mol)
        molblock, force_field, status = cached_3d(smiles)
        from src.visualization import ConformerResult

        # Keep the key in the main page, above the iframe, so it remains visible
        # at narrow widths and is never clipped by the embedded viewer.
        swatches = "".join(
            f'<span class="pill" style="display:inline-flex;align-items:center;gap:8px;">'
            f'<span aria-hidden="true" style="display:inline-block;width:16px;height:16px;'
            f'border-radius:50%;background:{colour};border:1px solid #64748b;"></span>'
            f'{escape(name)} ({escape(symbol)}) — {escape(colour_name)}</span>'
            for symbol, name, colour, colour_name in atom_colour_key(mol)
        )
        st.markdown(f'<div class="lab-card"><b>Atom colour key</b><div style="margin-top:10px;">{swatches}</div></div>', unsafe_allow_html=True)
        html = interactive_3d_html(ConformerResult(molblock, force_field, status), height=320)
        st.iframe(html, width="stretch", height=375)
        st.caption(f"Computational conformer: {force_field}; {status}. Rotate with mouse or trackpad; use the controls inside the viewer to change zoom.")
    except Exception:
        st.info("A 3D conformer could not be generated for this molecule in the current environment.")


def comparison_table(original: dict[str, object], modified: dict[str, object]) -> pd.DataFrame:
    rows = []
    for key in NUMERIC_PROPERTIES:
        before = float(original[key])
        after = float(modified[key])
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
    title: str = "Molecule Comparison",
) -> None:
    st.subheader(title)
    original_column, modified_column = st.columns(2, gap="large")
    with original_column:
        display_molecule_image(original_mol, "Starting molecule — edited site highlighted", candidate.starting_highlight_atoms)
    with modified_column:
        display_molecule_image(candidate.mol, "Modified molecule — changed site highlighted", candidate.modified_highlight_atoms)
    st.markdown(f"### {candidate.transformation}")
    st.write(candidate.description)
    st.markdown(f"<div class='lab-card'><b>Why this is chemically interesting</b><br>{escape(candidate.reason)}</div>", unsafe_allow_html=True)
    render_lab_table(comparison_table(original_descriptors, candidate.descriptors))
    with st.expander("Functional-group changes"):
        added, lost, retained = functional_group_change_text(original_mol, candidate.mol)
        st.write(f"Added: {', '.join(added) or 'None detected'}")
        st.write(f"Lost: {', '.join(lost) or 'None detected'}")
        st.write(f"Retained: {', '.join(retained) or 'None detected'}")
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


def render_sidebar(current_page) -> None:
    with st.sidebar:
        st.markdown(
            '<div class="lab-brand">CHEM-WHATIF</div>'
            '<div class="brand-description">Computational chemistry laboratory</div>',
            unsafe_allow_html=True,
        )
        for number, page in enumerate(LABORATORY_PAGES):
            with st.container(key=f"lab_nav_{number}"):
                st.page_link(page, label=page.title)
            if page.url_path == current_page.url_path:
                st.markdown(
                    f'<style>.st-key-lab_nav_{number} [data-testid="stPageLink"] a '
                    '{background:#e5eef6;border-left:3px solid #245b83;font-weight:600;}</style>',
                    unsafe_allow_html=True,
                )
        if st.session_state.analysis:
            molecule_name = escape(st.session_state.analysis["name"])
            st.markdown(
                f'<div class="rail-molecule"><small>Starting molecule</small>'
                f'<strong>{molecule_name}</strong></div>',
                unsafe_allow_html=True,
            )


def render_input_area() -> None:
    with st.form("molecule_name_form", clear_on_submit=False):
        input_column, action_column = st.columns((4, 1))
        with input_column:
            name = st.text_input("Molecule name", placeholder="e.g., Aspirin or Benzaldehyde")
        with action_column:
            st.markdown("<br>", unsafe_allow_html=True)
            submitted = st.form_submit_button("Analyze molecule", width="stretch", type="primary")
    if submitted:
        try:
            with st.spinner("Resolving the structure and calculating its molecular profile…"):
                resolved_name, smiles, source = cached_name_resolution(name)
                save_analysis(parse_smiles(smiles, name=resolved_name, source=source))
        except MoleculeError as error:
            st.error(str(error))
        except Exception:
            st.error("The molecule could not be analyzed. Please check its spelling and try again.")
    with st.expander("Example molecules"):
        example_column, example_action = st.columns((4, 1))
        with example_column:
            example = st.selectbox("Or choose a quick example", EXAMPLES, key="quick_example")
        with example_action:
            st.markdown("<br>", unsafe_allow_html=True)
            use_example = st.button("Load example", key="analyze_quick_example", width="stretch")
        if use_example:
            try:
                with st.spinner("Preparing the selected example…"):
                    resolved_name, smiles, source = cached_name_resolution(example)
                    save_analysis(parse_smiles(smiles, name=resolved_name, source=source))
                st.success(f"{resolved_name} is ready for exploration.")
            except MoleculeError as error:
                st.error(str(error))
            except Exception:
                st.error("The selected example could not be analyzed right now.")
    with st.expander("Technical input (optional)", expanded=False):
        st.caption("For advanced troubleshooting only. Normal use never requires chemical notation.")
        technical_smiles = st.text_input("SMILES structure", key="technical_smiles", placeholder="Optional technical structure input")
        if st.button("Analyze technical structure", key="analyze_technical"):
            try:
                save_analysis(parse_smiles(technical_smiles, name="Technical structure", source="Technical SMILES input"))
                st.success("Technical structure is ready for exploration.")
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
        st.markdown('<div class="section-tag">Molecular structure</div>', unsafe_allow_html=True)
        drawing, conformer = st.tabs(("2D structure", "3D conformer"))
        with drawing:
            display_molecule_image(record.mol, "Calculated 2D structure · atom connectivity")
        with conformer:
            display_3d(record.mol)
            st.caption("Computationally generated conformer; not a unique experimental geometry.")
    with properties:
        st.markdown('<div class="section-tag">Calculated properties</div>', unsafe_allow_html=True)
        render_metric_grid(descriptors)
        st.caption("RDKit-calculated descriptors. These values are computational estimates.")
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
    if st.button("Generate modifications", key=f"generate_{analysis_key}", type="primary"):
        with st.spinner("Scanning structural sites and validating candidate molecules…"):
            st.session_state.candidate_generation = generate_candidates(record.mol)
            st.session_state.optimization_result = None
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
    audit_columns = st.columns(6)
    audit_values = (
        ("Generated", result.generation.generated_count), ("Unique", result.generation.unique_count),
        ("Evaluated", result.evaluated_count), ("Feasible", result.feasible_count),
        ("Improving", result.improving_count), ("Rejected", result.rejected_count),
    )
    for column, (label, value) in zip(audit_columns, audit_values):
        with column:
            st.markdown(f'<div class="metric-card"><div class="metric-name">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)
    if result.best_candidate:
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
    render_workspace_header(page)
    if page == "analysis":
        render_input_area()
    record = record_from_state()
    if record is None:
        if page != "analysis":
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
    back_column, next_column = st.columns(2)
    with back_column:
        if index > 0:
            previous = LABORATORY_PAGES[index - 1]
            if st.button(f"← Back: {previous.title}", key=f"back_{index}", width="stretch"):
                st.switch_page(previous)
    with next_column:
        if index < len(LABORATORY_PAGES) - 1:
            following = LABORATORY_PAGES[index + 1]
            if st.button(
                f"Next: {following.title} →",
                key=f"next_{index}",
                width="stretch",
                type="primary",
                disabled=st.session_state.analysis is None,
            ):
                st.switch_page(following)
        elif st.button("Return to Molecule Analysis", key="return_to_analysis", width="stretch"):
            st.switch_page(ANALYSIS_PAGE)
    if st.session_state.analysis is None:
        st.caption("Analyze a molecule to continue to the next page.")


def main() -> None:
    initialise_state()
    apply_lab_theme()
    navigation = st.navigation(list(LABORATORY_PAGES), position="hidden")
    navigation.run()
    render_sidebar(navigation)
    render_page_navigation(navigation)


if __name__ == "__main__":
    main()
