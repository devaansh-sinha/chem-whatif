"""Reliable 2D and interactive 3D molecular visualization helpers."""
from __future__ import annotations

from dataclasses import dataclass
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from .chemistry import MoleculeError, validate_molecule

# One explicit palette drives both the rendered atoms and their legend.
ELEMENT_COLORS = {
    "C": "#14181F", "H": "#FFFFFF", "O": "#B3402F", "N": "#2F4F8F",
    "S": "#A8841F", "P": "#AC602C", "B": "#A85572", "Si": "#89775C",
    **dict.fromkeys(("F", "Cl", "Br", "I"), "#4A7A4A"),
}
DARK_COLORS = {**ELEMENT_COLORS, "C": "#E0E7DF", "O": "#FF9681", "N": "#93B6FF",
               "S": "#E5C65C", **dict.fromkeys(("F", "Cl", "Br", "I"), "#93CA90")}
ELEMENT_COLOR_NAMES = {
    "H": "White", "C": "Grey", "N": "Blue", "O": "Red", "F": "Light green",
    "Cl": "Green", "Br": "Dark red", "I": "Purple", "S": "Yellow",
    "P": "Orange", "B": "Pink", "Si": "Beige",
}


def atom_colour_key(mol: Chem.Mol, dark=False) -> tuple[tuple[str, str, str, str], ...]:
    """Return element, name, colour and colour name for the displayed atoms.

    The conformer has explicit hydrogens, so include them in this key even
    when the input molecule uses implicit hydrogens.
    """
    explicit = Chem.AddHs(validate_molecule(mol))
    table = Chem.GetPeriodicTable()
    elements = sorted({atom.GetSymbol() for atom in explicit.GetAtoms()}, key=table.GetAtomicNumber)
    return tuple(
        (symbol, table.GetElementName(table.GetAtomicNumber(symbol)),
         (DARK_COLORS if dark else ELEMENT_COLORS).get(symbol, "#DA70D6"), ELEMENT_COLOR_NAMES.get(symbol, "Orchid"))
        for symbol in elements
    )


@dataclass(frozen=True)
class ConformerResult:
    molblock: str
    force_field: str
    optimization_status: str


def molecule_png(
    mol: Chem.Mol,
    width: int = 620,
    height: int = 420,
    highlight_atoms: tuple[int, ...] = (),
    dark: bool = False,
) -> bytes:
    """Generate a centered 2D image, optionally highlighting an edited site."""
    try:
        copy = Chem.Mol(validate_molecule(mol))
        # Candidate construction uses atom-map numbers internally to track the
        # edited site. They are provenance metadata, not chemical labels, so
        # remove them from the temporary drawing molecule. Atom indices remain
        # unchanged and the requested highlight atoms still point to the right
        # place in the structure.
        for atom in copy.GetAtoms():
            atom.SetAtomMapNum(0)
        rdDepictor.Compute2DCoords(copy, canonOrient=True)
        drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
        options = drawer.drawOptions()
        options.padding = 0.08
        options.bondLineWidth = 2.2
        options.clearBackground = False
        palette = DARK_COLORS if dark else ELEMENT_COLORS
        options.updateAtomPalette({
            Chem.GetPeriodicTable().GetAtomicNumber(symbol):
            tuple(channel / 255 for channel in bytes.fromhex(color[1:]))
            for symbol, color in palette.items() if symbol != "H"
        })
        drawer.SetColour((0.08, 0.12, 0.18))
        valid_highlights = tuple(index for index in highlight_atoms if 0 <= index < copy.GetNumAtoms())
        rdMolDraw2D.PrepareAndDrawMolecule(
            drawer,
            copy,
            highlightAtoms=valid_highlights,
            highlightAtomColors={index: ((0.15, 0.35, 0.29) if dark else (0.69, 0.84, 0.74)) for index in valid_highlights},
        )
        drawer.FinishDrawing()
        return drawer.GetDrawingText()
    except Exception as exc:
        raise MoleculeError("A 2D structure image could not be generated for this molecule.") from exc


def generate_conformer(mol: Chem.Mol, seed: int = 0xC0FFEE) -> ConformerResult:
    """Create a deterministic ETKDG conformer and optimize it with MMFF/UFF.

    This is a convenient computational conformer—not a unique experimentally
    measured molecular geometry.
    """
    try:
        working = Chem.AddHs(validate_molecule(mol))
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.useSmallRingTorsions = True
        embedded = AllChem.EmbedMolecule(working, params)
        embedding_note = ""
        if embedded != 0:
            # A second deterministic attempt with random initial coordinates
            # salvages some constrained or unusual small molecules while still
            # making the fallback visible to the user.
            fallback_params = AllChem.ETKDGv3()
            fallback_params.randomSeed = seed
            fallback_params.useRandomCoords = True
            embedded = AllChem.EmbedMolecule(working, fallback_params)
            embedding_note = " using random-coordinate embedding fallback"
        if embedded != 0:
            raise ValueError("RDKit embedding returned a non-zero status")
        properties = AllChem.MMFFGetMoleculeProperties(working, mmffVariant="MMFF94s")
        if properties is not None:
            status = AllChem.MMFFOptimizeMolecule(working, mmffVariant="MMFF94s", maxIters=500)
            force_field = "MMFF94s"
        else:
            status = AllChem.UFFOptimizeMolecule(working, maxIters=500)
            force_field = "UFF fallback"
        status_text = ("Converged" if status == 0 else "Generated; optimization reached the iteration limit") + embedding_note
        return ConformerResult(Chem.MolToMolBlock(working), force_field, status_text)
    except Exception as exc:
        raise MoleculeError("A computational 3D conformer could not be generated for this molecule.") from exc


def interactive_3d_html(conformer: ConformerResult, theme: str = "light", height: int = 430) -> str:
    """Return a py3Dmol viewer with working in-view zoom/reset controls."""
    try:
        import json
        import py3Dmol

        dark = theme == "dark"
        background = "#1c201e" if dark else "#eeeee8"
        viewer = py3Dmol.view(width="100%", height=height)
        colors = DARK_COLORS if dark else ELEMENT_COLORS
        viewer.addModel(conformer.molblock, "mol")
        structure = Chem.MolFromMolBlock(conformer.molblock, removeHs=False)
        if structure is None:
            raise ValueError("The conformer could not be read for element colouring.")
        elements = sorted({atom.GetSymbol() for atom in structure.GetAtoms()}, key=lambda symbol: Chem.GetPeriodicTable().GetAtomicNumber(symbol))
        for symbol in elements:
            color = colors.get(symbol, "#DA70D6")
            viewer.setStyle({"elem": symbol}, {
                "stick": {"radius": 0.075 if symbol == "H" else 0.115, "color": color},
                "sphere": {"scale": 0.22 if symbol == "H" else 0.285, "color": color},
            })
        viewer.setBackgroundColor(background)
        viewer.setProjection("perspective")
        viewer.setViewStyle({"style": "outline", "color": background, "width": 0.012})
        viewer.rotate(18, "x")
        viewer.rotate(-16, "y")
        viewer.zoomTo()
        viewer.render()
        rendered = viewer._make_html()
        viewer_variable = f"viewer_{viewer.uniqueid}"
        text_color = "#eff1eb" if dark else "#192b3b"
        border = "#3b433d" if dark else "#b7c4cf"
        button_bg = "#252b27" if dark else "#f3f6f9"
        # These buttons live in the same iframe/document as py3Dmol. The calls
        # operate directly on its viewer object, so they are genuine 3D controls.
        # Fit the shorter viewport dimension, including when a hidden tab opens.
        fit = f"""
        const molecule = {viewer_variable};
        const initialView = molecule.getView().slice();
        window.fitModel = function(reset) {{
            if (reset) molecule.setView(initialView.slice());
            molecule.resize();
            molecule.zoomTo();
            const widthFactor = Math.min(1, (window.innerWidth - 6) / {height});
            molecule.zoom(widthFactor * .94);
            molecule.render();
        }};
        const palette = {json.dumps({symbol: colors.get(symbol, "#DA70D6") for symbol in elements})};
        window.styleModel = mode => {{
            for (const [elem,color] of Object.entries(palette)) {{
                const style = {{}};
                style.stick = {{color,radius:elem==='H'?.075:.115}};
                if(mode !== 'sticks') style.sphere = {{color,scale:elem==='H'?.22:.285}};
                molecule.setStyle({{elem}},style);
            }}
            molecule.render();
        }};
        window.fitModel(false);
        window.addEventListener('resize', () => window.fitModel(false));
        """
        end = rendered.rindex("});")
        rendered = rendered[:end] + fit + rendered[end:]
        controls = f"""
        <style>
        body{{margin:0;font:14px system-ui;color:{text_color}}}
        nav{{display:flex;gap:4px;flex-wrap:wrap;justify-content:center;padding:6px 0}}
        button,select{{background:{button_bg};color:inherit;border:1px solid {border};border-radius:6px;font:inherit;cursor:pointer;padding:4px 7px}}
        </style>
        <nav>
          <select aria-label="Model style" onchange="window.styleModel(this.value)">
            <option value="ball">Ball and stick</option><option value="sticks">Sticks</option>
          </select>
          <button data-zoom="out" title="Zoom Out" onclick="{viewer_variable}.zoom(.8).render()">−</button>
          <button data-zoom="reset" title="Reset" onclick="window.fitModel(true)">↺</button>
          <button data-zoom="in" title="Zoom In" onclick="{viewer_variable}.zoom(1.25).render()">+</button>
          <button title="Rotate or pause" onclick="const start=this.textContent==='Rotate';{viewer_variable}.spin(start?'y':false,0.5);this.textContent=start?'Pause':'Rotate'">Rotate</button>
        </nav>
        """
        return f"<div style='background:{background};padding:2px;border:1px solid {border};border-radius:6px'>{rendered}{controls}</div>"
    except Exception as exc:
        raise MoleculeError("The interactive 3D viewer could not be prepared in this environment.") from exc
