"""Interactive ball-and-stick preview of the built-in examples."""

import json
from html import escape
from pathlib import Path

from rdkit import Chem

from .chemistry import MoleculeError

# Highlight, label, shadow and rim for each element in the example library.
PALETTE = {
    "C": ["#14181F", "Carbon", "#10151b", "#102035"],
    "H": ["#ffffff", "Hydrogen", "#d3dee8", "#99adbf"],
    "N": ["#2F4F8F", "Nitrogen", "#1b315e", "#122783"],
    "O": ["#B3402F", "Oxygen", "#802620", "#9f1614"],
}


def preview_html(name: str, molblock: str) -> str:
    molecule = Chem.MolFromMolBlock(molblock, removeHs=False)
    if molecule is None:
        raise MoleculeError("Preview unavailable")
    coordinates = molecule.GetConformer().GetPositions()
    coordinates -= coordinates.mean(axis=0)
    payload = {
        "atoms": [
            [*xyz.tolist(), atom.GetSymbol()]
            for xyz, atom in zip(coordinates, molecule.GetAtoms())
        ],
        "bonds": [[bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()] for bond in molecule.GetBonds()],
        "palette": PALETTE,
    }
    template = Path(__file__).with_name("preview.html").read_text(encoding="utf-8")
    return template.replace("MODEL_DATA", json.dumps(payload)).replace("MODEL_TITLE", escape(name))
