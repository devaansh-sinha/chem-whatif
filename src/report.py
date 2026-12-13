"""Single-page printable summary of the current laboratory session."""
from io import BytesIO
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from .chemistry import calculate_descriptors, descriptor_label, descriptor_value_text, MoleculeError
from .visualization import molecule_png


def build_report(record, result):
    output = BytesIO()
    page = Canvas(output, pagesize=(595, 842))
    page.setTitle("CHEM-WHATIF | Molecular analysis")

    def label(x, y, text, size=11, font="Helvetica", width=490):
        text = str(text).replace("→", "to")
        while page.stringWidth(text, font, size) > width:
            text = text[:-4] + "..."
        page.setFont(font, size)
        page.drawString(x, y, text)

    page.setFillColorRGB(.08, .32, .24)
    page.setStrokeColorRGB(.76, .8, .77)
    label(48, 788, "CHEM-WHATIF    /    MOLECULAR ANALYSIS", 11, "Helvetica-Bold")
    page.line(48, 772, 547, 772)
    page.setFillColorRGB(.08, .1, .12)
    label(48, 729, record.name, 28, "Times-Roman")
    best = result.best_candidate.candidate if result and result.best_candidate else None
    if result:
        label(48, 700, f"Objective   /   {result.direction.capitalize()} {descriptor_label(result.property_key)}")
    else:
        label(48, 700, "Optimization has not been run.")
    columns = [(48, record.mol, "Original")]
    if best:
        columns.append((305, best.mol, "Best candidate"))
    elif result:
        label(305, 557, "No feasible improvement found.")
    for x, mol, title in columns:
        label(x, 660, title, 14, "Helvetica-Bold")
        try:
            page.drawImage(ImageReader(BytesIO(molecule_png(mol))), x, 492, 235, 155,
                           preserveAspectRatio=True, mask="auto")
        except MoleculeError:
            label(x, 560, "Drawing unavailable")
    if best:
        label(48, 466, best.transformation, 14, "Times-Bold")
        if sum(abs(item.objective_score - result.best_candidate.objective_score) < 1e-8
               for item in result.improving_candidates) > 1:
            label(48, 446, "One representative of the tied best results.", 10)
    original = calculate_descriptors(record.mol)
    for x, heading in [(48, "Descriptor"), (247, "Original"), (407, "Best candidate" if best else "")]:
        label(x, 410, heading, 11, "Helvetica-Bold")
    for index, key in enumerate(("formula", "molecular_weight", "logp", "tpsa", "hbd", "hba",
                                 "rotatable_bonds", "atom_count", "bond_count")):
        y = 378 - index * 32
        page.line(48, y + 21, 547, y + 21)
        label(48, y, descriptor_label(key))
        for x, data in [(247, original), (407, best.descriptors if best else None)]:
            if data:
                label(x, y, descriptor_value_text(key, data[key]), 10, "Courier", 140)
    page.line(48, 90, 547, 90)
    label(48, 65, "Calculated descriptors are computational estimates, not experimental measurements.", 10)
    page.save()
    return output.getvalue()
