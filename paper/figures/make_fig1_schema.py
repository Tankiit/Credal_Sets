#!/usr/bin/env python3
"""Generate Figure 1 for the twins paper as a draw.io schema plus a PNG/PDF preview.

The structure follows the twin-paper figure: two inputs at the top (original review,
human-edited review), a banner stating that the ordinary predictions are identical,
then an Original and a Twin row with the concept overwrite, the frozen residual, the
head, and the two outcomes (expected rating, predicted class).

The example is CEBaB original_id 2211, edit 2211000002 (food positive), model
runs/cebab-cbm-r16-logits-lr0.001-p8-s0, twin seed 0, mixing 1.0:
  reference 2.05 -> 2.76 stars (class 2 -> 3)
  twin      2.05 -> 1.65 stars (class 2 -> 2)
  human effect +3

Canvas 620 x 300, the proportions of a full-width ACL figure at 6.8 in, so the
9-11 px fonts land at roughly 7-9 pt. Edit PRIMS, not the outputs.

Usage: python3 make_fig1_schema.py
"""
from pathlib import Path
import xml.sax.saxutils as sx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[2] / "figures" / "twins"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 620, 300
FIG_W_IN = 6.8
PT_PER_PX = FIG_W_IN * 72 / W  # 0.79: draw.io px -> points at final width

INK = "#1F2937"; GREY = "#6B7280"; BORDER = "#C7CEDB"
BLUE = "#3F5BD8"; BLUE_FILL = "#E8EEF9"
ORANGE = "#D97757"; ORANGE_FILL = "#FBE9E7"
GREEN = "#2E7D32"; RED = "#C0392B"; CLASS_BLUE = "#2F5FE0"; CLASS_ORANGE = "#C77A2E"

# (kind, id, x, y, w, h, text, style-or-size)
PRIMS = [
    # inputs
    ("box", "orig", 20, 12, 250, 58,
     "Original review x\nThe food was disappointing, very bland.\nInput to both models", "card"),
    ("box", "human", 350, 12, 250, 58,
     "Human-edited review\nThe food was great, very tasty.\nSupplies food annotations", "card"),
    ("text", "human_lab", 282, 22, 64, 14, "human edit", 7.5, "center"),

    # banner
    ("box", "banner", 20, 84, 580, 20,
     "Same original input: identical concept probabilities and task predictions before the edit",
     "banner"),

    # original row
    ("box", "row_o", 20, 112, 580, 62, "", "rowblue"),
    ("box", "lab_o", 28, 120, 62, 20, "Original", "label_o"),
    ("box", "chip_o1", 95, 118, 95, 22, "food_pos: on", "chip"),
    ("box", "chip_o2", 195, 118, 95, 22, "food_neg: off", "chip"),
    ("box", "res_o", 95, 144, 195, 20, "Residual ρ held fixed", "res"),
    ("box", "h_o", 320, 124, 32, 32, "H", "node"),
    ("box", "rat_o", 368, 118, 130, 32, "Expected rating\nincreases (+0.7)", "green"),
    ("box", "cls_o", 508, 118, 86, 32, "Predicted class\nchanges", "classblue"),

    # twin row
    ("box", "row_t", 20, 184, 580, 62, "", "roworange"),
    ("box", "lab_t", 28, 192, 62, 20, "Twin", "label_t"),
    ("box", "chip_t1", 95, 190, 95, 22, "food_pos: on", "chip"),
    ("box", "chip_t2", 195, 190, 95, 22, "food_neg: off", "chip"),
    ("box", "res_t", 95, 216, 195, 20, "Residual ρ′ held fixed", "res"),
    ("box", "h_t", 320, 196, 32, 32, "H′", "node"),
    ("box", "rat_t", 368, 190, 130, 32, "Expected rating\ndecreases slightly (−0.4)", "red"),
    ("box", "cls_t", 508, 190, 86, 32, "Predicted class\nstays the same", "classorange"),

    # note
    ("text", "note", 20, 256, 580, 32,
     "The twin's residual keeps the original concept values; the concept overwrite does not reach it.",
     9, "left"),
]

EDGES = [
    ("e0", "orig", "human", False),
    ("e1", "chip_o2", "h_o", False),
    ("e2", "h_o", "rat_o", False),
    ("e3", "rat_o", "cls_o", False),
    ("e4", "chip_t2", "h_t", False),
    ("e5", "h_t", "rat_t", False),
    ("e6", "rat_t", "cls_t", False),
]

STYLE = {
    "card": "rounded=1;arcSize=8;fillColor=#FFFFFF;strokeColor=" + BORDER + ";fontColor=" + INK + ";align=left;"
            "verticalAlign=top;spacingLeft=5;spacingTop=3;whiteSpace=wrap;fontSize=9.5;",
    "banner": "rounded=1;arcSize=20;fillColor=" + BLUE_FILL + ";strokeColor=" + BORDER + ";fontColor=" + INK + ";"
              "align=center;verticalAlign=middle;whiteSpace=wrap;fontSize=9.5;fontStyle=1;",
    "rowblue": "rounded=0;fillColor=#F3F7FD;strokeColor=#D6E0F5;",
    "roworange": "rounded=0;fillColor=#FDF5F0;strokeColor=#F2DACD;",
    "chip": "rounded=1;arcSize=25;fillColor=#FFFFFF;strokeColor=" + BORDER + ";fontColor=" + INK + ";align=center;"
            "verticalAlign=middle;fontSize=8.5;",
    "res": "rounded=0;fillColor=none;strokeColor=none;fontColor=" + GREY + ";align=center;verticalAlign=middle;"
           "fontSize=8.5;",
    "node": "rounded=1;arcSize=20;fillColor=#FFFFFF;strokeColor=#9AA3B2;fontColor=" + INK + ";align=center;"
            "verticalAlign=middle;fontSize=10.5;fontStyle=1;",
    "green": "rounded=0;fillColor=none;strokeColor=none;fontColor=" + GREEN + ";align=center;verticalAlign=middle;"
             "fontSize=9.5;whiteSpace=wrap;",
    "red": "rounded=0;fillColor=none;strokeColor=none;fontColor=" + RED + ";align=center;verticalAlign=middle;"
           "fontSize=9.5;whiteSpace=wrap;",
    "classblue": "rounded=0;fillColor=none;strokeColor=none;fontColor=" + CLASS_BLUE + ";align=center;"
                 "verticalAlign=middle;fontSize=9.5;fontStyle=1;whiteSpace=wrap;",
    "classorange": "rounded=0;fillColor=none;strokeColor=none;fontColor=" + CLASS_ORANGE + ";align=center;"
                   "verticalAlign=middle;fontSize=9.5;fontStyle=1;whiteSpace=wrap;",
    "label_o": "rounded=0;fillColor=none;strokeColor=none;fontColor=" + BLUE + ";align=left;verticalAlign=middle;"
               "fontSize=10;fontStyle=1;",
    "label_t": "rounded=0;fillColor=none;strokeColor=none;fontColor=" + ORANGE + ";align=left;verticalAlign=middle;"
               "fontSize=10;fontStyle=1;",
}

NODES = {p[1]: p for p in PRIMS if p[0] != "text"}


def drawio() -> str:
    cells = []
    for p in PRIMS:
        if p[0] == "text":
            _, nid, x, y, w, h, txt, size, align = p
            style = ("text;html=0;align=%s;verticalAlign=top;fontSize=%s;fontColor=%s;whiteSpace=wrap;"
                     "spacingLeft=1;" % (align, size, GREY))
            cells.append(f'<mxCell id="{nid}" value="{sx.escape(txt)}" style="{style}" vertex="1" parent="1">'
                         f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        else:
            _, nid, x, y, w, h, txt, style_key = p
            cells.append(f'<mxCell id="{nid}" value="{sx.escape(txt)}" style="{STYLE[style_key]}" vertex="1" parent="1">'
                         f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    for eid, src, dst, dashed in EDGES:
        style = ("edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;"
                 "strokeColor=%s;strokeWidth=1;jumpStyle=arc;" % GREY)
        if dashed:
            style += "dashed=1;dashPattern=3 3;"
        cells.append(f'<mxCell id="{eid}" style="{style}" edge="1" parent="1" source="{src}" target="{dst}">'
                     f'<mxGeometry relative="1" as="geometry"/></mxCell>')
    body = "\n        ".join(cells)
    return (f'<mxfile host="app.diagrams.net" version="24.7.17" type="device">\n'
            f'  <diagram id="fig1-twins" name="Figure 1">\n'
            f'    <mxGraphModel dx="{W}" dy="{H}" grid="0" gridSize="5" guides="1" tooltips="1" connect="1" '
            f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" math="0" shadow="0">\n'
            f'      <root>\n        <mxCell id="0"/>\n        <mxCell id="1" parent="0"/>\n        {body}\n'
            f'      </root>\n    </mxGraphModel>\n  </diagram>\n</mxfile>\n')


def preview() -> None:
    fig, ax = plt.subplots(figsize=(FIG_W_IN, FIG_W_IN * H / W), dpi=300)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    fills = {
        "card": ("#FFFFFF", BORDER), "banner": (BLUE_FILL, BORDER),
        "rowblue": ("#F3F7FD", "#D6E0F5"), "roworange": ("#FDF5F0", "#F2DACD"),
        "chip": ("#FFFFFF", BORDER), "res": (None, None), "node": ("#FFFFFF", "#9AA3B2"),
        "green": (None, None), "red": (None, None),
        "classblue": (None, None), "classorange": (None, None),
        "label_o": (None, None), "label_t": (None, None),
    }
    colours = {"green": GREEN, "red": RED, "classblue": CLASS_BLUE, "classorange": CLASS_ORANGE,
               "label_o": BLUE, "label_t": ORANGE}
    for p in PRIMS:
        if p[0] == "text":
            _, _, x, y, w, h, txt, size, align = p
            ax.text(x + (w / 2 if align == "center" else 0), y, txt,
                    fontsize=size * PT_PER_PX, color=GREY, va="top",
                    ha="center" if align == "center" else "left", linespacing=1.3)
            continue
        _, _, x, y, w, h, txt, key = p
        fc, ec = fills[key]
        if fc is not None:
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=3",
                                        fc=fc, ec=ec, lw=0.8 if key.startswith("row") else 1.0))
        if not txt:
            continue
        colour = colours.get(key, INK)
        centred = key in ("banner", "chip", "res", "node", "green", "red", "classblue", "classorange")
        size = 9.5 if key not in ("chip", "res") else 8.5
        if key == "node":
            size = 10.5
        if key.startswith("label"):
            size = 10
        ax.text(x + w / 2 if centred else x + 5,
                y + h / 2 if key not in ("card",) else y + 4,
                txt, fontsize=size * PT_PER_PX, color=colour,
                va="center" if key != "card" else "top",
                ha="center" if centred else "left", linespacing=1.25,
                fontweight="bold" if key in ("node", "banner", "classblue", "classorange", "label_o", "label_t")
                else "normal")
    def boundary(rect, toward):
        x, y, w, h = rect[2], rect[3], rect[4], rect[5]
        cx, cy = x + w / 2, y + h / 2
        dx, dy = toward[0] - cx, toward[1] - cy
        if dx == 0 and dy == 0:
            return cx, cy
        tx = (w / 2) / abs(dx) if dx else float("inf")
        ty = (h / 2) / abs(dy) if dy else float("inf")
        t = min(tx, ty)
        return cx + dx * t, cy + dy * t
    for _, src, dst, dashed in EDGES:
        s, t = NODES[src], NODES[dst]
        sc = (s[2] + s[4] / 2, s[3] + s[5] / 2)
        tc = (t[2] + t[4] / 2, t[3] + t[5] / 2)
        ax.add_patch(FancyArrowPatch(boundary(s, tc), boundary(t, sc), arrowstyle="-|>",
                                     mutation_scale=5, lw=0.7, color=GREY,
                                     ls="--" if dashed else "-"))
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(OUT / "fig1_schematic.png", dpi=300, facecolor="white")
    fig.savefig(OUT / "fig1_schematic.pdf", facecolor="white")


if __name__ == "__main__":
    (OUT / "fig1_schematic.drawio").write_text(drawio(), encoding="utf-8")
    preview()
    print("wrote", OUT / "fig1_schematic.drawio")
    print("wrote", OUT / "fig1_schematic.png")
