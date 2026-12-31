"""Render the one-page talk sheet. Optional dependency: reportlab 4.4.9."""
from csv import DictReader
from math import sqrt
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
DIRECTORY = ROOT.parent/"output"/"pdf"
REPO = "https://github.com/holybeastz420-ai/Grigoris-Research/blob/main/"
DIRECTORY.mkdir(parents=True, exist_ok=True)
W, H = letter

for name, filename in {
    "Body": "open-sans/OpenSans-Regular.ttf",
    "Bold": "open-sans/OpenSans-Bold.ttf",
    "Medium": "open-sans/OpenSans-Semibold.ttf",
    "Title": "dejavu/DejaVuSerif-Bold.ttf",
    "Math": "dejavu/DejaVuSerif.ttf",
    "Symbols": "dejavu/DejaVuSans.ttf",
}.items():
    pdfmetrics.registerFont(TTFont(name, "/usr/share/fonts/truetype/"+filename))

ink, sub, teal, rust = "#152E3C", "#445C65", "#006A62", "#A73F24"
line, pale, slate = "#C5D4D5", "#EAF5F1", "#607680"
c = Canvas(str(DIRECTORY/"whiteboard.pdf"), pagesize=letter, invariant=1, pageCompression=1)
c.setTitle("How weight sharing changes what product networks can learn exactly")
c.setAuthor("Independent study notes")
c.setSubject("Whiteboard explanation of paired inputs in bias-free ReLU products")


def text(x, top, s, font="Body", size=11, color=ink, align="left", end=574):
    width = pdfmetrics.stringWidth(s, font, size)
    x -= width * {"left": 0., "right": 1., "center": .5}[align]
    if x < 30 or x+width > end:
        raise ValueError(f"Text bounds {x:.1f} to {x+width:.1f} (max {end}): {s}")
    missing = [ch for ch in s if ord(ch) not in pdfmetrics.getFont(font).face.charWidths]
    if missing:
        raise ValueError(f"Missing glyphs {missing}: {font}")
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    c.drawString(x, H-top, s)
    return width


def rule(x0, y0, x1=572, y1=None, color=line, width=.7):
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(color))
    c.line(x0, H-y0, x1, H-(y0 if y1 is None else y1))


def section(top, n, title):
    text(40, top, n, "Bold", 12, teal)
    text(68, top, title, "Bold", 14)


def link(x, top, label, url):
    length = text(x, top, label, "Medium", 8.5, teal)
    rule(x, top+2, x+length, color=teal, width=.45)
    c.linkURL(url, (x, H-top-4, x+length, H-top+9), relative=0, thickness=0)


def paired_diagram():
    cx, cy, r = 500, 192, 42
    c.setStrokeColor(HexColor("#ABD1CB"))
    c.setLineWidth(.9)
    c.circle(cx, H-cy, r)
    for ax, ay in ((1., 0.), (0., 1.), (1/sqrt(2), 1/sqrt(2))):
        dx, dy = r*ax, r*ay
        rule(cx-dx, cy+dy, cx+dx, cy-dy, color=teal if ay*ax else slate, width=1.)
        for sign in (1, -1):
            c.setLineWidth(1.5)
            c.setStrokeColor(HexColor(teal))
            c.setFillColor(HexColor(teal if sign == 1 else "#FFFFFF"))
            c.circle(cx+sign*dx, H-cy+sign*dy, 3.45, stroke=1, fill=1)
    text(cx+10, cy-r-2, "e₂", "Math", 10)
    text(cx+r+8, cy+3, "e₁", "Math", 10)
    text(cx+36, cy-35, "u", "Math", 10, teal)
    text(cx-52, cy+39, "−u", "Math", 10, teal)


with (ROOT/"results/training/paired_gaps.csv").open() as handle:
    gap, = [r for r in DictReader(handle) if r["condition"] == "main" and
            r["d"] == "5" and r["width_I"] == "1024" and r["start"] == "ordinary"]


def number(key):
    val = float(gap[key])
    return f"{val:.3f}" if val >= .0005 else f"{val*1e9:.1f} × 10⁻⁹"


text(40, 32, "WHITEBOARD NOTES", "Bold", 9, teal)
text(572, 32, "PRODUCT NETWORKS     /     1 OF 1", "Medium", 8.5, sub, "right")
rule(40, 41, color=teal, width=1.35)
text(40, 71, "How weight sharing changes what", "Title", 22)
text(40, 98, "product networks can learn exactly", "Title", 22)
text(40, 119, "Two networks fit every example. What forces either one to be right between examples?",
     "Medium", 11.2, sub)
section(148, "01", "Draw three lines through the origin")
text(40, 171, "q(x₁, x₂) = ax₁² + 2bx₁x₂ + cx₂²", "Math", 14, teal)
text(40, 191, "The two axes give a and c. The diagonal u = (1, 1)/√2 gives", end=440)
text(40, 211, "b = q(u) − (a + c)/2.", "Math", 12.5)
text(40, 231, "So the three labels fix the quadratic. The opposite points", end=440)
text(40, 246, "repeat the labels. Why bother training on both signs?", end=440)
paired_diagram()
rule(40, 262)
section(285, "02", "Average the predictions at x and −x")
text(40, 305, "Each row uses r(t) = max(t, 0). Let s and t be linear projections of x, with no bias.")
text(40, 320, "The output f is a weighted sum of rows. Compute g(x) = [f(x) + f(−x)] / 2 one row at a time.")
text(48, 342, "PROJECTIONS", "Bold", 8.5, sub)
text(221, 342, "ONE ROW", "Bold", 8.5, sub)
text(381, 342, "AVERAGE ON BOTH SIGNS", "Bold", 8.5, sub)
rule(40, 348)
c.setFillColor(HexColor(pale))
c.rect(40, H-400, 532, 26, stroke=0, fill=1)
for top, name, col, row, mean in (
    (366, "Independent", rust, "r(s) r(t)", "(st + |s| |t|) / 4"),
    (392, "Shared", teal, "r(s)²", "s² / 2"),
):
    text(48, top, name, "Bold", 11, col)
    text(221, top, row, "Math", 12)
    text(381, top, mean, "Math", 12)
text(40, 422, "The key identity is r(s)² + r(−s)² = s². The shared average is always a quadratic.", "Math", 11.4)
text(40, 440, "If f fits both signs on each line, g matches all three labels. Step 1 forces g to equal q everywhere.")
text(40, 455, "For independent rows, the absolute values can leave a corner in g.")
rule(40, 470)
section(493, "03", "Explain why one prediction can still miss")
text(40, 513, "The odd error f(x) − g(x) = [f(x) − f(−x)] / 2 flips sign when x flips.", "Math", 11.4)
text(40, 531, "A kernel fit adds curves centered on the examples. From zero, paired labels give a symmetric fit.")
text(40, 546, "Shared curves then give a quadratic. Independent curves have slope jumps that cannot cancel.")
text(40, 561, "An actual network can keep odd error from its random start, even when g is exact.")
rule(40, 576)
section(599, "04", "Show the test on unseen directions")
text(40, 619, "5 dimensions   /   25 paired lines   /   1,024 rows   /   5 seeds   /   ordinary random start",
     "Medium", 10.4, sub)
text(40, 643, "Mean test RMSE", "Bold", 10.5)
text(359, 643, "Independent", "Bold", 10.5, rust, "right")
text(539, 643, "Shared", "Bold", 10.5, teal, "right")
rule(40, 649)
for top, label, key in ((668, "One prediction", "raw"), (687, "Average of both signs", "even")):
    text(40, top, label, "Medium", 11)
    text(359, top, number(key+"_a"), "Symbols", 11.2, ink, "right")
    text(539, top, number(key+"_b"), "Symbols", 11.2, ink, "right")
text(40, 709, f"Single-pass gap {number('raw_gap')} in favor of sharing. Paired 95% t interval "
     f"[{number('raw_gap_lo')}, {number('raw_gap_hi')}].", "Medium", 10.6)
text(40, 729, "There is a cost. When the target was x₁⁴, the shared network could not fit the training labels.",
     "Symbols", 10.05)
rule(40, 744)
link(40, 762, "Proofs", REPO+"phase2/01-weight-sharing.md")
link(90, 762, "Training results", REPO+"phase2/04-training-results.md")
link(190, 762, "Wu et al. · Fig. 2", "https://arxiv.org/abs/2209.07736v2")
link(282, 762, "Liu et al. · p. 2", "https://arxiv.org/abs/2611.00656v1")
text(572, 762, "31 DECEMBER 2026", "Medium", 8., sub, "right")
c.showPage()
c.save()
