"""Regenerate the one-page explanation from frozen counts and unselected strips."""
from io import BytesIO
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"
DRAWS = ROOT.parent/"tmp/gap/draws"
STRIPS = OUT/"position_examples.npz"
for font, file in [("Body", "DejaVuSans"), ("Bold", "DejaVuSans-Bold"),
                   ("Display", "DejaVuSerif-Bold")]:
    fm.registerFont(TTFont(font, str(Path(matplotlib.get_data_path())/"fonts/ttf"/(file+".ttf"))))
navy = "#162d43"
teal = "#006a65"
muted = "#455e70"
rust = "#a0411a"

pdf = Canvas(str(ROOT/"WHY_POSITION.pdf"), pagesize=(612, 792), invariant=1)
pdf.setTitle("Why one sampler drew a central dot and the other rarely did")
pdf.setAuthor("Gap-filling study")


def line(x, y, s, style="Body", size=10, color=navy):
    assert fm.stringWidth(s, style, size)+x <= 578, s
    pdf.setFillColor(HexColor(color))
    pdf.setFont(style, size)
    pdf.drawString(x, 792-y, s)


def para(y, s, size=10, color=navy, limit=538, spacing=14):
    text = ""
    for word in s.split():
        row = (text+" "+word).strip()
        if fm.stringWidth(row, "Body", size) > limit:
            line(37, y, text, size=size, color=color)
            y += spacing
            text = word
        else:
            text = row
    line(37, y, text, size=size, color=color)
    return y


def rule(y):
    pdf.setStrokeColor(HexColor("#b8c9cf"))
    pdf.setLineWidth(.65)
    pdf.line(37, 792-y, 575, 792-y)


def screenshot(images):
    strip = np.concatenate(images, axis=1)
    strip = np.repeat(np.repeat(strip, 10, 0), 10, 1)
    f = BytesIO()
    Image.fromarray(strip).save(f, format="PNG")
    f.seek(0)
    return ImageReader(f)


def keyframes():
    if (DRAWS/"bridge_position/c0_0.npz").exists() and (DRAWS/"pilot_position_0_2.npy").exists():
        a = np.load(DRAWS/"pilot_position_0_2.npy")[:8]
        b = np.load(DRAWS/"bridge_position/c0_0.npz")["img"][:8]
        x = np.clip((a+1)*127.5, 0, 255).astype("u1")
        y = b.mean(-1).astype("u1")
        if not STRIPS.exists():
            np.savez_compressed(STRIPS, pilot=x, source=y)
        else:
            np.testing.assert_array_equal(x, np.load(STRIPS)["pilot"])
            np.testing.assert_array_equal(y, np.load(STRIPS)["source"])
    return np.load(STRIPS)


def verify():
    b = pd.read_csv(OUT/"bridge.csv")
    for name, rates in [("position", [0, 108, 140, 170]), ("length", [5, 6, 3, 33])]:
        counts = b[b.experiment == "bridge_"+name]
        assert counts.middle.tolist() == rates
        assert counts.n.eq(200).all()
    q = pd.read_csv(OUT/"pilot_controls.csv")
    for seed, hits, empty in [(0, 0, 139), (1, 1, 12)]:
        pos = q[(q.arch == "pilot") & (q.task == "position") & (q.seed == seed)]
        guide = pos[pos["mode"] == "2"].iloc[0]
        assert guide.n == 160 and guide.middle == hits and guide.no_object == empty
    swaps = pd.read_csv(OUT/"swap_effects.csv")
    assert not swaps.qualified_gain.any()


def main():
    verify()
    line(37, 36, "DIFFUSION   /   POSITION TEST                                      02 JAN 2027     ·     1 / 1",
         "Bold", 9, teal)
    rule(47)
    line(37, 81, "Why did the dot reach the middle?", "Display", 24)
    y = para(105, "Both procedures trained on the same 6,000 images of dots on the left or right. "
                  "Counting one intact dot near the middle of a 16 × 16 frame, the pilot scored 0 of 160. "
                  "The scaled version of the authors’ method scored 418 of 600 (69.7%).",
             size=10.8, spacing=15)
    assert y < 144
    for k, (label, sub) in enumerate([("Pilot", "Internal weight 2"),
                                      ("Scaled DDPM", "Classifier 0, λ = 30")]):
        y = 157+k*46
        line(37, y+17, label, "Bold", 11)
        line(37, y+31, sub, "Body", 9, muted)
        pdf.drawImage(screenshot(keyframes()[["pilot", "source"][k]]), 186, 792-y-41, 328, 41)
        for j in range(1, 8):
            pdf.setStrokeColor(HexColor("#ffffff"))
            pdf.setLineWidth(1)
            pdf.line(186+41*j, 792-y, 186+41*j, 792-y-41)
    line(37, 261, "First eight draws in each original batch. Different noise histories. Equal display scale.",
         size=9, color=muted)
    rule(273)
    line(37, 296, "1    The pilot can swap the odds and still miss the center", "Bold", 12)
    y = para(316, "Write A and B for the clean images predicted under each label and U for the unconditional "
             "prediction. With exact conditional means and posterior left probability p, U = pA + (1−p)B. "
             "Weight 2 returns A + B − U = (1−p)A + pB. Both means are black in the two central columns. "
             "Their average cannot place a white dot there. The exact empirical sampler gave 160 endpoints.")
    y = para(y+20, "The fitted network also spread out the light. The detector saw no object in 139 of 160 "
             "draws. A second fit had only 12 such misses but just one middle. The pilot learned to draw "
             "dots and bars. Its first fit gave 160 valid unguided dots and 150 guided middle lengths.")
    assert y < 430
    line(37, 449, "2    A separate classifier can move the reverse step", "Bold", 12)
    y = para(469, "The released sampler adds a gradient favoring equal left and right scores. Its learned "
             "update can put light where the exact pilot estimate cannot. A tie can also occur for a blank or "
             "two dots. The three classifier fits yielded 54%, 70% and 85% strict middles with the same "
             "denoiser, versus 0 of 200 unguided. Giving it explicit x coordinates changed 69.7% to 70.5%.")
    assert y < 522
    line(37, 542, "3    Swapping components rules out a simple explanation", "Bold", 12)
    y = para(562, "Keeping the pilot’s internal rule in the DDPM gave 0 of 100. Switching from the pilot’s "
             "external guide to the paper’s at λ = 30 raised position from 26% to 79% on the pilot denoiser, and from 12% to 73% "
             "on the DDPM, over the first 100 noise histories. All four combinations failed the length control. "
             "The scaled DDPM made 42 of 600 bars of intermediate length. At λ = 3 no swap gained 20 percentage points "
             "with both controls passing. Strong guidance helped on dots, at a cost to bars.")
    y = para(y+20, "Exact shift symmetry also puts dots in the middle by chance. A cyclic model gave 44 "
             "of 160 with internal guidance and 42 without it. Its length control passed only after shifting "
             "the bars back. The released U-Net lacks exact shift symmetry.")
    assert y < 687
    rule(696)
    y = para(715, "Scope   Deschenaux et al. (ICML 2024, §5.5) report 78% ± 8.7% across ten classifiers at 64 × 64. "
             "Their geometry and detector differ. Our scaled comparison uses one fitted DDPM, three classifiers "
             "and 200 shared noise histories, with a whole-shape fit and 0.25 < z < 0.75.",
             size=9, color=muted, spacing=12)
    assert y < 748
    line(37, 764, "Original paper   ↗", "Bold", 9, teal)
    pdf.linkURL("https://arxiv.org/pdf/2405.19201v2", (37, 25, 134, 39))
    line(160, 764, "Data, definitions and limits   ↗", "Bold", 9, teal)
    pdf.linkURL("https://github.com/holybeastz420-ai/Grigoris-Research/blob/main/gap/WHY_POSITION.md",
                (160, 25, 336, 39))
    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    main()
