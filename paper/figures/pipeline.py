"""Figure: offline construction of the intent space and online decision by type.   python paper/figures/pipeline.py"""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = pathlib.Path(__file__).parent
INK, GREY, BLUE, ORANGE, GREEN = "#1f2933", "#6b7785", "#2f6db5", "#c9731d", "#2e8b57"
FILL = {BLUE: "#e8f0fa", ORANGE: "#fbeee0", GREEN: "#e6f4ec", GREY: "#f1f3f5"}

fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 62.5); ax.axis("off")
plt.rcParams["font.family"] = "DejaVu Sans"


def box(x, y, w, h, title, body="", c=GREY):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.1", fc=FILL[c], ec=c, lw=1.0))
    ax.text(x + w / 2, y + h - 2.0 if body else y + h / 2, title, ha="center", va="top" if body else "center", fontsize=7.4, color=INK, weight="bold")
    if body:
        ax.text(x + w / 2, y + h - 4.9, body, ha="center", va="top", fontsize=6.3, color=INK, linespacing=1.3)
    return (x, y, w, h)


def arrow(p, q, label="", c=GREY, at=None):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.0, shrinkA=1, shrinkB=1))
    if label:
        x, y = at or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.8)
        ax.text(x, y, label, ha="center", va="bottom", fontsize=6.0, color=c)


R, L, T, B = (lambda b: (b[0] + b[2], b[1] + b[3] / 2)), (lambda b: (b[0], b[1] + b[3] / 2)), (lambda b: (b[0] + b[2] / 2, b[1] + b[3])), (lambda b: (b[0] + b[2] / 2, b[1]))

# lanes
for y, h, name in ((31.5, 30, "Offline, once per database"), (1, 28.5, "Online, per question")):
    ax.add_patch(FancyBboxPatch((0.5, y), 99, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec="#c9d0d8", lw=0.8, ls=(0, (4, 3))))
    ax.text(2, y + h - 1.6, name, fontsize=7.6, color=GREY, weight="bold", va="top")

# offline
db = box(3, 39, 15, 10, "Database", "schema\nstored values")
rule = box(27, 45.5, 28, 11, "Rule groups", "from schema and data, no LLM\njoin path, what a condition covers,\neach or shared, how to calculate", BLUE)
word = box(27, 33, 28, 11, "Word groups", "proposed and rated by an LLM\none word fits several\ncolumns or tables", ORANGE)
space = box(65, 37.5, 32, 13, "Intent space", "exclusive groups\none group = one open decision\none reading = one SQL template")
arrow(R(db), L(rule)); arrow(R(db), L(word)); arrow(R(rule), (65, 46.5)); arrow(R(word), (65, 41.5))

# online
q = box(3, 11.5, 13, 8, "Question")
m = box(22, 8, 27, 15, "Reading model", "DeBERTa-v3-base, 184M\nfor every group:\nnot involved / stated / left open")
dec = box(57, 17.5, 16, 8, "Rule group", "left open?", BLUE)
llm = box(57, 4, 16, 9.5, "Word group", "involved?\nask a large model", ORANGE)
amb = box(82, 15, 15, 10.5, "Ambiguous", "open group\nreadings as SQL", GREEN)
clr = box(82, 3.5, 15, 7, "Clear")
arrow(R(q), L(m)); arrow((49, 18.5), L(dec)); arrow((49, 12), L(llm))
arrow(R(dec), (82, 21.5), "yes", BLUE)
arrow(R(llm), (82, 17.5), "it says open", ORANGE, at=(76.6, 14.3))
arrow((73, 6.5), L(clr), "otherwise", GREY, at=(77.5, 4.2))
arrow((81, 37.5), (35.5, 23), "groups of this database", GREY, at=(84.5, 33.2))

for ext in ("pdf", "png"):
    fig.savefig(OUT / f"pipeline.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
print("written", OUT / "pipeline.pdf")
