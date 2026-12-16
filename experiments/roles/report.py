"""Build the report with native text, tables and the vector figures."""

from pathlib import Path
from io import BytesIO
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from matplotlib import get_data_path
import pandas as pd
from analyse import OUT, TAB, names, HERE

DEST = HERE.parents[1] / "output/pdf/Attention-and-Roles"
DEST.mkdir(parents=True, exist_ok=True)
F = OUT / "figures"
WIDTH, HEIGHT = 612, 814
X = 40
W = WIDTH - 2 * X
for typ, name in [
    ("D", "DejaVuSans"),
    ("B", "DejaVuSans-Bold"),
    ("S", "DejaVuSerif"),
    ("SB", "DejaVuSerif-Bold"),
]:
    pdfmetrics.registerFont(
        TTFont(typ, str(Path(get_data_path()) / "fonts/ttf" / (name + ".ttf")))
    )
pdfmetrics.registerFontFamily("D", normal="D", bold="B")
pdfmetrics.registerFontFamily("S", normal="S", bold="SB")
ink = "#15283D"
dim = "#405268"
violet = "#6226B9"
teal = "#007367"
pale = "#F4F1FB"
line = "#D8DFE8"
buf = BytesIO()
c = canvas.Canvas(buf, pagesize=(WIDTH, HEIGHT))
pages = []
chartlist = []


def label(a, b, s, sz=9, face="D", color=ink, align="left"):
    c.setFillColor(HexColor(color))
    c.setFont(face, sz)
    if align == "right":
        c.drawRightString(a, b, s)
    elif align == "center":
        c.drawCentredString(a, b, s)
    else:
        c.drawString(a, b, s)


def rule(y):
    c.setLineWidth(0.55)
    c.setStrokeColor(HexColor(line))
    c.line(X, y, X + W, y)


def start(title, section):
    global y
    if pages:
        print(len(pages), "bottom", round(y))
        assert y >= 36
        c.showPage()
    pages.append(title)
    chartlist.append([])
    label(X, 780, "PREFIX LENS     /     RESEARCH NOTE", 8, "B", violet)
    label(WIDTH - X, 780, section.upper(), 8, "B", dim, "right")
    rule(768)
    rule(39)
    label(
        X,
        21,
        "ATTENTION AND IMPLICIT ROLES      /      EXPLORATORY STUDY",
        7.6,
        "B",
        dim,
    )
    label(WIDTH - X, 20, str(len(pages)).zfill(2), 9, "B", violet, "right")
    size = min(22, 22 * W / pdfmetrics.stringWidth(title, "SB", 22))
    label(X, 730, title, size, "SB")
    y = 709


def text(s, size=10.1, gap=11, lead=1.46, face="D", color=ink):
    global y
    p = Paragraph(
        s,
        ParagraphStyle(
            name="p",
            fontName=face,
            textColor=HexColor(color),
            fontSize=size,
            leading=size * lead,
            splitLongWords=False,
        ),
    )
    _, h = p.wrap(W, HEIGHT)
    p.drawOn(c, X, y - h)
    y -= h + gap


def h(s):
    global y
    label(X, y - 12, s, 12, "B", violet)
    y -= 21


def fig(name, gap=14, width=W):
    global y
    im = PdfReader(F / (name + ".pdf")).pages[0]
    m = im.mediabox
    scale = width / float(m.width)
    ht = float(m.height) * scale
    y -= ht
    chartlist[-1].append((im, scale, X + (W - width) / 2, y))
    y -= gap


def table(headers, rows, ratios, emphasis=(), rowheight=20, fontsize=9):
    global y
    assert abs(sum(ratios) - 1) < 1e-6
    for r, parts in enumerate([headers] + rows):
        color = (
            ink
            if r == 0
            else pale
            if r - 1 in emphasis
            else "#F3F6F9"
            if r % 2 == 0
            else "#FFFFFF"
        )
        c.setFillColor(HexColor(color))
        c.rect(X, y - rowheight, W, rowheight, fill=1, stroke=0)
        x = X
        for k, (val, p) in enumerate(zip(parts, ratios, strict=True)):
            face = "B" if r == 0 or r - 1 in emphasis else "D"
            col = "#FFFFFF" if r == 0 else violet if r - 1 in emphasis else ink
            sz = min(fontsize, (W * p - 12) / pdfmetrics.stringWidth(str(val), face, 1))
            assert sz > 7.1, (val, sz)
            label(
                x + 7 if k == 0 else x + p * W - 7,
                y - rowheight * 0.5 - sz * 0.34,
                str(val),
                sz,
                face,
                col,
                "left" if k == 0 else "right",
            )
            x += p * W
        y -= rowheight
    rule(y)
    y -= 14


def comp(m, g, k, met="single"):
    return float(
        pd.read_csv(TAB / f"{m}-{g}-compare.csv")
        .set_index(["method", "metric"])
        .loc[(k, met), "value"]
    )


def fmt(z):
    return f"{z:.1f}%"


def series(g, k, met="single"):
    return [fmt(comp(m, g, k, met)) for m in names]


def bond(m, g, key, lens="prefix"):
    return bd.loc[(m, g, lens, key)]


def lineitem(m, g, key):
    z = bond(m, g, key)
    return f"{z.value:+.1f} [{z.lo:+.1f}, {z.hi:+.1f}]"


def mkrow(group, key):
    return [fmt(bond(m, group, key).value) for m in names]


bd = pd.read_csv(TAB / "binding.csv").set_index(["model", "group", "lens", "condition"])
check = pd.read_csv(TAB / "checks.csv")
strict = (
    pd.read_csv(TAB / "same-head.csv")
    .query('form=="all"')
    .set_index(["model", "group", "stage"])
)
col = ["Diagnostic", "OLMo 3 7B", "Qwen3.6 27B", "Gemma 4 31B"]
widths = [0.405, 0.189, 0.195, 0.211]
start("Which country did what?", "Question and finding")
text(
    "Two delegations come from São Paulo and Guadalajara. The first hosts the second. An observer can identify <b>Brazil</b> and <b>Mexico</b> without seeing either name. Can we also tell which country hosted the other from the model’s attention?",
    11.2,
    14,
    1.44,
    "S",
)
fig("00-qwen-example", 17)
h("A change in the question redirects attention")
text(
    "In the first row, asking for the host sends 92.5% of this Qwen head’s attention to São Paulo. Reverse the event while keeping the cities in place and Guadalajara’s share rises from 1.7% to 91.7%. Ask about the guests instead and the preference reverses again."
)
text(
    "At the period, this same head points more strongly to the future host or funder in just <b>220 of 528</b> events. Its strong performance after a question is evidence that it retrieves the requested participant. It does not show that this head already selected the participant before the question.",
    9.6,
    13,
)
h("What survives a harder test?")
text(
    "Before any question, the attention readout can often identify the acting delegation from the event alone. A simple text classifier solves that first test perfectly. We therefore hold the subject fixed and replace <b>lent to</b> with <b>borrowed from</b>, or <b>sent to</b> with <b>received from</b>."
)
text(
    "On this harder test, Qwen’s attention identifies the source city on <b>70.3%</b> of events. Requiring a separate match between countries and cities reduces accuracy to <b>59.3%</b>. Contrasting two explicit questions identifies the source city on <b>100%</b>. These are three different tasks.",
    10.2,
)
text(
    "<b>Scope.</b> These synthetic, two-option diagnostics measure how a model routes evidence. They do not establish that it has already formed a complete unspoken sentence.",
    9.3,
    6,
    1.46,
    "D",
    dim,
)

start("Finding a concept and assigning its role", "Controlled readouts")
text(
    "We use 224 development events and 528 held-out events per test. Before either question, we read the final period. The attention probe sees city spans. The vocabulary probes see the country scores aligned to those same spans. The shaded row uses two additional forward passes.",
    9.7,
    10,
)
fig("01-role-accuracy", 12)
fig("06-concepts", 10)
text(
    "On Gemma, Prefix Lens recovers both countries in at least one top-ten list each on <b>501 of 528</b> events. Its country-score classifier identifies the actor on <b>58.9%</b>. Recovering both names leaves the relationship between them unresolved on many examples.",
    9.6,
    6,
)

start("When the subject stays the same", "Reversal test")
text(
    "“The first lent a laptop to the second.” The source is the first delegation. “The first borrowed a laptop from the second.” Now it is the second. Cities, subject and question stay fixed. Each of the 264 matched reversals contributes two events.",
    10.3,
    11,
    1.44,
    "S",
)
fig("07-reversal", 15)
h("One head, one list, or a fitted combination?")
text(
    "Rows one to three use one head or list, selected and oriented by its development effect. Rows four and five fit a linear readout with as many relative-attention features as lens lists. The first uses the original Prefix heads. The second reselects heads for this task.",
    9.6,
    9,
)
methods = [
    ("One J++ list", "JPP single"),
    ("One Prefix list", "Prefix single"),
    ("One raw attention head", "Raw single"),
    ("Frozen Prefix heads", "SelectedRelative"),
    ("Role-selected heads", "BestRelative"),
    ("Two questions, one head", "Question single"),
    ("Two questions, final country logits", "Model"),
]
table(
    col,
    [[n] + series("transfer", key) for n, key in methods],
    widths,
    emphasis=(4,),
    rowheight=20,
)
text(
    "<b>Check the verb direction.</b> On Qwen the selected combination is right on 94.7% of direct statements and 45.8% of inverse statements. Its 70.3% average conceals a strong preference for the grammatical subject. In the table, final logits compare the country-score differences across two questions with the correct country–city mapping available.",
    9.7,
    5,
)

start("Can we recover the country itself?", "Country assignment")
text(
    "Give the probe two options in alphabetical order, for example Brazil and Mexico. Withhold the link from each country to its city. Fit a classifier on the Prefix score differences to predict whether the first option matches the first city. Separately predict which city supplied the item. Multiplying these two signed scores selects the country.",
    10,
    10,
)
fig("11-country-binding", 12)
h("What does the attention step add?")
text(
    "Each cell shows the change in percentage points with a paired 95% interval. The direct baseline predicts the source country in one step. The two-step score baseline uses the same alignment step and predicts the role from each list’s mean and absolute gap between the two country scores.",
    9.5,
    9,
)
rows = []
for m in names:
    rows.append(
        [
            names[m],
            lineitem(m, "transfer", "joint minus direct"),
            lineitem(m, "transfer", "joint minus two stage logits"),
            lineitem(m, "transfer", "joint strict minus direct strict"),
        ]
    )
table(
    ["Model", "vs. direct", "vs. two-step scores", "Strict vs. direct"],
    rows,
    [0.19, 0.258, 0.284, 0.268],
    rowheight=23,
    fontsize=8.65,
)
text(
    "<b>How to read strict accuracy.</b> A pair counts only if both source countries are right. A wrong identity and a wrong role can cancel in the product. On Qwen, both intermediate decisions are correct on 45.8% of individual events. The final choice is correct on 59.3%.",
    9.6,
    9,
)
text(
    "This additional test is exploratory. City boundaries and two possible country names are supplied. The names never appear in the input. Predicting the link and the role requires development labels.",
    9.35,
    4,
    1.4,
    "D",
    dim,
)

start("A correct shift can miss the answer", "Paired scores")
text(
    "Take two versions of one event. In one the first delegation is the source, in the other it is the recipient. The probe sees one event at a time. After scoring, we compare the two outputs. A positive score favors the first city and a negative score favors the second.",
    9.9,
    11,
)
fig("12-verb-reversals", 14)
h("Read the Qwen row from left to right")
text(
    "The J++ country-score probe moves in the expected direction on 160 of 264 reversals. The Prefix probe does so on 187. The relative-attention probe does so on <b>all 264</b>, yet only <b>107</b> fall in the correct quadrant. The other 157 move toward the right source while still selecting the same city for both versions.",
    9.9,
    10,
)
text(
    "On these templates, a paired comparison can detect a change in role even when a single event leaves the role uncertain. This is a comparison with the two city spans annotated. The experiment on page 4 additionally requires identifying the right country.",
    9.5,
    4,
    1.44,
    "D",
    dim,
)

start("Does the effect require particular heads?", "Depth and randomization")
fig("09-depth", 14)
fig("10-random-heads", 15)
text(
    "<b>Depth is an important control.</b> In the active/passive task, the median layer-matched Qwen set reaches 95.6%, compared with 91.1% for the development-selected heads. On the opposite-verb task those numbers are 68.5% and 70.3%. There is little evidence here that the exact chosen set is uniquely responsible.",
    9.9,
    9,
)
text(
    "The cutoffs restrict the layers available to the probe. They do not require the model to generate an answer at that depth. Random draws show sensitivity to head choice, separate from uncertainty over test events.",
    9.5,
    6,
    1.44,
    "D",
    dim,
)

start("Where do role preferences appear?", "Qwen and Gemma")
fig("02-map-qwen", 16)
fig("02-map-gemma", 15)
text(
    "A head that always follows the grammatical subject changes color when the sentence switches from active to passive. A head that follows the actor should keep its sign. The outlined heads were chosen using the development events. Each model uses its own scale. Qwen’s grid contains its 16 conventional attention layers.",
    9.8,
    4,
)

start("What is each head attending to?", "OLMo")
fig("02-map-olmo", 15)
fig("03-olmo-example", 17)
text(
    "At the period, OLMo’s most responsive single event head has 47.5% actor accuracy on the first test. Combining relative city attention across 31 role-selected heads reaches 77.3%. The map shows how the question changes the distribution over the same event.",
    10,
    9,
)
text(
    "<b>Magnitude and meaning.</b> The top maps show how much attention shifts on average. The bottom plot shows the actual fraction of attention assigned to each text span for one example. A large shift can coexist with a persistent preference for one position.",
    9.55,
    4,
    1.46,
    "D",
    dim,
)

start("Does rerouting attention change answers?", "OLMo intervention")
text(
    "The original event says the first delegation lent the laptop. The donor says it borrowed the laptop. In eight heads we replace the fraction of city attention sent to the first city with the donor’s fraction. All non-city weights, total city weight and the mix of tokens within each city stay fixed at that edit. The recipient keeps its own value vectors.",
    10.05,
    12,
)
fig("08-olmo-causality", 16)
text(
    "We ranked heads on the separate development pairs by how strongly their city preference switched with the question and the correct role. Control sets used total city attention, the event-period effect, the first eight frozen Prefix heads, or random alternatives within the same layers.",
    9.35,
    11,
    1.43,
    "D",
    dim,
)
h("A measurable effect on the answer margin")
text(
    "Over all 1,056 questions, the eight role heads move the country logit gap <b>+0.354</b> toward the donor (95% interval 0.315 to 0.396). A layer-matched random set moves it −0.001. Editing the same role heads at the event period yields +0.001. Editing only the highest-ranked head moves the gap −0.060.",
    9.95,
    11,
)
h("A weaker effect on complete role reversal")
text(
    "The eight heads flip 42 of 706 initially correct two-country preferences. Requiring a gap greater than 0.25 on both sides leaves 11 flips in 673 eligible questions. Among 186 events where both original preferences were correct, the role heads reverse both in <b>zero</b> events. The first eight Prefix heads do so once.",
    9.95,
    11,
)
text(
    "The self-donor control produces zero flips. Its largest absolute change in the country gap is 0.125, consistent with finite precision and batching sensitivity. All comparisons use the clean arm in the same batch. Only one layer-matched control set was run in this intervention. These are relative preferences, without a full-vocabulary top-one requirement.",
    9.45,
    4,
    1.44,
    "D",
    dim,
)

start("Does high attention imply a causal role?", "Earlier control experiments")
text(
    "These archived interventions use different prompts, edits and success criteria. They provide context for the OLMo experiment on the preceding page. Their counts stay separate.",
    9.9,
    11,
)
fig("04-city-transfer", 16)
fig("05-event-swap", 15)
text(
    "In the earlier role swap, editing the order words can change both answers. Replacing the outputs of the original concept-recovery heads yields no joint reversals in these cohorts. The small OLMo denominator limits conclusions. These results motivated testing where and when a head reads the cities.",
    9.9,
    4,
)
text(
    "In the city pilot, mean attention to the city and change in the language logit gap have a rank correlation of only 0.024 across the 1,024 heads. The pilot has five held-out pairs. Testing the same effect in other relation families would be necessary for a general claim.",
    9.4,
    4,
    1.42,
    "D",
    dim,
)
start("Do the gains survive stronger controls?", "Sensitivity analysis")
h("Hold concept recovery fixed")
text(
    "Restrict test A to events where the original Prefix Lens puts both countries in its top ten, possibly on different lists. Both classifiers see the same subset. We fit them on the full development set, without filtering by success. This descriptive subset favors items where country recovery is easy.",
    9.9,
    11,
)
subset = (
    pd.read_csv(TAB / "subset.csv")
    .query('group=="main" and subset=="both countries"')
    .set_index(["model", "method"])
)
table(
    ["Model", "Events", "Prefix scores", "City attention", "Text trigrams"],
    [
        [names[m], str(int(subset.loc[(m, "Prefix"), "n"])) + "/528"]
        + [fmt(subset.loc[(m, a), "pct"]) for a in ["Prefix", "relative", "Trigram"]]
        for m in names
    ],
    [0.23, 0.14, 0.21, 0.21, 0.21],
    rowheight=19,
)
h("Keep more information from the vocabulary lists")
text(
    "In the next table the pooled control uses the individual logits for both countries from every J++ and Prefix list. It has four times as many inputs as relative attention. The magnitude control uses each selected head’s combined attention on the two cities, discarding its direction.",
    9.9,
    11,
)
robust = pd.read_csv(TAB / "robustness.csv").set_index(["model", "group", "method"])
rows = []
for g, title in [("main", "A"), ("transfer", "B")]:
    for key, method in [
        ("both methods and countries", "All four country scores per index"),
        ("total mass only", "Total city mass"),
        ("raw selected", "City mass difference"),
        ("relative", "Relative city attention"),
    ]:
        rows.append(
            [title + "    " + method]
            + [fmt(robust.loc[(m, g, key), "value"]) for m in names]
        )
table(
    ["Diagnostic"] + col[1:], rows, widths, emphasis=(3, 7), rowheight=18, fontsize=8.7
)
h("Compare one head with one list before the question")
text(
    "The main analysis plan chose a single head or list on the development pairs. Test A pools both voices. Test B uses opposite verbs with the same subject. In all rows, we orient the sign on development events only.",
    9.7,
    10,
)
rows = [
    [tag + "    " + name] + series(g, k)
    for g, tag in [("main", "A"), ("transfer", "B")]
    for name, k in [
        ("One J++ list", "JPP single"),
        ("One Prefix list", "Prefix single"),
        ("One raw head", "Raw single"),
    ]
]
table(col, rows, widths, emphasis=(2, 5), rowheight=16)
text(
    "These results concern the two named candidate logits. Other vocabulary features, multilayer nonlinear probes or additional supervision could yield stronger predictions.",
    9.45,
    6,
    1.39,
    "D",
    dim,
)

start("How the tests were run", "Methods and limitations")
h("Stimuli and separation")
text(
    "We crossed 28 development country pairs with both city orders, both role assignments and active or passive voice. Development uses help and teach. Test A uses 66 pairs drawn from 12 different countries, with one of fund and host assigned to each pair. Test B reuses the same country pairs with grant or loan events and their converse verbs. Each test has 528 unique events. No prompts are dropped for the readout comparisons.",
    9.7,
    11,
)
h("What the probes can see")
text(
    "The text models see plain continuations with their tokenizers’ special tokens. One pass ends at the event period. Two separate passes append source and recipient prompts ending in “is”. We sum final-query softmax attention over each city span, including every subtoken. No target country token is present. The heads receive no answer options in the forward pass.",
    9.7,
    9,
)
text(
    "For city masses a and b, raw preference is a − b. Relative preference is (a − b)/(a + b), with a denominator floor of 10⁻²⁰. A head with little absolute mass can have a large relative preference. Each heatmap cell is half the change in raw preference when the actor switches. For a question contrast we first take half the difference of the two separate question preferences.",
    9.7,
    10,
)
h("Development choices and comparisons")
text(
    "The primary test fixes the one head or vocabulary list with the largest absolute mean role effect on development, and fixes its sign there. The multifeature analysis ranks relative-attention heads the same way. All fitted readouts standardize inputs using development statistics and minimize mean squared error plus the sum of squared coefficients. The two-country test on page 4 augments the training data with the two candidate orders. Swapping options exactly negates each country decision score.",
    9.7,
    9,
)
text(
    "J++ uses all fitted layers. The frozen Prefix Lens combines a mapped current state with one head’s mapped prefix contribution through Residual Binding. The probes compare the best accepted single-token logit for each country. Both use the same vocabulary mask for ranks. Tied decisions count as misses. Equal feature counts do not equalize the information available or the search over heads.",
    9.7,
    10,
)
table(
    ["Model", "Heads examined", "Features", "Min. cosine"],
    [
        [
            names[m],
            str(int(check[check.model == m].heads.iloc[0])),
            str(int(check[check.model == m].features.iloc[0])),
            f"{check[check.model == m].lowest_output_cosine.min():.6f}",
        ]
        for m in names
    ],
    [0.33, 0.27, 0.17, 0.23],
    rowheight=18,
)
text(
    "Minimum cosine compares the reconstructed attention projection with the native one. We checked 11,520 forward inputs across the three models, plus 9,504 OLMo intervention rows including controls. The models were OLMo 3 7B Instruct, Qwen3.6 27B and the text decoder of Gemma 4 31B. Runs used Tesla V100 GPUs with FP32 computation for unsupported BF16 operations.",
    9.25,
    11,
    1.4,
    "D",
    dim,
)
h("What would strengthen the claim?")
text(
    "Intervals resample 66 unordered pairs 10,000 times, keeping all variants together. Pairs share countries and there are few templates. The intervals describe this test set. The harder test, multifeature analyses and interventions are exploratory. A decisive replication should freeze the probes, hold out entire relation families and domains, balance the lexical cues, and test whether both country preferences can be changed together.",
    9.7,
    5,
)
print(len(pages), "bottom", round(y))
assert y >= 36
c.save()
doc = PdfReader(buf)
out = PdfWriter()
for k, page in enumerate(doc.pages):
    page = out.add_page(page)
    for art, scale, x, y in chartlist[k]:
        page.merge_transformed_page(art, Transformation().scale(scale).translate(x, y))
    out.add_outline_item(title=pages[k], page_number=k)
out.add_metadata(
    {
        "/Title": "Which country did what? Attention and implicit roles",
        "/Subject": "A controlled study of attention, role assignment and counterfactual interventions",
    }
)
out.write(DEST / "Role-Attention.pdf")
