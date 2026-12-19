"""Build the NorCal wind primer PDF."""
import re, sys, os
from fontTools.ttLib import TTFont as FTFont
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, PageBreak,
                                Table, TableStyle, Image, KeepTogether, Preformatted, CondPageBreak)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.lib.fonts import addMapping

OUT = sys.argv[1]
FIG = sys.argv[2]
SUP = "/System/Library/Fonts/Supplemental/"

# ----------------------------------------------------------------- fonts ---
pdfmetrics.registerFont(TTFont("Body", SUP + "Charter.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("Body-B", SUP + "Charter.ttc", subfontIndex=3))
pdfmetrics.registerFont(TTFont("Body-I", SUP + "Charter.ttc", subfontIndex=1))
pdfmetrics.registerFont(TTFont("Body-BI", SUP + "Charter.ttc", subfontIndex=2))
addMapping("Body", 0, 0, "Body"); addMapping("Body", 1, 0, "Body-B")
addMapping("Body", 0, 1, "Body-I"); addMapping("Body", 1, 1, "Body-BI")
pdfmetrics.registerFont(TTFont("Sans", SUP + "Arial.ttf"))
pdfmetrics.registerFont(TTFont("Sans-B", SUP + "Arial Bold.ttf"))
pdfmetrics.registerFont(TTFont("Sans-I", SUP + "Arial Italic.ttf"))
addMapping("Sans", 0, 0, "Sans"); addMapping("Sans", 1, 0, "Sans-B"); addMapping("Sans", 0, 1, "Sans-I"); addMapping("Sans", 1, 1, "Sans-B")
pdfmetrics.registerFont(TTFont("Mono", SUP + "Courier New.ttf"))
pdfmetrics.registerFont(TTFont("Mono-B", SUP + "Courier New Bold.ttf"))
addMapping("Mono", 0, 0, "Mono"); addMapping("Mono", 1, 0, "Mono-B"); addMapping("Mono", 0, 1, "Mono"); addMapping("Mono", 1, 1, "Mono-B")
pdfmetrics.registerFont(TTFont("Sym", SUP + "Arial Unicode.ttf"))

CMAPS = {name: set(FTFont(path, fontNumber=0).getBestCmap().keys()) for name, path in {
    "Body": SUP + "Charter.ttc", "Sans": SUP + "Arial.ttf", "Mono": SUP + "Courier New.ttf"}.items()}
SYM = set(FTFont(SUP + "Arial Unicode.ttf").getBestCmap().keys())
MISSING = set()


def fallback(markup, base):
    """Wrap any character the base font lacks in the symbol font, outside tags."""
    out, intag = [], False
    for ch in markup:
        if ch == "<": intag = True
        if not intag and ord(ch) > 127 and ord(ch) not in CMAPS[base]:
            if ord(ch) in SYM:
                out.append(f'<font name="Sym">{ch}</font>')
            else:
                MISSING.add(ch); out.append("?")
        else:
            out.append(ch)
        if ch == ">": intag = False
    return "".join(out)


# ---------------------------------------------------------------- styles ---
INK, INK2, ACC, RULE, SOFT = "#191919", "#555555", "#257de0", "#d9d9d9", "#f3f7fc"
st = {
    "body": ParagraphStyle("body", fontName="Body", fontSize=10.2, leading=14.6, textColor=INK, spaceAfter=7),
    "h1": ParagraphStyle("h1", fontName="Sans-B", fontSize=20, leading=24, textColor=INK, spaceBefore=4, spaceAfter=12),
    "part": ParagraphStyle("part", fontName="Sans-B", fontSize=11, leading=14, textColor=ACC, spaceAfter=2),
    "h2": ParagraphStyle("h2", fontName="Sans-B", fontSize=13, leading=16.5, textColor=INK, spaceBefore=12, spaceAfter=5),
    "h3": ParagraphStyle("h3", fontName="Sans-B", fontSize=10.5, leading=13.5, textColor=INK2, spaceBefore=8, spaceAfter=3),
    "bullet": ParagraphStyle("bullet", fontName="Body", fontSize=10.2, leading=14.2, textColor=INK, leftIndent=14, bulletIndent=3, spaceAfter=3),
    "key": ParagraphStyle("key", fontName="Body", fontSize=10, leading=14, textColor=INK),
    "keyh": ParagraphStyle("keyh", fontName="Sans-B", fontSize=8.5, leading=11, textColor=ACC, spaceAfter=2),
    "cap": ParagraphStyle("cap", fontName="Sans-I", fontSize=8.3, leading=11, textColor=INK2, spaceBefore=3, spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="Sans", fontSize=8.3, leading=10.6, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="Sans-B", fontSize=8.3, leading=10.6, textColor=INK),
    "eq": ParagraphStyle("eq", fontName="Body", fontSize=10.5, leading=15, alignment=TA_CENTER, textColor=INK, spaceBefore=3, spaceAfter=9),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8.2, leading=10.4, textColor=INK, leftIndent=8, backColor="#f5f5f5", borderPadding=6, spaceBefore=4, spaceAfter=10),
    "ref": ParagraphStyle("ref", fontName="Body", fontSize=9, leading=12.4, textColor=INK, leftIndent=14, firstLineIndent=-14, spaceAfter=4),
    "toc1": ParagraphStyle("toc1", fontName="Sans-B", fontSize=10, leading=14, leftIndent=0),
    "toc2": ParagraphStyle("toc2", fontName="Sans", fontSize=9, leading=12, leftIndent=16, textColor=INK2),
}
BASEFONT = {"body": "Body", "bullet": "Body", "key": "Body", "eq": "Body", "ref": "Body",
            "h1": "Sans", "h2": "Sans", "h3": "Sans", "part": "Sans", "cap": "Sans", "cell": "Sans", "cellh": "Sans",
            "code": "Mono", "keyh": "Sans"}

story = []


def para(text, style="body"):
    return Paragraph(fallback(text, BASEFONT[style]), st[style])


class Heading(Paragraph):
    def __init__(self, text, style, level):
        super().__init__(fallback(text, "Sans"), st[style])
        self.toc_level, self.plain = level, re.sub("<[^>]+>", "", text)
        Heading.count = getattr(Heading, "count", 0) + 1
        self.key = f"h{Heading.count}"


def PART(name):
    story.append(PageBreak())
    story.append(Spacer(1, 2.2 * inch))
    story.append(para(name.split(":")[0].upper(), "part"))
    h = Heading(name.split(":", 1)[1].strip(), "h1", 0)
    story.append(h)


def H1(t):
    story.append(CondPageBreak(3.5 * inch)); story.append(Spacer(1, 10)); story.append(Heading(t, "h1", 1))


def H2(t):
    story.append(CondPageBreak(1.2 * inch)); story.append(Heading(t, "h2", 2))


def H3(t):
    story.append(CondPageBreak(0.8 * inch)); story.append(para(t, "h3"))


def P(t):
    story.append(para(t))


def B(items):
    for it in items:
        story.append(Paragraph(fallback(it, "Body"), st["bullet"], bulletText="•"))
    story.append(Spacer(1, 4))


def EQ(t):
    story.append(para(t.replace("  ", "&nbsp;&nbsp;"), "eq"))


def CODE(t):
    story.append(Preformatted(t, st["code"]))


def KEY(t, head="Key idea"):
    tb = Table([[[para(head.upper(), "keyh"), para(t, "key")]]], colWidths=[6.3 * inch])
    tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(SOFT)),
                            ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(ACC)),
                            ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                            ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story.append(Spacer(1, 3)); story.append(tb); story.append(Spacer(1, 9))


def T(header, rows, widths):
    data = [[para(h, "cellh") for h in header]] + [[para(str(c), "cell") for c in r] for r in rows]
    tb = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    tb.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 1, colors.HexColor(INK2)),
                            ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor(RULE)),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                            ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]))
    story.append(Spacer(1, 2)); story.append(tb); story.append(Spacer(1, 10))


def FIGURE(name, caption, width=6.0):
    from PIL import Image as PI
    path = os.path.join(FIG, name)
    w, h = PI.open(path).size
    img = Image(path, width=width * inch, height=width * inch * h / w)
    story.append(KeepTogether([Spacer(1, 4), img, para(caption, "cap")]))


# ------------------------------------------------------------ doc + TOC ---
class Doc(BaseDocTemplate):
    def __init__(self, fn):
        super().__init__(fn, pagesize=letter, leftMargin=1.05 * inch, rightMargin=1.05 * inch,
                         topMargin=0.9 * inch, bottomMargin=0.85 * inch,
                         title="NorCal Wind Forecasting with AI Weather Models: A Primer",
                         author="Prepared for John Ou", subject="Project primer")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("p", [frame], onPage=self.decorate)])
        self.n = 0

    def decorate(self, canv, doc):
        if doc.page == 1:
            return
        canv.saveState()
        canv.setFont("Sans", 7.5); canv.setFillColor(colors.HexColor(INK2))
        canv.drawString(self.leftMargin, 0.5 * inch, "NorCal Wind Forecasting with AI Weather Models — Primer")
        canv.drawRightString(letter[0] - self.rightMargin, 0.5 * inch, str(doc.page))
        canv.restoreState()

    def afterFlowable(self, f):
        if isinstance(f, Heading):
            key = f.key
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(f.plain, key, level=max(0, f.toc_level), closed=f.toc_level == 0)
            if f.toc_level <= 1:
                self.notify("TOCEntry", (0 if f.toc_level == 0 else 1, f.plain, self.page, key))


# ================================================================ CONTENT ===
# ---- cover ----
story.append(Spacer(1, 1.7 * inch))
story.append(para("A PRIMER FOR THE NORCAL-WINDTUNE PROJECT", "part"))
story.append(Paragraph("NorCal Wind Forecasting<br/>with AI Weather Models",
                       ParagraphStyle("t", fontName="Sans-B", fontSize=30, leading=36, textColor=INK, spaceAfter=18)))
story.append(para("The concepts, data, models, papers and methods behind the project — from how wind is measured "
                  "to how a billion-parameter weather model is fine-tuned on a shared GPU cluster.",
                  "body"))
story.append(Spacer(1, 0.4 * inch))
story.append(para("Prepared for John Ou · 19 December 2026", "cap"))
story.append(Spacer(1, 1.6 * inch))
KEY("Read Part I first; it frames everything else. Parts II–V are reference chapters you can read in any order. "
    "Part VI ties them back to this project: the benchmark, the results so far, FarmShare and what comes next. "
    "A glossary, a formula sheet and an annotated reading list are at the end. Facts marked <i>(verify)</i> come from "
    "secondary coverage of very recent releases and should be checked against the primary source before you rely on them.",
    "How to read this")

story.append(PageBreak())
story.append(para("Contents", "h1"))
toc = TableOfContents()
toc.levelStyles = [st["toc1"], st["toc2"]]
story.append(toc)

# =====================================================================
PART("Part I: The problem")
H1("1. The project in one page")
P("The goal is the best possible <b>day-ahead (12–36 hour) forecast of 10-metre wind speed and direction</b> at deployment "
  "sites in Northern California, starting with the Alexander Valley near Healdsburg. A deployment is planned a day ahead, so the "
  "forecast that matters is the one issued the day before, not a nowcast for the next hour.")
P("The project is now a comparison of AI weather models. Instead of asking whether one model (Microsoft's Aurora) can be "
  "fine-tuned to do the job, it asks <b>which of several open AI weather models, once fine-tuned on NorCal winds, forecasts "
  "best — and whether fine-tuning beats simple statistical corrections</b>. That is Part A. Part B asks a more specific "
  "research question: can Ai2's <i>Vernier</i>, a terrain downscaler that turns a 3 km forecast into 100 m wind maps, run on "
  "Aurora's coarse global forecast instead of the HRRR forecast it was trained on?")
H2("Why the scope widened")
P("The first phase (v1) produced one result that shaped everything after it. At the Santa Rosa airport station (STS), the "
  "coarse 0.25° grid that global models use is <b>useless in summer and strongly skillful in winter</b>. In summer, wind at STS "
  "is controlled by the sea breeze pouring through the Petaluma Gap, a feature too small for a 25 km grid cell to see: the raw "
  "grid missed wind direction by 81° on average while a simple \"typical wind for this hour\" climatology missed by 26°. In "
  "winter, large weather systems drive the wind and the grid wins clearly (38° against 77°).")
KEY("The error at a site like STS in summer is <b>representativeness</b>, not forecast skill: the model may forecast its grid "
    "box well, but a grid box is not a point. Fine-tuning a global model cannot create detail its grid does not have. "
    "That is why the project now tests many stations and seasons, and includes regional and terrain-aware models.")
H2("The plan at a glance")
T(["Step", "What", "Status"], [
    ["A0", "Benchmark: domain, 66 stations, time splits, 5 years of observations", "Done"],
    ["A1", "Shared scorer and baselines (climatology, persistence)", "Done"],
    ["A2", "Aurora 1.5: untuned → per-station correction → LoRA fine-tune", "Next (FarmShare)"],
    ["A3", "AIFS, then WeatherNext 2-mini (global models)", "Planned"],
    ["A4", "StormCast, then Prithvi WxC (regional / downscaling)", "Planned"],
    ["A5–A6", "Optional Vernier fine-tune; results report", "Planned"],
    ["B", "Aurora → Vernier: zero-shot, then fine-tuned", "After A"],
], [0.6, 4.4, 1.3])

H1("2. Wind: the physics you need")
H2("Vectors, components and the direction convention")
P("Wind is a vector: a speed and a direction. Models store it as two components. <b>u</b> is the eastward component and "
  "<b>v</b> the northward component, in metres per second. A wind blowing toward the north-east has positive u and positive v.")
P("Meteorologists name a wind by where it comes <b>from</b>: a \"westerly\" blows from the west toward the east. Direction is "
  "measured clockwise from true north: 0° (or 360°) is a north wind, 90° east, 180° south, 270° west. This is the opposite "
  "of the mathematical convention (counter-clockwise from east, pointing where the vector goes), which is the single most "
  "common source of bugs in wind code. The project's <font name='Mono'>wind.py</font> handles the conversion in one place.")
EQ("speed = √(u² + v²)        direction<sub>from</sub> = (270° − atan2(v, u)) mod 360°")
EQ("u = −speed · sin(direction)        v = −speed · cos(direction)")
FIGURE("f1_convention.png", "Figure 1. The meteorological convention. A south-westerly wind comes from 225° and blows toward the "
       "north-east, so both components are positive.", 3.3)
H2("Why direction is a circular quantity")
P("Directions wrap around: 350° and 10° are 20° apart, not 340°. Any average or difference of directions has to respect "
  "this. Two consequences matter throughout the project:")
B(["<b>Differences wrap.</b> The error between a forecast of 10° and an observation of 350° is +20°. The code computes "
   "(a − b + 180) mod 360 − 180, which always gives the short way round, in [−180°, 180°).",
   "<b>Averages use vectors.</b> The average of 350° and 10° is north (0°), not south (180°), which a naive arithmetic mean "
   "would give. The climatology baseline averages u and v separately and converts back.",
   "<b>The worst possible error is 180°</b>, and a random guess averages 90°. So a direction MAE near 90° means no skill at all."])
H2("Height: the 10-metre convention and the log wind profile")
P("Wind speed increases with height because the ground slows the air through friction. Weather stations and models report "
  "wind at a standard <b>10 m</b> above ground. Masts and turbines often measure higher, so speeds have to be moved between "
  "heights. Near the ground, in neutral conditions, the profile is logarithmic:")
EQ("u(z) = (u<sub>*</sub> / κ) · ln(z / z<sub>0</sub>)        so        u(z<sub>2</sub>) = u(z<sub>1</sub>) · ln(z<sub>2</sub>/z<sub>0</sub>) / ln(z<sub>1</sub>/z<sub>0</sub>)")
P("Here u<sub>*</sub> is the friction velocity, κ ≈ 0.4 the von Kármán constant, and <b>z<sub>0</sub> the roughness "
  "length</b>, set by the surface: about 0.03 m for open grass, 0.1–0.5 m for crops and orchards, 1 m or more for forest and "
  "towns. The ratio form is all the project needs; u<sub>*</sub> and κ cancel. <font name='Mono'>score.py</font> uses "
  "z<sub>0</sub> = 0.03 m and only applies the adjustment when the instrument is not at 10 m.")
FIGURE("f2_logprofile.png", "Figure 2. Two log profiles with the same 10 m speed. Rougher ground gives a steeper profile, "
       "so the same 10 m wind means more wind at mast height.", 5.0)
P("The log law assumes <b>neutral stability</b>. On a clear, calm night the ground cools the air from below and the air "
  "becomes stable: layers stop mixing, winds near the ground can almost stop while winds a few hundred metres up speed up "
  "(the nocturnal low-level jet). On a sunny afternoon the opposite happens: convection mixes momentum down and surface "
  "winds gust. Monin–Obukhov similarity theory adds stability corrections to the log law; Stull (1988) is the standard text.")
H2("The atmospheric boundary layer and the daily cycle")
P("The lowest 0.5–2 km of the atmosphere, the <b>boundary layer</b>, feels the surface directly. It deepens through the day "
  "as the sun heats the ground and collapses at night. This drives a strong <b>diurnal cycle</b> in surface wind: light and "
  "often calm at night and early morning, strongest in the afternoon. It is why hour-of-day climatology is such a strong "
  "baseline, and why calm hours are so common in the observations (about a third of hours at STS).")

H1("3. Northern California wind regimes")
P("NorCal packs several distinct wind regimes into a few hundred kilometres. Knowing them explains most of what the "
  "benchmark numbers show.")
H2("The summer sea breeze and the marine layer")
P("In summer the Central Valley heats strongly and a shallow low-pressure area, the <b>thermal trough</b>, forms over it. "
  "The cool Pacific stays cold because of coastal upwelling. The pressure difference pulls cool, moist marine air inland "
  "every afternoon and evening. The coastal mountains block most of it, so it pours through the gaps:")
B(["<b>The Golden Gate</b> into San Francisco Bay.",
   "<b>The Petaluma Gap</b>, a low break in the coastal hills between Bodega Bay and San Pablo Bay, which channels marine air "
   "into Sonoma County, including the Santa Rosa plain where STS sits.",
   "<b>The Carquinez Strait</b> into the Sacramento–San Joaquin Delta, where it becomes the <b>Delta breeze</b>."])
P("These flows are only kilometres wide and are steered by every ridge and valley. They repeat day after day, which is why "
  "summer climatology and persistence both score around 28–30° at STS. They are also why a station 33 km away can be useless: "
  "borrowing Petaluma's climatology for Santa Rosa scores 113° in summer, worse than random, because the gap flow points a "
  "different way at each site.")
H2("Winter: storms, fronts and pressure gradients")
P("In winter, mid-latitude storms reach California. Ahead of a cold front, winds turn southerly and strengthen; behind it "
  "they veer west to north-west. These systems are hundreds to thousands of kilometres across, exactly the scale global "
  "models resolve well, so the grid has real skill. But they do not repeat on a daily schedule, so climatology fails "
  "(65–75° in winter). This is where a weather model should beat the baselines most clearly.")
H2("Offshore events: Diablo and north winds")
P("In autumn and winter, high pressure over the Great Basin can push dry air down the slopes toward the coast. Air warms "
  "and dries as it sinks; channelled through gaps and down canyons it becomes the <b>Diablo wind</b> (the northern counterpart "
  "of Southern California's Santa Ana). These events are rare, strong and terrain-shaped, and they matter enormously for "
  "fire weather. They are a good stress test: offshore flow is the opposite of the usual onshore regime, so climatology is "
  "badly wrong during them.")
H2("Valley and mountain flows")
P("Valleys and slopes produce their own daily winds. Heated slopes draw air upslope and up-valley in the afternoon; at night "
  "cold air drains downslope and down-valley. The Alexander Valley and the Russian River valley have these too, layered on "
  "top of the marine flow. In the Central Valley, northerly winds down the Sacramento Valley and southerly winds up it alternate "
  "with the season and the synoptic pattern.")

H1("4. Representativeness and resolution")
P("A model value is an average over a grid box. A station measures one point. The mismatch between them is "
  "<b>representativeness error</b>, and it exists even for a perfect model.")
H2("Grid spacing is not resolution")
P("A 0.25° grid has a spacing of about 28 km north–south at NorCal's latitude (and about 22 km east–west). But a model "
  "cannot represent features only one or two grid boxes wide. The <b>effective resolution</b> of numerical models is "
  "typically 4–8 grid spacings (Skamarock, 2004), so a 0.25° model resolves features of roughly 100–200 km. AI models trained "
  "with a mean-squared-error loss are often smoother still, because averaging is the safest guess under uncertainty "
  "(Chapter 8).")
T(["Grid", "Spacing", "Resolves features of roughly", "Sees the Petaluma Gap?"], [
    ["ERA5 / Aurora 0.25°", "~25 km", "100–200 km", "No"],
    ["IFS HRES / Aurora 0.1°", "~9–11 km", "40–80 km", "Barely, as a smudge"],
    ["HRRR / StormCast", "3 km", "12–25 km", "Yes, roughly"],
    ["Vernier", "100 m", "~0.5–1 km", "Yes, with local detail"],
], [1.6, 0.9, 1.8, 2.0])
H2("What fine-tuning can and cannot fix")
P("Fine-tuning a global model on station data can correct <b>systematic</b> errors that are predictable from the large-scale "
  "state: a constant direction offset, speed bias, a mistimed daily cycle, the typical response of a site to a given "
  "pressure pattern. It cannot add detail that is not encoded anywhere in the model's inputs. If the Petaluma Gap jet at "
  "STS is driven by a pressure difference the coarse model does represent, a fine-tune can learn the mapping. If it depends on "
  "small-scale features the model never sees, no amount of tuning on the global grid will find it. Regional and downscaling "
  "models attack the problem from the other side, by adding the missing resolution.")
KEY("The benchmark is built to tell these cases apart: training stations versus held-out stations shows whether a model "
    "learned NorCal or just memorised stations, and the seasonal breakdown shows where large-scale skill exists at all.")

# =====================================================================
PART("Part II: Data")
H1("5. Observations: ASOS and METAR")
P("The truth for this project is the <b>Automated Surface Observing System (ASOS)</b>: about 900 automated weather stations "
  "at US airports, run jointly by the National Weather Service, the FAA and the Department of Defense. Each reports wind, "
  "temperature, pressure, visibility, sky cover and precipitation.")
H2("How ASOS measures and reports wind")
B(["<b>Height:</b> the anemometer sits on a mast at the WMO standard 10 m (a few sites are lower).",
   "<b>Averaging:</b> the reported wind is a 2-minute average of speed and direction; gusts are reported separately.",
   "<b>Units:</b> speed in knots (1 kt = 0.5144 m/s), direction in degrees from true north, rounded to 10°.",
   "<b>Timing:</b> the routine hourly report (a <b>METAR</b>) is usually taken at about :53 past the hour. Special reports "
   "(SPECI) are issued when conditions change sharply.",
   "<b>Calm and variable:</b> calm is encoded as 00000KT (direction 0, speed 0). Light winds with a wandering direction "
   "are reported as VRB with no direction. Both mean \"no measurable direction\"."])
H2("The Iowa Environmental Mesonet (IEM)")
P("Iowa State University's IEM archives decoded METARs for every ASOS station back decades and serves them as CSV through a "
  "simple web API. <font name='Mono'>obs.py</font> uses it with three deliberate choices: ask for UTC (so no daylight-saving "
  "guesswork), ask for routine reports only (report_type 3, so each hour appears once), and request only the wind fields.")
H2("The cleaning rules")
P("<font name='Mono'>obs.py</font> keeps only rows that are real, scoreable measurements, and drops rather than repairs "
  "anything else:")
B(["Missing (M) and trace (T) values are dropped.",
   "<b>Direction 0 is dropped</b> because METAR uses it for both calm and variable. This test runs before 360° is folded to "
   "0°, so a true north wind (reported as 360) survives.",
   "Rows with unparseable timestamps are dropped."])
P("About a third of hours at STS are dropped this way, mostly calm nights. That is fine for direction (there is no direction "
  "to score in calm air) but it does mean the speed metrics describe non-calm hours only — something to keep in mind when "
  "comparing with published numbers.")
H2("Matching forecasts to observations")
P("Forecasts are valid on the hour; observations are stamped :53. An exact-time join returns nothing. "
  "<font name='Mono'>score.join_obs</font> pairs each forecast with the <b>nearest</b> observation within 30 minutes, using a "
  "binary search so that years of data join in seconds. A forecast with no observation inside the window is not scored.")

H1("6. How numerical weather prediction works")
P("AI weather models learn from the products of traditional <b>numerical weather prediction (NWP)</b>, so it helps to know "
  "how those are made.")
H2("The forecast problem")
P("The atmosphere is governed by known physics: conservation of mass, momentum and energy, plus moisture, radiation and "
  "turbulence. NWP discretises these equations on a grid and steps them forward in time. Processes smaller than the grid "
  "(cloud microphysics, turbulence, convection in coarse models) are represented by <b>parameterisations</b>, approximate "
  "sub-models that are a major source of error.")
H2("Initial conditions and data assimilation")
P("A forecast is only as good as its starting point. <b>Data assimilation (DA)</b> blends millions of observations (satellites, "
  "radiosondes, aircraft, surface stations, radar) with a short previous forecast (the \"background\") to estimate the current "
  "state of the atmosphere, the <b>analysis</b>. ECMWF uses 4D-Var, which finds the model trajectory over a time window that "
  "best fits all observations; HRRR uses a hybrid ensemble-variational method and assimilates radar every 15 minutes.")
P("An important consequence: an analysis is itself a model product. ERA5 at a station is not the station's observation; it is "
  "the model's best estimate of its grid box. That is why v1 found ERA5 itself showing the same summer direction error at STS "
  "as the Aurora forecast — the error was in what a grid box can represent, not in the forecast.")
H2("Lead time, chaos and ensembles")
P("Small errors in the initial state grow over time (the atmosphere is chaotic), so skill decays with <b>lead time</b>. Large "
  "scales stay predictable for about one to two weeks; small features such as a sea-breeze front lose predictability within "
  "hours to a day. <b>Ensembles</b> run many forecasts from slightly perturbed starts to estimate uncertainty: the spread "
  "between members indicates how much to trust the forecast.")

H1("7. Analysis and reanalysis datasets")
P("The models in this project are trained on, started from, or compared against the following products.")
T(["Product", "Producer", "Grid", "Time", "Role in this project"], [
    ["<b>ERA5</b>", "ECMWF (Copernicus)", "0.25°, 37 pressure levels", "Hourly, 1940–present, ~5-day delay",
     "Training data for most AI models; initial conditions for Aurora, AIFS, WeatherNext hindcasts"],
    ["<b>IFS HRES</b>", "ECMWF", "~9 km (0.1°)", "4× daily forecasts and analyses",
     "Aurora 0.1° and operational fine-tunes of AI models"],
    ["<b>HRRR</b>", "NOAA", "3 km, CONUS", "Hourly runs, forecasts to 18 h (48 h at 00/06/12/18Z)",
     "StormCast training and input; Vernier input; benchmark comparison"],
    ["<b>RRFS</b>", "NOAA", "3 km, North America", "Hourly", "HRRR's planned successor"],
    ["<b>RTMA / URMA</b>", "NOAA", "2.5 km", "Hourly analyses", "Possible gridded wind truth"],
    ["<b>MERRA-2</b>", "NASA GMAO", "0.5° × 0.625°", "1980–present", "Prithvi WxC training data and input"],
], [0.95, 1.05, 1.15, 1.4, 1.75])
H2("ERA5")
P("ERA5 (Hersbach et al., 2020) is the fifth ECMWF reanalysis: a single, consistent model and DA system (IFS cycle 41r2 with "
  "4D-Var) re-run over every hour since 1940. Because the system never changes, trends in the data reflect the atmosphere rather "
  "than upgrades to the model. That consistency, its length, and its free availability through the Copernicus Climate Data Store "
  "(CDS) made it the training set for nearly every AI weather model. Its native resolution is about 31 km; the 0.25° grid most "
  "people use is an interpolation of that.")
H2("HRRR")
P("The High-Resolution Rapid Refresh (Dowell et al., 2022) is NOAA's 3 km convection-allowing model over the continental US. "
  "It is re-run every hour, assimilating radar and surface data, which makes it the best widely available short-range "
  "forecast for local wind. Its archive is free on AWS. It is the input Vernier was built for and the training data for "
  "StormCast.")
H2("MERRA-2")
P("NASA's Modern-Era Retrospective analysis for Research and Applications, version 2 (Gelaro et al., 2017), uses the GEOS "
  "model and assimilates aerosol observations as well as meteorology. Prithvi WxC was pre-trained on 160 MERRA-2 variables, so "
  "using Prithvi means working in the MERRA-2 world (a NASA Earthdata login is required).")

# =====================================================================
PART("Part III: AI weather models")
H1("8. How machine-learning weather models work")
H2("The basic recipe")
P("An ML weather model learns a function that maps the state of the atmosphere at time t (and usually t − Δt) to the state at "
  "t + Δt. The state is a stack of global fields: temperature, wind components, humidity and geopotential on 13–37 pressure "
  "levels, plus surface fields such as 2 m temperature, 10 m wind and sea-level pressure. On a 0.25° grid that is roughly a "
  "million grid points times 70–200 channels. Training pairs come from decades of ERA5: input the state at one hour, compare "
  "the prediction with ERA5 six hours later, adjust the weights.")
H2("Autoregressive rollout")
FIGURE("f3_rollout.png", "Figure 3. Autoregressive rollout. A longer forecast is many applications of the same step.", 6.3)
P("To forecast further ahead the model is applied repeatedly, feeding its own output back in. Errors compound, and the "
  "model sees inputs at step two that are slightly unlike anything in its training data (its own imperfect forecasts). "
  "Two common fixes are <b>multi-step (rollout) fine-tuning</b>, where the loss is computed after several steps so the model "
  "learns to be stable on its own outputs, and the <b>push-forward trick</b>, where a replay buffer stores the model's "
  "predictions and reuses them as training inputs (used by Aurora).")
H2("Loss functions and the blurring problem")
P("Most deterministic models minimise a latitude-weighted mean squared error (MSE). MSE rewards the conditional mean: if a "
  "storm could be 100 km east or west, the MSE-optimal forecast is a weakened storm in the middle. So as lead time grows, "
  "deterministic AI forecasts get <b>smoother</b>, with small-scale detail and extremes damped. This scores well on RMSE but "
  "under-forecasts peak winds. Probabilistic models (GenCast, AIFS ENS, WeatherNext 2) avoid this by generating sharp, "
  "realistic samples and representing uncertainty by the spread of many samples, trained with a diffusion objective or the "
  "CRPS.")
H2("Deterministic versus probabilistic")
T(["Type", "Output", "Strength", "Weakness"], [
    ["Deterministic", "One forecast", "Low RMSE; cheap", "Blurs with lead time; no uncertainty"],
    ["Ensemble / probabilistic", "Many sampled forecasts", "Sharp fields; calibrated uncertainty; extremes",
     "Costs N× more; needs probabilistic metrics (CRPS)"],
], [1.3, 1.4, 1.9, 1.7])
H2("Foundation models")
P("A <b>foundation model</b> is pre-trained on a large, diverse dataset for a general objective, then adapted (fine-tuned) to "
  "specific tasks with much less data. Aurora was pre-trained on more than a million hours of data from many sources "
  "(reanalyses, forecasts, climate simulations) and then fine-tuned for medium-range weather, air quality, ocean waves and "
  "tropical cyclones. Prithvi WxC was pre-trained with a masked-reconstruction objective and fine-tuned for downscaling and "
  "hurricane tracks. The premise of this project, that a general weather model can be specialised to NorCal winds with a few "
  "years of station data, is exactly the foundation-model premise.")
H2("Why AI models caught up so fast")
B(["<b>Data:</b> ERA5 offers ~40 years of consistent, hourly, global training data.",
   "<b>Speed:</b> once trained, a forecast takes seconds to minutes on one GPU, against hours on a supercomputer for NWP.",
   "<b>Benchmarks:</b> WeatherBench (Rasp et al., 2020) and WeatherBench 2 (Rasp et al., 2024) gave a common scoreboard against "
   "ECMWF's operational models.",
   "<b>Architectures</b> from vision and language (transformers, graph networks, diffusion) transferred well."])
P("A sober caveat from operational evaluation (Ben Bouallègue et al., 2024): AI models excel at large-scale scores such as "
  "500 hPa geopotential and are competitive on surface variables, but they are still trained on and initialised from "
  "physics-based analyses, and can under-represent extremes and fine-scale structure.")

H1("9. Architecture building blocks")
P("You do not need to implement these, but knowing them makes the papers readable.")
H2("Convolutional networks and U-Nets")
P("A convolution slides a small learned filter over a grid; stacks of them detect patterns at growing scales. A <b>U-Net</b> "
  "(Ronneberger et al., 2015) downsamples to capture large context, then upsamples back to full resolution, with skip "
  "connections carrying fine detail across. Many downscaling models (CorrDiff, StormCast) use U-Nets.")
H2("Transformers, ViT and Swin")
P("A <b>transformer</b> (Vaswani et al., 2017) lets every element attend to every other, weighting them by learned relevance. "
  "A Vision Transformer (ViT) cuts an image (or a weather field) into patches and treats each patch as a token. Full attention "
  "over a million grid points is too expensive, so the <b>Swin Transformer</b> (Liu et al., 2021) attends within local windows "
  "and shifts the windows between layers so information spreads. Pangu-Weather and Aurora use 3D Swin variants; Prithvi WxC "
  "alternates local and global attention.")
H2("Perceiver encoders")
P("Different datasets have different variables and pressure levels. A <b>Perceiver</b>-style encoder (Jaegle et al., 2021) "
  "uses cross-attention to compress a variable number of inputs into a fixed set of latent tokens. Aurora uses this to "
  "accept heterogeneous datasets in one model, which is how it was pre-trained on many sources at once.")
H2("Graph neural networks and meshes")
P("A latitude–longitude grid crowds points together near the poles. <b>Graph neural networks (GNNs)</b> (Battaglia et al., "
  "2018) work on arbitrary meshes instead. GraphCast maps the grid onto a multi-scale icosahedral mesh, passes messages "
  "along mesh edges (long edges carry information far in one step), and maps back. This is the <b>encoder–processor–decoder</b> "
  "pattern also used by ECMWF's AIFS, whose encoder and decoder are GNNs around a transformer processor.")
H2("Neural operators")
P("Fourier Neural Operators (Li et al., 2021) learn in frequency space, mixing global information cheaply through the Fourier "
  "transform. FourCastNet used an adaptive Fourier variant; the Spherical Fourier Neural Operator (SFNO; Bonev et al., 2023) "
  "uses spherical harmonics, which respect the sphere and give stable long rollouts. FourCastNet 3 builds on this line.")
H2("Diffusion models")
P("A <b>diffusion model</b> (Ho et al., 2020; Karras et al., 2022 for the EDM formulation) learns to remove noise. To "
  "generate a sample, start from pure noise and denoise step by step, conditioned on inputs such as the current weather. Each "
  "run gives a different, realistic sample, which makes diffusion natural for ensembles (GenCast) and for downscaling, where "
  "many fine-scale fields are consistent with one coarse field (CorrDiff, StormCast). <b>CorrDiff</b> splits the job: a U-Net "
  "predicts the mean, and a diffusion model generates the residual detail around it.")

H1("10. The landscape: key models and papers")
T(["Year", "Model", "Group", "Idea", "Paper"], [
    ["2022", "FourCastNet", "NVIDIA", "Adaptive Fourier neural operator; first high-res global ML model", "Pathak et al., arXiv 2202.11214"],
    ["2023", "Pangu-Weather", "Huawei", "3D Earth-specific transformer; beat IFS on some scores", "Bi et al., Nature 619"],
    ["2023", "GraphCast", "Google DeepMind", "GNN on icosahedral multi-mesh; beat HRES on 90 % of targets", "Lam et al., Science 382"],
    ["2023", "SFNO / FourCastNet v2", "NVIDIA", "Spherical Fourier neural operator", "Bonev et al., ICML 2023"],
    ["2023–25", "CorrDiff", "NVIDIA", "Diffusion downscaling, 25 km → 2 km", "Mardani et al., Commun. Earth Environ. 2025"],
    ["2024", "Prithvi WxC", "IBM / NASA", "2.3B-parameter foundation model on MERRA-2", "Schmude et al., arXiv 2409.13598"],
    ["2024", "StormCast", "NVIDIA", "Diffusion emulation of km-scale HRRR", "Pathak et al., arXiv 2408.10958"],
    ["2024–25", "AIFS", "ECMWF", "GNN encoder/decoder + transformer; operational Feb 2025", "Lang et al., arXiv 2406.01465"],
    ["2024–25", "GenCast", "Google DeepMind", "Diffusion ensemble; beat ENS on 97 % of targets", "Price et al., Nature 637"],
    ["2025", "Aurora", "Microsoft", "1.3B foundation model; many fine-tuned tasks", "Bodnar et al., Nature 2025"],
    ["2025–26", "Aurora 1.5", "Microsoft", "Hourly; 22 more variables; ensemble (verify details)", "Microsoft Research blog"],
    ["2025–26", "WeatherNext 2", "Google DeepMind", "Fast probabilistic model; code and weights released Aug 2026 (verify)", "Google DeepMind"],
    ["2026", "Earth-2 open models", "NVIDIA", "Atlas, StormScope and others, trainable in PhysicsNeMo (verify)", "NVIDIA, Jan 2026"],
    ["2026", "Vernier", "Ai2", "HRRR → 100 m surface weather, trained on stations (verify)", "arXiv 2611.39922"],
], [0.55, 1.1, 0.95, 2.15, 1.55])

H1("11. The models in this project")
P("Five models, in two groups, plus Vernier as an optional sixth. For each: what it is, how it works, what it needs, and "
  "how we plan to fine-tune it.")
H2("Aurora and Aurora 1.5 (Microsoft)")
P("<b>What:</b> a 1.3-billion-parameter atmospheric foundation model (Bodnar et al., Nature 2025). <b>Architecture:</b> a "
  "Perceiver-style encoder that maps any set of variables and levels into a 3D latent representation, a 3D Swin Transformer "
  "U-Net backbone that evolves it, and a decoder back to physical variables. <b>Training:</b> pre-trained on over a million "
  "hours of diverse data, then fine-tuned for specific tasks, including 0.25° medium-range weather, 0.1° high-resolution "
  "weather, air pollution and ocean waves. The paper used LoRA for rollout fine-tuning, so the method we plan is one the authors "
  "used.")
P("<b>Aurora 1.5</b> adds hourly steps, more output variables (including total cloud cover, skin temperature, soil moisture and "
  "100 m wind) and an ensemble version <i>(verify exact list on the model card)</i>. Weights for 1.5 live on the Hugging Face "
  "repository <font name='Mono'>ikwessel/aurora-1.5</font>, not <font name='Mono'>microsoft/aurora</font>. "
  "<b>Practical notes:</b> needs float64 in places, so it will not run on Apple MPS; runs on CPU slowly (~29 min for ten 6 h "
  "steps on the Mac) and on an L40S in seconds per step.")
H2("ECMWF AIFS Single")
P("<b>What:</b> the Artificial Intelligence Forecasting System, the first ML model run operationally by a major centre "
  "(Lang et al., 2024; operational February 2025). <b>Architecture:</b> encoder–processor–decoder; graph networks map between "
  "the data grid (~0.25°) and a coarser processing mesh, where a sliding-window transformer evolves the state in 6-hour steps. "
  "<b>Training:</b> ERA5, then fine-tuned on operational analyses. <b>Framework:</b> <i>Anemoi</i>, an open toolkit built with "
  "several European weather services for datasets, training and inference — fine-tuning from a checkpoint is a supported "
  "workflow. <b>Licence:</b> open weights (CC-BY-4.0; verify). A probabilistic sibling, AIFS ENS, is trained with the CRPS.")
H2("Google DeepMind WeatherNext 2 (and GraphCast)")
P("<b>What:</b> Google's operational weather model family. GraphCast (Lam et al., 2023) and GenCast (Price et al., 2025) are "
  "the research ancestors. WeatherNext 2 is a faster probabilistic model; secondary coverage reports that code and weights for "
  "WeatherNext 2 and a compact <b>WeatherNext 2-mini</b> were released in August 2026 under terms allowing commercial use, with "
  "the mini model running in a free Colab notebook <i>(verify licence and details in the official repository)</i>. "
  "<b>Framework:</b> JAX. <b>Plan:</b> partial fine-tune of the mini model at small batch size on one GPU.")
H2("NVIDIA StormCast")
P("<b>What:</b> a km-scale regional model that emulates HRRR (Pathak et al., 2024). <b>Architecture:</b> CorrDiff-style: a "
  "regression U-Net predicts the next hour's mean state, and a diffusion model (EDM) adds realistic residual detail, conditioned "
  "on ERA5 for the large-scale context. <b>Training data:</b> HRRR over the central US in the original paper, so for NorCal "
  "it has to be fine-tuned or retrained on a NorCal HRRR subdomain. <b>Framework:</b> PhysicsNeMo, NVIDIA's open-source "
  "training library; Earth2Studio for inference. This is the model in the set most likely to resolve the Petaluma Gap.")
H2("IBM / NASA Prithvi WxC")
P("<b>What:</b> a 2.3-billion-parameter weather and climate foundation model (Schmude et al., 2024). <b>Architecture:</b> a "
  "transformer alternating local (window) and global attention. <b>Training:</b> 160 MERRA-2 variables with a combined "
  "masked-reconstruction and forecasting objective. <b>Downstream:</b> the authors fine-tuned it for downscaling, hurricane "
  "tracks and gravity-wave parameterisation, and IBM has published work on wind downscaling with it. <b>Plan:</b> adapt the "
  "downscaling recipe to produce NorCal station wind.")
H2("Ai2 Vernier (optional sixth, and Part B)")
P("<b>What:</b> an open model released in December 2026 that downscales HRRR's 3 km forecast to 100 m maps of 2 m temperature, "
  "2 m dew point and 10 m wind at 1–48 h leads <i>(details from coverage and the model card; verify)</i>. <b>How:</b> it starts "
  "from a physics-based first guess that adjusts HRRR for local terrain (inspired by the US Forest Service's WindNinja), and "
  "learns a residual correction from <b>station observations</b>, using 100 m terrain and Ai2's OlmoEarth land-surface embeddings. "
  "A probabilistic version produces 64-member ensembles. <b>Reported result:</b> 59 % lower wind-speed MAE than HRRR. "
  "<b>Licence:</b> OlmoEarth Artifact License, research and educational use — fine for this personal project. "
  "<b>Caveat:</b> trained on stations that probably include STS, so it must be scored on held-out stations and 2026.")

# =====================================================================
PART("Part IV: Fine-tuning")
H1("12. Fine-tuning concepts")
H2("Transfer learning")
P("<b>Fine-tuning</b> continues training a pre-trained model on new data for a new purpose. The pre-trained weights already "
  "encode atmospheric dynamics; fine-tuning nudges them toward what the new data rewards — here, matching NorCal station winds "
  "at 12–36 h leads. It needs far less data and compute than training from scratch.")
H2("How much of the model to train")
T(["Approach", "What changes", "Trainable share", "Use when"], [
    ["Post-hoc correction", "Nothing in the model; a small statistical model on its output", "0 %", "Always, as the floor"],
    ["Head-only / extra decoder", "A new output layer or decoder head", "&lt; 1 %", "Output-specific changes"],
    ["LoRA", "Low-rank additions to attention and linear layers", "0.1–2 %", "Default for large models, small data"],
    ["Partial", "Selected blocks (e.g. the encoder or last layers)", "5–30 %", "LoRA too weak"],
    ["Full", "Every weight", "100 %", "Lots of data and memory"],
], [1.4, 2.3, 1.0, 1.6])
H2("LoRA: low-rank adaptation")
P("LoRA (Hu et al., 2021) freezes each weight matrix W and learns a small update of <b>low rank</b>, written as the product of "
  "two thin matrices. B starts at zero, so training begins exactly at the pre-trained model. Because only A and B are "
  "trained, the optimiser memory and the risk of wrecking the pre-trained knowledge both shrink dramatically, and the adapter "
  "is a small file you can swap in and out.")
FIGURE("f4_lora.png", "Figure 4. LoRA adds a trainable low-rank update B·A to a frozen weight matrix W.", 6.0)
H2("Catastrophic forgetting and overfitting")
P("Fine-tuning on a narrow task can erode general skill, called <b>catastrophic forgetting</b>. For us the bigger danger is "
  "<b>overfitting</b>: 56 training stations are a sparse signal for a model with a billion parameters, and a full fine-tune "
  "could memorise each station's quirks rather than learn anything about NorCal. Defences:")
B(["Train few parameters (LoRA, frozen backbone).",
   "Early stopping on the validation year (2025): stop when validation error stops improving.",
   "Score on held-out stations, which reveals memorisation directly.",
   "Small learning rates, weight decay, and keeping the loss on the full field partly in play (so the model stays a weather model)."])
H2("Training targets: stations versus grids")
P("A global model outputs a grid; the truth is a set of points. The plan is to <b>interpolate the model's 10 m wind to each "
  "station location</b> (bilinear interpolation between the four surrounding grid points) and compute the loss there:")
EQ("loss = mean over training stations, leads 12–36 h, of  (u<sub>model</sub> − u<sub>obs</sub>)² + (v<sub>model</sub> − v<sub>obs</sub>)²")
P("Using vector components avoids the direction wrap-around inside the loss, and naturally weights direction errors by wind "
  "speed (a direction error in calm air barely matters). An alternative is a gridded target such as URMA, which gives a "
  "denser signal but is itself a model product. Stations are the stricter, more honest truth and match how everything is "
  "scored.")
H2("Validation discipline")
P("Three data roles, never mixed: <b>train</b> (2022–2024) to fit weights, <b>validation</b> (2025) to choose settings and stop "
  "training, <b>test</b> (2026) touched once at the end. Every decision made by looking at test results contaminates it.")

H1("13. GPUs, memory and compute")
H2("Where the memory goes")
P("Training needs memory for four things: the weights, their gradients, the optimiser state, and the <b>activations</b> "
  "saved during the forward pass for use in the backward pass. With the Adam optimiser in standard mixed precision, the first "
  "three cost about 16 bytes per trained parameter (weights and gradients plus Adam's two moment estimates, kept in 32-bit).")
T(["Model", "Parameters", "Full fine-tune states (~16 B/param)", "LoRA fine-tune"], [
    ["Aurora", "1.3 B", "~21 GB + activations: does not fit 48 GB easily", "~3 GB weights (bf16) + small adapter state"],
    ["Prithvi WxC", "2.3 B", "~37 GB + activations: no", "~5 GB weights + adapter"],
    ["AIFS Single", "~0.25 B", "~4 GB + large activations (global graph)", "Fits"],
], [1.1, 0.9, 2.4, 1.9])
P("Activations, not weights, are usually the limit for weather models, because each sample is a full global field. Standard "
  "tools:")
B(["<b>Mixed precision (bf16):</b> compute in 16-bit, keep master weights in 32-bit. Halves activation memory, speeds up tensor cores.",
   "<b>Activation (gradient) checkpointing:</b> save only some activations and recompute the rest in the backward pass. "
   "Trades ~30 % extra compute for a large memory saving. Aurora supports it.",
   "<b>Batch size 1 with gradient accumulation:</b> sum gradients over several samples before each update.",
   "<b>Multi-GPU:</b> DDP copies the model to each GPU and splits the batch; FSDP shards weights, gradients and optimiser state "
   "across GPUs so bigger models fit. The L40S has no NVLink, so GPUs talk over PCIe, which is slower — prefer one GPU per job when possible."])
H2("The NVIDIA L40S")
P("FarmShare's GPU nodes (and the EC2 G6e instances) use the L40S: an Ada Lovelace data-centre GPU with <b>48 GB</b> of memory "
  "and strong bf16 tensor-core throughput. It is a solid inference and fine-tuning card, but its memory bandwidth (~0.86 TB/s) "
  "is well below an H100's, so memory-heavy training is slower than on top-end hardware.")
H2("Inference cost: hindcasts")
P("Before any fine-tuning, each model has to produce <b>hindcasts</b>: forecasts for past dates, started from ERA5. Scoring "
  "the untuned model on 2025 and 2026 at two inits a day needs about 1,400 forecasts; training data for 2022–2024 needs more. "
  "The first FarmShare job will time one Aurora forecast, and that number sets the whole budget.")

H1("14. Statistical post-processing and downscaling")
H2("Model Output Statistics (MOS)")
P("Forecasters have corrected model output with statistics since the 1970s. <b>MOS</b> (Glahn and Lowry, 1972) fits regression "
  "equations from model output to station observations, per station, season and lead. It removes systematic bias and captures "
  "local effects the model cannot. MOS is the intellectual ancestor of everything in this project, and the reason the "
  "<b>calibration floor</b> exists: a fine-tune must beat a MOS-style correction of the same model's output, or it is not "
  "worth its GPU time.")
H2("Ridge regression")
P("The planned correction is a per-station <b>ridge regression</b> (Hoerl and Kennard, 1970): linear regression with a penalty "
  "on large coefficients, which keeps the fit stable when predictors are correlated or data are few. In v1, ridge chose a huge "
  "penalty in summer (effectively ignoring the grid and returning climatology) and a tiny one in winter (trusting the grid) — "
  "the seasonal story again, discovered automatically.")
EQ("minimise  Σ (y − Xβ)² + λ · Σ β²")
H2("Kinds of downscaling")
T(["Kind", "How", "Examples"], [
    ["Dynamical", "Run a higher-resolution physical model inside the coarse one", "HRRR inside GFS; WRF"],
    ["Statistical", "Regression from coarse predictors to local observations", "MOS; ridge correction"],
    ["Physics-based diagnostic", "Adjust coarse wind for terrain with mass conservation", "WindNinja (Forthofer et al., 2014)"],
    ["ML, emulator-trained", "Learn to reproduce a high-res model's output", "CorrDiff, StormCast, DEVINE"],
    ["ML, observation-trained", "Learn a correction from stations, on top of a physics prior", "Vernier"],
], [1.6, 2.9, 1.8])

# =====================================================================
PART("Part V: Verification")
H1("15. Metrics")
P("All metrics come from <font name='Mono'>score.py</font>, the \"Healdsburg protocol\", so every number in the project is "
  "computed the same way.")
T(["Metric", "Definition", "Notes"], [
    ["Direction MAE", "mean of |wrapped(forecast − observed)|", "Only hours with observed speed ≥ 1 m/s; random ≈ 90°"],
    ["Direction median", "median of the same", "Robust to a few huge misses"],
    ["Direction bias", "mean of the signed wrapped error", "The constant offset a correction would remove"],
    ["Speed MAE / bias", "mean |error| / mean error in m/s", "All matched hours; forecast lifted to sensor height"],
    ["Vector RMSE", "√ mean[(Δu)² + (Δv)²]", "Combines speed and direction; no speed floor"],
], [1.25, 2.3, 2.75])
H2("Why a speed floor for direction")
P("In near-calm air a wind vane wanders; its reading is noise. Scoring direction there would add random 90° errors that "
  "no forecast could avoid. The 1 m/s floor is applied to the <b>observed</b> speed, so a forecast cannot dodge a hard hour by "
  "forecasting calm.")
H2("Skill scores")
P("A raw error is hard to interpret alone. A <b>skill score</b> compares it with a reference forecast:")
EQ("skill = 1 − error<sub>model</sub> / error<sub>reference</sub>        (1 = perfect, 0 = no better than the reference, negative = worse)")
P("The natural references here are climatology and persistence, which is why they are computed first.")
H2("The double penalty")
P("A high-resolution forecast that predicts a sea-breeze front correctly but an hour late is penalised twice: once for "
  "missing it where it was, and once for predicting it where it was not. A smooth forecast that never commits scores better. "
  "Keep this in mind when comparing sharp regional models (StormCast, Vernier) with smooth global ones on point metrics: "
  "MAE can favour blur.")
H2("Ensemble verification")
P("For probabilistic forecasts (Aurora 1.5 ensemble, Vernier-Prob), the <b>CRPS</b> (continuous ranked probability score) "
  "generalises MAE to a forecast distribution, and the <b>spread–skill</b> relationship checks whether the ensemble spread "
  "matches the actual error. A well-calibrated ensemble's spread equals its error on average.")

H1("16. Experimental design")
H2("Splitting in time")
FIGURE("f5_splits.png", "Figure 5. The benchmark's time splits.", 6.2)
P("Weather is strongly autocorrelated: this hour looks like the last. A random split of hours would put near-copies of test "
  "hours into training, and every model would look better than it is. Splitting by whole years prevents this and keeps every "
  "season in every split. 2026 is the test year partly because Vernier also holds out 2026.")
H2("Splitting in space")
P("Ten stations are <b>held out</b>, chosen by a hash of their station ID so the choice never changes. No model trains on them. "
  "Deployment sites usually have no station, so the held-out score answers the real question: how good is the forecast "
  "somewhere the model has never seen? Roberts et al. (2017) discuss why spatial and temporal structure require blocked "
  "cross-validation.")
H2("Leakage")
P("<b>Leakage</b> is any path by which information about the test set reaches training. Examples in this project:")
B(["A pre-trained model that saw the test data. Vernier was trained on stations that likely include STS — hence scoring it on "
   "held-out stations and 2026.",
   "A baseline that uses data the models cannot. Own-history climatology at held-out stations uses those stations' history; the "
   "fair comparison is climatology borrowed from the nearest training station.",
   "Tuning settings on test results instead of validation."])
H2("Confidence intervals: the day-block bootstrap")
P("The <b>bootstrap</b> (Efron, 1979) estimates uncertainty by recomputing a metric on many resamples of the data. Resampling "
  "individual hours would treat correlated hours as independent and produce intervals far too narrow. <font name='Mono'>bench.py</font> "
  "resamples <b>whole days</b> across all stations at once, a block bootstrap (Künsch, 1989), because hours within a day and "
  "stations on the same day share weather. It reports 95 % intervals from 1,000 resamples.")
H2("The common sample")
P("Two forecasts scored on different hours are not comparable: persistence has no forecast after a calm hour, a regional "
  "model covers fewer stations. By default, <font name='Mono'>bench.py</font> scores all models only on the station-hours every "
  "model forecast. Otherwise a model could look better just by skipping hard cases.")
H2("Stratifying by season")
P("Overall averages hide the story. The seasonal breakdown (DJF, MAM, JJA, SON) is where the v1 finding lives, and where any "
  "model's real contribution will show.")

# =====================================================================
PART("Part VI: This project")
H1("17. The benchmark and results so far")
H2("Definition")
T(["Item", "Value"], [
    ["Domain", "36.5–42.0 °N, 124.5–119.5 °W (Monterey Bay to Oregon, coast to the Sierra)"],
    ["Stations", "66 IEM CA_ASOS stations with records since 2021 (frozen in norcal_stations.csv)"],
    ["Held out", "BAN CEC E16 FCH FOT O22 O86 PVF SMF WVI (BAN has no data after 2023)"],
    ["Splits", "train 2022–2024 · val 2025 · test Jan–Nov 2026"],
    ["Leads", "12–36 h"],
    ["Archive", "330 station-years in data/obs/, built by build_obs.py"],
], [1.2, 5.1])
FIGURE("f6_stations.png", "Figure 6. Benchmark stations. Held-out stations are scattered across regimes: coast (CEC, FOT), "
       "valley (SMF, FCH), Sierra foothills and mountains.", 4.6)
H2("Baseline results (validation year 2025)")
FIGURE("f7_baselines.png", "Figure 7. Direction MAE of the three baselines on the common sample of 261,765 station-hours.", 6.3)
P("What the numbers say:")
B(["<b>Summer is easy for simple methods.</b> The daily sea-breeze cycle repeats, so climatology and persistence both score "
   "about 28–30° at STS. A model must beat ~28° there in summer.",
   "<b>Winter is hard for everything.</b> Passing storms break the daily pattern; every baseline is at 58–84°. This is where a "
   "weather model should earn its keep.",
   "<b>Wind is very local.</b> Borrowing Petaluma's climatology (33 km away) for STS gives 113° in summer — worse than a random "
   "guess. At held-out stations, nearest-station climatology is 57° in summer and 73° in winter: the realistic bar at a new site.",
   "<b>Persistence wins in winter</b> where a station's own history exists, because winter regimes last for days."])
H2("Code map")
T(["File", "Role"], [
    ["norcal.py", "Benchmark definition: domain, splits, station roles"],
    ["build_obs.py", "Download all station-years (resumable)"],
    ["obs.py", "ASOS fetch, cleaning, canonical CSV"],
    ["wind.py", "u, v ↔ speed, direction"],
    ["score.py", "Healdsburg metrics and the observation join"],
    ["bench.py", "Point-forecast format; split/lead filters; common sample; groups; bootstrap CIs"],
    ["baselines.py", "Climatology (own and nearest-station) and 24 h persistence"],
    ["era5.py, forecast.py", "ERA5 inputs and the Aurora rollout"],
    ["checks/", "Five checkers, 100+ checks, all passing"],
], [1.6, 4.7])
H2("The point-forecast format")
P("Every model, however complex, ends by writing the same simple file, which is what makes the comparison fair:")
CODE("model,station,init_time_utc,lead_hours,valid_time_utc,speed_ms,dir_deg_from\n"
     "aurora15,STS,2025-07-13T12:00:00+00:00,24,2025-07-14T12:00:00+00:00,4.21,236.0")

H1("18. FarmShare and Slurm")
H2("The cluster")
P("FarmShare is Stanford's shared computing environment for coursework and unsponsored research. You log in to a <b>login "
  "node</b> (rice-01, rice-02, …) to edit, download and submit; the heavy work runs on <b>compute nodes</b>. The GPU nodes are "
  "oat-01 to oat-06, each with four L40S GPUs.")
T(["Limit", "Value", "Consequence"], [
    ["Max job length (gpu partition)", "2 days", "Long training must checkpoint and resume across jobs"],
    ["GPUs per user at once", "4", "At most one full node"],
    ["Queue", "24 GPUs, 100+ waiting jobs (Dec 2026)", "Small, short jobs start much sooner"],
], [2.0, 2.0, 2.3])
H2("Slurm in five commands")
CODE("sbatch job.sh            # submit a batch job; runs unattended, survives logout\n"
     "srun --gpus=1 cmd        # run interactively (holds your terminal while queued)\n"
     "squeue -u $USER --start  # your jobs, with estimated start times\n"
     "scancel JOBID            # cancel a job\n"
     "sinfo -p gpu             # node states in the gpu partition")
P("A batch script asks for resources in <font name='Mono'>#SBATCH</font> lines at the top:")
CODE("#!/bin/bash\n#SBATCH -p gpu\n#SBATCH --gpus=1\n#SBATCH --time=03:00:00\n#SBATCH --mem=64G\n"
     "#SBATCH -o logs/%x-%j.out\n\nsource ~/norcal-windtune/.venv/bin/activate\npython forecast_batch.py --resume")
H2("How the scheduler decides")
B(["<b>Priority and fair share:</b> users who have used little recently get higher priority. As a new user you start high.",
   "<b>Backfill:</b> while the scheduler reserves GPUs for a big job, it lets short jobs run in the gap if they will finish in "
   "time. Asking for 1 GPU and an honest, short time limit is how to get through a busy queue.",
   "<b>Job arrays</b> (<font name='Mono'>--array=0-99</font>) submit many similar small jobs at once — ideal for hindcasts split "
   "by month."])
H2("Storage")
T(["Location", "Size", "Use"], [
    ["Home (~)", "50 GB, backed up", "Code, environment, obs, results, final weights"],
    ["Scratch (/scratch/users/$USER)", "5 TB, ≤ 1 M files, purged after 90 days unmodified", "ERA5/HRRR/MERRA-2 inputs, checkpoints"],
    ["/tmp on the node", "Fast flash, wiped when the job ends", "Stage inputs at job start"],
], [2.0, 2.2, 2.1])
KEY("Copy anything worth keeping out of scratch when a run ends, never touch files to dodge the purge (it is against the "
    "rules), and keep files large to stay far below the one-million-file limit.", "Storage rules")

H1("19. Part B: Aurora into Vernier")
P("Vernier was trained only on HRRR input. Feeding it Aurora 1.5 output instead is a question of <b>distribution shift</b>: "
  "a model trained on one kind of input, applied to another. Aurora's 0.25° fields are much smoother than HRRR's 3 km fields, and "
  "come from a different model with different biases. The network may misread them.")
H2("Why try")
B(["Aurora runs anywhere in the world and beyond HRRR's 48-hour limit.",
   "Aurora 1.5 has an ensemble; paired with Vernier-Prob it could give calibrated local uncertainty.",
   "If it works, it decouples \"large-scale forecast\" from \"local terrain correction\", which is how the problem actually splits."])
H2("Hypotheses and arms")
T(["Hypothesis", "Test"], [
    ["H1: Aurora→Vernier beats raw Aurora (especially in summer)", "Arm G vs C"],
    ["H2: it trails HRRR→Vernier at ≤ 48 h", "Arm G vs E"],
    ["H3: fine-tuning Vernier on Aurora inputs closes at least half the gap", "Arm H vs G and E"],
    ["H4: beyond 48 h it beats all alternatives", "Lead-time curve"],
], [4.3, 2.0])
P("A key control is <b>ERA5→Vernier</b>: feeding the ERA5 analysis through the same adapter separates the cost of coarse "
  "input from the cost of Aurora's forecast error.")
H2("Engineering steps")
B(["Reproduce HRRR→Vernier at the site; read how Vernier loads HRRR (go/no-go: can the input be swapped?).",
   "Write an adapter: regrid Aurora from latitude–longitude to HRRR's Lambert conformal grid, map variables and units.",
   "Score the arms; diagnose the gap (input fields, physics prior, learned residual).",
   "Fine-tune in stages: a learned input adapter with Vernier frozen, then the encoder, then the full model."])

H1("20. Open questions and what to read next")
H2("Open questions")
B(["How long does one Aurora 1.5 forecast take on an L40S? This sets the hindcast budget.",
   "Do FarmShare compute nodes have internet access (can ERA5 be streamed)?",
   "Which deployment season matters most? Summer and winter tell different stories.",
   "Is the Healdsburg mast data available as a time series?",
   "Does each model's licence fit, and is Vernier's HRRR ingest separable from the model?"])
H2("Suggested reading order")
B(["<b>1.</b> Ben Bouallègue et al. (2024) for a balanced view of where AI forecasts stand.",
   "<b>2.</b> Lam et al. (2023), GraphCast — the clearest paper on the core recipe.",
   "<b>3.</b> Bodnar et al. (2025), Aurora — the model we start with, including its fine-tuning.",
   "<b>4.</b> Hu et al. (2021), LoRA — short and essential.",
   "<b>5.</b> Glahn and Lowry (1972), MOS — why statistical correction is a high bar.",
   "<b>6.</b> Mardani et al. (2025) CorrDiff and Pathak et al. (2024) StormCast — regional diffusion.",
   "<b>7.</b> The Vernier paper (2026) — Part B."])

# =====================================================================
PART("Appendix: Reference")
H1("Glossary")
gl = [
    ("Activation checkpointing", "Saving only some intermediate values in training and recomputing the rest, to save memory."),
    ("Analysis", "Best estimate of the current atmosphere, blending observations with a short forecast."),
    ("ASOS", "Automated Surface Observing System; US airport weather stations."),
    ("Autoregressive", "Producing a long forecast by repeatedly feeding a model its own output."),
    ("Backfill", "Slurm running short jobs in gaps reserved for bigger ones."),
    ("bf16", "16-bit 'brain' floating point; same range as 32-bit with less precision."),
    ("Bilinear interpolation", "Estimating a value at a point from the four surrounding grid values."),
    ("Block bootstrap", "Bootstrap that resamples blocks (here days) to respect correlation."),
    ("Boundary layer", "Lowest 0.5–2 km of the atmosphere, directly affected by the surface."),
    ("Climatology", "The typical value for a place and time (here: month × hour of day)."),
    ("Common sample", "Scoring all models only on the cases every model forecast."),
    ("CRPS", "Continuous ranked probability score; MAE generalised to probabilistic forecasts."),
    ("Data assimilation", "Combining observations with a model to estimate the atmospheric state."),
    ("Diffusion model", "A generative model that creates samples by gradually removing noise."),
    ("Distribution shift", "Applying a model to inputs that differ from its training data."),
    ("Downscaling", "Turning coarse-resolution information into fine-resolution information."),
    ("Effective resolution", "The smallest feature a model actually represents; several grid spacings."),
    ("ERA5", "ECMWF's hourly global reanalysis since 1940 at 0.25°."),
    ("Fine-tuning", "Continuing training of a pre-trained model on new data."),
    ("Foundation model", "A large model pre-trained broadly and adapted to many tasks."),
    ("GNN", "Graph neural network; passes messages along the edges of a graph or mesh."),
    ("HRRR", "NOAA's hourly-updated 3 km US forecast model."),
    ("Hindcast", "A forecast made now for a past date, for testing or training."),
    ("Leakage", "Test-set information reaching training, inflating scores."),
    ("Lead time", "How far ahead a forecast is valid, from its start time."),
    ("LoRA", "Low-rank adaptation: training small low-rank updates to frozen weights."),
    ("METAR", "The standard coded aviation weather report."),
    ("MOS", "Model Output Statistics: regression from model output to observations."),
    ("Persistence", "Forecasting that the weather will be the same as it was (here, 24 h ago)."),
    ("Reanalysis", "A consistent historical record produced by re-running one DA system over the past."),
    ("Representativeness error", "Mismatch between a grid-box average and a point measurement."),
    ("Ridge regression", "Linear regression with a penalty on large coefficients."),
    ("Roughness length (z0)", "Surface parameter in the log wind profile; larger for rougher ground."),
    ("Skill score", "Error relative to a reference forecast."),
    ("Slurm", "The job scheduler used on FarmShare and most clusters."),
    ("Swin Transformer", "Transformer that attends within shifted local windows."),
    ("u, v", "Eastward and northward wind components."),
]
T(["Term", "Meaning"], gl, [1.8, 4.5])

H1("Formula sheet")
T(["Quantity", "Formula"], [
    ["Speed from components", "S = √(u² + v²)"],
    ["Direction (from, compass)", "θ = (270° − atan2(v, u)) mod 360°"],
    ["Components from S, θ", "u = −S sin θ,  v = −S cos θ"],
    ["Wrapped difference", "Δ = (a − b + 180°) mod 360° − 180°"],
    ["Log-law height adjustment", "S(z2) = S(z1) · ln(z2/z0) / ln(z1/z0)"],
    ["Knots to m/s", "1 kt = 1852 / 3600 m/s ≈ 0.5144 m/s"],
    ["Vector RMSE", "√ mean[(u<sub>f</sub> − u<sub>o</sub>)² + (v<sub>f</sub> − v<sub>o</sub>)²]"],
    ["Skill score", "1 − E<sub>model</sub> / E<sub>reference</sub>"],
    ["LoRA update", "W' = W + (α/r) B A,  B ∈ ℝ<super>d×r</super>,  A ∈ ℝ<super>r×k</super>"],
    ["Adam training memory", "≈ 16 bytes × trained parameters + activations"],
    ["Ridge objective", "Σ(y − Xβ)² + λ Σβ²"],
    ["Great-circle distance", "2R · asin √( sin²(Δφ/2) + cos φ1 cos φ2 sin²(Δλ/2) ),  R = 6371 km"],
], [2.0, 4.3])

H1("Reading list")
refs = [
    "Battaglia, P. W., et al. (2018). Relational inductive biases, deep learning, and graph networks. <i>arXiv:1806.01261</i>.",
    "Ben Bouallègue, Z., et al. (2024). The rise of data-driven weather forecasting: a first statistical assessment of machine learning-based weather forecasts in an operational-like context. <i>Bulletin of the American Meteorological Society</i>, 105(6).",
    "Bi, K., et al. (2023). Accurate medium-range global weather forecasting with 3D neural networks (Pangu-Weather). <i>Nature</i>, 619, 533–538.",
    "Bodnar, C., et al. (2025). A foundation model for the Earth system (Aurora). <i>Nature</i>. Preprint arXiv:2405.13063.",
    "Bonev, B., et al. (2023). Spherical Fourier neural operators: learning stable dynamics on the sphere. <i>ICML 2023</i>.",
    "Dowell, D. C., et al. (2022). The High-Resolution Rapid Refresh (HRRR): an hourly updating convection-allowing forecast model. Part I. <i>Weather and Forecasting</i>, 37(8), 1371–1395.",
    "Efron, B. (1979). Bootstrap methods: another look at the jackknife. <i>Annals of Statistics</i>, 7(1), 1–26.",
    "Fisher, N. I. (1993). <i>Statistical Analysis of Circular Data</i>. Cambridge University Press.",
    "Forthofer, J. M., Butler, B. W., and Wagenbrenner, N. S. (2014). A comparison of three approaches for simulating fine-scale surface winds in support of wildland fire management (WindNinja). <i>International Journal of Wildland Fire</i>, 23(7), 969–981.",
    "Gelaro, R., et al. (2017). The Modern-Era Retrospective Analysis for Research and Applications, Version 2 (MERRA-2). <i>Journal of Climate</i>, 30(14), 5419–5454.",
    "Glahn, H. R., and Lowry, D. A. (1972). The use of Model Output Statistics (MOS) in objective weather forecasting. <i>Journal of Applied Meteorology</i>, 11(8), 1203–1211.",
    "Hersbach, H., et al. (2020). The ERA5 global reanalysis. <i>Quarterly Journal of the Royal Meteorological Society</i>, 146(730), 1999–2049.",
    "Ho, J., Jain, A., and Abbeel, P. (2020). Denoising diffusion probabilistic models. <i>NeurIPS 2020</i>.",
    "Hoerl, A. E., and Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. <i>Technometrics</i>, 12(1), 55–67.",
    "Hu, E. J., et al. (2021). LoRA: Low-rank adaptation of large language models. <i>arXiv:2106.09685</i> (ICLR 2022).",
    "Jaegle, A., et al. (2021). Perceiver: general perception with iterative attention. <i>ICML 2021</i>.",
    "Karras, T., et al. (2022). Elucidating the design space of diffusion-based generative models (EDM). <i>NeurIPS 2022</i>.",
    "Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. <i>Annals of Statistics</i>, 17(3), 1217–1241.",
    "Lam, R., et al. (2023). Learning skillful medium-range global weather forecasting (GraphCast). <i>Science</i>, 382(6677), 1416–1421.",
    "Lang, S., et al. (2024). AIFS — ECMWF's data-driven forecasting system. <i>arXiv:2406.01465</i>.",
    "Le Toumelin, L., et al. (2023). Emulating the adaptation of wind fields to complex terrain with deep learning (DEVINE). <i>Artificial Intelligence for the Earth Systems</i>, 2(1).",
    "Li, Z., et al. (2021). Fourier neural operator for parametric partial differential equations. <i>ICLR 2021</i>.",
    "Liu, Z., et al. (2021). Swin Transformer: hierarchical vision transformer using shifted windows. <i>ICCV 2021</i>.",
    "Mardani, M., et al. (2025). Residual corrective diffusion modeling for km-scale atmospheric downscaling (CorrDiff). <i>Communications Earth and Environment</i>. Preprint arXiv:2309.15214.",
    "Murphy, A. H. (1993). What is a good forecast? An essay on the nature of goodness in weather forecasting. <i>Weather and Forecasting</i>, 8(2), 281–293.",
    "Pathak, J., et al. (2022). FourCastNet: a global data-driven high-resolution weather model using adaptive Fourier neural operators. <i>arXiv:2202.11214</i>.",
    "Pathak, J., et al. (2024). Kilometer-scale convection allowing model emulation using generative diffusion modeling (StormCast). <i>arXiv:2408.10958</i>.",
    "Price, I., et al. (2025). Probabilistic weather forecasting with machine learning (GenCast). <i>Nature</i>, 637, 84–90.",
    "Rasp, S., et al. (2024). WeatherBench 2: a benchmark for the next generation of data-driven global weather models. <i>Journal of Advances in Modeling Earth Systems</i>, 16. Preprint arXiv:2308.15560.",
    "Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. <i>Ecography</i>, 40(8), 913–929.",
    "Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: convolutional networks for biomedical image segmentation. <i>MICCAI 2015</i>.",
    "Schmude, J., et al. (2024). Prithvi WxC: foundation model for weather and climate. <i>arXiv:2409.13598</i>.",
    "Skamarock, W. C. (2004). Evaluating mesoscale NWP models using kinetic energy spectra. <i>Monthly Weather Review</i>, 132(12), 3019–3032.",
    "Stull, R. B. (1988). <i>An Introduction to Boundary Layer Meteorology</i>. Kluwer.",
    "Vaswani, A., et al. (2017). Attention is all you need. <i>NeurIPS 2017</i>.",
    "Vernier (Ai2, 2026). Learning to resolve subkilometer surface weather from observations. <i>arXiv:2611.39922</i> (verify).",
    "Wilks, D. S. (2019). <i>Statistical Methods in the Atmospheric Sciences</i>, 4th ed. Elsevier. (The standard reference for forecast verification.)",
]
for r in refs:
    story.append(para(r, "ref"))
P("Software and data: Microsoft Aurora (github.com/microsoft/aurora); ECMWF Anemoi (anemoi.readthedocs.io); NVIDIA "
  "PhysicsNeMo and Earth2Studio; Ai2 Vernier (github.com/allenai/Vernier); Iowa Environmental Mesonet ASOS archive "
  "(mesonet.agron.iastate.edu); Copernicus Climate Data Store (cds.climate.copernicus.eu); NOAA HRRR on AWS Open Data; "
  "FarmShare documentation (docs.farmshare.stanford.edu).")

# ------------------------------------------------------------------ build ---
doc = Doc(OUT)
doc.multiBuild(story)
if MISSING:
    print("MISSING GLYPHS:", "".join(sorted(MISSING)))
print("wrote", OUT)
