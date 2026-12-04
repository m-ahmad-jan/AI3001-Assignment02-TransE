"""Builds 23P-3007/report.pdf. Numbers were copied from results.json, dev/part3_experiments.py
and dev/per_direction.py (seed 0) -- rerun those to check them."""
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import mm

body = ParagraphStyle("b", fontName="Helvetica", fontSize=10, leading=13, spaceAfter=4)
h = ParagraphStyle("h", parent=body, fontName="Helvetica-Bold", fontSize=11, spaceBefore=5, spaceAfter=3)
title = ParagraphStyle("t", parent=body, fontName="Helvetica-Bold", fontSize=13, leading=16, spaceAfter=1)
sub = ParagraphStyle("s", parent=body, fontSize=9, textColor=colors.HexColor("#444444"), spaceAfter=5)
P = lambda t, s=body: Paragraph(t, s)

def table(rows, widths):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 9.5), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8ECF2")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9AA5B4")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]))
    return t

t1 = table([["Relation", "spouseOf", "parentOf", "childOf", "grandparentOf", "livesIn", "hasResident"],
            ["Filtered MRR", "0.410", "0.905", "0.931", "0.940", "0.595", "0.563"]],
           [mm*w for w in (24, 22, 22, 22, 30, 22, 26)])
t2 = table([["Model", "Full MRR", "Full H@1", "Full H@3", "Clean MRR", "Clean H@1", "Clean H@3"],
            ["Rule baseline", "0.848", "0.846", "0.846", "0.016", "0.000", "0.000"],
            ["TransE", "0.727", "0.585", "0.853", "0.544", "0.357", "0.690"]],
           [24*mm] + [24*mm]*6)
t3 = table([["(learning rate, margin)", "(0.05, 2)", "(0.01, 1)", "(0.01, 2) default", "Best - worst"],
            ["Full-test MRR", "0.197", "0.559", "0.727", "0.530"]],
           [38*mm, 26*mm, 26*mm, 32*mm, 26*mm])

story = [
    P("AI3001 Assignment 2: TransE on My Own Knowledge Graph", title),
    P("Roll number 23P-3007 &nbsp;|&nbsp; Pack 8bc170765f &nbsp;|&nbsp; 548 train / 136 test triples, 132 entities, "
      "6 relations &nbsp;|&nbsp; dim 50, 400 epochs, batch 64, seed 0, filtered ranks with average ties (272 queries)", sub),

    P("Leakage", h),
    P("115 of the 136 test triples (<b>84.6%</b>) can be derived from training by the inverse/symmetric rules or the "
      "grandparent composition. Only <b>21</b> test triples are clean. Leakage is high for every relation "
      "(from 11/14 for grandparentOf to 29/33 for childOf)."),

    P("Table 1: TransE filtered MRR per relation (full test set)", h), t1, Spacer(1, 3),
    P("Table 2: Rule baseline vs TransE (TransE trained once; only the test triples change)", h), t2, Spacer(1, 3),
    P("Table 3: Tuning (seed 0, all else default)", h), t3, Spacer(1, 4),

    P("1. Relation patterns", h),
    P("<b>spouseOf (0.410, worst).</b> It is symmetric. TransE needs a + r = b and b + r = a, which forces r to be "
      "about 0 and spouses to sit on the same point, so a spouse cannot be separated from other close candidates. "
      "<b>livesIn (0.595) and hasResident (0.563).</b> livesIn is many-to-one: each place has on average 15.5 residents. "
      "TransE fails exactly on the 'many' side: the query (?, livesIn, place) gets MRR 0.458 and (place, hasResident, ?) "
      "gets 0.376, while the 'one' side gets 0.732 and 0.750. Exact translation would put all 15 residents on one "
      "point, which fights with keeping family members apart. "
      "<b>parentOf / childOf (0.905 / 0.931).</b> These are antisymmetric and inverses of each other; TransE can "
      "represent this with r_child = -r_parent, and it does well."),

    P("2. Trust", h),
    P("I would trust a single 'model A beats model B' result very little. Changing only the learning rate and margin "
      "moved my MRR by 0.53. Changing only the random seed (seeds 0-4, default settings) moved it between 0.714 and "
      "0.774. On top of that, the benchmark itself is mostly leakage: a rule with no learning beats TransE on the full "
      "test set (0.848 vs 0.727) but collapses to 0.016 on the clean set, where TransE drops to 0.544. A fair claim "
      "needs several seeds, equal tuning for both models and a check for leakage. "
      "<b>Predictions:</b> prediction 3 was wrong: I guessed a full-test MRR of 0.35-0.55 and got 0.727 (the drop on "
      "the clean set was right). Prediction 1 (spouseOf lowest) was right, and prediction 2 (about 80% derivable) was "
      "close to the real 84.6%."),

    P("3. Open question", h),
    P("grandparentOf has the highest MRR (0.940), even though it is many-to-many (2.86 grandchildren per grandparent "
      "on average) and needs a two-step composition. parentOf has fewer tails per head (1.62) and is a single step, "
      "yet scores lower (0.905). I cannot explain why the harder-looking relation is the easiest for TransE here."),

    P("Tools", h),
    P("Python 3 and NumPy only (no ML libraries). I used Claude (Anthropic's AI assistant) to help implement and debug "
      "the TODO functions in transe.py, write test scripts (slide update example, ranking ties, reproducibility, "
      "loss curve), check my Part 1 answers, and draft this report. All numbers come from running my transe.py on my "
      "pack; I checked the results and can explain the code."),
]
SimpleDocTemplate("23P-3007/report.pdf", pagesize=A4, leftMargin=16*mm, rightMargin=16*mm,
                  topMargin=13*mm, bottomMargin=12*mm, title="AI3001 A2 report 23P-3007").build(story)
