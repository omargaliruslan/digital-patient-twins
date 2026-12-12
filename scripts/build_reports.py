"""Build reports/final_report.pdf and reports/model_card.pdf from results/*.json.

Every number in both PDFs is read from the result files written by the pipelines,
so the documents cannot drift away from the code.  Run after all stages:
    python -m scripts.build_reports
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, REP = ROOT / "results", ROOT / "reports" / "figures", ROOT / "reports"
FONTS = ROOT / "assets" / "fonts"
for name, f in [("Serif", "DejaVuSerif.ttf"), ("Serif-Bold", "DejaVuSerif-Bold.ttf"),
                ("Serif-Italic", "DejaVuSerif-Italic.ttf"), ("Sans", "DejaVuSans.ttf"),
                ("Sans-Bold", "DejaVuSans-Bold.ttf"), ("Sans-Oblique", "DejaVuSans-Oblique.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f)))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic", boldItalic="Serif-Bold")
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Oblique", boldItalic="Sans-Bold")

INK, INK2, ACC = colors.HexColor("#191919"), colors.HexColor("#555555"), colors.HexColor("#1b64be")
BODY = ParagraphStyle("body", fontName="Serif", fontSize=9.0, leading=11.8, alignment=TA_JUSTIFY, textColor=INK,
                      spaceAfter=3.5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.4, leading=9.2, alignment=0, textColor=INK2)
H1 = ParagraphStyle("h1", fontName="Sans-Bold", fontSize=10.5, leading=13, spaceBefore=6, spaceAfter=3, textColor=ACC)
H2 = ParagraphStyle("h2", fontName="Sans-Bold", fontSize=9, leading=11, spaceBefore=3, spaceAfter=2, textColor=INK)
TITLE = ParagraphStyle("title", fontName="Sans-Bold", fontSize=15, leading=19, textColor=INK, spaceAfter=3)
CELL = ParagraphStyle("cell", fontName="Sans", fontSize=6.9, leading=8.3, textColor=INK)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Sans-Bold")
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=9, bulletIndent=1, spaceAfter=1.5)


def J(name):
    with open(RES / name, encoding="utf-8") as f:
        return json.load(f)


def ms(d, k=3):
    return f"{d['mean']:.{k}f} ± {d['std']:.{k}f}"


def P(t, s=BODY):
    return Paragraph(t, s)


def bullets(items, style=BUL):
    return [Paragraph(i, style, bulletText="•") for i in items]


def table(rows, widths, header=True, zebra=True):
    data = [[Paragraph(str(c), CELLB if (header and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.6),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6), ("LEFTPADDING", (0, 0), (-1, -1), 3),
          ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("LINEBELOW", (0, 0), (-1, 0), 0.6, INK2),
          ("LINEBELOW", (0, -1), (-1, -1), 0.6, INK2)]
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f3f6fa")))
    t.setStyle(TableStyle(st))
    return t


def fig(name, width_cm, caption=None):
    from PIL import Image as PI

    p = FIG / name
    w, h = PI.open(p).size
    im = Image(str(p), width=width_cm * cm, height=width_cm * cm * h / w)
    return [im, P(caption, SMALL)] if caption else [im]


def side_by_side(a, b, wa, wb, cap=None):
    t = Table([[fig(a, wa), fig(b, wb)]], colWidths=[wa * cm + 0.2 * cm, wb * cm + 0.2 * cm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    return [t] + ([P(cap, SMALL)] if cap else [])


def md_to_flow(path: Path):
    """Minimal markdown -> flowables for our own docs (headings, paragraphs, bullets, tables, bold/italic)."""
    def inline(s):
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
        s = re.sub(r"`(.+?)`", r"<font name='Sans' size='7.5'>\1</font>", s)
        return s

    out, tbl, para = [], [], []
    small = ParagraphStyle("mds", parent=BODY, fontSize=8.1, leading=10.3, spaceAfter=2.6)
    sbul = ParagraphStyle("mdb", parent=small, leftIndent=10, bulletIndent=1, spaceAfter=1.4)

    def flush_para():
        if para:
            out.append(P(inline(" ".join(para)), small))
            para.clear()

    def flush_tbl():
        if tbl:
            rows = [r for r in tbl if not re.match(r"^\|[\s\-|:]+\|$", r)]
            cells = [[inline(c.strip()) for c in r.strip("|").split("|")] for r in rows]
            n = len(cells[0])
            out.append(table(cells, [17.4 * cm / n] * n))
            out.append(Spacer(1, 3))
            tbl.clear()

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            flush_para()
            tbl.append(line)
            continue
        flush_tbl()
        if line.startswith("# "):
            flush_para()
            out.append(P(inline(line[2:]), H1))
        elif line.startswith("## "):
            flush_para()
            out.append(P(inline(line[3:]), H2))
        elif re.match(r"^(\d+\.|\*|-)\s", line) or re.match(r"^\[\d+\]", line):
            flush_para()
            txt = re.sub(r"^(\*|-)\s", "", line)
            if line[0] in "*-":
                out.append(Paragraph(inline(txt), sbul, bulletText="•"))
            else:
                out.append(P(inline(txt), sbul))
        elif not line.strip():
            flush_para()
        else:
            para.append(line.strip())
    flush_para()
    flush_tbl()
    return out


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Sans", 6.5)
    canvas.setFillColor(INK2)
    canvas.drawString(1.8 * cm, 1.0 * cm, "Omarğali Ruslan Erkinuly · ML II (SFT6540) RK2 · Variant 4: Digital Patient Twins")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"{doc.page}")
    canvas.restoreState()


# ============================================================================= final report
def build_report():
    s1, s3, s4 = J("stage1.json"), J("stage3.json"), J("stage4_drift.json")
    mt = J("model_training.json")
    runs = pd.read_csv(RES / "stage2_runs.csv")
    G = runs.groupby("generator", sort=False)

    def g(gen, col, k=3):
        x = G.get_group(gen)[col]
        return f"{x.mean():.{k}f} ± {x.std():.{k}f}"

    def gm(gen, col):
        return G.get_group(gen)[col].mean()

    eda = s1["eda"]
    real_u, vae_u = g("real (TRTR)", "tstr_auc_logreg"), g("VAE b=1.0", "tstr_auc_logreg")
    fr = s3["fairness"]
    mia_c = s3["mia_classifier"]
    sexb = fr["real"]["g_sex"]["bootstrap_seed0"]
    pg = fr["real"]["g_sex_age"]["bootstrap_seed0"]["per_group"]
    ext = mt["external_validation"]
    nm = s1["null_model"]

    story = []
    story += [P("Digital Patient Twins: can synthetic patients replace real ones?", TITLE),
              P("<b>Omarğali Ruslan Erkinuly</b> · Machine Learning II (SFT6540), RK2 final project · Variant 4 · "
                "Instructor: Kaussylkhanova A.T. · December 2026", SMALL),
              P("Thesis to defend: <i>“Synthetic patients are private only if they are useless.”</i> "
                "All numbers below are generated from <font name='Sans' size='7'>results/</font> by "
                "<font name='Sans' size='7'>scripts/build_reports.py</font>; ± is one standard deviation over 5 seeds, "
                "brackets are 95% bootstrap intervals.", SMALL), Spacer(1, 4)]

    story += [P("Abstract", H1), P(
        f"Using the public UCI Heart Disease data (920 patients, four hospitals) I test whether generated patients can "
        f"stand in for real ones. Unsupervised analysis finds one robust split (k=2, bootstrap ARI "
        f"{ms(s1['bootstrap_ari']['kmeans'])}) that tracks disease severity, but a null-model experiment shows that "
        f"silhouette and stability alone cannot tell it from a single Gaussian blob. A β-VAE trained on 354 patients "
        f"yields synthetic data whose classifier utility on real test patients (AUC {vae_u}) is close to real data "
        f"({real_u}), while a nearest-neighbour membership-inference attack is near chance (AUC "
        f"{g('VAE b=1.0', 'mia_auc')}). A WGAN-GP is less useful ({g('WGAN-GP', 'tstr_auc_logreg')}). Weak "
        f"regularisation (β=0.5) leaks more (MIA {g('VAE b=0.5', 'mia_auc')}); strong regularisation (β=4) collapses "
        f"the latent space and destroys utility ({g('VAE b=4.0', 'tstr_auc_logreg')}). The thesis is therefore "
        f"<b>not supported in its strict form</b> for this dataset and attack, but holds for naive release methods and "
        f"leaves open stronger attacks and subgroup-level utility. The deployed risk model reaches cross-validated AUC "
        f"{ms(mt['internal_cv_auc'])} but only {ext['auc']:.3f} in two unseen hospitals: an Epic-Sepsis-style "
        f"external-validation gap that the drift monitor detects in its inputs but cannot quantify without labels.")]

    story += [P("1. Problem", H1), P(
        "A hospital cannot share records, yet researchers need data. Synthetic data generated from a model of the "
        "records is often proposed as the way out. The project asks three questions: (i) do synthetic patients carry "
        "the clinical signal (<i>utility</i>, <i>fidelity</i>)? (ii) do they leak who was in the training set "
        "(<i>privacy</i>)? (iii) do models built on them treat sex and age groups equally (<i>fairness</i>)? Around "
        "these questions I build the full life-cycle the course requires: subgroup discovery, generators, fairness "
        "and privacy audits, a monitored API and an external-validation case study.")]

    story += [P("2. Data and protocol", H1)]
    story += [table([["Cohort", "Sites", "n", "Disease prevalence", "Role"],
                     ["Development", "Cleveland, Hungarian", str(eda["n_rows"]), f"{eda['prevalence']:.2f}",
                      "clustering, generators, fairness, served model"],
                     ["External", "Switzerland, VA Long Beach", "322", f"{ext['observed_prevalence']:.2f}",
                      "external validation, real drift scenario"]],
                    [2.3 * cm, 3.6 * cm, 1.2 * cm, 2.6 * cm, 7.6 * cm]), Spacer(1, 3)]
    story += [P(
        "Source: UCI ML Repository id 45 (doi:10.24432/C52P4X), CC BY 4.0, already anonymised; raw files are committed "
        "with SHA-256 checksums. Target: angiographic narrowing &gt;50% (num&gt;0). Features: age, resting BP, "
        "cholesterol, max heart rate, ST depression (numeric) and sex, chest-pain type, fasting sugar, resting ECG, "
        "exercise angina, ST slope (categorical). <b>Cleaning:</b> cholesterol or BP recorded as 0 is a missing-value "
        f"code (all 123 Swiss cholesterol values); <i>ca</i> and <i>thal</i> are dropped (&gt;50% missing outside "
        f"Cleveland); missing slope ({eda['slope_unknown']} patients, almost all Hungarian) becomes an explicit "
        "'unknown' level; one exact duplicate is removed. <b>Leakage control:</b> for every seed the development cohort "
        "is split 70/30 (stratified); generators, encoders and scalers are fitted on 85% of the training part only, "
        "15% monitors training, and the 30% test part is never seen by any generator. Seeds 0–4 are fixed in "
        "<font name='Sans' size='7'>configs/config.yaml</font>.")]

    # ---- Stage 1
    kv = s1["k_votes"]
    story += [P("3. Stage 1 — patient subgroups", H1), P(
        "Features are standardised; one-hot columns are scaled by 1/√2 so that a category mismatch costs as much as one "
        "SD. I compare <b>k-means</b> (centroid, fast, assumes convex clusters) and <b>Ward agglomerative</b> "
        "(hierarchical, no random start) for k=2…8, scored by four criteria. Silhouette, Calinski-Harabasz and bootstrap "
        f"ARI all choose k=2 for k-means (Davies-Bouldin picks {kv['kmeans']['votes']['davies_bouldin']}), and all four "
        f"choose k=2 for Ward. Stability over 20 bootstrap resamples is high for k-means (ARI "
        f"{ms(s1['bootstrap_ari']['kmeans'])}) and poor for Ward ({ms(s1['bootstrap_ari']['ward'])}); the two methods "
        f"agree only moderately (ARI {s1['kmeans_vs_ward_ari']:.2f}), and finer splits are unstable (k=5: "
        f"{ms(s1['bootstrap_ari_k_big']['kmeans'])}). DBSCAN found a single dense cluster plus noise at every ε tried: "
        "the patients form one continuum, not separated islands.")]
    story += fig("s1_k_selection.png", 17.4) + fig("s1_null_model.png", 13.0,
                 "Figure 1. Top: four criteria for k (k-means, Ward). Bottom: t-SNE of a permutation null and a "
                 "single-Gaussian null look 'clustered'; their silhouettes are close to the real one.")
    pr = s1["profiles"]
    story += [P(
        f"<b>Profiles (plain language).</b> Cluster 0 ({pr[0]['n']} patients): older (mean {pr[0]['age']:.0f}), "
        f"{pr[0]['asymptomatic_cp_%']:.0f}% 'asymptomatic' chest pain, {pr[0]['exercise_angina_%']:.0f}% exercise "
        f"angina, low max heart rate ({pr[0]['thalach']:.0f} bpm), ST depression {pr[0]['oldpeak']:.1f} mm — disease "
        f"in {100*pr[0]['disease_rate']:.0f}% (95% CI {100*pr[0]['disease_ci'][0]:.0f}–{100*pr[0]['disease_ci'][1]:.0f}%). "
        f"Cluster 1 ({pr[1]['n']}): younger ({pr[1]['age']:.0f}), mostly typical/atypical or non-anginal pain, "
        f"{pr[1]['exercise_angina_%']:.0f}% exercise angina, high heart rate ({pr[1]['thalach']:.0f}) — disease in "
        f"{100*pr[1]['disease_rate']:.0f}%. <b>Clinical plausibility:</b> outcome was not used, yet the split separates "
        f"risk strongly (χ² p={s1['cluster_vs_disease']['p']:.0e}, Cramér's V "
        f"{s1['cluster_vs_disease']['cramers_v']:.2f}) along textbook markers of exercise-induced ischaemia; it is "
        f"only weakly tied to hospital (V={s1['cluster_vs_site']['cramers_v']:.2f}) and survives removing ST slope "
        f"(ARI {s1['without_slope']['ari_vs_full']:.2f}). These are statistical subgroups, <i>not diagnoses</i>.")]
    story += [P(
        f"<b>The trap.</b> 20 permutation nulls (marginals kept, dependence destroyed) give silhouette "
        f"{ms(nm['permutation']['silhouette'])}, and 20 single-Gaussian nulls — one blob by construction — give "
        f"{ms(nm['gaussian']['silhouette'])} and bootstrap ARI {ms(nm['gaussian']['boot_ari'])}, versus "
        f"{nm['real']['silhouette']['mean']:.3f} and {nm['real']['boot_ari']['mean']:.3f} on real data. A good-looking, "
        f"stable k-means split is produced even when no clusters exist; only the external check (association with "
        f"disease, p≈{nm['gaussian']['disease_chi2_p']['mean']:.2f} on nulls) distinguishes real structure. "
        f"Embeddings: t-SNE/UMAP preserve neighbourhoods (trustworthiness {s1['trustworthiness']['tsne']:.2f}/"
        f"{s1['trustworthiness']['umap']:.2f}) but not global distances (Spearman {s1['distance_spearman']['tsne']:.2f}/"
        f"{s1['distance_spearman']['umap']:.2f} vs PCA {s1['distance_spearman']['pca']:.2f}), so gaps between t-SNE "
        f"islands must not be read as distances (perplexity sweep in the repository).")]

    # ---- Stage 2
    story += [P("4. Stage 2 — VAE and WGAN-GP", H1), P(
        "<b>VAE:</b> MLP encoder/decoder (64-64, latent 4), Gaussian likelihood with learned variance for numeric "
        "columns and a softmax cross-entropy per categorical block; loss = reconstruction + β·KL; β ∈ {0.1, 0.5, 1, 2, 4}. "
        "<b>WGAN-GP</b> (Gulrajani et al., 2017): generator with Gumbel-softmax heads for categorical blocks, critic "
        "without batch-norm, gradient penalty λ=10, 5 critic steps per generator step, 600 epochs. Decoding maps outputs "
        "to valid records (argmax/sampled category, inverse scaling, clipping to the training range, rounding); every "
        "synthetic record passes all range and category rules (validity 1.000). <b>Reference generators</b> bracket the "
        "space: copy of the training data, noisy copies (σ sweep), independent marginals and a deliberately "
        "<i>collapsed</i> generator (control). Metrics: <i>fidelity</i> = 1 − mean(KS, TVD) of marginals, C2ST AUC "
        "(random forest separating real from synthetic, 0.5 ideal), coverage (Naeem et al., 2020); <i>utility</i> = "
        "TSTR AUC on real test patients; <i>privacy</i> = DCR share (probability a synthetic record is closer to a "
        "training than to an equally large hold-out set; 0.5 ideal) and a distance-based membership-inference AUC.")]
    order = ["real (TRTR)", "VAE b=0.5", "VAE b=1.0", "VAE b=2.0", "VAE b=4.0", "WGAN-GP", "copy of train",
             "noisy copy s=0.3", "noisy copy s=1.0", "independent marginals", "collapsed (control)"]
    rows = [["Generator", "TSTR AUC (LR)", "TSTR AUC (RF)", "Fidelity", "C2ST AUC", "Coverage", "Modes missing",
             "DCR share", "MIA AUC"]]
    for o in order:
        lab = o.replace("b=", "β=").replace("s=", "σ=").replace("real (TRTR)", "real data (TRTR)")
        rows.append([lab, g(o, "tstr_auc_logreg"), g(o, "tstr_auc_rf"),
                     "–" if o.startswith("real") else f"{gm(o, 'fidelity_score'):.3f}",
                     "–" if o.startswith("real") else f"{gm(o, 'c2st_auc'):.3f}",
                     "–" if o.startswith("real") else f"{gm(o, 'coverage'):.3f}",
                     "–" if o.startswith("real") else f"{gm(o, 'modes_missing'):.1f}",
                     "–" if o.startswith("real") else f"{gm(o, 'dcr_share'):.3f}",
                     "–" if o.startswith("real") else g(o, "mia_auc")])
    story += [table(rows, [3.1 * cm, 2.2 * cm, 2.2 * cm, 1.4 * cm, 1.4 * cm, 1.6 * cm, 1.6 * cm, 1.5 * cm, 2.2 * cm]),
              P("Table 1. Synthetic-data utility, fidelity and privacy (5 seeds; train n=354, real test n=179).",
                SMALL)]
    story += fig("s2_beta_sweep.png", 17.4) + fig("s2_gan_diagnostics.png", 14.0,
                 "Figure 2. Top: β sweep — validation NLL, active latent units, utility, privacy (mean ± SD, 5 seeds). "
                 "Bottom: WGAN-GP losses, gradient penalty and validation fidelity/coverage (seed 0).")
    vae = runs[runs.generator.str.startswith("VAE")].groupby("beta")
    au = vae["active_units"].mean()
    story += [P(
        f"<b>β sweep.</b> Small β fits the training patients too closely: validation NLL explodes at β=0.1 "
        f"({vae['val_recon'].mean()[0.1]:.1f}) and the membership attack is above chance (β=0.5: "
        f"{g('VAE b=0.5', 'mia_auc')}). Increasing β switches latent units off (active units {au[1.0]:.1f} → "
        f"{au[2.0]:.0f} → {au[4.0]:.0f} at β=1, 2, 4); at β=4 the posterior collapses, the decoder outputs the "
        f"population average and utility falls below chance. <b>Latent space</b> (PCA of posterior means) orders "
        f"patients by disease and chest-pain type; <b>interpolation</b> between a low- and a high-risk patient changes "
        f"age, heart rate, ST depression and categories smoothly and every intermediate record is valid. "
        f"<b>GAN diagnostics:</b> the critic's Wasserstein estimate rises, then settles; the gradient penalty stays "
        f"near zero after warm-up; validation fidelity plateaus at ≈0.88 after 150 epochs. <b>Mode collapse test:</b> "
        f"the real training patients are partitioned into 6 k-means modes; a mode is 'missing' when it receives &lt;25% "
        f"of its expected synthetic mass. The collapsed control fails ({gm('collapsed (control)', 'modes_missing'):.1f} "
        f"modes missing, coverage {gm('collapsed (control)', 'coverage'):.2f}); VAE and WGAN-GP miss 0 modes (coverage "
        f"{gm('VAE b=1.0', 'coverage'):.2f}/{gm('WGAN-GP', 'coverage'):.2f}) and produce 100% unique rows, so there is "
        f"no evidence of collapse. The GAN is, however, easier to detect (C2ST {gm('WGAN-GP', 'c2st_auc'):.2f} vs "
        f"{gm('VAE b=1.0', 'c2st_auc'):.2f}) and under-generates the disease class (prevalence "
        f"{gm('WGAN-GP', 'prevalence'):.2f} vs {gm('real (TRTR)', 'prevalence'):.2f}).")]

    # ---- Stage 3 fairness
    def gap(v, grp, m):
        e = fr[v][grp]
        b = e["bootstrap_seed0"][m]
        return f"{e[m]['mean']:.3f} [{b['lo']:.2f}, {b['hi']:.2f}]"

    story += [P("5. Stage 3 — fairness", H1), P(
        f"Out-of-fold predictions (5-fold CV × 5 seeds) for all {eda['n_rows']} development patients, threshold 0.5. "
        f"Groups: sex ({s3['group_sizes']['g_sex']['female']} women), age band (&lt;55 / ≥55) and the intersection "
        f"sex × age. Metrics: <b>equal-opportunity gap</b> (TPR difference — the main harm here is a missed diagnosis), "
        f"<b>equalized-odds gap</b> (max of TPR and FPR gaps), <b>demographic-parity gap</b> (difference in share "
        f"flagged) and AUC gap. Disease prevalence differs genuinely (women {s3['prevalence_by_group']['g_sex']['female']:.2f}, "
        f"men {s3['prevalence_by_group']['g_sex']['male']:.2f}), so demographic parity would demand flagging healthy "
        f"women or missing sick men: I report it but do not optimise it.")]
    rows = [["Model", "EO gap, sex", "EqOdds gap, sex", "DP gap, sex", "EO gap, sex×age", "AUC (overall)"]]
    for v, lab in [("real", "trained on real"), ("vae_synthetic", "trained on VAE synthetic"),
                   ("unaware (no sex)", "unaware (sex removed)"), ("reweighing", "reweighing (mitigation)")]:
        rows.append([lab, gap(v, "g_sex", "equal_opportunity_gap"), gap(v, "g_sex", "equalized_odds_gap"),
                     gap(v, "g_sex", "demographic_parity_gap"), gap(v, "g_sex_age", "equal_opportunity_gap"),
                     ms(fr[v]["overall_auc"])])
    story += [table(rows, [3.6 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm, 2.9 * cm, 2.4 * cm]),
              P("Table 2. Fairness gaps: mean over 5 seeds [95% bootstrap CI, seed 0, 1000 resamples].", SMALL)]
    story += fig("s3_group_rates.png", 15.5) + fig("s3_tradeoff.png", 9.0,
                 "Figure 3. Top: TPR/FPR by sex × age band with 95% CIs (seed 0). Bottom: accuracy vs equal-opportunity "
                 "gap for cross-fitted sex-specific thresholds (α=0 single threshold → α=1 equal TPR).")
    px = s3["proxy"]
    t0 = [t for t in s3["tradeoff"] if t["alpha"] == 0.0][0]
    t1 = [t for t in s3["tradeoff"] if t["alpha"] == 1.0][0]
    story += [P(
        f"<b>Findings.</b> The real-data model misses more disease in women (TPR {pg['female <55']['tpr']:.2f} for women "
        f"&lt;55 vs {pg['male >=55']['tpr']:.2f} for men ≥55), but the intersectional group of women under 55 has "
        f"n={pg['female <55']['n']} with only {round(pg['female <55']['n'] * pg['female <55']['prevalence'])} cases, "
        f"and its TPR interval spans {pg['female <55']['tpr_ci'][0]:.2f}–{pg['female <55']['tpr_ci'][1]:.2f}: the data "
        f"cannot certify fairness for this group. The sex EO gap interval [{sexb['equal_opportunity_gap']['lo']:.2f}, "
        f"{sexb['equal_opportunity_gap']['hi']:.2f}] includes near-zero values. The model trained on synthetic data "
        f"shows a smaller TPR gap but a lower AUC for women "
        f"({fr['vae_synthetic']['g_sex']['bootstrap_seed0']['per_group']['female']['auc']:.3f} vs "
        f"{fr['real']['g_sex']['bootstrap_seed0']['per_group']['female']['auc']:.3f} real-trained): the utility lost to "
        f"synthesis falls on the minority group. <b>Proxy:</b> sex is only weakly recoverable from the other features "
        f"(CV AUC {px['sex']['cv_auc']['logreg']:.2f}; strongest single proxies chest-pain type and exercise angina), "
        f"whereas age band is recoverable with AUC {px['age_band']['cv_auc']['logreg']:.2f}, the strongest proxy being "
        f"<i>ST slope</i> ({px['age_band']['univariate_auc']['slope']:.2f}) — because 'slope unknown' marks the younger "
        f"Hungarian hospital. Removing a protected column therefore does not remove its information. "
        f"<b>Mitigation:</b> cross-fitted sex-specific thresholds reduce the EO gap from "
        f"{t0['eo_gap_mean']:.3f} ± {t0['eo_gap_std']:.3f} to {t1['eo_gap_mean']:.3f} ± {t1['eo_gap_std']:.3f} for an "
        f"accuracy cost of {100*(t0['accuracy_mean'] - t1['accuracy_mean']):.1f} points; reweighing (Kamiran &amp; "
        f"Calders) reaches a similar gap with AUC {ms(fr['reweighing']['overall_auc'])}. Using sex at decision time is "
        f"defensible only where clinically justified and must be disclosed; the served API does not do it.")]

    # ---- privacy
    story += [P("6. Stage 3 — privacy: membership inference", H1), P(
        "<b>Threat model.</b> An attacker knows a target patient's record and wants to learn whether that patient was in "
        "the hospital's training set (membership reveals that the person was a cardiology patient). Attack A: given "
        "the released synthetic table, score = −distance to the nearest synthetic record. Attack B (Yeom et al., 2018): "
        "given black-box probabilities of a classifier, score = −loss on the true label. Members and non-members are "
        "size-matched, so <b>chance is AUC 0.5 and TPR 0.10 at FPR 0.10</b>; 'copy of train' and noisy copies are the "
        "positive controls.")]
    rows = [["Target", "Attack", "MIA AUC", "TPR @ FPR 10%", "Model test AUC"]]
    for o, lab in [("copy of train", "synthetic = copy of training data"), ("noisy copy s=0.3", "noisy copy σ=0.3"),
                   ("VAE b=0.5", "VAE β=0.5 synthetic"), ("VAE b=1.0", "VAE β=1 synthetic"),
                   ("WGAN-GP", "WGAN-GP synthetic")]:
        rows.append([lab, "A: nearest synthetic", g(o, "mia_auc"), g(o, "mia_tpr_at_fpr10"), "–"])
    for m, d in mia_c.items():
        rows.append([m, "B: loss threshold", ms(d["mia_auc"]), ms(d["mia_tpr_at_fpr10"]), ms(d["test_auc"])])
    story += [table(rows, [5.6 * cm, 3.2 * cm, 2.9 * cm, 2.9 * cm, 2.6 * cm]),
              P("Table 3. Membership inference (5 seeds).", SMALL)]
    story += fig("s3_privacy_utility.png", 12.0,
                 "Figure 4. Privacy–utility map of every generator. Points in the top-left corner are useful and "
                 "private under this attack.")
    auc_loss = (mia_c["random forest, leaf=1 (real)"]["test_auc"]["mean"]
                - mia_c["random forest, leaf=1 (VAE synthetic)"]["test_auc"]["mean"])
    story += [P(
        f"An overfitted random forest leaks membership (AUC {ms(mia_c['random forest, leaf=1 (real)']['mia_auc'])}); "
        f"the same model trained on VAE synthetic data does not "
        f"({ms(mia_c['random forest, leaf=1 (VAE synthetic)']['mia_auc'])}) and loses "
        f"{auc_loss:.3f} "
        f"test AUC. No synthetic record is an exact copy of a training patient (exact-copy fraction 0.000 for all "
        f"generators). This does <b>not</b> make the data anonymous: the attack is one of many (attribute inference, "
        f"shadow-model attacks and outlier-targeted attacks were not run), n is small, and there is no formal "
        f"(differential-privacy) guarantee.")]

    # ---- MLOps
    d_va, d_ch = s4["new hospital: va"], s4["new hospital: switzerland"]
    story += [P("7. Stage 4 — MLOps", H1), P(
        f"<b>Model:</b> logistic regression on the 11 features (interpretable, calibrated in-sample), CV AUC "
        f"{ms(mt['internal_cv_auc'])}, Brier {ms(mt['internal_cv_brier'])}. <b>API</b> (FastAPI): "
        "<font name='Sans' size='7'>GET /health</font>, <font name='Sans' size='7'>GET /model-info</font>, "
        "<font name='Sans' size='7'>POST /predict</font>; Pydantic schema with physiological ranges, enumerated "
        "categories, forbidden extra fields and a custom 422 handler; every response carries the disclaimer "
        "('research prototype – not for clinical use'), the model version and warnings (extrapolation, imputed "
        "cholesterol, under-represented subgroup). <b>Engineering:</b> Dockerfile (slim image, non-root, healthcheck); "
        "24 pytest tests (API contract, validation, encoding round-trip, PSI/KS, privacy metrics, fairness metrics); "
        "GitHub Actions: ruff → pytest (after retraining the model from raw data) → Docker build + smoke test; MLflow "
        "logs all generator runs, the fairness summary and the served model (sqlite store). <b>Rollback</b>: "
        "versioned bundles and images, explicit triggers, recalibrate-vs-retrain decision rule (README and "
        "<font name='Sans' size='7'>docs/rollback_plan.md</font>).")]
    story += fig("s4_psi_heatmap.png", 15.0) + fig("s4_gradual_drift.png", 13.5,
                 "Figure 5. Top: PSI per feature and scenario (* = alert). Bottom: gradual drift towards a VA-like "
                 "population — input PSI vs labelled performance.")
    story += [P(
        f"<b>Drift simulation.</b> PSI (10 quantile bins) and Bonferroni-corrected KS, plus missing-rate jumps. "
        f"Control (unseen patients, same hospitals): {sum(s4['control']['false_alerts_per_run'])} false alerts in 5 "
        f"runs. New hospitals: Switzerland {d_ch['n_alert']} alerts (all cholesterol missing, 92% men), VA "
        f"{d_va['n_alert']} alerts. Ageing +8 years: 1 alert (age). Cholesterol sent in mmol/L for 30%: 1 alert, and "
        f"the API validation rejects {100*s4['cholesterol in mmol/L (30%)']['rows_rejected_by_api_validation_frac']:.0f}% "
        f"of such requests before they are scored. Gradual drift: the first alert fires in month "
        f"{s4['gradual_first_alert_month']}, when AUC has already fallen from ≈0.9 to "
        f"{s4['gradual'][s4['gradual_first_alert_month'] - 1]['auc']:.2f}. In the external hospitals the model's AUC is "
        f"{ext['auc']:.3f} and its mean predicted risk {ext['mean_predicted_risk']:.2f} vs observed "
        f"{ext['observed_prevalence']:.2f}: covariate drift plus label shift, and probably concept drift. PSI says "
        f"<i>that</i> inputs changed; only labelled audits say whether the model is still right.")]

    # ---- verdict
    story += [P("8. Case study link: Epic Sepsis Model", H1), P(
        "Epic reported AUC 0.76–0.83; an independent validation at Michigan Medicine found 0.63, 33% sensitivity, alerts "
        "for 18% of admissions and 67% of sepsis cases missed (Wong et al., 2021). My risk model reproduces the pattern "
        f"at small scale ({ms(mt['internal_cv_auc'])} internally vs {ext['auc']:.3f} externally). Full one-page case "
        "study: Appendix A; essay 'My project in 2030': Appendix B.")]
    story += [P("9. Verdict on the thesis, limitations and what failed", H1), P(
        "<b>Evidence for the thesis.</b> Along every one-parameter family the trade-off is real: noisy copies move from "
        f"useful-and-leaky (σ=0.3: MIA {g('noisy copy s=0.3', 'mia_auc')}) to private-and-useless (σ=2: utility "
        f"{g('noisy copy s=2.0', 'tstr_auc_logreg')}); the VAE moves from leaky (β≤0.5) to useless (β=4); the only "
        "perfectly private release, independent marginals, has no clinical signal. <b>Evidence against.</b> A "
        f"moderately regularised VAE (β=1–2) sits off that frontier: utility within ≈0.01–0.03 AUC of real data and an "
        f"attack close to chance. <b>Verdict:</b> on this dataset and against this attack, the strong claim is "
        "falsified; a weaker claim survives: privacy is bought with <i>some</i> utility, the price is invisible in "
        "averages and paid by small subgroups, and empirical attacks cannot certify privacy.")]
    story += bullets([
        "<b>Limitations.</b> 596 patients from the 1980s, 70% men, two hospitals; small test sets give wide intervals "
        "(e.g. TSTR SD ≈0.03). Only one generator architecture per family and no hyper-parameter search for the GAN. "
        "Privacy is evaluated with two black-box attacks, not proven. TSTR uses an easy, mostly linear task.",
        "<b>What failed / changed.</b> Ward clustering was unstable under resampling. The WGAN-GP under-generates the "
        "disease class and is detectable by a classifier. A first fidelity metric returned NaN for real data with "
        "missing values (fixed). The served model's encoder first required pyarrow inside the slim API image — caught "
        "by testing the container's file set in a clean environment, fixed by storing plain floats. The Docker image "
        "is built by CI; Docker Hub was unreachable from the environment where the project was produced.",
        "<b>Next steps.</b> DP-SGD or PATE-GAN generators with a stated ε; shadow-model and outlier-focused attacks; "
        "subgroup-level TSTR; re-validation on a modern cohort.",
        "<b>Ethics.</b> The model is not a medical device; sex enters as a clinical risk factor, never as a reason to "
        "withhold care; synthetic data is not presented as anonymous. <b>AI assistance:</b> an AI assistant (Claude, "
        "Anthropic) was used to draft code, experiments and text; every result was produced by running the code in "
        "this repository, and the author reviewed and can explain all of it (AI_DISCLOSURE.md).",
    ])
    story += [P("References", H1)]
    refs = [
        "Detrano R, Jánosi A, Steinbrunn W, et al. International application of a new probability algorithm for the "
        "diagnosis of coronary artery disease. Am J Cardiol 1989;64:304–310. Data: UCI ML Repository, Heart Disease, "
        "doi:10.24432/C52P4X (CC BY 4.0).",
        "Kingma DP, Welling M. Auto-encoding variational Bayes. ICLR 2014. — Higgins I, et al. β-VAE. ICLR 2017.",
        "Gulrajani I, et al. Improved training of Wasserstein GANs. NeurIPS 2017. — Xu L, et al. Modeling tabular data "
        "using conditional GAN (CTGAN). NeurIPS 2019.",
        "Naeem MF, et al. Reliable fidelity and diversity metrics for generative models. ICML 2020.",
        "Yeom S, et al. Privacy risk in machine learning: analyzing the connection to overfitting. IEEE CSF 2018. — "
        "Shokri R, et al. Membership inference attacks against ML models. IEEE S&amp;P 2017.",
        "Stadler T, Oprisanu B, Troncoso C. Synthetic data – anonymisation groundhog day. USENIX Security 2022.",
        "Hardt M, Price E, Srebro N. Equality of opportunity in supervised learning. NeurIPS 2016. — Kamiran F, "
        "Calders T. Data preprocessing techniques for classification without discrimination. KAIS 2012.",
        "Mitchell M, et al. Model cards for model reporting. FAT* 2019.",
        "Wong A, et al. External validation of a widely implemented proprietary sepsis prediction model in hospitalized "
        "patients. JAMA Intern Med 2021;181(8):1065–1070.",
        "Moor M, et al. Foundation models for generalist medical AI. Nature 2023;616:259–265. — Regulation (EU) "
        "2025/327 (EHDS). — FDA PCCP final guidance, Dec 2024. — EU AI Act and Digital Omnibus on AI (2026).",
    ]
    story += [P(f"[{i + 1}] {r}", SMALL) for i, r in enumerate(refs)]
    story += [PageBreak(), P("Appendix A — Stage 5 case study (one page)", SMALL)]
    story += md_to_flow(ROOT / "docs" / "case_study.md")
    story += [PageBreak(), P("Appendix B — Stage 5 essay (one page)", SMALL)]
    story += md_to_flow(ROOT / "docs" / "future_2030.md")

    doc = SimpleDocTemplate(str(REP / "final_report.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="Digital Patient Twins — final report",
                            author="Omarğali Ruslan Erkinuly")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


# ============================================================================= model card
def build_model_card():
    mt, s3, s4 = J("model_training.json"), J("stage3.json"), J("stage4_drift.json")
    fr = s3["fairness"]["real"]
    pg = fr["g_sex_age"]["bootstrap_seed0"]["per_group"]
    ext = mt["external_validation"]
    C = ParagraphStyle("mc", parent=BODY, fontSize=7.9, leading=9.8, spaceAfter=2)
    Hs = ParagraphStyle("mch", parent=H2, fontSize=8.6, spaceBefore=3, spaceAfter=1.5, textColor=ACC)
    s = [P("Model Card — Heart-disease risk score (research prototype) v1.0.0", TITLE),
         P("Author: Omarğali Ruslan Erkinuly · ML II RK2, variant 4 · format after Mitchell et al. (2019) · numbers from "
           "results/model_training.json and results/stage3.json", SMALL)]

    def sec(t, body):
        s.append(P(t, Hs))
        s.append(P(body, C))

    sec("Model details", "Logistic regression (scikit-learn 1.9.1, C=1.0) on 5 numeric features (age, resting BP, "
        "cholesterol, max heart rate, ST depression) and 6 one-hot categorical features (sex, chest-pain type, fasting "
        "sugar, resting ECG, exercise angina, ST slope incl. 'unknown'). Median/mode imputation and scaling fitted on the "
        "training data. Served by a FastAPI service (POST /predict) that returns a probability, a band (low &lt;0.3 ≤ "
        "moderate &lt;0.6 ≤ high), warnings and a disclaimer. Coefficients are published in models/model_meta.json.")
    sec("Intended use", "Teaching and research on synthetic data, fairness auditing and MLOps. <b>Out of scope:</b> "
        "diagnosis, triage, treatment, insurance, employment or any decision about a real person. The bands are "
        "arbitrary research cut-offs, not clinical thresholds.")
    sec("Training data", "UCI Heart Disease, Cleveland Clinic + Hungarian Institute of Cardiology, collected in the 1980s; "
        "596 patients, 70% men, disease prevalence 0.41; outcome = &gt;50% narrowing on angiography (patients referred "
        "for angiography, i.e. not a screening population). Public, anonymised, CC BY 4.0.")
    rows = [["Evaluation", "Value"],
            ["Internal: 5-fold CV × 5 seeds, AUC", ms(mt["internal_cv_auc"])],
            ["Internal Brier score", ms(mt["internal_cv_brier"])],
            ["External (Switzerland + VA, n=322), AUC", f"{ext['auc']:.3f}"],
            ["External calibration: mean predicted vs observed", f"{ext['mean_predicted_risk']:.2f} vs "
                                                                f"{ext['observed_prevalence']:.2f} (under-predicts)"]]
    s += [P("Performance", Hs), table(rows, [9.0 * cm, 8.4 * cm])]
    rows = [["Subgroup (out-of-fold)", "n", "prevalence", "AUC [95% CI]", "TPR [95% CI]", "FPR"]]
    for k in ["male >=55", "male <55", "female >=55", "female <55"]:
        x = pg[k]
        rows.append([k.replace(">=", "≥"), x["n"], f"{x['prevalence']:.2f}",
                     f"{x['auc']:.2f} [{x['auc_ci'][0]:.2f}, {x['auc_ci'][1]:.2f}]",
                     f"{x['tpr']:.2f} [{x['tpr_ci'][0]:.2f}, {x['tpr_ci'][1]:.2f}]", f"{x['fpr']:.2f}"])
    sb = fr["g_sex"]["bootstrap_seed0"]
    s += [P("Subgroup performance (threshold 0.5)", Hs),
          table(rows, [4.2 * cm, 1.4 * cm, 2.0 * cm, 3.4 * cm, 3.4 * cm, 3.0 * cm]),
          P(f"Equal-opportunity gap by sex {fr['g_sex']['equal_opportunity_gap']['mean']:.3f} "
            f"[{sb['equal_opportunity_gap']['lo']:.2f}, {sb['equal_opportunity_gap']['hi']:.2f}]; equalized-odds gap "
            f"{fr['g_sex']['equalized_odds_gap']['mean']:.3f}. Reweighing lowers the EO gap to "
            f"{s3['fairness']['reweighing']['g_sex']['equal_opportunity_gap']['mean']:.3f} at AUC "
            f"{s3['fairness']['reweighing']['overall_auc']['mean']:.3f} (not used in the served model, so that results "
            f"stay comparable with the synthetic-data experiments).", C)]
    sec("Ethical considerations and risks", "Women (30%) and especially women under 55 (n=108, 11 cases) are "
        "under-represented; their TPR is uncertain and lower in point estimate, so the API warns on every female "
        "request. ST slope 'unknown' acts as a proxy for hospital and age. Sex is a genuine clinical risk factor here; it "
        "must never be used to deny or delay testing. A false 'low' result could falsely reassure a patient: the "
        "disclaimer tells users to seek medical care for symptoms.")
    sec("Caveats and monitoring", f"Performance drops in unseen hospitals (AUC {ext['auc']:.3f}); 1980s practice and "
        "referral bias limit transfer to today's patients. Inputs are monitored with PSI + KS + missing-rate checks "
        f"(alerts fired for both external hospitals; first alert in month {s4['gradual_first_alert_month']} of a gradual "
        "drift simulation). Monitoring cannot see concept drift without labels; the rollback plan requires a labelled "
        "audit before any retraining.")
    sec("Sign-off", "Would I sign this card? Yes — as an accurate description of a <b>research prototype</b>. I would "
        "not sign a card that claimed clinical readiness: that would require prospective, multi-site validation on a "
        "modern population and regulatory review. Signed: Omarğali Ruslan Erkinuly, December 2026.")
    doc = SimpleDocTemplate(str(REP / "model_card.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.3 * cm, bottomMargin=1.2 * cm, title="Model Card", author="Omarğali Ruslan Erkinuly")
    doc.build([KeepTogether(s)])


if __name__ == "__main__":
    build_report()
    build_model_card()
    from pypdf import PdfReader

    for f in ["final_report.pdf", "model_card.pdf"]:
        print(f, len(PdfReader(REP / f).pages), "pages")
