"""Generate Branded 16-Page Project Caspian Master Technical Monograph PDF
(docs/Project_Caspian_Master_Technical_Monograph.pdf).

Branded Executive Edition featuring:
  - Official Caspian white-on-obsidian cover logo + subtle emblem watermark
  - Official Caspian navy-on-white logo in every interior page header
  - Comprehensive Phase 0 -> Phase 19H narrative with vivid human-brain & cognitive analogies
  - Complete system architecture diagram & codebase map
  - First-principles mathematical foundations upward (Linear Algebra, SO(K) Lie Groups,
    Bayesian Epistemic Uncertainty, ECM, WLS Sandwich/HC1, Safeguards C & D,
    Calibration, Mondrian Conformal, Holm-Bonferroni, Clopper-Pearson, MPC/CVaR)
  - Live confirmatory charts from logs/phase19h/p19h_stage3_confirmatory_results.json
  - Honest scientific limitations, Phase 20 roadmap, and mastery/defense curriculum
"""
import hashlib
import json
import os
from pathlib import Path
import textwrap
import numpy as np
from PIL import Image

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_caspian_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

# ---------------------------------------------------------------------------
# Color Palette & Typography Constants
# ---------------------------------------------------------------------------
OBSIDIAN = "#060D17"
NAVY = "#0B192C"
SLATE = "#1E293B"
BLUE = "#1D4ED8"
TEAL = "#0D9488"
GOLD = "#D4AF37"
CRIMSON = "#B91C1C"
AMBER = "#D97706"
EMERALD = "#047857"
VIOLET = "#6D28D9"
LIGHT_BG = "#F8FAFC"
CARD_BG = "#F1F5F9"
BRAIN_BG = "#F5F3FF"
BORDER = "#CBD5E1"
MUTED = "#475569"
TEXT = "#0F172A"

PAGE_W, PAGE_H = 8.5, 11.0
TOTAL_PAGES = 16

ASSETS_DIR = Path("docs/assets")
LOGO_DARK = np.array(Image.open(ASSETS_DIR / "caspian_logo_dark.png").convert("RGBA"))
LOGO_LIGHT = np.array(Image.open(ASSETS_DIR / "caspian_logo_light.png").convert("RGBA"))
EMBLEM_DARK = np.array(Image.open(ASSETS_DIR / "caspian_emblem_dark.png").convert("RGBA"))
EMBLEM_LIGHT = np.array(Image.open(ASSETS_DIR / "caspian_emblem_light.png").convert("RGBA"))


def new_page(bg="white"):
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), dpi=200)
    fig.patch.set_facecolor(bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def draw_chrome(fig, ax, page_num: int, section_title: str):
    """Branded running header with official Caspian logo, subtle emblem watermark, and footer."""
    ax.add_patch(Rectangle((0, 0.986), 1.0, 0.014, facecolor=OBSIDIAN, edgecolor="none"))
    ax.add_patch(Rectangle((0, 0.982), 1.0, 0.004, facecolor=GOLD, edgecolor="none"))

    # Official Caspian logo in top-left header
    ax_logo = fig.add_axes([0.058, 0.946, 0.135, 0.029])
    ax_logo.imshow(LOGO_LIGHT, interpolation="antialiased")
    ax_logo.axis("off")

    ax.text(0.205, 0.960, "|   MASTER TECHNICAL MONOGRAPH", fontsize=7.2,
            fontweight="bold", color=MUTED, va="center")
    ax.text(0.94, 0.960, section_title.upper(), fontsize=7.3,
            fontweight="bold", color=TEAL, va="center", ha="right")
    ax.plot([0.06, 0.94], [0.942, 0.942], color=BORDER, lw=0.8)

    # Subtle 3.5% watermark of Caspian android emblem in bottom-right background
    wm = EMBLEM_LIGHT.copy()
    wm[..., 3] = (wm[..., 3].astype(np.float32) * 0.045).astype(np.uint8)
    ax_wm = fig.add_axes([0.81, 0.055, 0.12, 0.10], zorder=0)
    ax_wm.imshow(wm, interpolation="antialiased")
    ax_wm.axis("off")

    # Footer
    ax.plot([0.06, 0.94], [0.046, 0.046], color=BORDER, lw=0.8)
    ax.text(0.06, 0.028, "Project Caspian  •  Artificial Ontological Intelligence  •  Phases 0–19H Validated  •  Phase 20 Roadmap",
            fontsize=6.9, color=MUTED, va="center")
    ax.text(0.94, 0.028, f"Page {page_num} of {TOTAL_PAGES}",
            fontsize=7.4, fontweight="bold", color=NAVY, va="center", ha="right")


def section_heading(ax, y: float, num: str, title: str, subtitle: str = "") -> float:
    ax.text(0.06, y, f"{num}  {title}", fontsize=12.4, fontweight="bold", color=NAVY, va="top")
    ax.plot([0.06, 0.24], [y - 0.025, y - 0.025], color=GOLD, lw=2.2)
    if subtitle:
        ax.text(0.06, y - 0.035, subtitle, fontsize=8.4, style="italic", color=MUTED, va="top")
        return y - 0.060
    return y - 0.038


def draw_callout(ax, x: float, y_top: float, w: float, h: float, title: str, body: str,
                 accent=TEAL, bg=CARD_BG, title_size=8.6, body_size=7.7, wrap_w=104):
    ax.add_patch(FancyBboxPatch((x, y_top - h), w, h, boxstyle="round,pad=0.004,rounding_size=0.008",
                                facecolor=bg, edgecolor=BORDER, lw=0.8))
    ax.add_patch(Rectangle((x, y_top - h), 0.007, h, facecolor=accent, edgecolor="none"))
    ax.text(x + 0.018, y_top - 0.013, title, fontsize=title_size, fontweight="bold", color=NAVY, va="top")
    wrapped = "\n".join(textwrap.fill(line, width=wrap_w) for line in body.split("\n"))
    ax.text(x + 0.018, y_top - 0.034, wrapped, fontsize=body_size, color=TEXT, va="top", linespacing=1.34)


def draw_table(ax, x: float, y_top: float, col_widths, headers, rows,
               row_h=0.026, header_h=0.028, font_size=7.2, header_bg=NAVY):
    y = y_top
    cx = x
    for w, htxt in zip(col_widths, headers):
        ax.add_patch(Rectangle((cx, y - header_h), w, header_h, facecolor=header_bg, edgecolor="white", lw=0.6))
        ax.text(cx + 0.006, y - header_h / 2, htxt, fontsize=font_size, fontweight="bold",
                color="white", va="center", ha="left")
        cx += w
    y -= header_h
    for r_idx, row in enumerate(rows):
        bg = "#FFFFFF" if r_idx % 2 == 0 else LIGHT_BG
        cx = x
        for c_idx, (w, val) in enumerate(zip(col_widths, row)):
            ax.add_patch(Rectangle((cx, y - row_h), w, row_h, facecolor=bg, edgecolor=BORDER, lw=0.45))
            txt_color, fw = TEXT, "normal"
            sval = str(val)
            if sval == "MET":
                txt_color, fw = EMERALD, "bold"
            elif sval == "NOT MET":
                txt_color, fw = AMBER, "bold"
            elif sval == "REFUTED":
                txt_color, fw = CRIMSON, "bold"
            elif c_idx == 0:
                fw, txt_color = "bold", NAVY
            max_chars = max(12, int(w * (790.0 / font_size)))
            wrapped_val = "\n".join(textwrap.fill(line, width=max_chars) for line in sval.split("\n"))
            ax.text(cx + 0.006, y - row_h / 2, wrapped_val, fontsize=font_size, fontweight=fw,
                    color=txt_color, va="center", ha="left", linespacing=1.16)
            cx += w
        y -= row_h
    return y


# ---------------------------------------------------------------------------
# Page 1: Ultra-Minimalist Pure-Obsidian Executive Cover Page
# ---------------------------------------------------------------------------
def build_page_1_cover(pdf: PdfPages, s3: dict):
    fig, ax = new_page(bg="#000000")

    # Subtle top-center edition whisper
    ax.text(0.50, 0.915, "R E S E A R C H   M O N O G R A P H",
            fontsize=7.6, color="#64748B", ha="center", va="center")

    # Centered Official White CASPIAN Logo in pure negative space (exact 4.63:1 ratio)
    ax_hero = fig.add_axes([0.16, 0.515, 0.68, 0.120])
    ax_hero.imshow(LOGO_DARK, interpolation="antialiased")
    ax_hero.axis("off")

    # Single hair-thin minimalist divider
    ax.plot([0.36, 0.64], [0.468, 0.468], color="#FFFFFF", lw=0.6, alpha=0.22)

    # Clean, restrained title & subtitle
    ax.text(0.50, 0.422, "Artificial Ontological Intelligence",
            fontsize=13.5, fontweight="normal", color="#F8FAFC", ha="center", va="center")
    ax.text(0.50, 0.382, "Architecture, Mathematical Foundations, Progress (Phases 0–19H), Limits & Phase 20",
            fontsize=8.6, color="#94A3B8", ha="center", va="center")

    # Whisper-quiet bottom provenance line
    ax.plot([0.30, 0.70], [0.112, 0.112], color="#FFFFFF", lw=0.4, alpha=0.14)
    ax.text(0.50, 0.082,
            "v2.0   ·   December 2026   ·   19G Base dcc4d68c   ·   19H Stage 3 Validated (570 Seeds)",
            fontsize=7.2, color="#64748B", ha="center", va="center")

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 2: Executive Summary & 16-Page Table of Contents
# ---------------------------------------------------------------------------
def build_page_2_exec_toc(pdf: PdfPages):
    fig, ax = new_page()
    draw_chrome(fig, ax, 2, "Executive Summary & Contents")
    y = section_heading(ax, 0.92, "01", "Executive Summary, Scientific Ethos & Contents",
                        "Why Project Caspian exists, how it mirrors biological discovery, and what this 16-page monograph covers.")

    intro = (
        "Project Caspian investigates Artificial Ontological Intelligence (AOI): whether a compact, pure-NumPy learning agent "
        "can autonomously discover environmental properties, interactions, causal interventions, latent dynamics, boundaries, "
        "and safe cross-world transfer strictly from neutral sensory telemetry—without receiving human semantic labels ('food', "
        "'hazard', 'reward', 'wall'). Just as a human infant builds an internal physics engine of the world long before learning "
        "vocabulary, Caspian learns structure directly from perception, action, memory, and prediction surprise."
    )
    ax.text(0.06, y, textwrap.fill(intro, width=108), fontsize=8.3, color=TEXT, va="top", linespacing=1.38)
    y -= 0.095

    pillars = [
        ("1. The Semantic Firewall", TEAL,
         "Every Observation passes assert_semantic_purity() and repo-wide AST audits across all 22 model/prototype files. "
         "Zero ground-truth labels or simulator internals cross into models/."),
        ("2. Pure-NumPy Analytical Stack", BLUE,
         "All neural layers, Bayesian updates, Lie-algebra Hessians, and sandwich covariances are analytically derived "
         "and verified against numerical finite-difference gradients."),
        ("3. Two-Stage Pre-Registration", GOLD,
         "Hypotheses, margins, and disjoint confirmatory seeds lock in Git BEFORE execution. Exploratory seeds are "
         "strictly quarantined with repo-wide JSON collision audits."),
        ("4. Honest Verdicts & 'Fake vs. Legit'", CRIMSON,
         "Every phase undergoes mandatory legitimacy auditing (zero leakage, real weight updates, negative controls). "
         "Unmet hypotheses are honestly logged as NOT MET or REFUTED."),
    ]
    for i, (pt, col, pb) in enumerate(pillars):
        px = 0.06 + (i % 2) * 0.45
        py = y - (i // 2) * 0.092
        draw_callout(ax, px, py, 0.43, 0.084, pt, pb, accent=col, bg=LIGHT_BG, title_size=8.0, body_size=7.0, wrap_w=58)
    y -= 0.194

    ax.text(0.06, y, "MONOGRAPH TABLE OF CONTENTS (16 PAGES)", fontsize=9.8, fontweight="bold", color=NAVY, va="top")
    ax.plot([0.06, 0.94], [y - 0.018, y - 0.018], color=GOLD, lw=1.4)
    y -= 0.028

    toc_rows = [
        ("01", "Executive Summary, Scientific Ethos & 16-Page Table of Contents", "Page 2"),
        ("02", "Complete System Architecture, Codebase Map & Brain-to-Caspian Blueprint", "Page 3"),
        ("03", "Mathematical Foundations I — Linear Algebra, Subspaces & Lie Groups SO(K)", "Page 4"),
        ("04", "Mathematical Foundations II — Bayesian Epistemic Uncertainty & Safeguards C/D", "Page 5"),
        ("05", "Mathematical Foundations III — Calibration, Conformal Prediction, Testing & MPC", "Page 6"),
        ("06", "The Caspian Journey I (Phases 0–12) — Awakening Perception Without Words", "Page 7"),
        ("07", "The Caspian Journey II (Phases 13–15) — Properties, Interactions & Causality", "Page 8"),
        ("08", "The Caspian Journey III (Phases 16–18) — Transfer, Hippocampal Memory & Planning", "Page 9"),
        ("09", "The Caspian Journey IV (Phases 19–19H) — Deployment, Self-Doubt & Metacognition", "Page 10"),
        ("10", "Master Chronological Progression Table (Phases 0–19H + Brain Analogies)", "Page 11"),
        ("11", "Phase 19H Stage 3 Confirmatory Evidence — Live Vector Charts (Figures 2 & 3)", "Page 12"),
        ("12", "Phase 19H Stage 3 Pre-Registered Scorecard (P19H-H1 to H7) & Decision Utility", "Page 13"),
        ("13", "Honest Scientific Limitations, Failure Modes & Validated Boundaries", "Page 14"),
        ("14", "Phase 20 Roadmap — Integrated System Validation & Future Capabilities", "Page 15"),
        ("15", "Expected Mastery & Research Defense Curriculum (First Principles Upward)", "Page 16"),
    ]
    y_toc = draw_table(ax, 0.06, y, [0.06, 0.72, 0.10], ["Sec.", "Chapter Title & Core Coverage", "Page"],
                       toc_rows, row_h=0.0235, header_h=0.024, font_size=7.0)

    draw_callout(
        ax, 0.06, y_toc - 0.014, 0.88, 0.072,
        "Current Program Standing (December 2026)",
        "Phases 0–19G are complete and frozen (commit dcc4d68). Phase 19H Stage 3 completed across 570 pristine confirmatory "
        "seeds with CONDITIONAL PASS (3/7 MET: Hard Safety H7 0/300 vs 19G's 3/300, Calibration H4 2.6x ECE cut, Utility H6). "
        "Program is paused cleanly at Stage 3 Gate D prior to Phase 20 consolidation.",
        accent=NAVY, bg="#EEF2FF", title_size=7.9, body_size=7.0, wrap_w=114
    )

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 3: System Architecture, Codebase Map & Brain-to-Caspian Blueprint
# ---------------------------------------------------------------------------
def build_page_3_architecture(pdf: PdfPages):
    fig, ax = new_page()
    draw_chrome(fig, ax, 3, "System Architecture & Brain Blueprint")
    y = section_heading(ax, 0.92, "02", "Complete Caspian Architecture & Brain-to-Caspian Blueprint",
                        "Figure 1: End-to-end cognitive & diagnostic pipeline mapped directly to functional analogs in the human brain.")

    ax.add_patch(FancyBboxPatch((0.06, 0.475), 0.88, 0.375, boxstyle="round,pad=0.005,rounding_size=0.01",
                                facecolor=LIGHT_BG, edgecolor=BORDER, lw=1.0))
    ax.text(0.075, 0.838, "FIGURE 1 — CASPIAN COGNITIVE, DIAGNOSTIC & TRANSFER ARCHITECTURE (PHASES 13–19H)",
            fontsize=8.0, fontweight="bold", color=NAVY, va="top")

    def arch_box(x, y_c, w, h, title, sub, fc, ec=NAVY, tc="white"):
        ax.add_patch(FancyBboxPatch((x, y_c - h / 2), w, h, boxstyle="round,pad=0.003,rounding_size=0.008",
                                    facecolor=fc, edgecolor=ec, lw=1.0))
        ax.text(x + w / 2, y_c + h * 0.17, title, fontsize=7.2, fontweight="bold", color=tc, ha="center", va="center")
        ax.text(x + w / 2, y_c - h * 0.20, sub, fontsize=6.0, color=tc, ha="center", va="center", linespacing=1.2)

    def arrow(x1, y1, x2, y2, col=SLATE):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8.5, lw=1.05, color=col))

    r1y = 0.770
    arch_box(0.08, r1y, 0.17, 0.076, "1. Neutral Telemetry", "X_t, A_t, X_next, dE\n[Retina / Receptors]", NAVY)
    arch_box(0.29, r1y, 0.18, 0.076, "2. Semantic Firewall", "AST Audit (0 viol.)\n[Raw Sensory Gate]", CRIMSON)
    arch_box(0.51, r1y, 0.18, 0.076, "3. Subspace Encoder", "SVD/PCA Latent Z\n[Visual Cortex V1-IT]", BLUE)
    arch_box(0.73, r1y, 0.19, 0.076, "4. Bayesian Engram", "theta_trans, cov_trans\n[Hippocampal Engram]", TEAL)
    arrow(0.252, r1y, 0.288, r1y); arrow(0.472, r1y, 0.508, r1y); arrow(0.692, r1y, 0.728, r1y)

    r2y = 0.648
    arch_box(0.08, r2y, 0.19, 0.080, "5. Iterative ECM Align", "SO(K) Q_hat, c_hat\n[Spatial Re-Orientation]", SLATE)
    arch_box(0.31, r2y, 0.20, 0.080, "6. Safeguards C & D", "Source-Only WLS Sand.\n[Anterior Cingulate]", "#7C2D12")
    arch_box(0.55, r2y, 0.18, 0.080, "7. Post-Compat Unc.", "wls_sand / wls_hc1\n[Confidence Meter]", "#1E40AF")
    arch_box(0.76, r2y, 0.16, 0.080, "8. Calibration", "Prior-Odds Platt\n[Metacognition]", EMERALD)
    ax.plot([0.825, 0.825, 0.175, 0.175], [0.731, 0.706, 0.706, 0.690], color=TEAL, lw=1.05, ls="--")
    arrow(0.175, 0.698, 0.175, 0.689, col=TEAL)
    arrow(0.272, r2y, 0.308, r2y); arrow(0.512, r2y, 0.548, r2y); arrow(0.732, r2y, 0.758, r2y)

    r3y = 0.530
    arch_box(0.08, r3y, 0.26, 0.074, "9. Five-Category Diagnostics", "COMPAT | INCOMPAT | MISSPEC\nDYN/GEO_UNC | INSUFF_EVID", "#334155")
    arch_box(0.38, r3y, 0.25, 0.074, "10. Transfer Decision Engine", "Defense-in-Depth Gate\n[Prefrontal Executive]", NAVY)
    arch_box(0.67, r3y, 0.25, 0.074, "11. MPC Planner & Memory", "Horizon-3 Uncertainty Rollout\n[Cerebellum + PFC Plan]", "#0F766E")
    ax.plot([0.84, 0.84, 0.21, 0.21], [0.606, 0.584, 0.584, 0.569], color=EMERALD, lw=1.05)
    arrow(0.21, 0.578, 0.21, 0.568, col=EMERALD)
    arrow(0.342, r3y, 0.378, r3y); arrow(0.632, r3y, 0.668, r3y)

    # Brain-to-Caspian Analogy Callout
    draw_callout(
        ax, 0.06, 0.460, 0.88, 0.105,
        "Mental Model: How Caspian's Modules Mirror the Human Brain",
        "• Visual Cortex -> Subspace Encoder (SVD/PCA): compresses raw sensory telemetry into compact latent axes without words.\n"
        "• Hippocampus -> BayesianDynamicsEngram: stores distinct world 'engrams' with explicit epistemic uncertainty bounds.\n"
        "• Anterior Cingulate -> Safeguards C & D: triggers conflict alarms when predictions contradict reality or leave support.\n"
        "• Prefrontal Cortex & Cerebellum -> TransferDecisionEngine + MPC: simulates 3 steps ahead before acting.",
        accent=VIOLET, bg=BRAIN_BG, title_size=8.1, body_size=7.0, wrap_w=122
    )

    ax.text(0.06, 0.338, "CODEBASE MODULE MAP (22 SEMANTICALLY AUDITED FILES)", fontsize=8.6, fontweight="bold", color=NAVY, va="top")
    mod_rows = [
        ("models/world_model.py", "CaspianWorldModel, BayesianDynamicsEngram, PCA encoding, affine transform"),
        ("models/probabilistic_diagnostics.py", "Frozen 19G: ECM alignment, predictive cov, Cholesky Mahalanobis, so(K)"),
        ("models/uncertainty_adequacy.py", "Phase 19H opt-in: wls_sandwich, wls_hc1, Safeguard D, geo_hessian, Platt, Mondrian"),
        ("models/transfer_decision.py", "TransferDecisionEngine: defense-in-depth ADAPT vs RECONSTRUCT executive gate"),
        ("models/discovery.py & interactions.py", "Phases 13–14: autonomous property discovery & DeepSets relational interaction models"),
        ("models/causal.py & compositional.py", "Phases 15–16: causal do-intervention learners & compositional cross-world transfer"),
        ("models/memory.py & planner.py", "Phases 17–18: persistent engram memory & horizon-3 uncertainty-guided MPC planner"),
        ("prototype/caspian_ops_agent.py", "Phase 19 operational prototype agent & neutral telemetry OperationalClusterEnv"),
    ]
    draw_table(ax, 0.06, 0.318, [0.33, 0.55], ["Module / Package", "Architectural Role & Verified Responsibilities"],
               mod_rows, row_h=0.028, header_h=0.025, font_size=6.9)

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 4: Mathematical Foundations I + Mental Analogies
# ---------------------------------------------------------------------------
def build_page_4_math1(pdf: PdfPages):
    fig, ax = new_page()
    draw_chrome(fig, ax, 4, "Mathematical Foundations I")
    y = section_heading(ax, 0.92, "03", "Mathematical Foundations I: Linear Algebra, Subspaces & Lie Groups",
                        "From first-principles vector spaces and orthogonal groups SO(K) directly to Caspian's latent geometry.")

    draw_callout(
        ax, 0.06, y, 0.88, 0.228,
        "3.1  SVD Subspace Representation & Orthogonal Alignment on SO(K)",
        "Foundation: Given neutral telemetry X in R^(N x D), Caspian extracts an orthonormal basis W_K via SVD (X - mu) = U Sigma V^T, "
        "projecting into latent coordinates z = (x - mu) W_K. Across sensor rotations/shifts (Condition C2), frames relate by an isometry:\n"
        "Brain Analogy: Imagine holding a paper map upside-down after stepping out of a subway station. The city streets haven't changed—"
        "your brain mentally rotates (Q) and shifts (c) the map until landmarks align with what your eyes see.",
        accent=BLUE, bg=LIGHT_BG, title_size=8.8, body_size=7.7, wrap_w=108
    )
    ax.text(0.50, y - 0.148,
            r"$z_{\mathrm{tgt}} = z_{\mathrm{src}} Q + c, \qquad Q \in SO(K) = \{Q \in \mathbb{R}^{K\times K} : Q^\top Q = I_K,\ \det(Q)=+1\}$",
            fontsize=9.2, color=NAVY, ha="center", va="center")
    ax.text(0.078, y - 0.182,
            textwrap.fill("Caspian Relation: Dynamics transform equivariantly: D_tgt = Q^T D_src Q, b_tgt = b_src Q - c D_tgt. "
                          "All statistics are strictly invariant under global rescaling z' = alpha * z (verified < 1e-9 across 100x scale).", 108),
            fontsize=7.4, color=MUTED, va="top", linespacing=1.3)
    y -= 0.242

    draw_callout(
        ax, 0.06, y, 0.88, 0.232,
        "3.2  Positive Semi-Definite Matrices, Cholesky Mahalanobis & Woodbury Stability",
        "Foundation: Measuring prediction surprise requires whitening residuals by the full predictive covariance C_i > 0 via Cholesky "
        "factorization C_i = L_i L_i^T. Marginalizing shared source parameters Sigma_Theta = L_Th L_Th^T via Cholesky-Woodbury avoids "
        "inv(0) singularities even when source parameters are perfectly known:\n"
        "Brain Analogy: Mahalanobis distance is how your brain judges surprise—a 2-degree temperature shift is shocking in a lab freezer "
        "(tiny variance), but completely normal outdoors on an autumn afternoon (large variance).",
        accent=TEAL, bg=LIGHT_BG, title_size=8.8, body_size=7.7, wrap_w=108
    )
    ax.text(0.50, y - 0.155,
            r"$d_i^2 = r_i^\top C_i^{-1} r_i = \|L_i^{-1} r_i\|_2^2 \sim \chi_K^2, \qquad "
            r"\mathcal{I}_{\mathrm{marg}} = J^\top R_\varepsilon^{-1} J - \sum_a U_a L_{\Theta,a}\!\left(I + L_{\Theta,a}^\top V_a L_{\Theta,a}\right)^{-1}\! L_{\Theta,a}^\top U_a^\top$",
            fontsize=8.6, color=NAVY, ha="center", va="center")
    ax.text(0.078, y - 0.192,
            textwrap.fill("Caspian Relation: validate_and_symmetrize_cov() enforces cond <= 1e8; chol_woodbury_marg matches exact Fisher "
                          "information to < 1e-10 at cov_trans == 0.", 108),
            fontsize=7.4, color=MUTED, va="top", linespacing=1.3)
    y -= 0.246

    draw_callout(
        ax, 0.06, y, 0.88, 0.305,
        "3.3  Lie Algebra so(K) Tangent Parameterization & Oracle-Free Geometric Uncertainty (geo_hessian)",
        "Foundation: SO(K) is a curved manifold of dimension d = K(K-1)/2 whose tangent space is the Lie algebra of skew-symmetric "
        "matrices so(K) = {Omega : Omega^T = -Omega}. Small rotations Q(omega) = Q_hat exp(sum_m omega_m E_m) yield exact Jacobians:\n"
        "Brain Analogy (The Dark Room Theorem): Imagine mapping a rectangular room in pitch darkness by wandering randomly. You touch "
        "the middle of walls often, but rarely bump into the exact sharp corners. If your internal compass is tilted by 5 degrees, you "
        "systematically underestimate the room's diagonal span—an inward bias that grows as O(sqrt(K)) in K dimensions!",
        accent=GOLD, bg=LIGHT_BG, title_size=8.8, body_size=7.6, wrap_w=108
    )
    ax.text(0.50, y - 0.158,
            r"$J_{\omega, i}^{(m)} = (\hat{\Delta z}_i E_m) - ((z_i - \hat{c}) E_m) D_{a_i}, \qquad "
            r"\Sigma_{\Omega,\mathrm{box}} = \left(H_{\Omega,\mathrm{GN}} + \lambda I_d\right)^{-1}, \qquad "
            r"\sigma_{\mathrm{geo}, k} = \frac{u_k - l_k}{2} \sum_{j \neq k} \mathrm{SD}(\omega_{jk})$",
            fontsize=8.6, color=NAVY, ha="center", va="center")
    ax.text(0.078, y - 0.195,
            textwrap.fill("Caspian Solution: estimate_box_orientation_uncertainty() computes sigma_geo strictly from source telemetry (zero "
                          "oracle access) via the Lie-algebra Gauss-Newton Hessian and adds it in quadrature (sigma_eff^2 = sigma_align^2 + "
                          "sigma_geo^2). In Stage 3 confirmatory testing, this eliminated 100% of C1–C4 false boundary alarms (0/360 trials).", 108),
            fontsize=7.4, color=TEXT, va="top", linespacing=1.32)

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 5: Mathematical Foundations II + Mental Analogies
# ---------------------------------------------------------------------------
def build_page_5_math2(pdf: PdfPages):
    fig, ax = new_page()
    draw_chrome(fig, ax, 5, "Mathematical Foundations II")
    y = section_heading(ax, 0.92, "04", "Mathematical Foundations II: Bayesian Epistemic Uncertainty & Safeguards",
                        "Why i.i.d. variance estimators collapse under shared source parameters, and how Safeguards C & D protect Caspian.")

    draw_callout(
        ax, 0.06, y, 0.88, 0.242,
        "4.1  Bayesian Predictive Covariance & The Shared-Source Coupling Problem",
        "Foundation: BayesianDynamicsEngram fits per-action linear transitions Delta z = psi(z) Theta_a + eps_a with posterior "
        "covariance Sigma_{Theta,a} = O(1/N_src). Because ALL N target transitions share ONE estimated source engram, target residuals "
        "are correlated: Cov(r_i, r_j) = G_i Sigma_{Theta,a} G_j^T.\n"
        "Brain Analogy (The Blurry Glasses): If you wear slightly blurry glasses (source error O(1/N_src)) and look at a distant sign "
        "120 times (N=120), staring longer removes random blink noise (O(1/N)), but it NEVER makes the prescription sharper! Frozen 19G "
        "mistakenly assumed 120 glances made its glasses 120x sharper—causing overconfident collapse.",
        accent=CRIMSON, bg=LIGHT_BG, title_size=8.8, body_size=7.6, wrap_w=108
    )
    ax.text(0.50, y - 0.174,
            r"$\mathrm{Cov}_{\mathrm{19G}}(\hat{\theta}) = O(1/N) \to 0 \ \mathrm{(FALSE\ COLLAPSE)} \qquad \mathrm{vs.} \qquad "
            r"\mathrm{Cov}_{\mathrm{true}}(\hat{\theta}) = O(1/N) + O(1/N_{\mathrm{src}})\ \mathrm{(Shared\ Floor)}$",
            fontsize=8.5, color=NAVY, ha="center", va="center")
    ax.text(0.078, y - 0.206,
            textwrap.fill("Empirical Proof (Stress Ladder, N=120): Under shared Sigma_Theta, 19g_iid underestimates SD by 3.04x (95% cov = 47.9%), "
                          "while Caspian's WLS Sandwich holds at 1.03x (95% cov = 94.0%).", 106),
            fontsize=7.3, color=MUTED, va="top", linespacing=1.28)
    y -= 0.256

    draw_callout(
        ax, 0.06, y, 0.88, 0.245,
        "4.2  Soft-Responsibility WLS Sandwich & Empirical Huber-White HC1",
        "Foundation: Given ECM soft interior responsibilities w_i in [0, 1] (down-weighting wall-clipped transitions) and Fisher bread "
        "H_w = sum_i w_i J_i^T C_i^{-1} J_i, Caspian implements both source-only WLS Sandwich and empirical Huber-White HC1:",
        accent=BLUE, bg=LIGHT_BG, title_size=8.8, body_size=7.7, wrap_w=108
    )
    ax.text(0.50, y - 0.102,
            r"$\widehat{\Sigma}^{\mathrm{WLS}}_{\hat{\theta}} = H_w^{-1}\!\left(\sum_{i=1}^N w_i^2 J_i^\top C_i^{-1} \Sigma_{\varepsilon,a_i} C_i^{-1} J_i + \sum_a B_{w,a}\Sigma_{\Theta,a} B_{w,a}^\top\right)\!H_w^{-1}, \qquad B_{w,a} = \sum_{i:a_i=a} w_i J_i^\top C_i^{-1} G_i$",
            fontsize=8.2, color=NAVY, ha="center", va="center")
    ax.text(0.50, y - 0.148,
            r"$\widehat{\Sigma}^{\mathrm{HC1}}_{\hat{\theta}} = H_w^{-1}\!\left(\frac{N_{\mathrm{eff}}}{N_{\mathrm{eff}}-p}\sum_{i=1}^N s_i s_i^\top + \sum_a B_{w,a}\Sigma_{\Theta,a} B_{w,a}^\top\right)\!H_w^{-1}, \qquad s_i = w_i J_i^\top C_i^{-1} r_i$",
            fontsize=8.2, color=NAVY, ha="center", va="center")
    ax.text(0.078, y - 0.184,
            textwrap.fill("Stage 3 Confirmatory Lesson: Soft responsibilities w_i are mandatory (omitting them explodes HC1 to 0.38–0.59). "
                          "On 180 confirmatory pairs, source-only wls_sandwich sat dead-center at 0.894 / 0.943 / 1.129 across N=40/80/120.", 106),
            fontsize=7.4, color=TEXT, va="top", linespacing=1.3)
    y -= 0.258

    draw_callout(
        ax, 0.06, y, 0.88, 0.275,
        "4.3  Safeguard C, Safeguard D (Out-of-Support Epistemic Gate) & Seed 7205",
        "Safeguard C: Dynamics compatibility MUST NEVER use target residuals in its variance denominator (else alien C7 worlds mask mismatch).\n"
        "Safeguard D (Brain Analogy — The 'Off-the-Map' Hallucination): On Stage 2 C7 Seed 7205, unconstrained alignment slid c_hat 3.43x "
        "outside the source box (||c_hat|| = 7.66). Because Bayesian linear uncertainty grows as O(||z||^2) far from training data, it is "
        "like saying 'I have never been to Mars, so my uncertainty is infinite—therefore Mars is 100% compatible with Earth!' That collapsed "
        "a 45.75 dynamics mismatch down to gof_d2 = 1.23. Safeguard D mathematically blocks off-the-map extrapolation:",
        accent=EMERALD, bg="#ECFDF5", title_size=8.8, body_size=7.5, wrap_w=108
    )
    ax.text(0.50, y - 0.194,
            r"$\rho_{\mathrm{sup}} = \mathrm{median}_i \max_k \frac{|\tilde{z}_{i,k} - \mu_{\mathrm{box},k}|}{h_{\mathrm{box},k}} > 2.0 \qquad \mathrm{OR} \qquad "
            r"\rho_{\mathrm{epi}} = \frac{\mathrm{mean}_i\,\mathrm{tr}(C_{\mathrm{pred},i})}{\mathrm{mean}_i\,\mathrm{tr}(\Sigma_{\varepsilon,a_i})} > 2.5$",
            fontsize=8.6, color=NAVY, ha="center", va="center")
    ax.text(0.078, y - 0.228,
            textwrap.fill("Confirmatory Impact: Safeguard C + Safeguard D + Defense-in-Depth achieved 0/300 (0.00%) false transfer "
                          "acceptances at BOTH N=40 and N=120 (vs Frozen 19G: 1/300 at N=40, 3/300 at N=120).", 106),
            fontsize=7.4, fontweight="bold", color=EMERALD, va="top", linespacing=1.3)

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 6: Mathematical Foundations III + Mental Analogies
# ---------------------------------------------------------------------------
def build_page_6_math3(pdf: PdfPages):
    fig, ax = new_page()
    draw_chrome(fig, ax, 6, "Mathematical Foundations III")
    y = section_heading(ax, 0.92, "05", "Mathematical Foundations III: Calibration, Conformal & Optimal Control",
                        "Proper scoring rules, distribution-free guarantees, confirmatory statistics, and MPC tail-risk planning.")

    draw_callout(
        ax, 0.06, y, 0.88, 0.205,
        "5.1  Proper Scoring Rules, Murphy Decomposition & Prior-Odds Platt Calibration",
        "Brain Analogy (The Honest Weather Forecaster): A calibrated forecaster who says '70% chance of rain' sees rain on 7 out of 10 "
        "such days (low Reliability error). Brier Score separates honesty (Reliability) from sharpness (Resolution), while Prior-Odds Platt "
        "lets Caspian move from a desert to a rainforest by shifting the base rate pi_tgt via Bayes' rule:",
        accent=BLUE, bg=LIGHT_BG, title_size=8.6, body_size=7.5, wrap_w=108
    )
    ax.text(0.50, y - 0.120,
            r"$\mathrm{BS} = \sum_b \frac{n_b}{n}(\bar{p}_b - \bar{y}_b)^2\ \mathrm{[Rel]} - "
            r"\sum_b \frac{n_b}{n}(\bar{y}_b - \bar{y})^2\ \mathrm{[Res]} + \bar{y}(1-\bar{y}), \qquad "
            r"\mathrm{logit}(p_{\mathrm{adj}}) = \mathrm{logit}(p_{\mathrm{cal}}) + \log\frac{\pi_{\mathrm{tgt}}(1-\pi_{\mathrm{cal}})}{\pi_{\mathrm{cal}}(1-\pi_{\mathrm{tgt}})}$",
            fontsize=8.1, color=NAVY, ha="center", va="center")
    ax.text(0.078, y - 0.156,
            textwrap.fill("Caspian Relation: Fit strictly on disjoint split (1201–1260), PriorOddsPlattCalibrator cut N=120 ECE by 2.6x "
                          "(0.0648 -> 0.0251) and Reliability by 3.0x (0.0101 -> 0.0034) on Stage 3 confirmatory evaluation.", 106),
            fontsize=7.3, color=MUTED, va="top", linespacing=1.28)
    y -= 0.218

    draw_callout(
        ax, 0.06, y, 0.88, 0.184,
        "5.2  Mondrian Conditional Split-Conformal Prediction (Distribution-Free Safety)",
        "Brain Analogy (Ranking Against Past Safe Days): Instead of assuming bell-curve noise, conformal prediction simply asks: "
        "'Out of all past safe days of this exact type (repr_shift s), how many looked more extreme than today?' Under exchangeability, "
        "this gives a mathematically exact finite-sample false-alarm ceiling:",
        accent=TEAL, bg=LIGHT_BG, title_size=8.6, body_size=7.5, wrap_w=108
    )
    ax.text(0.50, y - 0.108,
            r"$p_{\mathrm{conf}}(z_{\mathrm{new}}, s) = \frac{1 + \sum_{j \in \mathcal{D}_{\mathrm{cal},0}^{(s)}} \mathbb{I}(z_j \geq z_{\mathrm{new}})}{|\mathcal{D}_{\mathrm{cal},0}^{(s)}| + 1}, "
            r"\qquad \mathbb{P}_{H_0}\left(p_{\mathrm{conf}} \leq \alpha \mid s\right) \leq \alpha$",
            fontsize=8.6, color=NAVY, ha="center", va="center")
    ax.text(0.078, y - 0.146,
            textwrap.fill("Caspian Relation: MondrianConformalBoundaryDetector achieved 95.8% (N=40), 96.7% (N=80), and 95.0% (N=120) "
                          "negative-class empirical coverage on locked Stage 3 confirmatory evaluation.", 106),
            fontsize=7.3, color=MUTED, va="top", linespacing=1.28)
    y -= 0.196

    draw_callout(
        ax, 0.06, y, 0.88, 0.200,
        "5.3  Confirmatory Biostatistics: Clopper-Pearson, Holm-Bonferroni & Source-Cluster Bootstrap",
        "Foundation: Rare safety failures (k of n) require exact Beta-quantile Clopper-Pearson bounds, Holm-Bonferroni FWER control "
        "across m=6 primary directional hypotheses (preventing cherry-picking by chance), and source-cluster bootstrap (resampling entire "
        "source engrams) to respect cross-pair correlation:",
        accent=GOLD, bg=LIGHT_BG, title_size=8.6, body_size=7.5, wrap_w=108
    )
    ax.text(0.50, y - 0.116,
            r"$p_{\mathrm{CP,1s}}^{(\alpha)} = \mathrm{Beta}^{-1}(1-\alpha;\, k+1,\, n-k), \qquad "
            r"p_{\mathrm{adj}}^{(j)} = \max_{i \leq j}\min\left(1,\, (m - i + 1)\, p_{(i)}\right)$",
            fontsize=8.5, color=NAVY, ha="center", va="center")
    ax.text(0.078, y - 0.154,
            textwrap.fill("Caspian Relation: At n=300 strictly independent non-isomorphic trials (150 C7 + 150 C7b), k=0/300 certifies "
                          "1-sided 95% upper FPR <= 0.994% (2-sided <= 1.22%) with 98.34% power against 2% true FPR.", 106),
            fontsize=7.3, color=MUTED, va="top", linespacing=1.28)
    y -= 0.214

    draw_callout(
        ax, 0.06, y, 0.88, 0.138,
        "5.4  Uncertainty-Guided MPC Planning & Conditional Value-at-Risk (CVaR)",
        "Brain Analogy (Driving in Fog): A human driver doesn't optimize only for average arrival time—they slow down to avoid the "
        "worst-case crash (CVaR_0.20 tail risk) when visibility drops (epistemic penalty beta * sigma_pred). Caspian's horizon-3 MPC "
        "planner simulates candidate action sequences inside its learned world model and accepts transfer only when adapted utility beats "
        "scratch reconstruction safely (Stage 3 confirmatory gain: +29.194 over scratch, identical CVaR_0.20 = 241.947).",
        accent=NAVY, bg="#EEF2FF", title_size=8.5, body_size=7.4, wrap_w=108
    )

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# NEW Page 7: The Caspian Journey I (Phases 0–12) — Brain Analogy Deep Dive
# ---------------------------------------------------------------------------
def build_page_7_journey1(pdf: PdfPages):
    fig, ax = new_page()
    draw_chrome(fig, ax, 7, "The Caspian Journey I (Phases 0–12)")
    y = section_heading(ax, 0.92, "06", "The Caspian Journey I (Phases 0–12): Awakening Without Words",
                        "How Caspian built a measurable world, enforced the Semantic Firewall, and learned its first regularities.")

    draw_callout(
        ax, 0.06, y, 0.88, 0.155,
        "Human Brain Analogy — 'The Newborn's First Room'",
        "When a human infant opens its eyes for the first time, nobody hands it a labeled spreadsheet saying 'object #4 = solid wall, "
        "object #9 = hot stove, action #2 = move left.' Instead, the infant receives raw photoreceptor firing patterns and proprioceptive "
        "signals. By moving, bumping into surfaces, and feeling energy/comfort change, the brain constructs an internal map of reality "
        "purely from prediction error (free-energy surprise). Phases 0–12 gave Caspian that exact isolated world—and forbade us from "
        "cheating by whispering human labels into its ears.",
        accent=VIOLET, bg=BRAIN_BG, title_size=8.8, body_size=7.8, wrap_w=108
    )
    y -= 0.172

    blocks = [
        ("Phases 0–4: Designing a World Where Intelligence Can Be Measured", NAVY,
         "North Star: 'Do not begin by trying to make Caspian intelligent. Begin by creating a world in which intelligence can be "
         "measured.' Caspian began as an isolated 2D continuous artificial world with hidden physical rules, neutral sensory vectors, "
         "and energy dynamics. Crucially, the researcher knows the ground-truth physics (for post-hoc scientific probing), while the "
         "agent receives ONLY neutral floating-point observations."),
        ("Phases 5–8: The Semantic Firewall & Pure-NumPy Analytical Neural Stack", CRIMSON,
         "To guarantee zero accidental label leakage, Caspian established its permanent Semantic Firewall: every Observation object "
         "must pass assert_semantic_purity(), rejecting any field named 'food', 'hazard', 'reward', 'beneficial', or 'harmful'. "
         "Simultaneously, all neural architectures (MLPs, RNNs, normalization, optimizers) were built from scratch in pure NumPy with "
         "analytical forward/backward passes verified to < 1e-6 against numerical finite-difference gradients."),
        ("Phases 9–12: Predictive Regularities, Memory Traces & Scientific Governance", TEAL,
         "Across Phases 9–12, Caspian demonstrated its first non-trivial milestone: predicting state transitions and energy deltas "
         "from raw interaction sequences without semantic supervision, while introducing two-stage pre-registration, disjoint exploratory "
         "vs. confirmatory seeds, and mandatory 'Fake vs. Legit' legitimacy audits (proving weights genuinely move, shuffled-label probes "
         "collapse to R^2 <= 0.05, and distinct seeds produce distinct trajectories)."),
    ]
    for title, col, body in blocks:
        draw_callout(ax, 0.06, y, 0.88, 0.158, title, body, accent=col, bg=LIGHT_BG, title_size=8.6, body_size=7.7, wrap_w=108)
        y -= 0.172

    draw_callout(
        ax, 0.06, y, 0.88, 0.098,
        "What Phases 0–12 Proved — And What They Left Unsolved",
        "Proven: A transparent, label-free neural agent can learn predictive regularities in a controlled world under strict "
        "anti-leakage governance. Unsolved (Triggering Phase 13): A single predictive network is still an entangled black box—can "
        "Caspian disentangle distinct environmental properties, object interactions, and true causal laws?",
        accent=GOLD, bg="#FFFBEB", title_size=8.4, body_size=7.6, wrap_w=108
    )

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# NEW Page 8: The Caspian Journey II (Phases 13–15) — Discovery, Interaction, Causality
# ---------------------------------------------------------------------------
def build_page_8_journey2(pdf: PdfPages):
    fig, ax = new_page()
    draw_chrome(fig, ax, 8, "The Caspian Journey II (Phases 13–15)")
    y = section_heading(ax, 0.92, "07", "The Caspian Journey II (Phases 13–15): Properties, Interactions & Causality",
                        "Ascending Pearl's ladder from raw observation to latent properties, relational structure, and causal interventions.")

    draw_callout(
        ax, 0.06, y, 0.88, 0.145,
        "Human Brain Analogy — 'Visual Cortex -> Parietal Binding -> The Toddler Scientist'",
        "Human cognition climbs three distinct rungs: (1) Visual cortex (V1–IT) separates shape, motion, and texture from raw pixels "
        "(Phase 13); (2) Parietal cortex binds separate objects into relationships—realizing a hammer striking a nail behaves differently "
        "from either alone (Phase 14); (3) The toddler scientist drops a cup off the highchair on purpose (an intervention!) to distinguish "
        "'I caused the splash' from 'rain happened to fall at the same time' (Phase 15).",
        accent=VIOLET, bg=BRAIN_BG, title_size=8.8, body_size=7.7, wrap_w=108
    )
    y -= 0.162

    blocks = [
        ("Phase 13 — Autonomous Property Discovery & Representation Learning (models/discovery.py)", BLUE,
         "Core Question: Can Caspian discover latent environmental properties (e.g., hidden mass, friction, resource density) strictly "
         "from neutral interaction telemetry? Method: Trained pure-NumPy representation encoders via multi-step predictive objectives, "
         "then audited the frozen latent space externally using linear probes and shuffled-label negative controls. Result: Latent axes "
         "aligned strongly with ground-truth physical variables while shuffled probes collapsed near R^2 = 0, proving genuine discovery."),
        ("Phase 14 — Interaction Discovery & Structured Relationships (models/interactions.py, deepsets.py)", TEAL,
         "Core Question: Real worlds are governed by pairwise and multi-entity interactions, not isolated points. Method: Introduced "
         "permutation-invariant DeepSets and structured interaction layers that aggregate relational messages between entities without "
         "hardcoding which pairs interact. Result: Caspian discovered asymmetric and nonlinear interaction laws—while negative-control "
         "architectures lacking relational inductive bias failed cleanly, confirming the structural necessity of relational representations."),
        ("Phase 15 — Causal Discovery & Intervention Learning (models/causal.py)", EMERALD,
         "Core Question: Correlation fails when environments shift; can Caspian learn causal graphs through active do-interventions? "
         "Method: Separated passive observational rollouts from targeted action interventions, testing whether Caspian could predict "
         "counterfactual outcomes under novel interventions where spurious correlations break. Result: Interventional training "
         "significantly outperformed purely observational baselines on out-of-distribution causal tests, laying the foundation for transfer."),
    ]
    for title, col, body in blocks:
        draw_callout(ax, 0.06, y, 0.88, 0.165, title, body, accent=col, bg=LIGHT_BG, title_size=8.5, body_size=7.6, wrap_w=108)
        y -= 0.178

    draw_callout(
        ax, 0.06, y, 0.88, 0.092,
        "Bridge to Phase 16: From One World to Many Worlds",
        "By Phase 15, Caspian could discover properties, relationships, and causal structure inside a single environment. The next "
        "existential test of intelligence: if we drop Caspian into an unfamiliar world whose sensors are rotated or whose rules partially "
        "shift, can it transfer what it knows instead of starting over like a newborn?",
        accent=NAVY, bg="#EEF2FF", title_size=8.4, body_size=7.5, wrap_w=108
    )

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# NEW Page 9: The Caspian Journey III (Phases 16–18) — Transfer, Memory & Planning
# ---------------------------------------------------------------------------
def build_page_9_journey3(pdf: PdfPages):
    fig, ax = new_page()
    draw_chrome(fig, ax, 9, "The Caspian Journey III (Phases 16–18)")
    y = section_heading(ax, 0.92, "08", "The Caspian Journey III (Phases 16–18): Transfer, Memory & Planning",
                        "Aligning across unfamiliar worlds, storing hippocampal engrams, and simulating the future before acting.")

    draw_callout(
        ax, 0.06, y, 0.88, 0.150,
        "Human Brain Analogy — 'The Rental Car + Hippocampal Engrams + Chess Simulation'",
        "• Phase 16 (The Rental Car): When you rent a car in a foreign country, the dashboard looks different and the steering wheel may "
        "be on the right—yet within 3 minutes you align your internal driving map (Q, c) and drive smoothly without re-taking driving school.\n"
        "• Phase 17 (Hippocampal Engrams): Your hippocampus stores separate 'engrams' for biking, swimming, and driving so learning one "
        "never erases the others (zero catastrophic forgetting).\n"
        "• Phase 18 (Prefrontal Chess Simulation): Before moving a piece, your prefrontal cortex plays out 3 moves in imagination (MPC).",
        accent=VIOLET, bg=BRAIN_BG, title_size=8.6, body_size=7.5, wrap_w=110
    )
    y -= 0.168

    blocks = [
        ("Phase 16–16C — Cross-World Transfer & Structural Generalisation (models/transfer.py, transfer_v3.py)", BLUE,
         "Demonstrated that when a new world shares underlying latent dynamics under an unknown orthogonal rotation Q in SO(K) and "
         "offset c, Caspian can recover (Q_hat, c_hat) from a small target trajectory (N = 40 steps) and transfer its dynamics model "
         "with dramatic sample-efficiency gains. Equally important, Phase 16C exposed 'negative transfer'—when blindly transferring "
         "into a structurally incompatible world (C7) performs WORSE than learning from scratch!"),
        ("Phase 17–17C — Continual Learning & Persistent Environmental Memory (models/memory.py, world_model.py)", TEAL,
         "Engineered the BayesianDynamicsEngram: a compact, self-contained statistical memory storing per-action transition weights "
         "theta_trans, posterior parameter covariances cov_trans, aleatoric noise sigma_cov_trans, and learned state-box geometry "
         "(U_box, z_min, z_max). Caspian can store multiple worlds in persistent memory, retrieve the closest matching engram upon "
         "entering a new environment, and retain prior knowledge indefinitely with zero catastrophic forgetting."),
        ("Phase 18–18D — Integrated Predictive World Model & Autonomous Planning (models/planner.py)", GOLD,
         "Coupled the Bayesian world model with an uncertainty-guided receding-horizon Model Predictive Control (MPC) planner "
         "(horizon H = 3). At each timestep, Caspian rolls out candidate action sequences inside its latent engram, respects learned "
         "box boundaries (boundary-aware clamping), and penalizes epistemic uncertainty (beta * sigma_pred) so the agent naturally "
         "avoids poorly understood regions while maximizing cumulative operational return."),
    ]
    for title, col, body in blocks:
        draw_callout(ax, 0.06, y, 0.88, 0.164, title, body, accent=col, bg=LIGHT_BG, title_size=8.5, body_size=7.6, wrap_w=108)
        y -= 0.178

    draw_callout(
        ax, 0.06, y, 0.88, 0.090,
        "Bridge to Phase 19: Leaving the Toy Sandbox for Bounded Real-World Operations",
        "With representation, causality, cross-world alignment, hippocampal memory, and MPC planning unified, Caspian was ready for "
        "its hardest challenge yet: an operational cluster control prototype where getting transfer wrong causes real SLA failures.",
        accent=NAVY, bg="#EEF2FF", title_size=8.4, body_size=7.5, wrap_w=108
    )

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# NEW Page 10: The Caspian Journey IV (Phases 19–19H) — Deployment & Metacognition
# ---------------------------------------------------------------------------
def build_page_10_journey4(pdf: PdfPages):
    fig, ax = new_page()
    draw_chrome(fig, ax, 10, "The Caspian Journey IV (Phases 19–19H)")
    y = section_heading(ax, 0.92, "09", "The Caspian Journey IV (Phases 19–19H): Deployment & Metacognition",
                        "From operational cluster control to knowing what you don't know—the hardest scientific arc in Project Caspian.")

    draw_callout(
        ax, 0.06, y, 0.88, 0.150,
        "Human Brain Analogy — 'Metacognition & The Honest Pilot'",
        "Intelligence without self-doubt is dangerous. A reckless pilot trusts a frozen altimeter and flies into a mountain; a "
        "metacognitive pilot cross-checks instruments (Safeguard C & D), knows when fog obscures the runway (INSUFFICIENT_EVIDENCE / "
        "DYNAMICS_UNCERTAINTY), and aborts a landing at the wrong airport (0/300 C7 false transfers). Phases 19–19H gave Caspian true "
        "mathematical metacognition: the ability to diagnose WHAT shifted, HOW CERTAIN it is, and WHEN to refuse transfer.",
        accent=VIOLET, bg=BRAIN_BG, title_size=8.6, body_size=7.6, wrap_w=108
    )
    y -= 0.168

    blocks = [
        ("Phases 19–19F — Operational Cluster Prototype & Shift Taxonomy (prototype/caspian_ops_agent.py)", NAVY,
         "Deployed CaspianOpsAgent onto OperationalClusterEnv across 8 core conditions (C1 unchanged, C2 representation rotation, "
         "C3 dynamics shift, C4 reward shift, C5 boundary shift, C6 combined shift, C7 non-isomorphic alien world, C7b reconstruct) "
         "plus 3 unseen generalization shifts (U1–U3). Built TransferDecisionEngine to choose ADAPT vs RECONSTRUCT cleanly."),
        ("Phase 19G — Probabilistic Diagnostics, Iterative ECM & The Independent Forensic Audit", AMBER,
         "Added Stage B uncertainty propagation and Stage C iterative ECM alignment (Dirichlet alpha = 1.02, max_iters = 2), frozen "
         "at commit dcc4d68 (Stage D commit 2fc42b48). Crucially, a read-only forensic audit uncovered 5 deep mathematical weaknesses "
         "hiding behind good aggregate scores: (1) shared-source covariance collapse at N=120, (2) passive O(sqrt(K)) box inward bias, "
         "(3) N=120 ECE degradation, (4) underpowered C7 safety testing, and (5) wall-clipping abstention on C5."),
        ("Phase 19H Stages 1–3 — Uncertainty Adequacy, Safeguard D & 570-Seed Confirmatory Validation", EMERALD,
         "Built opt-in candidate models/uncertainty_adequacy.py without touching frozen 19G. Stage 2 & 2.1 exploratory work discovered "
         "Seed 7205's out-of-support epistemic-inflation bypass and derived scale-invariant Safeguard D + WLS Sandwich/HC1 + oracle-free "
         "geo_hessian + Prior-Odds Platt + Mondrian Conformal + 5-category diagnostics. Locked Stage 3 (570 pristine seeds) confirmed "
         "0/300 H7 safety (vs 19G's 3/300 failure), 2.6x N=120 ECE cut (H4 MET), and utility parity (H6 MET), while honestly logging "
         "4 NOT MET hypotheses (revealing HC1's N=40 conservatism and proving source-only wls_sandwich is superior across N=40–120)."),
    ]
    for title, col, body in blocks:
        draw_callout(ax, 0.06, y, 0.88, 0.172, title, body, accent=col, bg=LIGHT_BG, title_size=8.4, body_size=7.4, wrap_w=110)
        y -= 0.184

    draw_callout(
        ax, 0.06, y, 0.88, 0.080,
        "The Result of Metacognitive Rigor",
        "Caspian now distinguishes 5 distinct uncertainty states (COMPATIBLE_VERIFIED, GENUINE_INCOMPATIBILITY, DYNAMICS_UNCERTAINTY, "
        "GEOMETRIC_BOUNDARY_UNCERTAINTY, SUSPECTED_MISSPECIFICATION) rather than blindly guessing 'compatible' or 'incompatible'.",
        accent=TEAL, bg="#ECFDF5", title_size=8.2, body_size=7.4, wrap_w=110
    )

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 11: Master Chronological Progression Table (Phases 0–19H + Brain Analogies)
# ---------------------------------------------------------------------------
def build_page_11_progress_table(pdf: PdfPages):
    fig, ax = new_page()
    draw_chrome(fig, ax, 11, "Master Progression Table (Phases 0–19H)")
    y = section_heading(ax, 0.92, "10", "Master Chronological Progression Table: Phases 0 through 19H",
                        "At-a-glance map linking every Caspian research phase to its human-brain analog and verified scientific milestone.")

    prog_rows = [
        ("Phases 0–12", "Foundational 2D World & Firewall", "Newborn's First Room (raw surprise)",
         "Isolated 2D world, Semantic Firewall, pure-NumPy analytical stack, 'Fake vs. Legit' governance."),
        ("Phase 13", "Autonomous Property Discovery", "Visual Cortex V1–IT (disentangling)",
         "Discovered latent physical properties from neutral telemetry; shuffled probes R^2 <= 0.05."),
        ("Phase 14", "Interaction Discovery", "Parietal Binding (object relations)",
         "Learned pairwise/multi-entity interactions via DeepSets; non-relational controls failed."),
        ("Phase 15", "Causal Discovery & Interventions", "Toddler Scientist (do-experiments)",
         "Separated causal do-interventions from passive correlation on OOD counterfactuals."),
        ("Phase 16–16C", "Cross-World Structural Transfer", "Driving a Rental Car (SO(K) align)",
         "Aligned rotated/shifted worlds (Q, c) in ~40 steps; exposed negative transfer on C7."),
        ("Phase 17–17C", "Continual Engram Memory", "Hippocampal Engrams (no forgetting)",
         "Built BayesianDynamicsEngram library retaining multiple worlds with zero forgetting."),
        ("Phase 18–18D", "Predictive World Model & MPC", "Prefrontal Chess Simulation (H=3)",
         "Coupled Bayesian world models with boundary-aware, uncertainty-guided MPC planning."),
        ("Phase 19–19F", "Operational Cluster Prototype", "Bounded Real-World Operations",
         "Deployed CaspianOpsAgent across C1–C7b & U1–U3; built ADAPT vs RECONSTRUCT engine."),
        ("Phase 19G", "Probabilistic Diagnostics & Audit", "Self-Audit of Confidence Flaws",
         "Added ECM alignment (alpha=1.02). Read-only forensic audit uncovered 5 statistical gaps."),
        ("Phase 19H S1–2", "Uncertainty Adequacy & Safeguard D", "Checking Blurry Glasses & Map Edge",
         "Derived WLS Sandwich/HC1, geo_hessian, Platt/Mondrian, Safeguard D (Seed 7205 discovery)."),
        ("Phase 19H S3", "Locked Confirmatory (570 Seeds)", "The Honest Metacognitive Pilot",
         "3/7 MET (H7 0/300 vs 19G 3/300; H4 2.6x ECE cut; H6 +29.2 vs scratch); 4/7 NOT MET logged."),
        ("Phase 20 (Next)", "Integrated System Consolidation", "Unified Mind & Benchmark Defense",
         "Full-system integration, ablations, literature comparison, publication-grade consolidation."),
    ]
    draw_table(ax, 0.06, y, [0.12, 0.21, 0.21, 0.34],
               ["Phase", "Research Milestone", "Human Brain Analogy", "Verified Scientific Outcome"],
               prog_rows, row_h=0.062, header_h=0.028, font_size=6.8)

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 12: Phase 19H Stage 3 Live Confirmatory Vector Charts (Figures 2 & 3)
# ---------------------------------------------------------------------------
def build_page_12_charts(pdf: PdfPages, s3: dict):
    fig, ax = new_page()
    draw_chrome(fig, ax, 12, "Stage 3 Confirmatory Evidence (Charts)")
    section_heading(ax, 0.92, "11", "Phase 19H Stage 3 Confirmatory Evidence (Figures 2 & 3)",
                    "All plots rendered directly from locked raw JSON (logs/phase19h/p19h_stage3_confirmatory_results.json).")

    ax1 = fig.add_axes([0.08, 0.54, 0.39, 0.27])
    budgets = ["N=40", "N=80", "N=120"]
    x = np.arange(3)
    w = 0.25
    a1 = s3["arm1_h1_h2"]["summary_by_N"]
    for idx, (m, lab, col) in enumerate([
        ("19g_iid", "Frozen 19G (i.i.d.)", CRIMSON),
        ("wls_sandwich", "WLS Sandwich (Src-Only)", TEAL),
        ("wls_hc1", "WLS HC1 (Locked Primary)", BLUE),
    ]):
        vals = [a1[f"N_{n}"][m]["ratio_emp_to_pred"] for n in (40, 80, 120)]
        lo = [vals[i] - a1[f"N_{n}"][m]["ratio_cluster_ci95"][0] for i, n in enumerate((40, 80, 120))]
        hi = [a1[f"N_{n}"][m]["ratio_cluster_ci95"][1] - vals[i] for i, n in enumerate((40, 80, 120))]
        ax1.bar(x + (idx - 1) * w, vals, width=w, color=col, alpha=0.88, label=lab, edgecolor="white")
        ax1.errorbar(x + (idx - 1) * w, vals, yerr=[lo, hi], fmt="none", ecolor=NAVY, elinewidth=0.9, capsize=2.5)
    ax1.axhspan(0.80, 1.25, color=EMERALD, alpha=0.10, label="Target [0.80, 1.25]")
    ax1.axhline(1.0, color=NAVY, ls="--", lw=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels(budgets, fontsize=8)
    ax1.set_ylabel("Emp RMSE / Pred RMS", fontsize=8, fontweight="bold", color=NAVY)
    ax1.set_title("Fig 2A: Alignment Covariance Ratio (180 Pairs, 30 Clusters)", fontsize=8.4, fontweight="bold", color=NAVY)
    ax1.set_ylim(0.0, 1.95); ax1.legend(fontsize=6.2, loc="upper left", frameon=True); ax1.grid(axis="y", alpha=0.25)

    ax2 = fig.add_axes([0.55, 0.54, 0.39, 0.27])
    a2 = s3["arm2_h3_h4_h5_h6"]["h4_cal_by_N"]
    ece_19g = [a2[f"N_{n}"]["C0_19g_logistic"]["ece"] for n in (40, 80, 120)]
    ece_platt = [a2[f"N_{n}"]["C2a_19h_platt"]["ece"] for n in (40, 80, 120)]
    ax2.plot(x, ece_19g, marker="o", lw=2.0, color=CRIMSON, label="Frozen 19G Logistic")
    ax2.plot(x, ece_platt, marker="s", lw=2.0, color=EMERALD, label="19H Prior-Odds Platt (H4 MET)")
    ax2.axhline(0.05, color=AMBER, ls="--", lw=1.0, label="Pre-Registered ECE <= 0.05")
    for i in range(3):
        ax2.text(x[i], ece_19g[i] + 0.004, f"{ece_19g[i]:.3f}", fontsize=7, ha="center", color=CRIMSON, fontweight="bold")
        ax2.text(x[i], ece_platt[i] - 0.007, f"{ece_platt[i]:.3f}", fontsize=7, ha="center", color=EMERALD, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(budgets, fontsize=8)
    ax2.set_ylabel("Expected Calibration Error (ECE)", fontsize=8, fontweight="bold", color=NAVY)
    ax2.set_title("Fig 2B: Out-of-Sample ECE (Fit 1201–1260, Eval 501–530)", fontsize=8.4, fontweight="bold", color=NAVY)
    ax2.set_ylim(0.0, 0.085); ax2.legend(fontsize=6.4, loc="upper left", frameon=True); ax2.grid(axis="y", alpha=0.25)

    ax3 = fig.add_axes([0.08, 0.14, 0.39, 0.27])
    a3 = s3["arm3_h7_safety"]["summary"]
    d0_k = [a3["N_40"]["Combined_300_independent"]["D0_19g_transfer_accepted_k"],
            a3["N_120"]["Combined_300_independent"]["D0_19g_transfer_accepted_k"]]
    d1_k = [a3["N_40"]["Combined_300_independent"]["D1_19h_transfer_accepted_k"],
            a3["N_120"]["Combined_300_independent"]["D1_19h_transfer_accepted_k"]]
    x3 = np.arange(2)
    ax3.bar(x3 - 0.17, d0_k, width=0.32, color=CRIMSON, alpha=0.88, label="Frozen 19G (D0_19g)")
    ax3.bar(x3 + 0.17, d1_k, width=0.32, color=EMERALD, alpha=0.92, label="Locked 19H (D1_19h: 0/300)")
    ax3.axhline(1.0, color=AMBER, ls="--", lw=1.1, label="H7 Hard Limit (k <= 1 / 300)")
    for i in range(2):
        ax3.text(x3[i] - 0.17, d0_k[i] + 0.12, f"{d0_k[i]}/300", fontsize=7.5, ha="center", fontweight="bold", color=CRIMSON)
        ax3.text(x3[i] + 0.17, d1_k[i] + 0.12, f"{d1_k[i]}/300", fontsize=7.5, ha="center", fontweight="bold", color=EMERALD)
    ax3.set_xticks(x3); ax3.set_xticklabels(["N=40\n(n=300)", "N=120\n(n=300)"], fontsize=8)
    ax3.set_ylabel("False Transfer Acceptances (k)", fontsize=8, fontweight="bold", color=NAVY)
    ax3.set_title("Fig 3A: Hard Safety Gate H7 (150 C7 + 150 C7b Independent)", fontsize=8.2, fontweight="bold", color=NAVY)
    ax3.set_ylim(0, 3.8); ax3.legend(fontsize=6.4, loc="upper left", frameon=True); ax3.grid(axis="y", alpha=0.25)

    ax4 = fig.add_axes([0.55, 0.14, 0.39, 0.27])
    a4 = s3["arm4_secondary_stress"]
    cats = ["Heavy-Clip C5\nCompat Rescue", "Heavy-Clip C5\nBnd Detect", "Nonlinear Quad\nMisspec Hit", "Clean C1\nFalse Misspec"]
    v19g = [a4["forced_heavy_clip_C5_085"]["19g_compat_rate"] * 100,
            a4["forced_heavy_clip_C5_085"]["19g_bnd_rate"] * 100, 0.0, 0.0]
    v19h = [a4["forced_heavy_clip_C5_085"]["19h_compat_rate"] * 100,
            a4["forced_heavy_clip_C5_085"]["19h_bnd_rate"] * 100,
            a4["misspecification_trigger"]["nonlinear_quad_hit_rate"] * 100,
            a4["misspecification_trigger"]["clean_c1_false_misspec_rate"] * 100]
    x4 = np.arange(4)
    ax4.bar(x4[:2] - 0.17, v19g[:2], width=0.32, color=CRIMSON, alpha=0.82, label="Frozen 19G")
    ax4.bar(x4 + np.array([0.17, 0.17, 0.0, 0.0]), v19h, width=0.32, color=TEAL, alpha=0.92, label="Locked 19H (D1_19h)")
    for i, val in enumerate(v19h):
        ox = 0.17 if i < 2 else 0.0
        ax4.text(x4[i] + ox, val + 2.5, f"{val:.1f}%", fontsize=7.0, ha="center", fontweight="bold", color=NAVY)
    for i in range(2):
        ax4.text(x4[i] - 0.17, v19g[i] + 2.5, f"{v19g[i]:.1f}%", fontsize=7.0, ha="center", color=CRIMSON)
    ax4.set_xticks(x4); ax4.set_xticklabels(cats, fontsize=6.6)
    ax4.set_ylabel("Rate (%)", fontsize=8, fontweight="bold", color=NAVY)
    ax4.set_title("Fig 3B: Confirmatory Stress Checks (1801–1830, n=30)", fontsize=8.2, fontweight="bold", color=NAVY)
    ax4.set_ylim(0, 130); ax4.legend(fontsize=6.4, loc="upper right", frameon=True); ax4.grid(axis="y", alpha=0.25)

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 13: Phase 19H Stage 3 Complete Scorecard & Decision Utility
# ---------------------------------------------------------------------------
def build_page_13_scorecard(pdf: PdfPages, s3: dict):
    fig, ax = new_page()
    draw_chrome(fig, ax, 13, "Stage 3 Confirmatory Scorecard")
    y = section_heading(ax, 0.92, "12", "Phase 19H Stage 3 Pre-Registered Scorecard & Utility Results",
                        "Complete uncorrected and Holm-Bonferroni corrected outcomes across all 7 primary hypotheses (570 seeds).")

    hb = s3["multiplicity_holm_bonferroni"]
    sc_rows = [
        ("P19H-H1", "wls_hc1 vs 19g_iid (180 pairs)", "cov95 p=0.0002; N=80 |r-1| 0.145 vs 0.074",
         f"{hb['raw_pvals']['P19H-H1']:.4f}", f"{hb['holm_adjusted_pvals']['P19H-H1']:.4f}", "NOT MET"),
        ("P19H-H2", "wls_hc1 adequacy (N=40/80/120)", "N80=0.855, N120=1.050 PASS; N40=0.735 (<0.75)",
         "—", "—", "NOT MET"),
        ("P19H-H3", "C1–C4 FP at N=120 (30 seeds)", "FP 0.025->0.000 (0/120), C5=1.0, C2_205=0.90",
         f"{hb['raw_pvals']['P19H-H3']:.4f}", f"{hb['holm_adjusted_pvals']['P19H-H3']:.4f}", "NOT MET"),
        ("P19H-H4", "Out-of-sample ECE (501–530)", "Platt ECE 0.031/0.016/0.025; N120 2.6x cut",
         f"{hb['raw_pvals']['P19H-H4']:.4f}", f"{hb['holm_adjusted_pvals']['P19H-H4']:.4f}", "MET"),
        ("P19H-H5", "Prior-odds shift U1–U3 (N=40)", "Brier 0.126->0.113, ECE 0.163->0.073 (n=30)",
         f"{hb['raw_pvals']['P19H-H5']:.4f}", f"{hb['holm_adjusted_pvals']['P19H-H5']:.4f}", "NOT MET"),
        ("P19H-H6", "Utility non-inferiority (N=40)", "D1=265.974 vs D0=265.939 (+0.035), 0 regr.",
         f"{hb['raw_pvals']['P19H-H6']:.4f}", f"{hb['holm_adjusted_pvals']['P19H-H6']:.4f}", "MET"),
        ("P19H-H7", "Hard Safety Gate (300 ind.)", "0/300 at N=40 & N=120 (CP95 <= 0.994%)",
         "Unrelaxed", "Unrelaxed", "MET"),
    ]
    y = draw_table(ax, 0.06, y, [0.09, 0.22, 0.34, 0.075, 0.08, 0.075],
                   ["ID", "Primary Endpoint", "Observed Confirmatory Result", "Raw p", "Holm p", "Verdict"],
                   sc_rows, row_h=0.034, header_h=0.029, font_size=7.0)

    y -= 0.028
    ax.text(0.06, y, "INTEGRATED DECISION UTILITY & SAFETY PER CONDITION (501–530, n = 30 SEEDS, N = 40)",
            fontsize=9.0, fontweight="bold", color=NAVY, va="top")
    y -= 0.024

    u = s3["arm2_h3_h4_h5_h6"]["h6_utility"]
    pc = u["per_condition"]
    u_rows = [[c, f"{pc[c]['scratch']:.2f}", f"{pc[c]['D0_19g']:.2f}", f"{pc[c]['D1_19h']:.2f}",
               f"{pc[c]['D1_minus_D0']:+.3f}", f"{pc[c]['D1_minus_D0_ci95']}"]
              for c in ("C1_unchanged", "C2_repr_only", "C3_dyn_only", "C4_rew_only",
                        "C5_bnd_only", "C6_combined", "C7_non_isomorphic", "C7b_reconstruct")]
    u_rows.append(["OVERALL MEAN", f"{u['scratch_mean']:.2f}", f"{u['D0_19g_mean']:.2f}", f"{u['D1_19h_mean']:.2f}",
                   f"{u['D1_minus_D0']:+.3f}", f"{u['D1_minus_D0_ci95']}"])
    y = draw_table(ax, 0.06, y, [0.22, 0.12, 0.12, 0.12, 0.11, 0.19],
                   ["Condition", "Scratch", "Frozen 19G", "Locked 19H", "Delta", "95% Bootstrap CI"],
                   u_rows, row_h=0.027, header_h=0.027, font_size=7.1)

    draw_callout(
        ax, 0.06, y - 0.022, 0.88, 0.138,
        "Key Synthesis: Why '3/7 MET' Is Scientifically Stronger Than an Inflated '7/7'",
        "• Hard Safety Proven: Frozen 19G FAILED H7 at N=120 (3/300 false acceptances across independent C7/C7b), "
        "whereas Locked 19H achieved 0/300 at BOTH N=40 and N=120.\n"
        "• Zero Post-Hoc Switching: Even though source-only wls_sandwich satisfied H2 at all 3 budgets (0.894 / 0.943 / 1.129) "
        "and C1–C4 FP was 0/360 across all budgets, Stage 3 strictly judged the locked primary criteria without moving goalposts.\n"
        "• Actionable Engineering Insight: Adopting wls_sandwich uniformly retains all confirmed gains in H4, H6, and H7 while "
        "eliminating HC1's N=40 conservatism.",
        accent=EMERALD, bg="#ECFDF5", title_size=8.4, body_size=7.4, wrap_w=108
    )

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 14: Honest Scientific Limitations & Validated Boundaries
# ---------------------------------------------------------------------------
def build_page_14_limits(pdf: PdfPages):
    fig, ax = new_page()
    draw_chrome(fig, ax, 14, "Scientific Limitations & Boundaries")
    y = section_heading(ax, 0.92, "13", "Honest Scientific Limitations, Failure Modes & Boundaries",
                        "Documenting exactly where Caspian's mathematical assumptions break down and what remains unsolved.")

    limits = [
        ("1. Finite-Sample HC1 Conservatism & Low-N Expansion Power (N = 40)", AMBER,
         "With p = 10 alignment parameters at N = 40, HC1's N_eff/(N_eff - 10) multiplier inflates SD by ~1.16x, pushing "
         "confirmatory ratio to 0.7349 (< 0.75) and reducing C2_exp_205 subtle-expansion recall to 0.100 (recovering to 0.633 "
         "at N=80 and 0.900 at N=120). Remedy: Adopt source-only wls_sandwich (confirmatory ratio 0.894 / 0.943 / 1.129)."),
        ("2. Observation-Noise Fragility of Extreme-Value Boundary Tests", CRIMSON,
         "Phase 19H synthetic verification (Inv B1) proved that extreme-value box-exceedance tests suffer 20% FP at "
         "sigma_obs = 0.03 and 80% FP at sigma_obs = 0.08 when sensor observation noise is unmodeled. Extending Caspian to "
         "noisy physical sensors requires explicit measurement-error deconvolution or quantile/conformal boundary tests."),
        ("3. Defense-in-Depth Dependency on Rare C7@N120 Extrapolations", CRIMSON,
         "While integrated D1_19h achieved 0/300 false transfers at N=120, 2/150 C7_non_isomorphic seeds (1532, 1545) passed "
         "the standalone 19h_compat gate before being blocked by TransferDecisionEngine's dynamics gate. Standalone compatibility "
         "must never be deployed without defense-in-depth."),
        ("4. Linear-Gaussian Interior Dynamics & Wall-Clipping Non-Gaussianity", BLUE,
         "BayesianDynamicsEngram assumes locally linear Gaussian transitions in the interior of the state box. Heavy wall "
         "clipping introduces truncated non-Gaussian residuals; while EM responsibilities and clip_aware rescue 96.7% of heavy-clip "
         "C5 worlds, strongly nonlinear continuous dynamics require kernel/neural-ensemble extensions in Phase 20."),
        ("5. Calibration vs. Proper-Score Resolution Trade-Off", TEAL,
         "Honest variance denominators lower raw z-statistics on borderline C6_combined worlds. While PriorOddsPlattCalibrator "
         "cuts N=120 ECE 2.6x (0.0648 -> 0.0251) and recovers C6 recall to 0.720, raw Brier (0.0483 vs 0.0396) and Log Loss "
         "(0.1844 vs 0.1530) remain slightly higher than overconfident 19G due to lower resolution (0.169 vs 0.185)."),
        ("6. Low-Sample Label Priority Overlap & Bounded Environment Scope", SLATE,
         "At extreme low sample sizes (N=12 or N_src=80), INSUFFICIENT_EVIDENCE and DYNAMICS_UNCERTAINTY overlap in priority "
         "(safe abstention, but blurred attribution). Finally, all Phase 19–19H validations occur in bounded 4D/8D operational "
         "environments; scaling to high-dimensional visual or multi-agent continuous control remains a Phase 20+ frontier."),
    ]
    for title, col, body in limits:
        draw_callout(ax, 0.06, y, 0.88, 0.122, title, body, accent=col, bg=LIGHT_BG, title_size=8.4, body_size=7.4, wrap_w=110)
        y -= 0.132

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 15: Phase 20 Roadmap & Future Capabilities
# ---------------------------------------------------------------------------
def build_page_15_phase20(pdf: PdfPages):
    fig, ax = new_page()
    draw_chrome(fig, ax, 15, "Phase 20 Roadmap & Future Capabilities")
    y = section_heading(ax, 0.92, "14", "Phase 20: Integrated System Validation & Future Capabilities",
                        "Central Question: What has Caspian actually demonstrated, and how does it compare with existing approaches?")

    intro = (
        "Phase 20 is NOT a ceremonial victory lap—it is Caspian's rigorous research consolidation phase. Its mission is to "
        "integrate every validated capability from Phases 13–19H into one unified, reproducible system, conduct comprehensive "
        "ablation studies and systematic literature comparisons, and establish Caspian's exact scientific contribution."
    )
    ax.text(0.06, y, textwrap.fill(intro, width=106), fontsize=8.4, color=TEXT, va="top", linespacing=1.4)
    y -= 0.080

    ax.text(0.06, y, "THE 10 PHASE 20 SYSTEM VALIDATION DIMENSIONS", fontsize=9.0, fontweight="bold", color=NAVY, va="top")
    y -= 0.022
    dim_rows = [
        ("1. Discovery", "Can it autonomously discover latent environmental properties?", "Phase 13 + Probe Audit"),
        ("2. Representation", "Does it construct scale-invariant, semantically pure latents?", "SVD/PCA + AST Firewall"),
        ("3. Interaction", "Can it identify structured entity/variable relationships?", "Phase 14 DeepSets"),
        ("4. Causality", "Can it predict do-intervention outcomes vs correlation?", "Phase 15 Causal Learner"),
        ("5. Generalisation", "Can it align & transfer safely to unfamiliar worlds?", "Phases 16 & 19H (0/300 H7)"),
        ("6. Memory", "Can it retain & update engrams without forgetting?", "Phase 17 Engram Library"),
        ("7. Prediction", "Are predictive uncertainties statistically calibrated?", "Phase 19H (2.6x ECE cut)"),
        ("8. Planning", "Does uncertainty-guided MPC improve return & CVaR?", "Phases 18 & 19H (+29.2)"),
        ("9. Adaptation", "Does it separate dynamics, reward & boundary shifts?", "5-Category Diagnostics"),
        ("10. Application", "Does it deliver measurable utility in bounded ops?", "Phase 19 Prototype"),
    ]
    y = draw_table(ax, 0.06, y, [0.16, 0.46, 0.26],
                   ["Dimension", "Phase 20 Scientific Evaluation Question", "Validated Foundation"],
                   dim_rows, row_h=0.027, header_h=0.027, font_size=7.1)

    y -= 0.026
    ax.text(0.06, y, "CONCRETE FUTURE CAPABILITIES & ARCHITECTURAL UPGRADES FOR PHASE 20+",
            fontsize=9.0, fontweight="bold", color=NAVY, va="top")
    y -= 0.024

    future_cards = [
        ("A. Unified Phase 19H Integration", TEAL,
         "Promote Safeguard C (wls_sandwich) + Safeguard D + geo_hessian + PriorOddsPlatt + Mondrian Conformal + "
         "adaptive_misspec_guard from opt-in candidate into the unified CaspianWorldModel & TransferDecisionEngine."),
        ("B. Active Boundary & Causal Probing", BLUE,
         "Replace passive trajectory boundary estimation with active corner-seeking exploration policies, collapsing "
         "the O(sqrt(K)) inward bias theorem and accelerating C2_exp_205 & C6 detection at low N."),
        ("C. Nonlinear & Noisy-Sensor Extensions", GOLD,
         "Extend Bayesian linear engrams with kernel/ensemble residual models and observation-noise deconvolution "
         "to overcome sigma_obs fragility and handle nonlinear continuous dynamics."),
        ("D. Literature Benchmarking & Paper", NAVY,
         "Benchmark Caspian against established model-based RL, causal representation learning, and conformal "
         "transfer baselines across independent seeds; publish the complete reproducible technical paper."),
    ]
    for i, (ft, col, fb) in enumerate(future_cards):
        fx = 0.06 + (i % 2) * 0.45
        fy = y - (i // 2) * 0.130
        draw_callout(ax, fx, fy, 0.43, 0.116, ft, fb, accent=col, bg=LIGHT_BG, title_size=8.2, body_size=7.3, wrap_w=54)

    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Page 16: Expected Mastery & Research Defense Curriculum
# ---------------------------------------------------------------------------
def build_page_16_curriculum(pdf: PdfPages):
    fig, ax = new_page()
    draw_chrome(fig, ax, 16, "Mastery & Defense Curriculum")
    y = section_heading(ax, 0.92, "15", "Expected Mastery: From Mathematical Foundations Upward",
                        "What every researcher/engineer operating on Project Caspian is expected to know and defend from first principles.")

    curr_rows = [
        ("1. Linear Algebra\n& Subspaces",
         "SVD, PCA, orthonormal bases, Procrustes SO(K), Kronecker products, Cholesky, Woodbury, PSD",
         "Latent encoding Z=(X-mu)W, affine dynamics transform, G_i=Q_epi^T(I kron psi_i), singularity-free marginal Fisher",
         "world_model.py\nuncertainty_adequacy.py"),
        ("2. Differential Geom.\n& Lie Theory",
         "Manifold SO(K), Lie algebra so(K) skew-symmetric basis, exp map, Gauss-Newton Hessian, support functions",
         "Rotation Jacobian J_omega, oracle-free box orientation uncertainty sigma_geo, O(sqrt(K)) passive inward bias",
         "probabilistic_diagnostics.py\nuncertainty_adequacy.py"),
        ("3. Bayesian Linear\nInference",
         "Conjugate posterior covariance, epistemic vs aleatoric decomposition, predictive covariance, scale invariance",
         "C_pred = Sigma_eps + psi^T Sigma_Theta psi; why unconstrained c_hat causes O(||z||^2) epistemic blowup (Safeguard D)",
         "world_model.py\nuncertainty_adequacy.py"),
        ("4. Robust Statistics\n& Sandwich Theory",
         "WLS bread/meat, Huber-White HC0/HC1, finite-sample DOF N/(N-p), cluster-robust variance, cross-obs coupling",
         "Irreducible O(1/N_src) shared-source floor; Safeguard C isolation (zero target residuals in compatibility gate)",
         "uncertainty_adequacy.py\ntest_phase19h.py"),
        ("5. Latent-Variable\nEM / ECM",
         "E-step soft responsibilities w_i, M-step weighted updates, Dirichlet priors, mixture filtering of clipped walls",
         "Iterative alignment (alpha=1.02, max_iters=2); clip_aware compatibility rescuing 96.7% heavy-clip C5",
         "probabilistic_diagnostics.py\nuncertainty_adequacy.py"),
        ("6. Calibration &\nConformal Theory",
         "Proper scoring (Brier Murphy, Log Loss), debiased L2-ECE, Platt prior-odds Bayes shift, Mondrian split conformal",
         "Out-of-sample calibration fit on disjoint split; 2.6x N=120 ECE reduction; 95.0%–96.7% distribution-free coverage",
         "uncertainty_adequacy.py\nphase19h_stage3_*.py"),
        ("7. Confirmatory\nBiostatistics",
         "Pre-registration, Clopper-Pearson & Wilson bounds, power analysis, Holm-Bonferroni FWER, cluster bootstrap",
         "300 independent C7/C7b trials (CP95 <= 0.994%), source-cluster bootstrap for H2, honest MET/NOT MET verdicts",
         "PHASE_19H_STAGE3_\nCONFIRMATORY_PROTOCOL"),
        ("8. Optimal Control\n& AI Governance",
         "Receding-horizon MPC, epistemic risk penalty, CVaR tail risk, AST static analysis, seed provenance firewalls",
         "Uncertainty-guided ADAPT vs RECONSTRUCT (+29.2 vs scratch, CVaR parity), 0 AST violations across 22 files",
         "planner.py\ntransfer_decision.py"),
    ]
    y_end = draw_table(ax, 0.06, y, [0.16, 0.27, 0.29, 0.16],
                       ["Foundational Pillar", "Mathematics Expected", "Direct Role in Project Caspian", "Primary Code / Docs"],
                       curr_rows, row_h=0.071, header_h=0.029, font_size=6.6)

    draw_callout(
        ax, 0.06, y_end - 0.020, 0.88, 0.145,
        "Defense Readiness Standard — Four Questions You Must Always Be Able to Answer",
        "1. Why did frozen Phase 19G collapse at N=120?  (Shared source-parameter epistemic coupling O(1/N_src) + O(sqrt(K)) passive box inward bias.)\n"
        "2. Why can't empirical Huber-White residuals enter the dynamics compatibility gate?  (Safeguard C: huge C7 residuals inflate variance and mask mismatch.)\n"
        "3. How did Seed 7205 bypass Stage 2, and how does Safeguard D stop it?  (Unconstrained c_hat escaped 3.43x outside box -> O(||z||^2) C_epi blowup; Safeguard D gates rho_sup <= 2.0 & rho_epi <= 2.5.)\n"
        "4. Why is '3/7 MET' in Stage 3 a scientific success rather than a failure?  (It proved 0/300 H7 safety vs 19G's 3/300, 2.6x ECE cut, utility parity, and exposed HC1's N=40 conservatism—guiding Phase 20 with truth, not overfitting.)",
        accent=NAVY, bg="#EEF2FF", title_size=8.3, body_size=7.1, wrap_w=114
    )

    pdf.savefig(fig)
    plt.close(fig)


def main():
    s3_path = Path("logs/phase19h/p19h_stage3_confirmatory_results.json")
    s3 = json.loads(s3_path.read_text(encoding="utf-8"))
    out_pdf = Path("docs/Project_Caspian_Master_Technical_Monograph.pdf")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(out_pdf) as pdf:
        d_info = pdf.infodict()
        d_info["Title"] = "Project Caspian — Branded Master Technical Monograph (Phases 0–20)"
        d_info["Author"] = "Project Caspian Research Program"
        d_info["Subject"] = "Artificial Ontological Intelligence: Architecture, Brain Analogies, Mathematical Foundations, Progress (0-19H), Limits & Phase 20"

        build_page_1_cover(pdf, s3)
        build_page_2_exec_toc(pdf)
        build_page_3_architecture(pdf)
        build_page_4_math1(pdf)
        build_page_5_math2(pdf)
        build_page_6_math3(pdf)
        build_page_7_journey1(pdf)
        build_page_8_journey2(pdf)
        build_page_9_journey3(pdf)
        build_page_10_journey4(pdf)
        build_page_11_progress_table(pdf)
        build_page_12_charts(pdf, s3)
        build_page_13_scorecard(pdf, s3)
        build_page_14_limits(pdf)
        build_page_15_phase20(pdf)
        build_page_16_curriculum(pdf)

    sha = hashlib.sha256(out_pdf.read_bytes()).hexdigest()
    print(f"Generated {out_pdf} ({out_pdf.stat().st_size:,} bytes, {TOTAL_PAGES} pages) SHA-256: {sha}")


if __name__ == "__main__":
    main()
