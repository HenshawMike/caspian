"""Generate CASPIAN_PLAIN_ENGLISH_GUIDE.pdf in a clean monochrome layout.

Run:
    .venv/bin/python Caspian_Application/docs/generate_guide_pdf.py
"""
from __future__ import annotations

from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

APP_ROOT = Path(__file__).resolve().parent.parent
LOGO_LIGHT = APP_ROOT / "ui" / "public" / "logo-light.png"
OUT_PDF = APP_ROOT / "docs" / "CASPIAN_PLAIN_ENGLISH_GUIDE.pdf"


def _styles():
    base = getSampleStyleSheet()
    s = {
        "title": ParagraphStyle(
            "CaspianTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=colors.black,
            alignment=0,
            spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "CaspianSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            textColor=colors.HexColor("#555555"),
            spaceAfter=14,
        ),
        "h1": ParagraphStyle(
            "CaspianH1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=13.5,
            leading=17,
            textColor=colors.black,
            spaceBefore=12,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "CaspianH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#222222"),
            spaceBefore=8,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "CaspianBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.8,
            textColor=colors.HexColor("#1A1A1A"),
            spaceAfter=6,
        ),
        "mono": ParagraphStyle(
            "CaspianMono",
            parent=base["Code"],
            fontName="Courier",
            fontSize=8.3,
            leading=11.5,
            textColor=colors.black,
            backColor=colors.HexColor("#F4F4F4"),
            leftIndent=6,
            rightIndent=6,
            spaceBefore=3,
            spaceAfter=6,
        ),
        "callout": ParagraphStyle(
            "CaspianCallout",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13.2,
            textColor=colors.black,
            backColor=colors.HexColor("#F5F5F5"),
            borderColor=colors.black,
            borderWidth=0.6,
            borderPadding=7,
            spaceBefore=4,
            spaceAfter=8,
        ),
        "cell": ParagraphStyle(
            "CaspianCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.4,
            leading=11.2,
            textColor=colors.HexColor("#1A1A1A"),
        ),
        "cell_hdr": ParagraphStyle(
            "CaspianCellHdr",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.4,
            leading=11.2,
            textColor=colors.white,
        ),
    }
    return s


def _make_table(headers, rows, col_widths, st):
    data = [[Paragraph(h, st["cell_hdr"]) for h in headers]]
    for row in rows:
        data.append([Paragraph(str(v), st["cell"]) for v in row])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#111111")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F7F7")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D4D4D4")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return t


def _architecture_diagram() -> Drawing:
    """Clean monochrome system-flow diagram showing how every piece connects."""
    w, h = 480, 130
    d = Drawing(w, h)

    boxes = [
        (0, 74, 108, 44, "1. REAL DATA", "CSV / Linux /proc\nSPY & BTC OHLCV"),
        (124, 74, 108, 44, "2. FIREWALL", "Strips human labels\nChecks NaN / finite"),
        (248, 74, 112, 44, "3. CASPIAN ENGINE", "WorldModel + 19G\nPlanner + Breaker"),
        (376, 74, 104, 44, "4. SAVED BRAIN", "state.pkl (15-95 KB)\nIsolated engrams"),
        (124, 8, 160, 40, "5. FASTAPI SERVER (:8010)", "/api/learn, adapt, recommend\nmonitor, linux SSE, finance"),
        (308, 8, 172, 40, "6. DESKTOP APP & CLI", "Electron + React UI\nor terminal `caspian` CLI"),
    ]

    for x, y, bw, bh, title, sub in boxes:
        d.add(Rect(x, y, bw, bh, fillColor=colors.HexColor("#FAFAFA"), strokeColor=colors.black, strokeWidth=0.8))
        d.add(String(x + 6, y + bh - 13, title, fontName="Helvetica-Bold", fontSize=7.4, fillColor=colors.black))
        lines = sub.split("\n")
        for idx, line in enumerate(lines):
            d.add(
                String(
                    x + 6,
                    y + bh - 25 - idx * 10,
                    line,
                    fontName="Helvetica",
                    fontSize=6.8,
                    fillColor=colors.HexColor("#444444"),
                )
            )

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=colors.black, strokeWidth=0.8))
        if abs(y2 - y1) < 1:
            d.add(Polygon([x2, y2, x2 - 4, y2 + 2.5, x2 - 4, y2 - 2.5], fillColor=colors.black, strokeColor=colors.black))
        else:
            d.add(Polygon([x2, y2, x2 - 2.5, y2 + 4, x2 + 2.5, y2 + 4], fillColor=colors.black, strokeColor=colors.black))

    # Top row arrows
    arrow(108, 96, 124, 96)
    arrow(232, 96, 248, 96)
    arrow(360, 96, 376, 96)
    # Down from Engine to FastAPI
    arrow(304, 74, 304, 58)
    d.add(Line(304, 58, 204, 58, strokeColor=colors.black, strokeWidth=0.8))
    arrow(204, 58, 204, 48)
    # FastAPI to Desktop/CLI
    arrow(284, 28, 308, 28)

    return d


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#DDDDDD"))
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(18 * mm, 9.5 * mm, "CASPIAN  |  Plain-English System, Model & Numbers Guide")
    canvas.drawRightString(A4[0] - 18 * mm, 9.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf() -> Path:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    st = _styles()
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=20 * mm,
        title="CASPIAN Plain-English Guide",
        author="Project Caspian",
    )

    story = []

    # ---- PAGE 1: BIG PICTURE & ARCHITECTURE ----
    if LOGO_LIGHT.exists():
        img = Image(str(LOGO_LIGHT), width=62 * mm, height=34 * mm, kind="proportional")
        img.hAlign = "LEFT"
        story.append(img)
        story.append(Spacer(1, 2 * mm))

    story.append(Paragraph("CASPIAN: Plain-English Guide to the App, Models & Numbers", st["title"]))
    story.append(
        Paragraph(
            "A clear guide explaining what Caspian does, how every part of Caspian_Application connects, "
            "what each model is responsible for, and what every number on your screen means.",
            st["subtitle"],
        )
    )

    story.append(Paragraph("1. What Caspian Actually Does (In One Minute)", st["h1"]))
    story.append(
        Paragraph(
            "Caspian is a small, pure-NumPy world-model engine that works strictly on numbers. "
            "It does not read English, filenames, or human labels. Instead, you feed it streams of numeric measurements "
            "from any system (a server cluster, your Linux PC, or stock market prices), and it performs four jobs:",
            st["body"],
        )
    )
    story.append(
        _make_table(
            ["Job", "Plain-English Meaning", "Where You See It"],
            [
                [
                    "<b>1. Learn</b>",
                    "Watches a normal baseline system and learns a compact mathematical map of how its numbers normally move from step t to step t+1.",
                    "Vault & Gate (Learn), CLI `learn`, Linux/Finance baseline",
                ],
                [
                    "<b>2. Adapt / Reject</b>",
                    "Given a small sample (about 40 rows) from a new environment, decides whether the old model safely transfers (ADAPT) or whether the new world is too different (REJECT / RECONSTRUCT).",
                    "Vault & Gate (Transfer Safety Gate), CLI `adapt`",
                ],
                [
                    "<b>3. Recommend Action</b>",
                    "Simulates each possible discrete action (A0, A1, A2, A3, A4) several steps ahead and picks the one with the highest expected gain minus uncertainty.",
                    "Action Planner tab, CLI `recommend`",
                ],
                [
                    "<b>4. Guard Live Drift</b>",
                    "Watches live incoming data step by step and trips a Circuit Breaker alarm the moment reality stops matching the learned model.",
                    "Linux Live tab, Finance Lab tab, CLI `monitor`",
                ],
            ],
            [32 * mm, 92 * mm, 50 * mm],
            st,
        )
    )

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("2. How All the Pieces Connect", st["h1"]))
    story.append(_architecture_diagram())
    story.append(Spacer(1, 3 * mm))
    story.append(
        Paragraph(
            "<b>The Engine vs. The Saved Model (.pkl):</b> Think of <b>Caspian_Application</b> as the engine "
            "(like a music player or PyTorch) and <b>state.pkl</b> as the saved brain it produces (15 to 95 KB). "
            "Inside state.pkl, each learned world is stored as an isolated <b>engram</b> (cluster_a #0, cluster_b #1). "
            "Adding a new world never overwrites an old world, which is why Caspian has 0% forgetting. "
            "state.pkl holds zero raw data and cannot run on its own until the Caspian engine loads it.",
            st["callout"],
        )
    )

    # ---- PAGE 2: TWO REPOSITORIES & FILE MAP ----
    story.append(PageBreak())
    story.append(Paragraph("3. Research Repo vs. Application Folder", st["h1"]))
    story.append(
        Paragraph(
            "We separated your work into two clean layers so experiments never clutter the runnable app:",
            st["body"],
        )
    )
    story.append(
        _make_table(
            ["Location", "Purpose", "What Lives Inside"],
            [
                [
                    "<b>Project_Caspian/</b><br/>(Research Lab)",
                    "The 20-phase scientific record proving the math works.",
                    "Phases 0 to 20 experiment scripts, 51 permanent DOCX reports (docs/reports/), arXiv LaTeX paper, immutable confirmatory JSON logs, and SHA-256 manifests.",
                ],
                [
                    "<b>Caspian_Application/</b><br/>(Runnable App)",
                    "The lean standalone SDK, CLI, web server, and native desktop app.",
                    "Only the 12 frozen pure-NumPy model files, CSV/JSON/Linux/Finance adapters, FastAPI backend, React/Tailwind UI, and Electron desktop wrapper.",
                ],
            ],
            [42 * mm, 52 * mm, 80 * mm],
            st,
        )
    )

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("4. Map of Everything Inside Caspian_Application/", st["h1"]))
    story.append(
        _make_table(
            ["Folder / File", "Role", "How It Relates to the Rest"],
            [
                ["<b>models/</b> (12 files)", "Frozen math core copied bit-for-bit from Project_Caspian.", "Contains WorldModel, Phase 19G, MinUCD-D/E, AutonomousPlanner, and PostTransferCircuitBreaker. Never modified by the UI."],
                ["<b>caspian_app/firewall.py</b>", "Semantic Firewall", "Scans every CSV header and JSON key for forbidden words (reward, food, hazard, goal, etc.). Blocks data if any appear."],
                ["<b>caspian_app/telemetry.py</b>", "CSV & JSON Loader", "Reads x_0..x_D, action, x_next_0..x_D, dE into clean NumPy arrays and checks for NaN/Inf values."],
                ["<b>caspian_app/linux_telemetry.py</b>", "Live Linux /proc Reader", "Reads real CPU, RAM, load, and context switches directly from /proc/stat, /proc/meminfo, and /proc/loadavg."],
                ["<b>caspian_app/finance_telemetry.py</b>", "Financial OHLCV Adapter", "Converts any Date,Open,High,Low,Close,Volume CSV into 6 stationary channels with zero future lookahead."],
                ["<b>caspian_app/runtime.py</b>", "CaspianAppRuntime", "The main Python API combining learn(), adapt(), recommend(), monitor(), status(), save(), and load()."],
                ["<b>caspian_app/cli.py</b>", "Command-Line Tool", "Lets you run learn, adapt, recommend, monitor, watch-linux, watch-finance, and demo from the terminal."],
                ["<b>api/server.py</b>", "FastAPI Backend (:8010)", "Exposes CaspianAppRuntime as HTTP endpoints (/api/*) and serves the built React UI at /."],
                ["<b>ui/</b> (React + TS + Tailwind)", "Minimalist Monochrome UI", "The 4-tab dashboard (Vault & Gate, Action Planner, Linux Live, Finance Lab) with Dark/Light logo toggle."],
                ["<b>desktop/</b> + <b>run_desktop.sh</b>", "Electron Desktop Wrapper", "Starts FastAPI on :8010 automatically, opens the native CASPIAN desktop window, and stops FastAPI when closed."],
            ],
            [46 * mm, 36 * mm, 92 * mm],
            st,
        )
    )

    # ---- PAGE 3: THE 5 CORE MODELS ----
    story.append(PageBreak())
    story.append(Paragraph("5. The 5 Core Models and How They Work Together", st["h1"]))
    story.append(
        Paragraph(
            "When you click buttons in the desktop app, five specialized modules inside models/ cooperate in sequence. "
            "Each module solves one specific mathematical job:",
            st["body"],
        )
    )

    story.append(Paragraph("Model 1: Semantic Firewall (The Blindfold)", st["h2"]))
    story.append(
        Paragraph(
            "Before any data reaches a model, the Semantic Firewall ensures Caspian sees only neutral numbers (x_0, x_1, ...). "
            "Because it has no LLM prompt loop and rejects human labels, it cannot cheat via label leaks and is immune to prompt injection.",
            st["body"],
        )
    )

    story.append(Paragraph("Model 2: CaspianWorldModel & Engram Memory (The Physics Notebook)", st["h2"]))
    story.append(
        Paragraph(
            "When you click Learn, CaspianWorldModel compresses your raw sensor vector X_t (for example, 8 numbers) into a "
            "4-dimensional internal state z_t. For every discrete action a, it fits an affine transition rule: "
            "next_z = z_t + Theta_a * [1, z_t], along with the normal prediction-error covariance Sigma_a and physical box walls "
            "(U_box, z_min, z_max). All of these matrices are saved as one engram inside state.pkl.",
            st["body"],
        )
    )

    story.append(Paragraph("Model 3: Frozen Phase 19G TransferDecisionEngine (The Default Safety Gate)", st["h2"]))
    story.append(
        Paragraph(
            "When a new environment arrives with only 40 transitions (such as target_shifted.csv), Phase 19G checks whether "
            "the new world is a rotated or shifted version of the source world. It aligns the latent spaces using Procrustes + "
            "Dirichlet-MAP ECM, propagates alignment uncertainty via a joint Fisher covariance matrix, and checks compatibility "
            "using scale-invariant Mahalanobis distance. Result: ADAPT (safe to transfer) or REJECT / RECONSTRUCT (block transfer "
            "and learn fresh). In Phase 20 testing, Phase 19G delivered +42.53 SLA utility gain over scratch with 0/20 harmful transfers.",
            st["body"],
        )
    )

    story.append(Paragraph("Model 4: Caspian-MinUCD-E (Opt-In Strict Nonlinear Auditor)", st["h2"]))
    story.append(
        Paragraph(
            "Included as an opt-in engine in models/caspian_min_ucd_e.py. It adds three stricter statistical checks: "
            "(a) Hurdle Bayes calibration for exact-zero compatibility scores, (b) non-double-trimmed five-fold target geometry "
            "so wall clipping does not cause false alarms, and (c) a Dependent Wild Bootstrap ICM test that catches 100% (20/20) "
            "of hidden nonlinear drift. If evidence is too weak, it emits fail-closed sentinels and refuses confident transfer.",
            st["body"],
        )
    )

    story.append(Paragraph("Model 5: AutonomousPlanner + PostTransferCircuitBreaker (The Strategist & Smoke Alarm)", st["h2"]))
    story.append(
        Paragraph(
            "Once a world engram is approved, AutonomousPlanner simulates every sequence of future actions (horizon H = 1 to 4) "
            "inside the learned world model and chooses the action maximizing expected outcome minus uncertainty. "
            "In parallel, PostTransferCircuitBreaker watches every live step after deployment. If live physics suddenly change "
            "(such as a server spike or market crash), the breaker trips to TRIPPED_FALLBACK_RECONSTRUCT and automatically locks "
            "out Action Planner recommendations (SAFE_FALLBACK_REQUIRED) so Caspian cannot make bad decisions on stale math.",
            st["body"],
        )
    )

    # ---- PAGE 4: UNDERSTANDING THE NUMBERS (PART 1) ----
    story.append(PageBreak())
    story.append(Paragraph("6. Understanding Every Number You See on Screen", st["h1"]))
    story.append(
        Paragraph(
            "This section translates every number in the CSV files, CLI output, and desktop dashboard into plain English.",
            st["body"],
        )
    )

    story.append(Paragraph("A. Input Telemetry Numbers (What One Row in a CSV Means)", st["h2"]))
    story.append(
        Paragraph(
            "Example row from target_shifted.csv:  x_0..x_7 = [1.27, -0.42, ...]  |  action = 0  |  x_next_0..x_7 = [1.14, -0.27, ...]  |  dE = -2.57",
            st["mono"],
        )
    )
    story.append(
        _make_table(
            ["Column", "What It Means", "Concrete Examples Across Modes"],
            [
                ["<b>x_0 .. x_{D-1}</b>", "Current sensor/state vector before the step.", "Cluster sample: 8 server metrics. Linux Live: 8 kernel metrics (CPU user/sys/iowait, RAM, cache, load1, load5, context switches). Finance Lab: 6 stationary features (1d/5d log returns, high-low range, open-close body, 10d volatility, 20d volume ratio)."],
                ["<b>action</b>", "Integer ID of the discrete action taken at that step.", "Active control (Cluster A/B): 0, 1, 2, 3, or 4. Passive monitoring (Linux Live & Finance Lab): always 0 (observe only)."],
                ["<b>x_next_0 .. x_next_{D-1}</b>", "Sensor/state vector right after the step.", "Notice that x_next on row 2 becomes x on row 3 because the data is a continuous time series."],
                ["<b>dE</b>", "Scalar outcome change produced by that step.", "Positive (+2.32) means system health/score improved; negative (-2.57) means it got worse. In Finance Lab, dE is the next-day realized log return."],
            ],
            [36 * mm, 48 * mm, 90 * mm],
            st,
        )
    )

    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("B. Vault & Gate Numbers (Tab 1)", st["h2"]))
    story.append(
        _make_table(
            ["Metric on Screen", "Typical Value", "Plain-English Meaning"],
            [
                ["<b>Engrams</b>", "1, 2, 3...", "How many separate world models are saved inside state.pkl. Each world has its own ID (#0, #1, #2) and never erases older worlds."],
                ["<b>State Size</b>", "18 KB to 125 KB", "Total disk size of state.pkl. Only compact math matrices are stored; 0 bytes of raw telemetry rows are kept."],
                ["<b>Firewall 0</b>", "0", "Number of Semantic Firewall violations detected. Must always stay 0."],
                ["<b>one_step_rmse</b>", "0.06 to 0.08 (Cluster/Linux)<br/>~0.95 (Daily Stocks)", "Root Mean Squared Error of 1-step predictions in latent space. Lower means the world is more predictable. Stock returns are noisy, so ~0.95 (on standardized z-scores) is normal."],
                ["<b>ADAPT / REJECT</b>", "Green / Red badge", "ADAPT means the new world matches the source physics after alignment. REJECT / RECONSTRUCT means the new world is incompatible, so transfer was blocked."],
            ],
            [36 * mm, 38 * mm, 100 * mm],
            st,
        )
    )

    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("C. Action Planner Numbers (Tab 2)", st["h2"]))
    story.append(
        _make_table(
            ["Metric on Screen", "Example Value", "Plain-English Meaning"],
            [
                ["<b>Recommended Action</b>", "A3", "The single best discrete action to take right now out of A0..A4."],
                ["<b>Sequence</b>", "[3 -> 1 -> 3]", "The best H-step lookahead plan found by AutonomousPlanner (take A3 now, then A1, then A3). Only the first action (A3) is recommended now."],
                ["<b>Plan Score</b>", "30.49", "Total risk-adjusted score across the H-step horizon: sum of gamma^h * (expected_dE - beta * uncertainty). Higher is better."],
                ["<b>Step-0 dE</b>", "+6.58", "Expected immediate outcome change if you take the recommended action on this step."],
                ["<b>Uncertainty</b>", "+/- 0.50", "Model's 1-sigma predictive uncertainty for Step-0 dE. Larger uncertainty reduces the Plan Score so Caspian avoids reckless guesses."],
                ["<b>SAFE_FALLBACK_REQUIRED</b>", "Red Lockout Banner", "Shown whenever the Circuit Breaker is tripped. Caspian refuses to recommend transferred actions until you investigate and click Reset."],
            ],
            [40 * mm, 34 * mm, 100 * mm],
            st,
        )
    )

    # ---- PAGE 5: UNDERSTANDING CUSUM & REAL EXAMPLES ----
    story.append(PageBreak())
    story.append(Paragraph("D. The Circuit Breaker & CUSUM Number (Most Important Metric)", st["h2"]))
    story.append(
        Paragraph(
            "You see <b>CUSUM</b> and <b>Peak CUSUM</b> in every monitoring tab (Vault, Linux Live, Finance Lab). "
            "Here is the exact two-step math behind it, in plain English:",
            st["body"],
        )
    )
    story.append(
        Paragraph(
            "Step 1 (Single-step surprise u_t):  On each new step, Caspian predicts the next latent state (clipped to the learned walls) "
            "and measures how many squared standard deviations away the real observation landed:<br/>"
            "  u_t = (1 / K) * (z_real - z_pred)^T * Sigma^(-1) * (z_real - z_pred)<br/>"
            "When reality matches the learned model, u_t averages around <b>1.0</b>. When reality breaks, u_t jumps to <b>10, 50, or 1,000+</b>.<br/><br/>"
            "Step 2 (Cumulative Sum S_t):  To ignore tiny one-off blips while catching real regime breaks fast, Caspian tracks:<br/>"
            "  S_t = max(0,  S_{t-1} + u_t - 1.0 - 1.5)  =  max(0,  S_{t-1} + u_t - 2.5)<br/>"
            "  - Normal operation (u_t around 1.0): u_t - 2.5 is negative, so S_t resets to <b>0.0</b> (stays flat and quiet).<br/>"
            "  - Real drift or crash (u_t >> 2.5): S_t climbs rapidly. The instant <b>S_t > 18.0</b> (the red dashed line), "
            "the Circuit Breaker trips to <b>TRIPPED_FALLBACK_RECONSTRUCT</b>.",
            st["callout"],
        )
    )

    story.append(Paragraph("Real Numbers Verified in Your App", st["h2"]))
    story.append(
        _make_table(
            ["Scenario", "Peak CUSUM", "Threshold (h)", "Verdict", "What Actually Happened"],
            [
                ["Sample Clean Telemetry<br/>(live_clean.csv, 120 steps)", "0.80", "18.0", "NOMINAL", "Normal behavior matched Cluster A's learned walls and noise. Zero false alarms."],
                ["Real 2019 S&P 500 Control<br/>(SPY, Jul-Dec 2019, 127 days)", "6.71", "18.0", "NOMINAL", "6 full months of real stock trading stayed well below 18.0. Zero false alarms."],
                ["Real 2020 S&P 500 Crash<br/>(SPY, Jan-Apr 2020, 82 days)", "1,341.55", "18.0", "TRIPPED<br/>(2020-02-25)", "Stayed NOMINAL all of Jan and early Feb. Crossed 18.0 (CUSUM 22.68) on Feb 25, day 2 of the COVID selloff, 2+ weeks before the mid-March bottom."],
                ["Live Linux /proc Spike<br/>(Real machine CPU jump)", "33.84 - 63.82", "18.0", "TRIPPED", "Stayed 0.00 during calm ticks; tripped the instant CPU jumped from ~14% to 86%."],
                ["Sample Stealth Drift<br/>(live_drift.csv, 120 steps)", "28,329.5", "18.0", "TRIPPED<br/>(step 1)", "Non-isomorphic dynamics broke prediction immediately on step 1."],
            ],
            [44 * mm, 22 * mm, 20 * mm, 24 * mm, 64 * mm],
            st,
        )
    )

    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph("7. Quick-Start Commands & What to Try Next", st["h1"]))
    story.append(
        Paragraph(
            "<b>Launch the native desktop app:</b><br/>"
            "  cd /home/henshawmike/Projects/Project_Caspian/Caspian_Application<br/>"
            "  ./run_desktop.sh<br/><br/>"
            "<b>Run the terminal CLI directly:</b><br/>"
            "  PYTHONPATH=. ../.venv/bin/python -m caspian_app.cli demo<br/>"
            "  PYTHONPATH=. ../.venv/bin/python -m caspian_app.cli watch-linux --baseline-steps 40 --watch-steps 25 --inject-stress-at 12<br/>"
            "  PYTHONPATH=. ../.venv/bin/python -m caspian_app.cli watch-finance --csv examples/real_finance/spy_2018_2020.csv --train-start 2018-01-01 --train-end 2019-12-31 --watch-start 2020-01-01 --watch-end 2020-04-30",
            st["mono"],
        )
    )
    story.append(
        Paragraph(
            "<b>Where Caspian can grow next:</b> (1) <b>Tool Mode A</b>: map Action Planner outputs (A0..A4) to real, bounded, "
            "reversible local actions with dry-run approval; (2) <b>Voice Outside the Firewall</b>: connect an optional local Ollama "
            "or Gemini front-end to talk to Caspian in plain English without ever letting text touch the math core.",
            st["body"],
        )
    )

    # ---- PAGE 6-7: TERMINOLOGY GLOSSARY & FUNCTIONS ----
    story.append(PageBreak())
    story.append(Paragraph("8. Glossary of Caspian Terminologies and Their Functions", st["h1"]))
    story.append(
        Paragraph(
            "Every technical word you see in Caspian maps to one concrete job. Keep this table handy whenever a term shows up in the UI, CLI, or research reports.",
            st["body"],
        )
    )
    story.append(
        _make_table(
            ["Term", "Plain-English Meaning", "What Function It Performs in Caspian"],
            [
                ["<b>World Model</b>", "A compact mathematical simulator of how an environment reacts to actions.", "Predicts the next state (X_next) and outcome change (dE) without touching the real environment."],
                ["<b>Latent Space (z_t)</b>", "A compressed 4-number summary of your raw 8-number (or 6-number) sensor readings.", "Removes redundant sensor noise so dynamics, alignment, and drift math stay fast and stable."],
                ["<b>Engram</b>", "One saved memory slot for one learned world inside state.pkl.", "Isolates each environment (cluster_a #0, cluster_b #1) so learning a new world never overwrites an older one (0% forgetting)."],
                ["<b>Semantic Firewall</b>", "A strict rule that blocks human labels (food, reward, hazard, goal) from entering the model.", "Forces Caspian to learn only from raw numeric physics, preventing label leakage and prompt injection."],
                ["<b>Affine Dynamics (Theta_a)</b>", "A small matrix learned per action describing how z_t moves to z_{t+1}.", "Lets Caspian predict what each action (A0..A4) will do one or more steps into the future."],
                ["<b>Covariance (Sigma_a)</b>", "A matrix measuring how noisy or spread out normal prediction errors are.", "Scales surprise fairly across quiet and noisy channels, and feeds uncertainty penalties into planning."],
                ["<b>Box Walls / Clipping (U_box, z_min, z_max)</b>", "The learned physical minimum and maximum boundaries of the environment.", "Prevents the circuit breaker from firing false alarms when healthy trajectories bounce off normal system limits."],
                ["<b>Procrustes Alignment</b>", "A geometric method that rotates and shifts one coordinate frame to match another.", "Tests whether a new environment is just the old environment viewed through rotated or shifted sensors."],
                ["<b>Mahalanobis Distance</b>", "A scale-invariant measure of how far a point is from a distribution in standard deviations.", "Checks transfer compatibility accurately even if sensors are rescaled by 0.1x or 10x."],
                ["<b>Fisher Covariance</b>", "An estimate of how uncertain the alignment rotation and offset themselves are.", "Stops Caspian from making overconfident transfer decisions when only 40 samples are available."],
                ["<b>Dirichlet-MAP ECM</b>", "An iterative optimization algorithm that refines alignment and mixture weights cleanly.", "Guarantees monotonic convergence without divergence or division-by-zero crashes."],
                ["<b>Non-Isomorphic World</b>", "A target environment whose underlying rules cannot be rotated or shifted to match the source.", "Triggers REJECT / RECONSTRUCT / ABSTAIN so Caspian refuses to cause negative transfer."],
                ["<b>Hurdle Bayes (MinUCD-E)</b>", "A two-part probability model splitting exact zeros (Z <= 1e-6) from positive tails (Z > 1e-6).", "Fixes calibration errors under representation shift where a single sigmoid curve fails."],
                ["<b>DWB-ICM (MinUCD-E)</b>", "Dependent Wild Bootstrap Integrated Conditional Moment test.", "Detects hidden nonlinear drift (such as quadratic curves) that simple linear residual checks miss."],
                ["<b>Fail-Closed Sentinel</b>", "An explicit typed status (CALIBRATION_INVALID, ICM_INSUFFICIENT_INTERIOR).", "Blocks silent escalation to confident TRANSFER whenever evidence is too sparse or noisy."],
                ["<b>Horizon (H) &amp; Planner</b>", "Number of future steps (1 to 4) simulated by AutonomousPlanner.", "Compares multi-step action sequences by expected gain minus uncertainty penalty to choose the best next action."],
                ["<b>CUSUM (S_t, u_t, h)</b>", "Cumulative Sum of standardized prediction surprises above a slack margin (threshold h = 18.0).", "Stays near 0 during normal operation and trips the circuit breaker the moment live dynamics break."],
                ["<b>Zero Lookahead</b>", "Fitting scalers and models strictly on past training dates, never future watch dates.", "Ensures financial crash tests (like 2020 S&amp;P 500) are genuine out-of-sample detections, not hindsight."],
            ],
            [36 * mm, 64 * mm, 74 * mm],
            st,
        )
    )

    # ---- PAGE 8: ESSAY ON CASPIAN AND THE LARGER POSSIBILITY ----
    story.append(PageBreak())
    story.append(Paragraph("9. Essay: Caspian and the Larger Possibility", st["h1"]))
    story.append(
        Paragraph(
            "Most modern AI follows one recipe: collect huge amounts of human text, train a massive neural network to predict "
            "the next token, and wrap it in tools. That recipe produces fluent conversation and strong coding assistance, "
            "yet it comes with built-in weaknesses. Large language models depend on human labels and text corpora, require "
            "heavy compute, forget or hallucinate under distribution shift, and can be tricked by prompt injection whenever "
            "untrusted input enters their context.",
            st["body"],
        )
    )
    story.append(
        Paragraph(
            "Project Caspian started from a different question: what happens if you strip away language, human categories, "
            "and giant parameter counts, and ask a small mathematical system to understand an environment strictly through "
            "numerical interaction? Over twenty pre-registered phases, Caspian tested that question piece by piece. "
            "Along the way, it disproved several comfortable assumptions. In Phase 10, standard neural networks could decode "
            "underlying properties cleanly with linear probes yet still failed to combine those properties on unseen situations. "
            "In Phase 19H, a model that passed hard safety still broke calibration under base-rate shifts and missed mild "
            "nonlinear drift until the mathematics was rebuilt from first principles.",
            st["body"],
        )
    )
    story.append(
        Paragraph(
            "What survived twenty phases of testing and red-teaming is surprisingly small. The runnable engine inside "
            "Caspian_Application is twelve pure-NumPy files with no GPU requirement, and the learned brain it saves to disk "
            "is 15 to 95 kilobytes. Yet that small engine does four things that much larger systems still struggle to guarantee: "
            "it remembers multiple worlds with zero forgetting, it refuses unsafe transfer onto incompatible environments, "
            "it plans actions with explicit uncertainty penalties, and it detects real-world breaks without prior training "
            "(staying quiet through six calm months of 2019 S&amp;P 500 trading, then tripping on February 25, 2020 on the "
            "second day of the COVID selloff).",
            st["body"],
        )
    )
    story.append(
        Paragraph(
            "This points to three larger possibilities for where systems like Caspian can matter in the coming years.",
            st["body"],
        )
    )
    story.append(Paragraph("1. Local, Private Intelligence on Real Hardware", st["h2"]))
    story.append(
        Paragraph(
            "A huge share of the physical and operational world cannot send continuous telemetry to a cloud GPU. "
            "Factory controllers, power substations, battery packs, drones, medical monitors, and private enterprise servers "
            "need fast, local models that run in milliseconds on ordinary CPUs and store zero raw user data. "
            "A 20-kilobyte world model that learns normal behavior on the spot and pulls a circuit breaker when physics "
            "change fits directly onto edge hardware that giant models cannot touch.",
            st["body"],
        )
    )
    story.append(Paragraph("2. The Two-Brain Architecture for Safe Autonomous Agents", st["h2"]))
    story.append(
        Paragraph(
            "As language agents gain access to terminals, files, APIs, and physical systems, relying on an LLM alone to police "
            "its own safety is fragile. A more reliable design separates the voice from the safety computer. "
            "An LLM can sit outside the firewall to handle English conversation, planning documents, and open-ended tasks, "
            "while a compact Caspian-style engine sits underneath watching live numeric telemetry (CPU, disk writes, latency, "
            "risk limits, sensor physics). Because the lower layer never parses prompts, it cannot be talked out of its safety "
            "bounds. When live numbers break the learned physics, the circuit breaker trips and locks out actions automatically.",
            st["body"],
        )
    )
    story.append(Paragraph("3. Grounded Discovery Before Language", st["h2"]))
    story.append(
        Paragraph(
            "Longer term, Caspian reflects a broader shift in how artificial agents can acquire knowledge. "
            "Instead of treating human language as the foundation of understanding, an agent can first discover latent "
            "variables, causal rules, boundaries, and failure modes directly from experience, and attach human symbols to "
            "those grounded states only afterward. Systems built that way know not just what sounds plausible, "
            "but when their internal map of the world has stopped matching reality, and when to stop and relearn.",
            st["body"],
        )
    )

    # ---- PAGE 9: BIGGER PICTURE, REAL-WORLD USE CASES & WHO BENEFITS ----
    story.append(PageBreak())
    story.append(Paragraph("10. Caspian in the Bigger Picture: Real-World Use & Who Benefits", st["h1"]))
    story.append(
        Paragraph(
            "In the wider technology world, most teams are stuck between two extremes: rigid hand-coded rules "
            "(like 'alert if CPU exceeds 80%'), which break whenever hardware or workloads change, and giant cloud "
            "AI models, which are expensive, slow, hard to audit, and unsafe to trust with hard operational cutoffs. "
            "Caspian sits in the practical middle: a 15 to 95 KB pure-NumPy engine that runs locally on any CPU, "
            "learns normal dynamics on the spot, refuses unsafe transfers, and pulls a mathematical circuit breaker "
            "the instant live behavior drifts.",
            st["body"],
        )
    )

    story.append(Paragraph("How to Use Caspian in Real-World Applications", st["h2"]))
    story.append(
        _make_table(
            ["Real-World Domain", "How Caspian Is Deployed", "Concrete Output"],
            [
                [
                    "<b>Cloud &amp; Linux Operations (DevOps / SRE)</b>",
                    "Runs beside servers or Kubernetes clusters reading /proc or Prometheus metrics (CPU, RAM, latency, queue depth).",
                    "Transfers scaling models to new regions with ~40 samples; trips exit-code-2 alerts on runaway processes, memory leaks, or bad deploys.",
                ],
                [
                    "<b>Financial Risk &amp; Trading Desks</b>",
                    "Ingests daily or intraday OHLCV returns, volatility, and volume with zero future lookahead.",
                    "Stays quiet in calm markets (0 false alarms in H2 2019 SPY) and locks out automated strategies on regime breaks (tripped Feb 25, 2020).",
                ],
                [
                    "<b>Industrial, Energy &amp; IoT Hardware</b>",
                    "Deployed on edge gateways for HVAC systems, EV battery packs, factory lines, or wind turbines.",
                    "Adapts a learned model from Unit #1 to Unit #2, rejects incompatible units, and catches early mechanical wear or sensor drift offline.",
                ],
                [
                    "<b>Robotics &amp; Physical Control</b>",
                    "Reads joint/position/velocity vectors and discrete actuator commands.",
                    "Adapts quickly when mass, friction, or sensor calibration shifts; halts control if an actuator fails or physics change suddenly.",
                ],
                [
                    "<b>AI Agent Safety Kill Switch</b>",
                    "Sits underneath an LLM coding or ops agent watching disk writes, CPU, API latency, and error rates.",
                    "Cannot be prompt-injected because it never reads text; freezes the LLM agent automatically if system metrics spike abnormally.",
                ],
                [
                    "<b>Cybersecurity &amp; Network Anomaly Guard</b>",
                    "Reads packets/sec, inbound/outbound byte ratio, active connections, DNS query rate, and failed auth rate.",
                    "Learns normal network flow locally without storing packet payloads; trips immediately on DDoS floods, lateral movement, or data exfiltration.",
                ],
                [
                    "<b>Medical Vitals &amp; Wearable Health (Privacy-First)</b>",
                    "Tracks heart rate, HRV, SpO2, respiratory rate, skin temperature, and movement.",
                    "Learns one person's baseline with 0 bytes of raw medical history stored; adapts across swapped sensors, rejects cross-patient transfer, and flags early drift.",
                ],
                [
                    "<b>Smart Agriculture, Greenhouses &amp; Aquaculture</b>",
                    "Monitors soil moisture, temperature, humidity, light, pH, and dissolved oxygen with discrete actions (hold, irrigate, vent, shade, heat).",
                    "Transfers from Greenhouse #1 to #2 in ~40 readings, plans safe control actions, and trips if a pump clogs or a sensor fails.",
                ],
                [
                    "<b>Data-Center Cooling &amp; Microgrid Energy</b>",
                    "Tracks rack temperatures, chiller flow, solar output, battery charge, and power tariff with discrete cooling/charge modes.",
                    "Stores seasonal regimes (summer vs. winter) as isolated engrams with 0% forgetting and catches cooling degradation early.",
                ],
                [
                    "<b>Onboard Drone, Vehicle &amp; Aerospace Watchdog</b>",
                    "Reads IMU acceleration, gyro rates, motor RPM, battery voltage/current, and attitude error.",
                    "At ~20 KB on a low-power CPU, runs onboard to detect chipped propellers, actuator wear, or sensor drift in milliseconds.",
                ],
                [
                    "<b>MLOps Drift Guardrail for Other AI Models</b>",
                    "Watches live feature means/variances, prediction entropy, latency, and error rates of another production ML model.",
                    "Trips a circuit breaker to pause automated fraud, pricing, or credit decisions the moment real-world inputs shift out of distribution.",
                ],
            ],
            [40 * mm, 66 * mm, 68 * mm],
            st,
        )
    )
    story.append(
        Paragraph(
            "<b>Simple Rule of Thumb:</b> If you can describe a system's state as a row of numbers over time, "
            "Caspian can learn it, test transfer to a similar system, plan discrete actions, and pull an alarm when reality breaks.",
            st["callout"],
        )
    )

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("Who Benefits Most and Why", st["h2"]))
    story.append(
        _make_table(
            ["Who Benefits", "Their Current Pain Point", "Why Caspian Helps"],
            [
                [
                    "<b>DevOps, SRE &amp; Infrastructure Teams</b>",
                    "Alert fatigue from static thresholds and slow manual retuning after every server migration.",
                    "Learns each server's multivariate baseline in seconds, adapts across hardware shifts, and trips only when true dynamics break.",
                ],
                [
                    "<b>Quant &amp; Risk Managers</b>",
                    "Models trained in calm regimes fail silently during sudden crashes or liquidity shocks.",
                    "Provides a transparent, zero-lookahead CUSUM regime-break switch that locks out stale models before losses compound.",
                ],
                [
                    "<b>Industrial &amp; Edge Engineers</b>",
                    "Cannot run cloud GPUs on remote factories, turbines, vehicles, or embedded devices.",
                    "Runs in milliseconds on a basic CPU with only NumPy/SciPy and a ~20 KB model file.",
                ],
                [
                    "<b>Privacy-Strict Sectors (Healthcare, Banking, Defense)</b>",
                    "Regulations forbid sending raw telemetry or customer logs to external AI APIs.",
                    "100% local execution with 0 bytes of raw telemetry stored inside state.pkl.",
                ],
                [
                    "<b>AI Engineers Building Autonomous Agents</b>",
                    "LLM agents can enter runaway loops or be hijacked by prompt injection.",
                    "Adds a prompt-injection-immune mathematical circuit breaker underneath language-level tools.",
                ],
            ],
            [40 * mm, 64 * mm, 70 * mm],
            st,
        )
    )

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return OUT_PDF


if __name__ == "__main__":
    p = build_pdf()
    print(f"Generated PDF: {p} ({p.stat().st_size} bytes)")

