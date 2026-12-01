"""Generate permanent Layer B DOCX report docs/CSP-P19F-E002.docx for Phase 19F Stage F."""
import json
from pathlib import Path
from docx import Document
from docx.shared import Pt


def _add_table(doc: Document, headers, rows) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    for j, h in enumerate(headers):
        tbl.rows[0].cells[j].text = str(h)
    for i, r in enumerate(rows):
        for j, val in enumerate(r):
            tbl.rows[i + 1].cells[j].text = str(val)
    for row in tbl.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8.5)


def generate_stage_f_docx(
    res_path: Path = Path("logs/phase19f/p19f_stage_f_confirmatory_results.json"),
    out_path: Path = Path("docs/CSP-P19F-E002.docx"),
) -> None:
    d = json.loads(res_path.read_text(encoding="utf-8"))
    doc = Document()
    doc.add_heading("Project Caspian — Phase 19F Stage F Confirmatory Report (CSP-P19F-E002)", level=0)
    doc.add_paragraph(
        "Title: Compatibility-Gated Constraint Diagnosis & Mechanism Integration (M6)\n"
        f"Locked Pre-Confirmatory Commit: 7f23a46142f4a2472b23830870ac4f91ffabeed8 (feature/application-prototype)\n"
        f"Confirmatory Seeds: {d['seeds'][0]}..{d['seeds'][-1]} (n = {d['n_seeds']}, strictly disjoint from 1..410 & 9001..9975)\n"
        f"Official Verdict: {sum(1 for v in d['verdicts'].values() if v == 'MET')}/6 Pre-Registered Hypotheses MET "
        f"({', '.join(f'{k}: {v}' for k, v in d['verdicts'].items())})"
    )

    doc.add_heading("1. Executive Summary & Research Question", level=1)
    doc.add_paragraph(
        "Research Question: Can Caspian establish when two internal world representations are sufficiently "
        "compatible to permit meaningful constraint comparison, and abstain (INSUFFICIENT_EVIDENCE) when that "
        "comparison is unjustified?\n\n"
        "Stage F implemented M6 (compatibility-gated constraint inference) in models/constraint_inference.py and "
        "models/transfer_decision.py behind an opt-in feature flag (compatibility_gated_constraint_inference=False "
        "default), preserving Phase 19D, 19E, and 19F Stage B-E artifacts untouched. On fresh confirmatory seeds "
        "421..440 (n=20), M6 achieved 4/6 MET: Stage B observability F1=0.9877 with 40/40 (100%) zero-contact "
        "abstention (H3 MET), Stage C Brier=0.0829 / ECE=0.1182 / Latency=16.55 steps (H4 MET), downstream gain "
        "+23.17 vs scratch (Holm p=0.00040, Cohen's d=+1.465) with 0/20 (0.0%) negative transfer on C7 (H5 MET), "
        "and 2.77 ms diag overhead / 0.0 determinism diff / 0 AST violations (H6 MET). M6 outperformed M0, M2, M4, "
        "M5, and M6_m2 on integrated bnd_shift F1 (0.6981) and Macro-F1 (0.8109), cutting C7 false positives from "
        "20/20 to 8/20, but missed H1 and H2 due to an unnormalized MSE override (0.025) in the interior compatibility "
        "gate and finite-sample Procrustes alignment jitter on C2_repr_only."
    )

    doc.add_heading("2. Pre-Registered Hypothesis Verdicts (M6 Primary)", level=1)
    ds_m6 = d["downstream_integrated"]["M6"]
    sc_m6 = d["stage_c_isolated"]["M6"]
    sb_m6 = d["stage_b_isolated"]["M6"]
    pt = d["paired_tests"]
    ci_inf = d["compute_and_integrity"]
    _add_table(
        doc,
        ["ID", "Pre-Registered Criterion", "Observed (M6)", "Verdict"],
        [
            ["P19F-F-H1", "bnd_F1>=0.80, C7 FPR<=0.05, C7 INSUFF>=0.90, Macro-F1>=0.85",
             f"bnd_F1={ds_m6['bnd_f1_all']}, C7 FPR={ds_m6['c7_bnd_fpr']}, C7 INSUFF={ds_m6['c7_insuff_rate']}, Macro-F1={ds_m6['macro_f1']}",
             d["verdicts"]["P19F-F-H1"]],
            ["P19F-F-H2", "Stage C F1>=0.85, FPR<=0.15, C01_dyn_only FPR<=0.15",
             f"F1={sc_m6['f1']}, FPR={sc_m6['fpr']}, C01 FPR={sc_m6['c01_dyn_only_fpr']}",
             d["verdicts"]["P19F-F-H2"]],
            ["P19F-F-H3", "Stage B B1+B2 F1>=0.85, B3 zero-contact INSUFF>=0.90",
             f"F1={sb_m6['f1']}, B3 INSUFF={sb_m6['b3_insuff_rate']} ({sb_m6['b3_insuff_count']}/{sb_m6['b3_total']})",
             d["verdicts"]["P19F-F-H3"]],
            ["P19F-F-H4", "Stage C Brier<=0.12, ECE<=0.12, Latency<=20.0",
             f"Brier={sc_m6['brier']}, ECE={sc_m6['ece_5bin']}, Lat={sc_m6['mean_latency']}",
             d["verdicts"]["P19F-F-H4"]],
            ["P19F-F-H5", "Gain vs scratch>=+20 (Holm p<0.01), dM0/dM5>=-1, C7 NegTr==0%",
             f"+{pt['M6_vs_scratch']['mean_delta']:.2f} (Holm p={pt['M6_vs_scratch']['p_holm']}), C7 NegTr={ds_m6['c7_neg_transfer_rate']}",
             d["verdicts"]["P19F-F-H5"]],
            ["P19F-F-H6", "diag<=5ms, adapt<=2000ms, infer<=15ms, det==0, AST==0",
             f"{ci_inf['m6_diag_ms_mean']}ms, {ci_inf['m6_adapt_ms_mean']}ms, {ci_inf['m6_infer_ms_per_step']}ms, det={ci_inf['determinism_max_diff']}, AST={len(ci_inf['ast_violations'])}",
             d["verdicts"]["P19F-F-H6"]],
        ],
    )

    doc.add_heading("3. Isolated Stage B & Stage C Mechanism Comparison", level=1)
    _add_table(
        doc,
        ["Mech", "B: TP/FP/FN/TN", "B: F1", "B: B3 INSUFF", "C: TP/FP/FN/TN", "C: F1 / FPR", "C01 FP", "C_NI FP / INSUFF", "Brier / ECE / Lat"],
        [
            [
                m,
                f"{d['stage_b_isolated'][m]['tp']}/{d['stage_b_isolated'][m]['fp']}/{d['stage_b_isolated'][m]['fn']}/{d['stage_b_isolated'][m]['tn']}",
                d["stage_b_isolated"][m]["f1"],
                f"{d['stage_b_isolated'][m]['b3_insuff_count']}/{d['stage_b_isolated'][m]['b3_total']}",
                f"{d['stage_c_isolated'][m]['tp']}/{d['stage_c_isolated'][m]['fp']}/{d['stage_c_isolated'][m]['fn']}/{d['stage_c_isolated'][m]['tn']}",
                f"{d['stage_c_isolated'][m]['f1']} / {d['stage_c_isolated'][m]['fpr']}",
                f"{d['stage_c_isolated'][m]['c01_dyn_only_fp']}/20",
                f"{d['stage_c_isolated'][m]['c_non_iso_fp']}/20 | {d['stage_c_isolated'][m]['c_non_iso_insuff']}/20",
                f"{d['stage_c_isolated'][m]['brier']} / {d['stage_c_isolated'][m]['ece_5bin']} / {d['stage_c_isolated'][m]['mean_latency']}",
            ]
            for m in ["M2", "M4", "M5", "M6", "M6_m2"]
        ],
    )

    doc.add_heading("4. Downstream 8-Condition Integration (C1-C7b) & Paired Tests", level=1)
    _add_table(
        doc,
        ["Mech", "bnd_F1 (All)", "bnd_F1 (C1-6)", "Macro-F1", "C5 / C6 Rec", "C7 FP / INSUFF", "C7 NegTr", "Mean Score"],
        [
            [
                m,
                d["downstream_integrated"][m]["bnd_f1_all"],
                d["downstream_integrated"][m]["bnd_f1_c1_c6"],
                d["downstream_integrated"][m]["macro_f1"],
                f"{d['downstream_integrated'][m]['c5_recall']} / {d['downstream_integrated'][m]['c6_recall']}",
                f"{d['downstream_integrated'][m]['c7_bnd_fp']}/20 | {d['downstream_integrated'][m]['c7_insuff_count']}/20",
                f"{d['downstream_integrated'][m]['c7_neg_transfer_count']}/20",
                d["downstream_integrated"][m]["mean_score"],
            ]
            for m in ["M0", "M2", "M4", "M5", "M6", "M6_m2"]
        ],
    )
    doc.add_paragraph(
        f"Paired Tests (M6, Holm-Bonferroni corrected): "
        f"M6 vs scratch = +{pt['M6_vs_scratch']['mean_delta']:.4f} (95% CI {pt['M6_vs_scratch']['ci95_diff']}, "
        f"Cohen's dz={pt['M6_vs_scratch']['cohens_dz']:+.3f}, Holm p={pt['M6_vs_scratch']['p_holm']}); "
        f"M6 vs M0 = {pt['M6_vs_M0']['mean_delta']:+.4f} (Holm p={pt['M6_vs_M0']['p_holm']}); "
        f"M6 vs M5 = {pt['M6_vs_M5']['mean_delta']:+.4f} (Holm p={pt['M6_vs_M5']['p_holm']})."
    )

    doc.add_heading("5. Forensic Audit & First-Principles Root-Cause Analysis", level=1)
    doc.add_paragraph(
        "Legitimacy Audit (LEGIT): 0 AST leakage violations, determinism_max_diff=0.0, 100% zero-contact abstention "
        "(40/40), 0% C7 negative transfer, and 0 modifications to historical Phase 19-19F Stage B-E artifacts.\n\n"
        "Root Cause of H1 & H2 (NOT MET):\n"
        "1. Unnormalized MSE Override (14/29 FPs on C7 & C7b): raw Mahalanobis f_compat was <=0.25 (<0.50) on 20/20 "
        "seeds of BOTH C7 and C7b, but f_compat_gate=max(raw_f_compat, f_compat_interior) used a fixed unnormalized "
        "MSE threshold (0.025) that let 8/20 C7 and 6/20 C7b seeds pass when PCA shrank variance. Fix for Phase 20: "
        "use variance-normalized interior-median Mahalanobis compatibility (Q_epi + cov_trans).\n"
        "2. Procrustes Alignment Jitter on C2_repr_only (11/29 FPs): 40-step PCA+Procrustes alignment introduces "
        "residual jitter exceeding nominal sigma_int~0.05. Fix for Phase 20: inflate sigma_int by observed alignment "
        "residual variance when repr_shift=True.\n"
        "3. C01_dyn_only Filter Leakage (5/20 FPs in Stage C): Replace fixed 0.04 25th-percentile filter with "
        "variance-normalized per-action compatibility mask from TransferDecisionEngine."
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"Generated permanent report: {out_path}")


if __name__ == "__main__":
    generate_stage_f_docx()
