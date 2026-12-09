"""Generate the Phase 3 DOCX experiment report from saved results (logs/phase3_all_experiments_results.json)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from experiments.report_generator import generate_p3_docx_report

if __name__ == "__main__":
    with open("logs/phase3_all_experiments_results.json", "r", encoding="utf-8") as f:
        all_results = json.load(f)["experiments"]

    out = generate_p3_docx_report(all_results, output_path="docs/CSP-P3-E001.docx")
    print(f"Report saved to: {out}")
