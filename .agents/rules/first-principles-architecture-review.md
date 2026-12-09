# Project Caspian — Mandatory First-Principles & Holistic Architecture Review Rule

**Rule:** Every new architecture or major architectural redesign introduced in any new phase of Project Caspian MUST be independently questioned, challenged, and reviewed from a **first-principles mathematical and holistic systems point of view** *before* implementation, promotion, or confirmatory execution.

## Mandatory Review Checklist
1. **Challenge the Problem Formulation:** Verify we are solving the right mathematical problem, not patching symptoms of a flawed abstraction.
2. **Audit Assumptions & Identifiability:** Explicitly state all assumptions, hidden assumptions, identifiability boundaries, and counterexamples.
3. **Trace Holistic System Coupling:** Map end-to-end dependencies across representation, uncertainty, calibration, abstention, safety, decision utility, and compute so local fixes do not introduce cross-component regressions.
4. **Compare Against Disciplined Alternatives:** Benchmark the proposed architecture conceptually and mathematically against at least two principled alternatives (including simpler formulations), preferring the simplest formulation that satisfies safety and statistical rigor.
5. **Falsify Before Committing:** Design targeted, low-cost synthetic falsification tests (including adversarial and boundary cases) on fresh exploratory seeds before investing in large confirmatory runs.
6. **Never Defend Sunk Cost:** Do not defend an existing or previously proposed design merely because substantial work has already gone into it.
