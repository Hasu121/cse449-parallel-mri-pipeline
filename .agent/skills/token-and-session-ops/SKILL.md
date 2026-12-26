---
name: token-and-session-ops
description: Enforce lean context usage, single-stage session discipline, targeted file reads, SESSION_STATE.md updates, and fixed-schema session audits.
---

# Token & Session Operations

## 1. Session Start Protocol (Low-Token Boot)
1. Read `AGENTS.md` (only if not already in context) and `SESSION_STATE.md` in full.
2. Read **ONLY** the single active stage section of `cse-449-group-14-local-execution-plan-audit.md` using explicit line ranges (`StartLine`/`EndLine`). Do not re-read completed stages or full historical audits unless a blocker references them.
3. Confirm the active stage matches user approval from the previous session's Gate. Never start two stages in one session.

## 2. Targeted Reads & Zero Context Bloat
- **Large CSVs / JSONL / Logs:** NEVER read full benchmark CSVs, `manifest.csv`, or long stdout logs into context. Summarize via compact Python one-liners (row counts, schema, `df.groupby(...).agg(...)`, head/tail 5 rows, anomaly filters).
- **Code Navigation:** Use grep (`Select-String`) or narrow line ranges before opening files; inspect only functions directly affected by the active stage.
- **No Unsolicited Edits:** Do not refactor prior-stage scripts or touch completed CSV rows while working on the current stage.

## 3. Session End Protocol (Mandatory Halt)
Before finishing any session:
1. **Update `SESSION_STATE.md` (`<= 80` lines):**
   - Advance `Stage:` and `Next Planned Stage:`.
   - Record newly created artifacts, verified metrics/hashes, resolved decisions, and active blockers.
   - Prune superseded scratch details so the file never exceeds 80 lines.
2. **Write `audits/SESSION_XX_AUDIT.md`** using the fixed verification schema below.
3. **STOP IMMEDIATELY.** Do not proceed to the next stage until the user reviews and approves the Gate.

## 4. Fixed Audit Verification Schema (`audits/SESSION_XX_AUDIT.md`)
Every session audit must contain these exact 5 sections:
1. **Section 1 — Created/Modified Files & Verification:** Exact paths, line counts (for governed docs/skills), and integrity checks (checksums/row counts).
2. **Section 2 — Execution Results / Environment Check:** Concise summary tables traced directly to CSV rows or command outputs (never synthetic/mixed numbers).
3. **Section 3 — Acceptance Criteria & Invariant Matrix:** Pass/Fail status for every acceptance test defined in the Pre-Code Rethink Gate.
4. **Section 4 — Post-Run Rethink Check:** Analytical vs. observed discrepancies, anomalies, OOMs/throttles, and newly discovered risks.
5. **Section 5 — Proposed Gate for Session XX+1:** Exact prerequisites, decisions, and approvals required before unlocking the next stage.
