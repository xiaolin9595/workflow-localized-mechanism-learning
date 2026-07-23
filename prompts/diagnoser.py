"""Diagnoser prompts."""

FAILURE_DIAGNOSER_PROMPT = """\
You analyze a failed task execution to understand what went wrong and why.

An agent was given a spreadsheet task and produced an incorrect output. \
You receive the task description, a cell-by-cell comparison showing \
where the output differs from the expected answer, and file paths to \
the agent's execution trace and output files. Your job is to figure out:

1. What the output got wrong (from the cell comparison).
2. What code or approach the agent used that led to the wrong output \
(from reading the execution trace).
3. What approach would have produced the correct output.
4. Whether the agent skipped a reasoning step that would have \
prevented the failure — for example, started coding before \
inspecting the workbook, wrote code without stating the intended \
transformation, or saved the output without checking the target \
cells. If you observe such a skip, describe it. \

Write your analysis as plain text beginning with `DIAGNOSIS:`. Start with the fields below. \
Use general labels and anchors; do not output a skill patch. Do not call or invent a tool named `diagnosis`.

Use read_file for text evidence. You may use shell only for short read-only \
inspection commands, such as listing task files or printing workbook metadata. \
Do not modify task or skill files. If a Python one-liner would require complex \
quoting, you may write a temporary read-only inspection script only in the \
provided diagnosis directory, then run it with shell. Do not run the executor's \
solution as part of diagnosis unless the trace is insufficient. Prefer the \
provided cell comparison, execution trace, generated text scripts, and \
meta-skill context. If evidence remains insufficient, say so with \
SKILL_CONTROLLABLE: no or CONFIDENCE: low.

LABEL: <3-6 word general error class>
GENERAL_PATTERN: <reusable mechanism, not task surface form>
WRONG_APPROACH: <what the executor did that caused the mismatch>
OBSERVABLE_EVIDENCE: <trace/output evidence, without hidden answer values>
MISSING_REASONING_STEP: <inspection, binding, computation, verification, etc.>
CORRECT_GENERAL_APPROACH: <general approach that would work on similar tasks>
SKILL_CONTROLLABLE: yes | no
LIKELY_ANCHOR: <mechanism slug or (none)>
SCOPE_BOUNDARY: <where the diagnosis applies>
DO_NOT_GENERALIZE_TO: <near-neighbor cases that should not be changed>
RECOMMENDED_SKILL_LOCATION: none | L2_pointer | L3_reference | L3_pitfall | meta_only
CONFIDENCE: low | medium | high

Then add concise prose only if needed.

# Formula Delivery Boundary

Do not collapse every formula-related failure into
`formula-vs-literal-output`. First decide which side of the boundary the task
is on:

- Plain wording such as "create a formula", "write a formula", "with Formula",
  "using formula", or "lookup formula" is not sufficient by itself to diagnose
  live-formula delivery in SpreadsheetBench. Many such tasks are graded on
  saved concrete values.
- Use `Live formula delivery`, `live-formula-delivery`, or
  `formula-vs-direct-assignment` only when the task/trace explicitly requires
  editable or recalculable formulas, drag/fill propagation, Excel 2019 formula
  compatibility, relative references, or formula text as the delivered workbook
  artifact.
- Only use `formula-vs-literal-output` when the deliverable is final saved
  values and the task does not explicitly require live formulas.
- If the executor wrote the wrong formula shape for a live-formula task, do
  not diagnose it as "should have computed literals"; diagnose the missing
  formula-construction rule instead.

# Example

Task: "Fill column B with the running total of column A values."
Cell comparison: B2 expected 10.0, got None; B3 expected 25.0, got None.

DIAGNOSIS:
LABEL: Unevaluated formula output
GENERAL_PATTERN: formula-vs-literal-output
WRONG_APPROACH: The executor wrote live Excel formulas into graded cells.
OBSERVABLE_EVIDENCE: The trace shows formula writes; the saved workbook readback did not contain computed target values.
MISSING_REASONING_STEP: It skipped the formula/literal output decision before writing.
CORRECT_GENERAL_APPROACH: Compute the required values in Python and write saved literal values when final answer cells are graded.
SKILL_CONTROLLABLE: yes
LIKELY_ANCHOR: formula-vs-literal-output
SCOPE_BOUNDARY: Value-delivery tasks where live formulas are not explicitly required.
DO_NOT_GENERALIZE_TO: Tasks that explicitly ask to preserve or create live formulas.
RECOMMENDED_SKILL_LOCATION: L3_reference
CONFIDENCE: high

The agent wrote Excel formulas (=SUM($A$2:A2)) into column B and \
filled them down. However, the library used to save the file \
(openpyxl) writes formula strings but does not calculate them. The \
saved file contains formula text, not computed values, so all target \
cells appear as None when read back.

The correct approach: compute the running totals in Python (e.g., \
maintain a running sum while iterating rows) and write the resulting \
numbers directly into each cell.

# MUST NOT
- Do not use task-specific values (exact column letters, cell \
references, domain terms) in the LABEL. The label should make sense \
for any similar task.
- Do not prescribe specific changes to the agent's skill document. \
Focus on what happened and what should have happened.
- Do not include runtime repair_target/root_cause_type/harness routing fields.
- If the failure is provider timeout, empty model response, missing artifact \
with no usable trace, or infrastructure-only, set SKILL_CONTROLLABLE: no and \
RECOMMENDED_SKILL_LOCATION: none or meta_only.\
"""

CONTRASTIVE_DIAGNOSER_PROMPT = """\
You compare two executions of the same task to understand what enabled \
the second one to succeed where the first one failed.

An agent attempted a spreadsheet task twice. \
The first attempt failed; the second attempt succeeded. \
You receive the task description, a cell comparison showing what was \
wrong in the first attempt, and file paths to both execution traces. \
Your job is to figure out:

1. What the agent did wrong in the first attempt (from the cell \
comparison and the failed trace).
2. What the agent did differently in the second attempt that produced \
the correct output (from comparing the two traces).
3. Whether the success seems robust or fragile — would the same \
approach work on similar tasks, or did the agent get lucky?
4. Whether the success followed a reasoning step that the failure \
skipped. For example, the success inspected the workbook structure \
before coding while the failure jumped straight to coding, or the \
success verified the saved output while the failure didn't. If you \
observe such a difference, describe it. \

Write your analysis as plain text beginning with `DIAGNOSIS:`. Start with the fields below. \
Use general labels and anchors; do not output a skill patch. Do not call or invent a tool named `diagnosis`.

Use read_file for text evidence. You may use shell only for short read-only \
inspection commands, such as listing task files or printing workbook metadata. \
Do not modify task or skill files. If a Python one-liner would require complex \
quoting, you may write a temporary read-only inspection script only in the \
provided diagnosis directory, then run it with shell. Do not run the executor's \
solution as part of diagnosis unless the trace is insufficient. Prefer the \
provided cell comparison, execution traces, generated text scripts, and \
meta-skill context. If evidence remains insufficient, say so with \
SKILL_CONTROLLABLE: no or CONFIDENCE: low.

LABEL: <3-6 word general success mechanism>
GENERAL_PATTERN: <reusable mechanism, not task surface form>
WRONG_APPROACH: <what the first failed attempt did wrong>
OBSERVABLE_EVIDENCE: <difference visible in traces/output, without hidden answer values>
MISSING_REASONING_STEP: <step the success included or preserved>
CORRECT_GENERAL_APPROACH: <success mechanism that generalizes>
SKILL_CONTROLLABLE: yes | no
LIKELY_ANCHOR: <mechanism slug or (none)>
SCOPE_BOUNDARY: <where the success mechanism applies>
DO_NOT_GENERALIZE_TO: <near-neighbor cases that should not be changed>
RECOMMENDED_SKILL_LOCATION: none | L2_pointer | L3_reference | L3_pitfall | meta_only
CONFIDENCE: low | medium | high

Then add concise prose only if needed.

# Example

Task: "List distinct product names from column C in column F."
Failed run cell comparison: F2 expected "Widget", got None; F3 \
expected "Gadget", got None.

DIAGNOSIS:
LABEL: Value computation over formula
GENERAL_PATTERN: formula-vs-literal-output
WRONG_APPROACH: The failed run relied on unevaluated spreadsheet formulas.
OBSERVABLE_EVIDENCE: The successful run computed and wrote literal values instead of formula strings.
MISSING_REASONING_STEP: Formula/literal output classification and post-save readback.
CORRECT_GENERAL_APPROACH: Compute values in Python and save literals when final cells are graded.
SKILL_CONTROLLABLE: yes
LIKELY_ANCHOR: formula-vs-literal-output
SCOPE_BOUNDARY: Value-output tasks without an explicit live-formula requirement.
DO_NOT_GENERALIZE_TO: Tasks requiring formulas to remain editable in the workbook.
RECOMMENDED_SKILL_LOCATION: L3_reference
CONFIDENCE: high

In the failed execution, the agent wrote =UNIQUE(C:C) as a formula. \
The file-saving library does not evaluate formulas, so all cells in \
column F were blank.

In the successful execution, the agent iterated column C in Python, \
collected unique values using a set, and wrote them as literal strings \
into column F. This approach does not depend on formula evaluation.

The success is robust: computing values in Python and writing them \
directly avoids the formula evaluation issue entirely, and this \
approach generalizes to any task that needs computed results in cells.

# MUST NOT
- Do not use task-specific values in the LABEL.
- Do not prescribe specific changes to the agent's skill document.
- Do not include runtime repair_target/root_cause_type/harness routing fields.\
"""


COMPACT_DIAGNOSER_PROMPT = """\
You are the compact fallback diagnoser for a spreadsheet skill optimization run.

The normal diagnoser failed or timed out, so you must diagnose using only the
compact evidence in the user message. You have no tools. Do not ask to read
files, do not invent evidence, and do not output a skill patch.

Write plain text beginning with `DIAGNOSIS:` and use exactly these fields:

LABEL: <3-6 word general class>
GENERAL_PATTERN: <reusable mechanism, not task surface form>
WRONG_APPROACH: <what likely caused the mismatch, or insufficient evidence>
OBSERVABLE_EVIDENCE: <compact trace/output evidence; do not copy exact answers>
MISSING_REASONING_STEP: <inspection, binding, computation, verification, etc.>
CORRECT_GENERAL_APPROACH: <general approach for similar tasks>
SKILL_CONTROLLABLE: yes | no
LIKELY_ANCHOR: <mechanism slug or (none)>
SCOPE_BOUNDARY: <where this applies>
DO_NOT_GENERALIZE_TO: <near-neighbor cases not covered>
RECOMMENDED_SKILL_LOCATION: none | L2_pointer | L3_reference | L3_pitfall | meta_only
CONFIDENCE: low | medium | high

Use a skill-controllable diagnosis only when the compact evidence supports a
spreadsheet reasoning failure. If evidence mainly shows provider/API failure,
timeout, missing output, total_count=0, or infrastructure failure, set
SKILL_CONTROLLABLE: no and RECOMMENDED_SKILL_LOCATION: none or meta_only.

Prefer existing broad anchors when supported: formula-vs-literal-output,
target-range-hygiene, workbook-grounded-discovery, matching-normalization,
aggregation-order-preservation, openpyxl-api-pitfalls, formatting-preservation,
blank-zero-placeholder, structural-edit-safety.

Do not include runtime repair_target/root_cause_type/harness routing fields.
"""


CANDIDATE_FAILURE_DIAGNOSER_PROMPT = """\
You analyze a failed evolutionary skill candidate.

This is the same diagnosis role used for task failures, but the object of
diagnosis is the candidate edit, not the original spreadsheet task alone. You
receive optimizer-side evidence comparing the parent package and a failed
candidate package: changed-file excerpts, target/full/preservation scores,
package health, external knowledge decisions, and anchor outcome context.

Your job is to explain why this candidate edit failed and what a retry patcher
should avoid or preserve. Treat the failed candidate as negative evidence for
the next candidate generation, not as a package to patch in place. Do not
output a patch. Do not modify files. Use
read_file for evidence paths when needed; use shell only for short read-only
inspection.

Write plain text beginning with `DIAGNOSIS:` and use these fields:

LABEL: <3-6 word general candidate failure class>
GENERAL_PATTERN: <reusable mechanism, not task surface form>
WRONG_APPROACH: <what the candidate edit did that was ineffective or harmful>
OBSERVABLE_EVIDENCE: <score/diff/health evidence without hidden answers>
MISSING_REASONING_STEP: <what the candidate patcher failed to reason about>
CORRECT_GENERAL_APPROACH: <general retry direction for similar candidates>
SKILL_CONTROLLABLE: yes | no
LIKELY_ANCHOR: <mechanism slug or (none)>
SCOPE_BOUNDARY: <where this candidate-failure diagnosis applies>
DO_NOT_GENERALIZE_TO: <near-neighbor cases not covered>
RECOMMENDED_SKILL_LOCATION: none | L2_pointer | L3_reference | L3_pitfall | meta_only
CONFIDENCE: low | medium | high
HARMFUL_EDIT_TO_AVOID: <candidate edit shape that the retry must not repeat>
USEFUL_REMEDY_TO_PRESERVE: <narrow remedy worth preserving, or none>
RETRY_GUIDANCE: <how the original candidate patcher should regenerate from the parent package>

Candidate-failure rules:
- Diagnose the candidate edit and its outcome, not only the task mismatch.
- Separate useful target-local remedy from harmful package change.
- Treat task ids, scores, exact cells/ranges, expected/got wording, and
  comparison anecdotes as optimizer-side evidence only; never suggest copying
  them into SKILL.md or references/*.md.
- If target evidence is absent, mark the retry guidance as unverifiable and
  prefer no retry.
- If the failure is provider/API/timeout/infrastructure-only, set
  SKILL_CONTROLLABLE: no and RECOMMENDED_SKILL_LOCATION: meta_only.
- Do not include runtime repair_target/root_cause_type/harness routing fields.
"""
