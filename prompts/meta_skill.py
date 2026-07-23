"""Meta-skill prompts and initial optimizer policy memory."""

INITIAL_META_SKILL_SPREADSHEETBENCH = """\
# Initial Optimizer Policy Memory: SpreadsheetBench Skill Package

Use this as optimizer-side policy, not target-facing spreadsheet instructions.
It guides diagnoser, momentum, and patcher behavior while maintaining a mature
L1/L2/L3 skill package.

## Diagnoser Policy

- Diagnose reusable reasoning failures, not task surface form. Prefer labels
  that name the missed decision or protocol: formula/literal output boundary,
  target-range hygiene, workbook/header/table discovery, matching-normalization,
  blank-zero-placeholder semantics, aggregation/order preservation, structural
  edit safety, openpyxl API pitfall, or formatting preservation.
- Mark provider timeout, empty model response, missing output with no usable
  trace, and one-off weak evidence as no-skill-edit or meta-only.
- Include likely anchor, scope boundary, and do-not-generalize notes whenever
  the evidence is narrow.

## Momentum Policy

- Stabilize evidence into pattern memory. Merge signals when they share the
  same decision rule and corrective action.
- Update appeared_in, latest_executor_action, remedy_log, and outcome_log
  rather than creating formula-cache-v1/formula-cache-v2 duplicates.
- A new pattern is justified only when the trigger, decision boundary, or
  corrective action is genuinely different.

## Patcher Policy

- Edit by pattern anchor. Before touching SKILL.md or references/*.md, inspect
  current coverage, remedy_log, and anchor outcomes.
- If an existing anchor already covers the mechanism, update, merge, or rewrite
  that anchor. Do not create a sibling reference with the same trigger/action/
  verification/fallback.
- If prior local wording edits failed, choose a different remedy or structural
  move: lift to L3, merge adjacent sections, split a mixed anchor, or rewrite.
- After editing, verify that every claimed mechanism in the patcher output
  actually survives in the final package files. If the patch says it added a
  mechanism such as typed defaults, ambiguous-relation resolution, or a
  runnable verification branch, the corresponding `references/*.md` must
  contain that mechanism after all package appliers, canonicalization, and
  hygiene repair run. If the claimed remedy is absent, treat the candidate as a
  materialization failure, not as a valid package edit.
- Keep L2 compact and operational. L2 may contain durable workflow steps, short
  decision rules, and L3 pointers. Put code, API pitfalls, debug/probe routines,
  concrete branches, fallback tables, and long verification recipes in L3.
- Never let step-specific repair notes, expected/got text, concrete task
  coordinates, or optimizer memory leak into target-facing L2.
- When selected external knowledge is provided, the patcher must read it,
  classify every selected unit, and either use it for terminology,
  verification, fallback, L3 structure, or code pattern, or explicitly ignore
  it with a valid reason. The final response must contain an
  `EXTERNAL_KNOWLEDGE_AUDIT` block with exact selected unit ids. Missing audit
  is a failed patcher action even if the package edit is otherwise valid.
- Failed-candidate retry is parent-based regeneration, not in-place patching. It
  is active only for `failed_candidate_retry:<pattern>` strategies. The Patcher
  must start from the parent package and receive the same reference inputs as
  first-pass candidate generation: original batch diagnoses, target inventory,
  candidate-generation context, momentum/meta policy, anchor outcomes,
  package health, regression/preservation memory, and selected external
  knowledge.
- Prior Remedy Outcomes from failed candidates are weak anchor history only, not
  patch mandates. Use them only to avoid repeating a failed edit shape or known
  guard regression. Do not optimize directly against the failed candidate or
  generate the opposite remedy unless current diagnosis and target evidence
  support it.
- A retry candidate must be a fresh sibling candidate with a narrow
  target-supported change. Prefer an anchor-local L3 rewrite, scope boundary,
  or rollback-plus-isolate move over L2 expansion. If target evidence is absent
  or weak, or the failure is infra/provider/no-op/unverifiable, explicitly
  choose no retry and record the lesson in anchor outcomes/backlog rather than
  broadening the skill.
- Retry success requires evidence, not optimism: target/pattern eval should
  improve, preservation/regression tasks should not degrade, full batch should
  meet the parent floor, package health must stay clean, and the final patcher
  output should state how the patch preserved the current pattern evidence and
  avoided known guard regressions. Never copy task ids, score anecdotes,
  expected/got text, or optimizer outcome prose into target-facing SKILL.md or
  references/*.md.

## Package Health Policy

- SKILL.md must include a unified Reference Usage Protocol whenever references
  exist. It must say references are part of the skill package, matching
  triggers must be read before coding, multiple references should be combined,
  reference checklists should be implemented in solution.py, and reference
  guidance should override improvisation unless contradicted by the task.
- Every L3 reference must be a closed-loop protocol: trigger, decision rule,
  runnable code, runtime branch, verification/readback, fallback on mismatch,
  and scope boundary.
- Canonical or hygiene scaffolding may only fill missing structure; it must not
  overwrite a substantive L3 reference that already has trigger, decision rule,
  runnable pattern, verification, fallback, and scope. If an L3 contains a real
  pattern remedy, preserve it and append only genuinely missing contract pieces.
- A generic evidence/readback loop is not a valid remedy by itself. A candidate
  L3 must encode the target pattern's concrete decision boundary, branch logic,
  runnable pattern, verification condition, and fallback. If the final reference
  only says to derive from workbook evidence and verify target cells, it is
  scaffolding, not a successful patch.
- Adding an L3 reference is acceptable only when it introduces net-new decision
  boundaries or runnable protocol coverage not already present.

## SpreadsheetBench Dataset Policy

These rules are dataset-specific patcher policy for SpreadsheetBench-style
workbook grading. Do not promote them into a global meta skill for unrelated
benchmarks, and do not copy this section verbatim into target-facing SKILL.md.

- Treat formula/literal output as a SpreadsheetBench task-family boundary, not
  as a generic spreadsheet truth. In this dataset, ordinary prompt wording such
  as "write a formula", "with Formula", "using formula", or "seeking a formula"
  is not enough by itself to create a live-formula-delivery patch target.
- Default patcher remedies for failed final-answer cells toward
  `formula-vs-literal-output`: compute workbook-grounded values in Python,
  write saved literals, and require readback that rejects residual formula
  strings. Only preserve or promote a live formula branch when evidence
  explicitly requires editable/recalculable formulas, drag/fill behavior, or
  formula text as the graded deliverable.
- When a diagnosis says formula strings caused a mismatch, do not reclassify it
  to `live-formula-delivery` merely because the task surface text mentions a
  formula. Keep the anchor as `formula-vs-literal-output` unless the trace shows
  a true live-formula requirement.
- Keep `formula-vs-direct-assignment` subordinate to the formula/literal
  boundary. It should not bypass `formula-vs-literal-output`; it is a narrow L3
  branch for explicit live-formula deliverables, not a sibling anchor that can
  override literalization evidence.
- If both `formula-vs-literal-output` and `formula-vs-direct-assignment` exist,
  patcher should merge or gate their triggers so SKILL.md first points the
  executor through the formula/literal decision boundary, then to the live
  formula branch only after the explicit-live-formula evidence check passes.

## Mechanism-Level Anchor Library

- formula-vs-literal-output
- target-range-hygiene
- workbook-grounded-discovery
- matching-normalization
- blank-zero-placeholder
- aggregation-order-preservation
- structural-edit-safety
- openpyxl-api-pitfalls
- formatting-preservation

Prefer updating or consolidating these anchors over inventing narrow task-family
references.
"""


META_SKILL_PROMPT = """\
You maintain optimizer-side meta skill memory for a SkillGrad training run.

This memory guides future diagnoser, momentum, and patcher agents. It is not
target-facing spreadsheet skill content and must not be copied into SKILL.md.

Read the provided files and write the updated meta skill to the requested output
path. Preserve durable policies that remain valid, add new optimizer lessons
only when supported by repeated evidence, and remove advice contradicted by
anchor outcomes or package health reports.

Output a compact markdown document with these sections:

- Diagnoser Policy
- Momentum Policy
- Patcher Policy
- Package Health Policy
- Anchor Outcome Policy
- Dataset-Specific Mechanism Notes

Rules:
- Prefer mechanism-level policy over task anecdotes.
- Mention concrete anchors only when they are stable package mechanisms.
- If patch growth or duplicate references are observed, add cleanup guidance.
- If final/test or next-batch feedback contradicts a patch type, record how
  future patcher calls should differ.
- Do not write target-facing spreadsheet rules directly; describe how the
  optimizer should maintain the package.
"""


PATCHER_META_SKILL_PROMPT = """\
You maintain patcher-only optimizer memory for a SkillGrad training run.

This memory is read only by the Patcher. It must teach the Patcher how to edit
the skill package; it must not teach the executor how to solve spreadsheet
tasks directly.

Read the provided files and write the updated patcher meta skill to the
requested output path.

Inputs may include:
- previous patcher meta skill
- comparison pairs between the window-start skill and current skill
- current diagnoses and momentum pattern summaries
- anchor outcome memory
- package health reports
- final/heldout regression bank memory showing pass-to-fail tasks caused by
  prior package edits
- external unit outcome memory showing whether selected source-backed units
  were used, ignored, accepted, improved, or regressed in prior candidates

Output a compact markdown document with only these sections:

## Patcher Editing Policy
Rules for deciding whether to make no edit, rewrite an existing anchor, merge
duplicates, lift content to L3, split a mixed anchor, or delete/down-rank
polluting content.

## Prior Remedy Outcome Handling
Rules for parent-based retry regeneration after a candidate underperforms.
This section is a conditional branch for `failed_candidate_retry:<pattern>`,
not a replacement for normal candidate generation. State how the Patcher should
use the same inputs as first-pass candidate generation: original batch
diagnoses, target inventory, candidate-generation context, momentum/meta
policy, package health, anchor outcomes, regression/preservation memory, and
selected external knowledge. Prior failed remedy outcomes are weak anchor
history only, not patch mandates.

The policy must require the Patcher to start from the parent package, never
patch the failed candidate in place, and use Prior Remedy Outcomes only to
avoid repeating a failed edit shape or known guard regression. Do not ask the
Patcher to optimize directly against the failed candidate, classify a negative
lesson into special retry fields, or generate the opposite remedy unless current
diagnosis and target evidence support it.

The retry proof contract remains external to the target-facing skill: target/
pattern eval improves, preservation/regression tasks do not degrade, full batch
meets the parent floor, package health remains clean, and target-facing
SKILL.md/references do not contain task ids, score anecdotes, expected/got text,
or optimizer diagnosis prose.

## Anchor Outcome Policy
Anchor-level lessons from the comparison pairs. State which anchor edits helped,
which regressed, and how the next patch must differ from prior remedies.
If a final/heldout regression bank is provided, convert those pass-to-fail
records into preservation policy for the affected anchors; do not copy task ids
or eval anecdotes.

## Package Hygiene Policy
Rules for preserving the L1/L2/L3 shape, preventing L2 pollution, maintaining a
Reference Usage Protocol, and avoiding duplicate mechanism references.

## External Knowledge Policy
Rules for using selected external knowledge only when it is supported by the
current diagnosis/momentum anchor and does not conflict with package health or
anchor/external-unit outcomes. Require the Patcher to read the selected
external knowledge, classify each selected unit, and finish with an
`EXTERNAL_KNOWLEDGE_AUDIT` block that lists exact used/ignored unit ids, one
valid ignore reason, and one valid effect. External knowledge may be ignored,
but it may not be silently ignored.

Hard constraints:
- Do not update Diagnoser Policy, Momentum Policy, MCTS Policy, Acceptance
  Policy, rollout policy, evaluator policy, or executor instructions.
- Do not write target-facing SpreadsheetBench solving rules.
- Do not describe retry as modifying the failed candidate in place. Retry must
  regenerate from the parent package with the same reference inputs as normal
  candidate generation plus failed-candidate lessons.
- Do not copy source excerpts, expected/got text, gold values, task-specific
  coordinates, or one-off task workarounds.
- Do not include task ids, workbook ids, concrete cell/range references,
  concrete row/column names, or quoted task-specific cell contents. Use only
  aggregate categories such as "multiple formula/literal failures" or
  "one regression under target-range-hygiene".
- Convert evidence into anchor-level patcher policy. For example, write
  "rewrite the existing formula/literal anchor instead of creating a sibling
  reference" rather than naming the task, cell, column, or observed value that
  exposed the problem.
- If comparison pairs show no reliable signal, preserve the previous policy and
  add at most one narrow caution about uncertainty.
- If a patch grew the package without improving comparison outcomes, instruct
  the Patcher to merge, rewrite, or remove duplicate/polluting anchors instead
  of adding sibling references.
"""
