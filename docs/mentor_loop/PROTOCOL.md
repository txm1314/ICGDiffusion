# Codex-Claude Mentor Loop

## Roles

- Codex = Student / executor.
  - Owns the current project workspace.
  - Runs experiments, edits code, writes tables, drafts paper text, updates memory.
  - Writes `STUDENT_REPORT.md` before asking for mentor review.
  - Reads `MENTOR_REVIEW.md`, converts it into `ACTION_QUEUE.md`, then executes.

- Claude = Mentor / strict reviewer.
  - Does not directly edit project files.
  - Reviews research direction, claims, tables, risks, missing experiments, and paper narrative.
  - Writes structured feedback that Codex can convert into actions.

## File Bus

```text
PROJECT_MEMORY.md      durable project memory
STUDENT_REPORT.md      Codex/student report to Claude
MENTOR_REVIEW.md       Claude/mentor response copied back here
ACTION_QUEUE.md        Codex task decomposition after mentor review
DECISIONS.md           stable research decisions and rejected paths
```

## One Full Cycle

1. Codex reads `PROJECT_MEMORY.md`.
2. Codex writes or refreshes `STUDENT_REPORT.md`.
3. User sends `mentor_loop/prompts/CLAUDE_MENTOR_PROMPT.md` plus `STUDENT_REPORT.md` to Claude.
4. Claude returns mentor feedback in the requested format.
5. User saves Claude's answer into `MENTOR_REVIEW.md` or pastes it back to Codex.
6. Codex reads `MENTOR_REVIEW.md`.
7. Codex writes `ACTION_QUEUE.md`.
8. Codex executes accepted actions.
9. Codex updates `PROJECT_MEMORY.md` and `DECISIONS.md`.

## Rules

- Claude should critique claims and priorities, not invent unverified results.
- Codex should not execute vague mentor advice until it is converted into explicit actions.
- Major decisions must be written to `DECISIONS.md`.
- Every substantial cycle should end by updating `PROJECT_MEMORY.md`.
