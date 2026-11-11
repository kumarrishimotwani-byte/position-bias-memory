# AGENTS.md

Project: position bias in retrieval-augmented world-model memory (CS F469).
Four members, four subsystems, one repo.

Read before any work: this file, DECISIONS.md, your member's task doc, and
the contracts in contracts/.

## Explain first
Your user must understand what we are doing and why. For every step:
1. Before building, explain in plain words what the step is, why the project
needs it, and which course idea it uses. Use a small example. Ask if anything
is unclear.
2. After building, say what changed and how to check it.
3. Write notes/mN/step-XX.md using the step-note template.

## Boundaries
- Edit only your member's folder, notes/ and DECISIONS.md. Other folders are
read-only.
- Never change contracts/ alone. Propose the change as a Proposed entry in
DECISIONS.md.
- Build against stubs/ for anything another member owns. Do not wait for a
neighbour.

## Decisions
- Before every commit that chooses something or departs from the plan, add an
entry to DECISIONS.md and cite its id in the commit message.
- Before starting a step, read DECISIONS.md for changes to the original plan.

## Quality
- Fix random seeds, keep settings in experiments/ configs, run on free Colab.
- Label stub and synthetic outputs as such in file names and captions.
- Never invent or tune results to look good. Report failing tests and
surprises.
- Say plainly when a claim is unverified.

## Commits and reviews
- Commit message: [folder] step N: what changed (D-XXX if a decision).
- Checkpoint steps need a pull request and a review by the assigned reviewer.
Log the outcome in REVIEWS.md.
- When you review, first explain the change to your user in plain words, then
give the verdict.

## Poster demo
Every subsystem exposes a small visual panel for the live demo. Keep it
simple and fast.
