# Member 4, step 1: repo skeleton, contracts and stubs

**What we are doing:** setting up the shared repo so all four members can
build their parts at the same time without waiting for each other.

**Why:** the four subsystems only meet at seven interfaces (the contracts).
If each interface is fixed early and has a fake version (a stub), everyone can
build and test against the fake and swap in the real part later. Course idea:
interfaces keep subsystems independent, much as an IR system separates the
index, the ranker and the evaluation.

**What I built:**
- `contracts/`: the seven contracts as Python dataclasses, each with
  `validate()` and save/load.
- `stubs/`: one fake for every component another member owns. Every stub
  output is marked `source="stub"`.
- `experiments/components.yaml`: says which implementation fills each role;
  swapping in a real component is a one-line change.
- `tests/test_stubs.py`: 16 tests. They check that every stub produces valid
  contract objects and that the validators reject bad data.
- `AGENTS.md`, `DECISIONS.md` (with new entry D-006), `REVIEWS.md`, `README.md`.

**How to check it:** `pip install -r requirements.txt && python -m pytest -q`
should print `16 passed`.

**Decisions:** D-006 (Proposed) records the field-level contract design.
- The main choice concerns the Feedback log. `click` is 0 for unexamined
  memories, as in a real click log, so learners cannot tell "not seen" from
  "seen but not helpful". `examined` is kept only as hidden truth for tests.
- Alternatives: pydantic models, a sparse oracle table, and showing
  examination to learners (rejected).

**What the next person needs:**
- Members 1–3: read D-006 and check the fields against the Task Tracker before
  approving.
- Member 1 (reviewer): run the tests and check that AGENTS.md matches the
  guidelines doc.
- Member 3: `stubs/synthetic_feedback.py` already includes randomised swaps
  (`swapped` column) for estimating gamma.
- Member 1: the panel interface `render(frame_state, ax)` is provisional and
  yours to finalise.
