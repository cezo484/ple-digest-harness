# The model could calculate. It just had not read the number.

**Headline finding.** On long-horizon engineering tasks, the dominant
failure is not arithmetic. It is grounding: the agent computes fluently
from a value it assumed, while the governing number sits unread in a
project file. Our harness therefore spends its first, cheapest seconds
building a document digest — a file inventory plus text excerpts — and
puts it in front of the model before the first reasoning token. Everything
else in the design follows from protecting that grounding under a hard
cost budget.

[Figure 1: Architecture diagram — evaluator, serve container, task
container, digest step, agent loop, wrap-up gate.]

## 1. Insight and failure analysis

We catalogued dev-set failures into five classes: misread callouts,
wrong code clauses, unit errors, premature stopping, and assumed values.
The last class is the most damaging because it is invisible in the
transcript: the reasoning looks correct, the arithmetic is correct, and
only the input is invented. Two interventions mattered. First, the digest
step: listing every file with its size and excerpting text-bearing files
before the first model call, so project numbers enter context without the
model having to spend turns discovering them. Second, deliverable-first
execution: the agent writes outputs at the declared paths early and
improves them in place, so a timeout still grades real work instead of an
empty folder.

Ideas that failed are worth stating plainly. Asking the model to verify
its own work in a separate pass changed little: the same assumed input
survives self-review, because the same assumed input
survives self-review, because the reviewer shares the assumption.
Verification only helped when it re-read source files, which is grounding
again, not introspection. Longer system prompts with domain checklists
also underperformed the digest: instructions compete with context, while
extracted project text does not.

[Figure 3: Dev-set failure breakdown by class, before and after the
digest step.]

## 2. Engineering reasoning

Consider a typical dev task: size a member from drawings, a load schedule,
and a code excerpt. A licensed engineer reads the drawing callout first,
checks the schedule for the governing load case, confirms the code clause
and its units, calculates, then checks the result against limits. Our
agent's successful trajectories follow the same order, and the digest is
what makes the first two steps cheap: the schedule values are already in
context, so the model spends its turns on clause selection and
calculation. Failures cluster where the engineer would slow down: unit
conversions between schedules and code tables, and geometry checks that
require reading a second drawing. The harness counters the first with an
explicit units rule in the system prompt and script-based calculation
(calculations are written as runnable code, so units and arithmetic can
be re-checked), and the second by keeping file reads cheap through
truncated head-and-tail tool output.

## 3. Cross-model generalizability

The harness talks to any OpenAI-compatible Chat Completions endpoint
through the injected gateway variables, so model choice is a
configuration change, not a code change. [Comparison table to be filled
from dev-set runs on at least two models: model, mean dev score, mean
tokens per task, mean cost per task.] The digest and deliverable-first
rules are model-agnostic by construction: they change what enters context
and when files are written, not how a specific model reasons. Budget
controls (wrap-up fraction, output caps, compaction) are likewise
portable, though the optimal wrap-up point shifts with model speed.

Transparency note: the dev-set artifacts behind this writeup are
produced with Gemini 3.8 Flash on the Gemini API free tier, served to
the harness through a local LiteLLM proxy under the declared model
name, with the LLM judge on the same proxy. The submitted entry
declares `google-cloud/gemini-3.8-flash`, so Stage 2 runs the same
model on Google's sponsored gateway.

## 4. Efficiency and scaling

Stage 2 ranks systems on the performance-cost Pareto frontier, so a
harness that buys small score gains with large token spend loses. Our
cost controls are structural: the digest replaces exploratory turns,
tool output is capped, histories compact, and reasoning effort is set
explicitly instead of defaulting to maximum, and the wrap-up gate stops
verification loops that no longer change deliverables. [Figure 2:
Dev-set score versus compute budget, with the plateau marked.] The
expected shape is a fast rise while grounding improves, then a plateau
where extra turns mostly re-verify; the remaining headroom is in
geometry-heavy tasks, where better CAD/IFC extraction, not more tokens,
is the binding constraint.

## 5. Clarity

For an ML reader: this is a grounding-and-budget harness. It reads the
project before it reasons, writes deliverables before it perfects them,
and treats the cost budget as a first-class constraint with a hard
wrap-up gate. The model is interchangeable; the discipline is the
contribution.

---

*Draft status: figures and the cross-model table are placeholders pending
dev-set runs on a Docker-capable machine. Word count target: under 2,000.*
