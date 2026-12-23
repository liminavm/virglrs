# Reviewing virglrs

virglrs follows limina's [design review](https://github.com/liminavm/limina/blob/main/docs/reviews/README.md): three read-only reviewers with one focus each
(overall, ahead, tenets), then an agent for each that tries to refute the findings. Bugs, mismatches
and cleanups are fixed; design changes go to the owner. It also follows limina's
[disciplines](https://github.com/liminavm/limina/blob/main/docs/disciplines.md). This file holds what is virglrs's own.

**Held against:** `CLAUDE.md`, `docs/design.md`, `harness/README.md`, this file, and the oracles: the C
renderer through the harness's scores, the Vulkan and GLES specifications, and Mesa's guest drivers
for what a guest really sends.

**Deliberate exceptions** are in `docs/design.md`, *Where virglrs deliberately differs from the C*,
each with its reason and, where there is one, the fixture that pins it. A difference from the C that
is not there is a mismatch. What is unfinished is under *Owed, and waiting on work*.

**Where to look**

- Overall: fixes since the last review, grouped by the rule of `CLAUDE.md` that each one broke.
- Ahead: a new capset, context type or export path: how many places have to learn about it, and
  whether the snapshot journal is one of them.
- Tenets: `unsafe` outside the listed modules; what `ffi.rs` lets inward; an assertion that a guest
  can reach; a guard without a sabotage entry.

## Risky patterns

- **A name that comes to mean something else.** A sampler view kept the storage its resource handle
  named at creation, and went on sampling it after the handle was reused (3ae2e05). *Closes it:*
  store what the guest asked for, and keep the object it resolves to on the thing it was made from.
- **Fields that must move together.** A stage's views, samplers and dirty mask were three fields, and
  two sites forgot the mask (da27493). *Closes it:* one value whose methods keep them in step.
- **A cached view of state that others change.** The current GL context was remembered, while the
  embedder switched it between commands (d1b6278). *Closes it:* ask the owner of the state.
- **A record made before the driver agrees.** A refused submit left its fence and signals recorded, and
  a snapshot restored them as done (c053e85). *Closes it:* call first, record on success.
- **A refusal that hands back less than it took.** A refused type change lost the blob's storage
  (15125e4). *Closes it:* borrow while it can still fail, and consume at the end.
- **A fence retired before the work it covers.** It was harmless while every reader used the same
  queue, and showed other buffers' contents once one did not (728e64c). *Closes it:* a fence retires
  on the completion of its own work, with no premise about who reads.
- **A wake lost around going idle.** A doorbell that found the ring awake was cleared as the ring went
  to sleep (c3f6e4b), and a thread was woken after it could already have left (3a00757). *Closes it:*
  wake under the lock that the sleeper checks, and model it with loom.
- **Waiting for everyone.** Each page flip finished every context, so a cursor update paid for an
  unrelated client's frame (8dc2589). *Closes it:* wait for those that can have touched the resource.
- **Advertised, not served.** A guest was offered extensions whose commands poison its context
  (1cc9f87). *Closes it:* the offer is derived from what is served.
- **A refusal wider than the specification.** Asking again for a queue or a physical device is legal,
  and was refused as a duplicate (5520666). *Closes it:* name the specification's rule in the check,
  and test the legal neighbour of what it refuses.
- **An export of what was accepted, not of what is held.** A snapshot carried state commands naming
  resources the guest had since freed, and one refused command refuses the whole restore (fd626a9,
  2fd52a9). *Closes it:* ask what each name still stands for when it is exported, not when it came.
- **History kept where state was meant.** The venus journal held every descriptor update for the life
  of its set, so memory and snapshots grew with each frame (4f3c778). *Closes it:* keep the entry
  while something is still what it wrote.
- **Two waits that need each other.** The render thread waited at the fence depth for a batch whose
  answer it had itself to give (197a1b6). *Closes it:* whoever waits first answers what waits for it.
- **A start that is taken for granted.** A thread was started with `expect`, and a guest can start
  them until one fails (66c1276). *Closes it:* the start is fallible, and counted in the budget.
- **Folklore from the C.** A comment in the C tree states a limitation that is no longer true.
  *Closes it:* reproduce it in the harness before porting it (`CLAUDE.md`).
