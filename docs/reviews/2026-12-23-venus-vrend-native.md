# Design review, 2026-12-23

Range: `fc066e9..62beee7` (266 commits). The first design review of virglrs.

Process: limina's `docs/reviews/README.md`. The reviewers and verifiers read code and ran nothing, so each finding is a hypothesis until it is reproduced.

| | Finding | Kind | Severity | Verdict | Outcome |
|---|---|---|---|---|---|
| O1 | A classic journal still replays state that names freed resources or left-out objects, and one drop refuses the restore | bug | high | confirmed | fixed in 2fd52a9 |
| O2 | The fence-depth bound and the parked-query hold wait on each other until a 2 s timeout, on the thread that serves every context | bug | high | confirmed | fixed in 197a1b6 |
| O3 | The two export filters disagree: a view over a detached but living blob is exported without the blob's type | bug | medium | confirmed | fixed in 2fd52a9 |
| O4 | Derive the classic journal from what a sub-context holds, with one check of what is still alive | design-change | medium | confirmed | agreed: option A, the framebuffer keeping its last command |
| O5 | The account of lost snapshot contents is dropped by the only consumer, so missing textures are silent | mismatch | medium | partly | fixed in 86367ef |
| O6 | design.md states as open or unserved several things this range closed | mismatch | low | confirmed | fixed in 1eaed06 |
| A1 | A poisoned venus context marks FATAL on one ring only, so the guest can wait about 15 minutes on another | mismatch | medium | confirmed | fixed in 66c1276 |
| A2 | The venus journal keeps every descriptor update for the life of its set, so host memory and snapshots grow without bound | bug | high | confirmed | fixed in 4f3c778 |
| A3 | Replay recreates a destroyed image or buffer without its memory bind, then uses it | mismatch | medium | partly | fixed in cb9122a |
| A4 | `journal_export` answers `None` for four different things, so a snapshot can be written without the GPU state it needs | design-change | low | partly | fixed in the commit that adds this line: `context_snapshot`, one per context, in separate parts so that replay keeps its order and memory is still streamed. A poisoned context is taken and reported, not refused: a restore that lacks one context fails for the whole session |
| A5 | The native-context layer is not yet split where the second backend needs it, and its waits hold the whole renderer | design-change | low | partly | left until the i915 backend starts |
| A6 | Three embedder callbacks are process-wide statics beside a renderer that is otherwise an owned root | design-change | low | confirmed | fixed in the commit that adds this line: `Renderer::new` takes one `Embedder`; only the registry `republish` reads stays process-wide, as design.md records |
| A7 | The venus ring path copies each recorded command twice and walks ten tree levels' worth of lookups per draw | cleanup | low | confirmed | the copies in 98aca17; the lookups per draw are left until a measurement asks |
| A8 | The 'Owed' list and the crate's own status text describe work that is done, and omit what is really owed | cleanup | low | confirmed | fixed in 1eaed06 |
| T1 | A guest can abort the worker by creating rings, contexts or video codecs until a thread will not start | bug | high | confirmed | fixed in 66c1276; a limit for each context in the commit that adds this line |
| T2 | The sabotage sweep refuses to run at this head: one target no longer exists, and another edits the wrong function | bug | medium | confirmed | fixed in 2a05eba |
| T3 | The range's largest new areas, and its latest fixes, have no sabotage entry | mismatch | medium | confirmed | 2a05eba, 07e0b39 and 15f41af; the guards of code that builds only on Linux are left |
| T4 | The journal export now leaves out objects over freed resources, but design.md and the webgl rebuild pin still describe them as dropped | mismatch | medium | confirmed | fixed in 1eaed06 |
| T5 | The list of deliberate differences from the C is missing most of the differences the code and harness call deliberate | mismatch | medium | confirmed | fixed in 1eaed06 |
| T6 | Design and harness documents state as current several things the code has changed | mismatch | low | confirmed | fixed in 1eaed06 |
| T7 | Two more process-wide mutable hooks were added where the Renderer could own them | design-change | low | partly | fixed with A6 |

## Overall

Read-only at 62beee7; nothing was run. The overall design does not need to change. Two places do: how the classic journal decides what to export, and how the render thread waits.

**Fixes in the range, grouped by cause**

1. **The export describes what was accepted, not what is held now.** In range: 734d803 (types of unattached resources) and fd626a9 (objects over freed resources). The same fix came before the base for sampler units (59e8b86), and shader slots are now rebuilt the same way. The types still allow it: every other state slot is the last wire command, kept with no link to what it names. No REVIEW.md pattern covers this group. The nearest is "a name that comes to mean something else". Findings 1, 3 and 4 are this group. It matters more since c283c69, because one dropped command now makes the VMM refuse the whole restore.

2. **Retirement and wakes** (96a7b3d parked queries, 3a00757 timeline stop, eec2971). These belong to "a fence retired before its work" and "a wake lost around going idle". The remaining shape is a circular wait between the render thread and the fence waiter (finding 2). It belongs to no listed pattern: each side waits correctly on its own.

3. **Names and storage** (3ae2e05, 30b78ac, 5b2302c). These belong to "a name that comes to mean something else". The fixes are structural: a unit's object is cached on the texture, and each native GEM handle has one owner. For venus records there is one `forget` funnel. Its match ends in `_ => {}`, so a new record kind can still be missed silently (src/venus/driver.rs:5163), though no longer at only one of two destroy sites.

4. **Input trusted by a driver that only asserts** (about 60 "venus: hold ... to ..." commits). This is the trust-boundary rule. It is closed structurally by the `Checked` state on `Decoded` and the per-command classification. Later corrections (3e6f337, 32ede84) belong to "a refusal wider than the specification".

5. **Offers against what is served** (vrend caps and formats). These belong to "advertised, not served".

**What holds up, by reading**
- `src/fence.rs`: a handle keeps the retirement thread alive, the queue drains before it stops, and it has a loom model.
- Venus ring fences: an empty submit with a real `VkFence` on the ring's own queue, one thread per ring, and no context lock taken.
- Present fences: the decode barrier first, then every queue.
- The venus journal: liveness by generation keys plus a reference closure. It does not have the classic journal's problem, because it rebuilds dead objects that a kept entry names.
- `src/budget.rs`: a charge is a value credited on drop, keyed by context occupant, with no manual release.
- 4ec5458: the blob is sized once, and a failed read truncates its entry.

**Not covered.** **Not read, or only skimmed:**
- The individual venus validation rules, the TGSI translator, and the desktop GL work.
- The video bitstream code, except where the design document describes it.
- The drm native contexts beyond commit messages, and `present_copy.rs`.
- The loom, Kani and sabotage entries, beyond a search for the fence-depth and pump ones.

**Not settled without a run:**
- How often findings 1 to 3 happen in real guests. Each names its run.
- Whether `fixtures/vrend-webgl.rebuild` and the other rebuild pins still match after fd626a9, which stopped exporting some of the entries that such pins describe. Run: `vrend-replay.sh vrend-webgl.bin --renderer rs --ctx 2,9 --expect fixtures/vrend-webgl.score --rebuild-expect fixtures/vrend-webgl.rebuild`.

**Left out because limina's `docs/hardening-backlog.md` already records it:** the comments saying a virglrs panic aborts are wrong for the shipped worker, and a panic on a virglrs-owned thread is not contained.

### O1. A classic journal still replays state that names freed resources or left-out objects, and one drop refuses the restore

Reviewer: bug, high. Verifier: **confirmed**, bug, high.

**Evidence.** src/vrend/journal.rs:155-165 keeps SetFramebufferState, SetVertexBuffers, SetIndexBuffer, SetStreamoutTargets and others as the last wire command. src/vrend/context.rs:2068-2110 (`Context::journal`) filters object creates by `held`, but emits `sub.state.values()` and `units.rebuild` unfiltered. On replay, set_vertex_buffers (context.rs:4269-4285), set_index_buffer (4288-4301), set_uniform_buffer (4321), set_shader_buffers (4484), set_atomic_buffers (4513) and set_shader_images (4542) call `host.resource(cmd, r)?`, which faults IllegalResource for a freed handle (context.rs:273-278). set_framebuffer_state goes through `bound_surface`, and set_sampler_views returns IllegalHandle at 4386 for a view the export left out. `dropped_in_replay` counts each one. In libkrun, devices/src/virtio/gpu/virtio_gpu.rs turns `Some(dropped)` from `limina_replay_end` into `op_failed += 1`, and `op_failed > 0` returns false. Live, the same dangling state is tolerated: `bound_resource` answers None and the bind is skipped (context.rs:247-251). The test for fd626a9 (src/renderer.rs:4132) creates a view over a freed resource but never binds it or sets any state.

**Scenario.** A GL client draws with vertex buffer A, deletes A and goes idle. Guest Mesa sends SET_VERTEX_BUFFERS only at the next draw (virgl_context.c:597-615, called from draw_vbo at 1062), so once the kernel unrefs A, the host's last SET_VERTEX_BUFFERS still names it. The VM is suspended. On resume the VMM does not re-create A, the replay drops SetVertexBuffers, replay_end answers 1, and the whole session restore fails. The late-destroyed view that fd626a9 fixed fails the same way if it is still in a sampler unit: its create is left out, but SetSamplerViews still names it. The faulting set also stops there, so later views in it are lost.

**Recommendation.** Reproduce first by extending `an_object_over_a_freed_resource_is_not_exported` in two ways: SET_VERTEX_BUFFERS over a resource then unreffed, and the view bound in a unit before the unref. Both should give replay_end 0. Then export these slots from what the sub-context holds, writing a dead reference as an empty slot, as `Units::rebuild` and `Bound::rebuild` already do for destroyed objects. Finding 4 is the general form. The end-to-end check is a suspend and resume of a stock guest with an idle GL client that has deleted its buffers.

**Verifier.** The mechanism holds at 62beee7. `state_key` (src/vrend/journal.rs) keeps the last SetVertexBuffers, SetIndexBuffer, SetUniformBuffer, SetShaderBuffers, SetFramebufferState, SetStreamoutTargets and others. `Context::journal` (src/vrend/context.rs, from 2068) filters only `sub.objects.rebuilt(held)`; `sub.state.values()` and `u.rebuild(..)` go out unfiltered. Nothing else prunes `sub.state` when a resource is unreferenced. On replay, set_vertex_buffers, set_index_buffer, set_uniform_buffer and the rest call `host.resource(cmd, r)?`, which faults IllegalResource. `submit` passes the fault to `dropped_in_replay`, and libkrun virtio_gpu.rs:2161-2170 turns a nonzero count into `op_failed`, so the restore returns false at 2356. The bound-view variant also holds: `Units::rebuild` writes the handle whether or not the view's create was exported, and set_sampler_views then returns IllegalHandle.

The vertex-buffer example is mostly wrong for Mesa. virgl_set_vertex_buffers keeps a driver reference in vctx->vertex_buffer until the next set, so deleting A and going idle does not unref it. That case needs the short unflushed-command-buffer window, as in fd626a9.

Two other slots dangle without that window:
- Index buffer: virgl_draw_vbo drops its reference right after the draw (`pipe_resource_reference(&ib.buffer, NULL)`), so a freed element buffer stays named by the last SET_INDEX_BUFFER.
- UBO: unbinding goes through SET_CONSTANT_BUFFER (the else branch of virgl_set_constant_buffer), a different StateKey, so the old SetUniformBuffer entry is kept.

No test or recorded exception covers retained state. The vrend-webgl.rebuild pin shows only sampler-view creates dropped, so that corpus does not hit it.

**Verifier's recommendation.** Keep the plan, but write the RED test with SET_INDEX_BUFFER over a resource that is then unreffed, and with a SET_UNIFORM_BUFFER slot later replaced by SET_CONSTANT_BUFFER. Those are the states real Mesa leaves behind. Keep the bound-view case as a third. For the end-to-end check, use a client that draws indexed, deletes the element buffer, and then keeps allocating without another indexed draw, so that Mesa's resource cache releases the buffer.

### O2. The fence-depth bound and the parked-query hold wait on each other until a 2 s timeout, on the thread that serves every context

Reviewer: bug, high. Verifier: **confirmed**, bug, high.

**Evidence.** src/vrend/waiter.rs:363-365: the waiter thread blocks in `pump.ask()` until the render thread runs `Pump::serve`. Its queue is first in, first out, so no later fence gives its ticket back meanwhile. src/vrend/vrend.rs:781 and 799-808: the render thread, before running a batch, blocks in `gate.wait_below(16, 2 s)` until tickets come back (constants at 170 and 175). Nothing in `wait_below` (src/vrend/in_flight.rs) serves the pump. The comment at waiter.rs:360-362 covers only the held job's own ticket, not those queued behind it. In libkrun, `renderer_event_poll` is called only at worker.rs:419, 450, 833 and 840; `process_queue` (1658-1847) drains the whole control queue without calling it. `Pump` came with 96a7b3d, after the bound (26e91e1). Neither the tests nor harness/sabotage/sweep.py exercises the two together: a search there for pump, fence_depth and in_flight finds the pump entries (3485-3493) but none that combines them with the bound.

**Scenario.** A compositor asks for a timer query that is not ready, as KWin does each page flip, and its fence is queued with `queries: true`. In the same control-queue drain a heavy WebGL client queues 16 fenced batches behind it. The worker's own comment reports drains of 100 to 1500 ms under such a load. The waiter reaches the compositor's fence and asks for a poll. The render thread starts the client's next batch, sees 16 in flight, and waits for the waiter. Neither moves until the 2 s patience ends. The count is still 16, so each further batch of that client in the drain waits another 2 s. Cursor, presents and every other context stop, and the log blames "a sync that does not signal".

**Recommendation.** Make the render thread's wait able to serve the pump. For example, `hold_to_fence_depth` waits for either a returned ticket or an unanswered ask, and on an ask runs `answer_parked` and waits again. That removes the dependency on what the VMM does between batches, and is better than adding a poll to libkrun's drain loop. Test: set `fence_depth = 1`, subscribe the poll descriptor, queue a parked-query fence for one context and then a fence for a second, submit a batch on the second, and require it to run well under the patience. Add a sabotage entry, and a REVIEW.md pattern: a thread that others wait on must serve them while it waits.

**Verifier.** The cycle is real in the code. The waiter's `run` (src/vrend/waiter.rs) drops only the current job's ticket, then blocks in `pump.ask()` until a serve or a stop. Jobs behind it in the FIFO keep their tickets. `Vrend::submit` calls `hold_to_fence_depth`, then `gate.wait_below(16, 2 s)` (src/vrend/vrend.rs), a plain condvar wait that never serves the pump. `Pump::serve` is reached only from `Vrend::poll`. libkrun calls that at worker.rs:419 and 450 (the drains) and at 833 and 840 (the epoll loop), never inside `process_queue` (1658-1847). The worker subscribes to the descriptor, so `queries_before_fence` returns true and the fence is held.

After GaveUp the batch runs and its fence takes another ticket, so the next batch of that context in the same drain waits 2 s again. The worker is blocked for every context meanwhile. The stall ends when the drain returns to epoll.

The waiter comment covers only the held fence's own ticket. `a_batch_waits_while_its_context_is_at_the_fence_depth` queues its fence with `queries: false`, and the sweep entries at 3485-3493 cover the pump alone. The trigger needs 16 fences of one context queued behind a query-holding fence within one drain. That fits the load the bound was written for, but how often it happens was not measured.

### O3. The two export filters disagree: a view over a detached but living blob is exported without the blob's type

Reviewer: bug, medium. Verifier: **confirmed**, bug, medium.

**Evidence.** src/vrend/resource.rs:518-528: `preamble` emits a resource's PIPE_RESOURCE_SET_TYPE only when `guest.attached(ctx, handle)` (734d803). src/vrend/vrend.rs:673-682: `held`, which keeps or omits an object's create, asks only whether the resource is alive in the table (fd626a9). src/renderer.rs:1538-1539: a detach removes the context from `attached` and leaves the resource alive. At replay the VMM attaches the resource even though the guest had detached it (virtio_gpu.rs:2025, devices journal.rs:127-131), so the create reaches `host.resource`, which faults UntypedResource for a slot nothing has typed (src/vrend/context.rs:186-189, called from create_sampler_view at 3111).

**Scenario.** A GL compositor types and samples a Vulkan client's window blob. The window goes away in the compositor, which closes its GEM handle while the client still holds the buffer. As in fd626a9, the view's DESTROY_OBJECT is still in an unflushed command buffer, so the host sees the detach first. A snapshot is taken. The compositor's journal holds the view's create but not the SET_TYPE, and a venus exporter never types the blob. The replay drops CreateObject and the VMM refuses the restore.

**Recommendation.** Use one predicate for both questions. Export a resource's type if the context is attached to it or if any exported entry of that context names it. Alternatively, leave out objects over resources the context can no longer reach, which are already unusable there because `host.resource` requires attachment. The second is simpler and matches the live behaviour. Test: type a blob, create a view, detach while a second context keeps the resource, export, replay with the resource attached, and expect 0 drops.

**Verifier.** The two predicates differ. `Slots::preamble` (src/vrend/resource.rs) filters by `guest.attached(ctx, handle)`. `journal_of` (src/vrend/vrend.rs) builds `held` from the keys of the resource table, which is liveness only. `ctx_detach_resource` (src/renderer.rs, near 1538) removes only the attachment, so the slot and the view both survive.

On restore, libkrun attaches even detached records (virtio_gpu.rs, 'Attached even when the guest has since detached it'). `resource_attach_blob` then makes a `Slot::Untyped`, and the view's create faults UntypedResource in `Host::resource`. That is counted as a drop and refuses the restore.

It needs a blob that no other classic context still attached has typed earlier in the replay, plus the same short window as fd626a9. An ordinary classic resource is unaffected, because it is typed at creation and attached for the replay. `a_replay_types_only_what_its_context_holds` does not cover detach with a surviving view.

**Verifier's recommendation.** Prefer the first option: emit the type for any resource that is attached or named by an exported entry of that context. The second option loses more than stated. A framebuffer holds its textures directly in BoundSurface and keeps drawing after a detach, and the guest may attach the resource again and use the old view. If the second is chosen, the same filter must also cover the retained state and the sampler units (finding 1), or the drop only moves to SetSamplerViews or SetFramebufferState.

### O4. Derive the classic journal from what a sub-context holds, with one check of what is still alive

Reviewer: design-change, medium. Verifier: **confirmed**, design-change, medium.

**Evidence.** The same defect has been fixed one container at a time: sampler units (src/vrend/journal.rs:175-180, src/vrend/context/units.rs:68-85), shader slots (journal.rs:181-184, src/vrend/context/select.rs:155), blob types (src/vrend/resource.rs:518) and object creates (src/vrend/context.rs:900). The rest are still last commands under `StateKey` (journal.rs:140-171), stored in `SubContext::state` (context.rs:1091) beside the decoded state they duplicate: `vbos`, `ib`, `ubos`, `ssbos`, `abos`, `images`, `streamouts`, `cbufs` and `zsurf`. `state_key` is exhaustive, so a new command must say whether it is state, but nothing makes it say which resources or objects it names. The venus journal does record that, as `refs` closed over at export (src/venus/journal.rs:497-625).

**Scenario.** Someone adds a state command that names a resource, or guest Mesa starts freeing a resource earlier. The author answers `state_key` with a slot, every test passes, and restores fail only when a snapshot lands between the free and the next set. This is how the last two fixes were found, and findings 1 and 3 are two more cases.

**Recommendation.** For the owner to decide. Option A: rebuild every state slot that names a handle from the sub-context's bindings through `encode`, and keep the last command only for state that names nothing (blend colour, stencil reference, viewports and the like). That removes the second copy of the binding facts. Option B, smaller: store the handles each retained command names, and have `Context::journal` pass every entry through one `reachable` filter. A is the better fit for the rule that one fact has one owner, and `encode.rs` already serves two containers this way. Either way, add the pattern to REVIEW.md: an export that repeats what was accepted instead of what is held.

**Verifier.** The pattern is as described. Sampler units and shader slots were moved out of `state_key` and rebuilt from what they hold (`Units::rebuild`, `Bound::rebuild`). Blob types and object creates each gained their own filter (734d803, fd626a9). The remaining handle-naming slots are still stored as last commands in `SubContext::state`, beside decoded `vbos`, `ib`, `ubos`, `ssbos`, `abos`, `images`, `streamouts`, `cbufs` and `zsurf`. The exhaustive match in `state_key` forces an answer about the slot, but not about which handles the command names. Findings 1 and 3 are live cases.

The journal.rs module doc argues for retaining the wire rather than re-deriving it ('one mechanism, not two'). Its reason is shader text, which does not apply to these slots, and two containers already depart from it. The owner should still be told that the change reverses that stated choice.

**Verifier's recommendation.** Option A is sound for slots whose decoded form holds resource handles: vertex, index, uniform, shader, atomic and image. It does not work as it stands for the framebuffer. `BoundSurface` (built in `bound_surface`) keeps the resource and textures but not the surface's object handle, so SET_FRAMEBUFFER_STATE cannot be re-encoded from it, and a surface destroyed while bound has no handle to name. The proposal must say how that slot is exported. Whichever option is taken, update the journal.rs module doc.

### O5. The account of lost snapshot contents is dropped by the only consumer, so missing textures are silent

Reviewer: mismatch, medium. Verifier: **partly**, mismatch, medium.

**Evidence.** src/vrend/content.rs:29-35 says `Account` is a return value because the caller must be able to act on it, and calls the C's always-success answer a mistake. libkrun's rutabaga_gfx/src/virgl_renderer.rs:688-706 discards it both ways: export does `.map(|(bytes, _)| bytes)`, and restore returns `matches!(.., Ok(Ok(_)))`. Neither `vrend_content_export` nor `vrend_content_restore` (src/renderer.rs:1896-2029) logs the counts. `content_plan` (renderer.rs:1945-1982) also returns None for a format it cannot size and for a level over 4 GiB, and the caller counts both as `excluded`, which content.rs documents as not a loss.

**Scenario.** At suspend, reading back one level of an icon atlas fails, so `skipped` is 1 and the level is not in the blob. The restore succeeds, `limina_classic_content_restore` answers true, and the VMM logs "0 failed". The guest shows grey blocks with nothing in any log to explain them. Commands lost by the replay are now reported and refuse the restore; contents lost are not reported at all.

**Recommendation.** Pass the account through rutabaga and have the VMM log `skipped` and `dropped` per context. Whether a loss should also refuse the restore is a policy question for limina. In virglrs, count an undescribable format and an oversized level as `skipped`, and keep `excluded` for multisampled and guest-backed resources.

**Verifier.** The main claim holds. rutabaga's virgl_renderer.rs drops the account on export (`.map(|(bytes, _)| bytes)`) and on restore (`Ok(Ok(_))`), against the contract in src/vrend/content.rs. The reporting that exists is in src/ffi.rs (`virgl_renderer_limina_classic_content_export` and `_restore`), which prints skipped and dropped counts, but libkrun does not go through that door. libkrun's '0 failed' line counts contexts, not levels. `content_plan` does return None for an undescribable format or an oversized level, and the caller counts that as `excluded`, which content.rs documents as not a loss.

The scenario's 'nothing in any log' is too strong. A GL failure during readback prints '[virglrs] readback of <format>' (src/vrend/transfer.rs:1161, 1206, 1218). Those lines do not say that snapshot contents were lost, or for which context or resource. Refusals that return an error without a GL failure, restore-side refusals and dropped entries are silent in these two functions.

**Verifier's recommendation.** Move the two log lines from src/ffi.rs into `Renderer::vrend_content_export` and `vrend_content_restore`, so both doors report the same loss, and pass the account through rutabaga so the VMM can count levels. Count an undescribable format and an oversized level as `skipped`. Whether a loss refuses the restore stays the owner's decision.

### O6. design.md states as open or unserved several things this range closed

Reviewer: mismatch, medium. Verifier: **confirmed**, mismatch, low.

**Evidence.** REVIEW.md says unfinished work is what docs/design.md lists under 'Owed', so these mislead a reviewer. (1) docs/design.md:960-966 says promoted commands resolve only by core name; f804783 fixed it (venus-gen/rustgen.py:2321-2327). (2) design.md:968-970 says the opaque-journal branch is parked; libkrun already treats the journal as opaque (devices/src/virtio/gpu/virtio_gpu.rs:1862). (3) design.md:497-503 says records are dropped at two destroy sites; 5b2302c made one funnel (src/venus/driver.rs:5122-5165). (4) design.md:577-580 lists advanced blend equations, the copy through guest memory and video as not served; 8ee796d, 9a71c3e and the video work serve them. (5) design.md:724 and the module doc at src/vrend/video/h264_slice.rs:14-15 say field pictures are refused; 33bf854 decodes them, and the field lists are in the same file at 496-580. (6) design.md:1070-1079 says a create over a freed resource is dropped and named at the rebuild; since fd626a9 it is left out of the export, and since c283c69 any drop is returned so the VMM can refuse the restore. harness/README.md:80-88 also says a guest cannot free a resource under a view within one process, which fd626a9's commit message contradicts.

**Scenario.** Someone reads (6) and concludes that a dropped entry is an accepted cost of a snapshot, then ships a change that adds one. The restore is now refused for it. Or someone picks up (1) or (3) from the list and does finished work again.

**Recommendation.** Delete items 1 and 2 and rewrite 3 to 6 to say what is true now. In item 6, state the current rule: a drop refuses the restore, so an export must contain nothing the rebuild cannot run. Correct the h264_slice.rs module doc and the harness README sentence in the same change.

**Verifier.** Each item was checked at the head.
1. venus-gen/rustgen.py (about 2321-2327) falls back through `ty.aliases`, while design.md under 'Owed' still says there is one `get` per command.
2. libkrun virtio_gpu.rs:1862 already treats the journal as opaque, while design.md calls the branch parked.
3. `Driver::forget` (src/venus/driver.rs) is now the one funnel for both destroy paths, while design.md says there are two sites.
4. 8ee796d, 9a71c3e and the video work serve three things design.md lists as not served.
5. h264_slice.rs has a `field_pic` branch in `ref_lists` (566-580), while its module doc at line 14 and design.md:724 say field pictures are refused.
6. 'Consequences to accept' still says the create is dropped and named and that 'the drop stands'. The export now leaves it out, and libkrun refuses a restore on any drop.

The harness README's claim that one process cannot free a resource under a view contradicts fd626a9's commit message. These are document errors with no runtime effect, so low. Item 6 is the one that could mislead a design decision.

**Verifier's recommendation.** As proposed, with three precisions. For item 3, keep the part that is still true: the records are separate maps keyed by host handle, matched per type inside `forget`. For item 5, keep that field-capable streams are still refused on VideoToolbox (src/vrend/video/h264.rs:151). For item 6, also revisit harness/replay/fixtures/vrend-webgl.rebuild and the README text on what earns a pin. The five drops pinned there are sampler-view creates, the kind fd626a9 now leaves out, and that commit did not touch the fixture. Running vrend-replay.sh on vrend-webgl.bin with --rebuild-expect would show whether the pin is stale.

## Ahead

The core of the design is ready for what comes next. The places that need a decision or a fix are the venus journal's retention model, how a poisoned context is announced to the guest, and the snapshot API shape before a new capset joins it.

What holds up, read at 62beee7:
- Context dispatch goes through `Bound` and its witness types (src/renderer.rs:671-718, 1756-1764), so a new context type is a compile error at every match, the journal family included.
- The vrend journal keeps one current command per state slot and stores creates inside the object they made. `state_key` is an exhaustive match, so a new classic command cannot be left out silently (src/vrend/journal.rs:130-240).
- Video codecs and decode targets are in that journal. A rebuilt codec starts gated on a key frame (src/vrend/video/mod.rs:2011-2019, 2090-2097).
- The video `Backend` trait is private, has one implementation per build and is not a test seam (src/vrend/video/mod.rs:984-1011).
- The classic trace recorder costs an inlined empty call unless the `trace` feature is built and armed (src/trace.rs:183-256).
- Reading snapshot contents straight into the blob (4ec5458) is sound: it sizes once, and it truncates the entry when a readback fails (src/vrend/content.rs:75-125).
- Venus transport and driver waits suspend with no lock held.

What does not hold up:
- The venus journal retains whole commands, not the state they leave. It grows without bound for descriptor updates, and it replays creates without their memory binds.
- Poison reaches the guest only on one ring.
- The snapshot API folds 'nothing to save', 'cannot save' and 'renderer dead' into one `None`.

Everything was checked by reading only: virglrs at the head commit, the C reference, the libkrun consumer, and the host and guest Mesa trees for the driver side. Nothing was built or run.

**Not covered.** - No run was made. Open to a run: what KosmicKrisp and Metal do with a replayed copy from an unbound buffer, how large real guests' venus journals get, and the measured cost of the per-command lookups and copies.
- Not reviewed in depth: the codec bitstream builders, the TGSI-to-GLSL translator, vaapi.rs, egl.rs, gbm.rs, dmabuf.rs, the generated venus code, budget.rs, and most of the validation handlers in venus/driver.rs.
- The 64 MiB-class corpora and the sabotage sweep were only searched, not checked entry by entry.
- limina's own native-context extension in the devices crate (`ExtSnapshot`) was seen only at its call sites.
- Guest Mesa was read in limina's guest branch only. Upstream Mesa's `vn_relax` was not available to compare, so claims about stock guests are marked as such.

### A1. A poisoned venus context marks FATAL on one ring only, so the guest can wait about 15 minutes on another

Reviewer: mismatch, high. Verifier: **confirmed**, mismatch, medium.

**Evidence.** virglrs: the FATAL status bit is set in three places, each on a single ring: src/venus/ring_thread.rs:349-353 (`RingWaiter::die`, the waited-for ring), :735-738 (`Verdict::Poisoned`, the ring whose batch was refused) and :782-784 (`die`). Search: grep for STATUS_FATAL / set_bits / set_status_bits over src; the control is that it also finds the IDLE and ALIVE stamps. `poison` and `run_streams` in src/venus/context.rs:1865-1871 and 1793-1857 set only the shared flag. The ring loop never reads that flag: an idle ring reaches `park_if_quiet` (ring_thread.rs:654-662, 812-826) without looking. A doorbell cannot wake it afterwards, because `vkNotifyRingMESA` arrives on the context's stream, which returns `Poisoned` before dispatch (context.rs:814-816). The monitor keeps stamping ALIVE whatever the poison says (src/venus/monitor.rs:187-194).

Guest driver: src/virtio/vulkan/vn_common.c:267-277 (`vn_relax`) reads FATAL from the instance ring only, and gives up otherwise only at abort_order, documented there as 895 s (lines 192-223). vn_ring.c:204-212 also checks the ring being waited on, but not the other rings. The C has the same shape (vkr_ring.c:796-798).

**Scenario.** A guest process uses a per-thread ring beside its instance ring, and the instance ring is parked. A command on the context's stream or on the per-thread ring is refused, so the context is poisoned. The main thread then submits on the instance ring: it reads IDLE and not FATAL, and rings a doorbell that the poisoned context drops. ALIVE keeps being stamped, so neither the watchdog nor the FATAL path fires. The window stays frozen until the 895 s abort, instead of getting VK_ERROR_DEVICE_LOST at once. A fence or semaphore wait has the same hole after a per-thread ring dies.

**Recommendation.** Give the poison one owner: a shared value that holds the flag, the `WaitRing` and a `Weak<RingControl>` for every ring of the context (the monitor's registry already has this shape). Its single `poison(why)` sets the flag, stamps FATAL on every ring and wakes parked rings and waiters. Replace the bare `Arc<AtomicBool>` with it, so no call site can set the flag alone. A ring created on a poisoned context should be stamped too. This is also the prerequisite for any re-arming after a fatal error, which then has one place to clear. Test: two rings with one parked, poison through the context's stream and through the other ring, and require FATAL on both.

**Verifier.** Read at 62beee7. FATAL is written only at src/venus/ring_thread.rs:349-353, :735-738 and :782-784, each time on one ring's control. Handler and stream refusals only store the shared flag (src/venus/context.rs, `poison` and `run_streams`). `run` never reads the flag itself, so a ring in `park_if_quiet` (:812-826) learns nothing. A later vkNotifyRingMESA arrives on the context's stream, where `submit_on` returns Poisoned before dispatch (context.rs:814-816). The monitor keeps stamping ALIVE (monitor.rs, `run`).

Guest side: vn_ring_submit_internal reads IDLE and not FATAL, queues the work and rings the dropped doorbell (vn_ring.c:485-514). vn_relax then gives up only on the instance ring's FATAL, an expired ALIVE, or the abort order (895 s). I found no test, document or recorded exception covering this. design.md:445-449 says the fatal bit is what tells a guest a ring is not advancing, so the design's own premise fails here.

Severity lowered from high for three reasons. The context is already dead, so this is about how the loss is announced. An instance ring that is refused, or still awake, stamps itself on its next batch, which is the common case. Guest Mesa takes the per-thread ring in one place only, pipeline creation (vn_pipeline.c:465). What is left is a poison through the context's stream or a pipeline ring while the instance ring is parked. The C has the same shape (vkr_ring.c:796-798, vkr_context.c:668), so the mismatch is with the guest driver, not with the C.

**Verifier's recommendation.** The proposed single owner of the poison is right. It must also wake a ring asleep in `wait_virtqueue_seqno` (ring_thread.rs), not only a parked one. The seqno that ring waits for comes on the context's stream, which a poisoned context drops, and the ring is then neither IDLE nor FATAL. Add that case to the test.

### A2. The venus journal keeps every descriptor update for the life of its set, so host memory and snapshots grow without bound

Reviewer: bug, high. Verifier: **confirmed**, bug, high.

**Evidence.** `vkUpdateDescriptorSets` and `vkUpdateDescriptorSetWithTemplate` are filed as mutations of the set (src/venus/context.rs:1767-1779, 1628-1653). `Journal::mutated` appends a new entry each time (src/venus/journal.rs:340-348), and an entry is kept while any set it names lives (journal.rs:567). Nothing supersedes an earlier write to the same binding: latest-wins exists only for ring state (`ring_latest`). `compact` keeps exactly what an export would (journal.rs:404-440), so it cannot drop these, and `kept` rises with them, which postpones the next pass (`due`, :399-402). `keep_set` then rebuilds maps over the whole journal under the context lock. Each stale update also drags in the creates of every buffer, view and sampler it named (:586-617).

The recorder is not gated on snapshots being wanted (context.rs:1504-1506), and the budget does not charge it. The classic journal states the opposite rule: a desktop left alone for a day must not have a larger journal than one just seated (src/vrend/journal.rs:243-246). No test or sabotage entry covers repeated updates: grep of harness/sabotage/sweep.py for 'descriptor' finds only validation, pool and template entries. The C keeps these the same way, but ends an entry when any object it names dies (vkr_journal.c:467, 841-847).

**Scenario.** A guest renderer that recycles its descriptor sets and rewrites them each frame, instead of resetting the pool, sends 200 updates of about 200 bytes at 60 fps. That is about 2.4 MB/s of wire kept, near 8 GB an hour, plus per-entry vectors. The worker grows until the host is short of memory, compaction stalls the ring for longer each time, and a suspend writes and replays millions of dead updates.

**Recommendation.** Retain descriptor contents as state, not as commands: per live set, the last write for each (binding, array element), re-encoded at export. This is what vrend already does for sampler units and shader slots (`rebuild`). It fixes the growth, and it also stops a stale descriptor from resurrecting destroyed views (see the next finding). As a stopgap, count journal bytes per context and log when they pass a limit. RED test: update one binding 100,000 times and require the journal's length to stay constant. A run of a set-recycling guest with the journal's byte size logged would show the real rate.

**Verifier.** Both update commands are classified as mutations of the DESCRIPTOR_SET (context.rs, `mutates`) and reach `Journal::mutated`, which always pushes a new entry (journal.rs:340-348). `keep_set` keeps a Mutated entry while any set it wrote lives (:567). `compact` keeps exactly that set and then stores it as `kept` (:404-440), so the `due` baseline rises with the dead updates. Latest-wins exists only in `ring_state`. The closure (:586-617) also keeps the creates of every object a stale update named. `collect_journal` runs after a batch with the context borrowed mutably (context.rs, `submit_on`), so each pass is a stall that grows with the journal.

The recorder is ungated by its own comment (`record`). vn_UpdateDescriptorSets sends each update on the ring (vn_descriptor_set.c:905), so a set that lives long and is rewritten does grow the journal. The stated rule in src/vrend/journal.rs (`Census`) is that the size is bounded by the live world, not by running time. No journal test covers repeated updates, and I found no recorded exception.

A guest that resets its pools is unaffected, because the sets' keys die. The 8 GB an hour figure is an estimate. The rate for a real workload needs a run of a set-recycling or update-after-bind guest with the journal's bytes logged, but the unbounded growth does not depend on it.

**Verifier's recommendation.** Keep descriptor contents as state per live set, as proposed. Two details must be settled first. A descriptor copy has to be resolved into the source's contents when it is recorded, because the source may be rewritten or freed later. A write whose count runs over into following bindings has to be split by the set's layout, or an old write to the later binding will survive.

### A3. Replay recreates a destroyed image or buffer without its memory bind, then uses it

Reviewer: mismatch, medium. Verifier: **partly**, mismatch, medium.

**Evidence.** The export closure follows references to creates only: `creator` is filled from `About::Created` (src/venus/journal.rs:544-556) and the walk adds only those (:586-617). A `vkBindImageMemory` or `vkBindBufferMemory` is `About::Mutated` and is kept only while its target lives (:567). So when a kept entry drags in the create of a destroyed image, that image's bind is left out. No test covers it: `a_recording_drags_in_what_it_bound_after_the_guest_dropped_it` (:976) uses a pipeline, and the bind tests (:995, :1022) keep a live target.

The C differs: a pinned key defers the prune of everything filed under it, the bind included (vkr_journal.c:826-829, with pins taken for a create's arguments at :764-810).

A driver need not check for an object that was never bound.

**Scenario.** A guest uploads through a staging buffer, waits, destroys the buffer and leaves the command buffer in its pool until the next begin. The VM is suspended. On restore the journal creates the buffer, never binds it, and replays `vkCmdCopyBuffer` from it. The same happens with a live framebuffer or a stale descriptor naming a destroyed view of a destroyed image. The best case is a silent null object; the worst is a null dereference in the driver that takes the worker down during the resume.

**Recommendation.** Settle it per kind. A recording that names a destroyed buffer, image, view or pipeline is invalid in Vulkan and can never be submitted again, so drop that recording, as is already done for a primary whose secondary changed. For live objects whose create names a dead image, make the closure bring the image's bind (and its allocation) with its create. Keeping descriptors as state removes the third source. Settle the severity with a run: a replay corpus that destroys a staging buffer after its copy, rebuilt on KosmicKrisp.

**Verifier.** The missing bind is confirmed by reading. `creator` is filled only from About::Created (journal.rs:544-556), the walk adds only creators (:586-617), and a bind is kept only while its target lives (:567). A destroyed buffer or image dragged in by a recording, a live create or a stale descriptor update is therefore replayed without its bind. The tests at :976, :995 and :1022 do not cover it, and I found no recorded exception.

Two parts are overstated.
(1) The C comparison holds only for a create's arguments. vkr_journal_pin_refs_locked pins for CREATE entries, and a RECORDING is keyed by its command buffer alone and pins nothing (vkr_journal.c, post-dispatch switch). The staging-buffer scenario is therefore not a difference from a C that gets it right.
(2) Whether a driver crashes on it was shown only for a narrow path, by reading.

The run that settles the severity: on KosmicKrisp, rebuild a replay corpus that destroys a staging buffer after its copy, and one with a live framebuffer over a destroyed view and image.

**Verifier's recommendation.** Bring the bind and its allocation along with the create of any dead buffer or image in the closure. That one rule covers live objects, recordings and descriptors, and it is safe for all of them. Dropping recordings that name dead objects is a riskier second step. It has to exempt objects that may legally be destroyed after recording, such as pipeline layouts, and it reverses what the test at journal.rs:976 pins.

### A4. `journal_export` answers `None` for four different things, so a snapshot can be written without the GPU state it needs

Reviewer: design-change, medium. Verifier: **partly**, design-change, low.

**Evidence.** `Renderer::journal_export` returns `Option<Vec<u8>>` (src/renderer.rs:1801-1812). `None` means an unknown context, a venus context with nothing retained (src/venus/journal.rs:641-645), a native context ('its state is the kernel's') or an unserved capset. vrend treats the empty case the other way, because `None` 'is what the VMM reads as this context is not mine to rebuild' (src/vrend/vrend.rs:664-667). rutabaga adds a fifth meaning: a renderer that has panicked (`.ok().flatten()`, libkrun src/rutabaga_gfx/src/virgl_renderer.rs, `limina_journal_export`). The VMM logs all of them at debug and goes on (libkrun src/devices/src/virtio/gpu/virtio_gpu.rs:1711-1724). A poisoned context exports with nothing to say that it is poisoned.

The pieces of one context's state are also spread out: `journal_*`, `vrend_content_*`, `venus_memory_*`, `venus_sync_*`, each mirrored twice in rutabaga_core.rs (lines 93-151 and 741-841). The VMM decides which apply by comparing the capset number with 4 (virtio_gpu.rs:1710, 1725). The content restore's `Account`, which exists 'because the caller has to be able to act on it' (src/vrend/content.rs:27-33), is reduced to a bool.

**Scenario.** virglrs has panicked earlier in the session, and rutabaga refuses every call from then on. The user suspends the VM. Every context's export is `None`, the snapshot is written as a success, and the resume rebuilds contexts with nothing in them. The same silence is waiting for the next capset or a native context on a snapshotting VMM: the new author has to find the VMM's `is_venus` branch, about four trait methods in two layers, and the payload format, and nothing fails to compile if one is missed.

**Recommendation.** Owner's decision: one call per context, for example `context_snapshot(ctx) -> Result<ContextSnapshot, NotSnapshottable>`, where the error names why (native, unserved, poisoned) and empty is a valid value. Let the snapshot carry its own parts (journal, contents, sync) as one opaque, tagged blob, and let restore return one account of what was lost. The VMM would then fail or warn on a refusal before the VM stops, and it would no longer need to know which capset has which parts. Before that, have rutabaga distinguish the dead renderer from 'nothing retained', which is a small fix.

**Verifier.** The API claims hold. `journal_export` answers None for an unknown context, an absent renderer, an empty venus journal, and a native or unserved context (src/renderer.rs, `journal_export`; venus/journal.rs:641-645). vrend deliberately exports an empty journal instead (vrend.rs:660-667). rutabaga folds a dead renderer into the same None with `.ok().flatten()`. The VMM logs it at debug and continues, choosing the parts by capset number 4 (virtio_gpu.rs, `snapshot_gpu_payload`). The classic content `Account` is discarded in both directions in rutabaga's virgl_renderer.rs.

The scenario is weaker than stated. A renderer that panicked has already been reported at error level as dead for the rest of the VM's life (virgl_renderer.rs, `contain`), and its GPU state was lost then, not by the snapshot. Unreadable mapped blobs are also warned about at snapshot time. The resume is not silent either: with no journal replayed, a venus context's CREATE_BLOB has no allocation to export, so it is logged as an error and counted in `op_failed` (`restore_gpu_payload`). What is really lost is an early, named reason at suspend. The cost for the next capset is real but is a design question.

**Verifier's recommendation.** Do the small fix now: have rutabaga and the VMM tell a dead renderer from 'nothing retained', and warn or refuse at suspend. Leave the single tagged per-context snapshot to the owner, to be decided when a third snapshotting context type is planned.

### A5. The native-context layer is not yet split where the second backend needs it, and its waits hold the whole renderer

Reviewer: design-change, medium. Verifier: **partly**, design-change, low.

**Evidence.** docs/native-context.md says the shared layer owns objects and blobs, and names `drm-i915` as next. But the shared `Buffer::host_mapping` calls `gem.amdgpu_mmap` (src/drm/mod.rs:215-230), whose ioctl is DRM_COMMAND_BASE + 0x01 (src/drm/sys.rs:119, 443-449). On i915 that number is DRM_I915_FLUSH (C tree src/drm/drm-uapi/i915_drm.h:429). The pending and bound tables, the one-copy-per-file import rule, blob size checks and dma-buf import live in the amdgpu backend although nothing in them is amdgpu's (src/drm/amdgpu/device.rs:772-869). Buffers are described by amdgpu's write-combining rule (:336-338).

Waits: a venus wait suspends the batch, but a native one blocks in the handler for up to a second per submission with the renderer lock held (src/drm/context.rs:80-113, amdgpu/device.rs:669-708), and `resume_cmd` refuses a native context (src/renderer.rs:1697). The document lists this wait under Open. msm has a wait command of the same kind (C tree src/drm/msm/msm_renderer.c:963-990).

**Scenario.** Someone adds the i915 backend. They copy about 100 lines of import and bind rules, including the rule that a GEM handle closes once, and the two copies can drift. The first `resource_map` of an i915 buffer sends the wrong ioctl through shared code. Separately, a guest thread that polls a fence with one-second timeouts holds up every other context's submissions and page flips on that VM.

**Recommendation.** Do this before the second backend, while there is one caller. Move `pending`, `bound`, `attach`, `forget`, `get_blob` and the import rule into the shared context, leaving a backend its commands, how a buffer is made, and how it is mapped. Make the mmap offset a property the backend gives the `Object`. Then let `Backend::dispatch` return a wait, so a native submission suspends through the same `Submitted::Waiting` and `resume_cmd` route that venus uses. That needs `Wait::Driver` and `Answered` to be owned by the renderer module instead of venus.

**Verifier.** The split is as described. The shared `Buffer::host_mapping` calls `gem.amdgpu_mmap` (src/drm/mod.rs:215-230), whose ioctl is COMMAND_BASE + 0x01 (src/drm/sys.rs), which is DRM_I915_FLUSH on i915 (i915_drm.h:429). `get_blob`, `attach`, `forget` and the import rule sit in amdgpu/device.rs:772-869, although docs/native-context.md gives objects and blobs to the shared layer and names drm-i915 as next.

The wait half is already recorded. native-context.md lists it under Open with the same remedy (suspend as venus does), and explains the one-second bound in the backend section and at `Waits::BOUND`. It is a known item, not a new finding.

The msm support for it is wrong. msm_ccmd_wait_fence passes the current time as its timeout, with the comment 'to avoid blocking' (msm_renderer.c:963-990), so it is a poll and does not need a suspending wait.

Severity is low: there is one backend, it is Linux-only, and the document says limina does not use it. Nothing is wrong today.

**Verifier's recommendation.** When the i915 backend starts, first move `pending`, `bound`, `get_blob`, `attach`, `forget` and the import rule into the shared context, and make mapping something the backend supplies. Keep the suspending wait as the separate item already under Open, justified by amdgpu alone.

### A6. Three embedder callbacks are process-wide statics beside a renderer that is otherwise an owned root

Reviewer: design-change, low. Verifier: **confirmed**, design-change, low.

**Evidence.** src/venus/present_copy.rs:233-244 (`COPIER`, `set_copier`), src/vrend/video/mod.rs:66-81 (`DECODE_OBSERVER`, `set_decode_observer`) and src/metal.rs:1243 (`PUBLISHER`, `set_publisher`). The first two were added in this range (2efa024, 43f9d1e). CLAUDE.md says 'No global mutable state', and that state is reached through an owned root in 'one place, not a habit'. docs/design.md records only the surface registry as process-global (line 107-109); a grep of docs, REVIEW.md and harness/README.md for set_publisher, copier and observer finds no exception for these. The fence sink, which is the same kind of callback, is passed to `Renderer::new` (src/renderer.rs:827-836). limina installs the three from three different modules: limina-vmm src/video_state.rs:173, src/surface_publisher.rs:52, src/scanout_copier.rs:172.

**Scenario.** The next export path or event copies the newest example and adds a fourth static. Order then matters in ways no type shows: the decode observer is read when a codec is created and the publisher when a surface is minted, while the copier is read at each present. A late install silently does nothing for objects that already exist. Two renderers in one process, or parallel tests, share the callbacks.

**Recommendation.** Take the copier, the observer and the publisher as one `Embedder` value of optional callbacks given to `Renderer::new` with the fence sink, and hand each to the part that uses it. If the publisher has to stay process-wide because `metal::republish` works after its renderer is gone, record that one as an exception with its reason. rutabaga's `init` would carry the value through.

**Verifier.** The three statics are at src/venus/present_copy.rs:233, src/vrend/video/mod.rs:66 and src/metal.rs:1243. 2efa024 and 43f9d1e are in the range; the publisher (044bc8d) is older. CLAUDE.md says 'No global mutable state', with state reached through an owned root. design.md:107-109 records only the surface registry as process-global, and a grep for set_publisher in docs, REVIEW.md and harness/README.md finds nothing. The fence sink goes through `Renderer::new`. limina installs the three from three modules (video_state.rs:173, surface_publisher.rs:52, scanout_copier.rs:172).

The timing differences are real but documented at each setter: a codec keeps the observer it was created under, and a surface keeps its publisher. No present fault follows, so this is the owner's choice.

**Verifier's recommendation.** One `Embedder` value given to `Renderer::new` works for all three, and the publisher needs no exception. `metal::republish` does not read PUBLISHER; it uses the publisher stored in the surface's PUBLISHED entry (metal.rs:1276-1290). Only that registry has to stay process-wide, and design.md already records it.

### A7. The venus ring path copies each recorded command twice and walks ten tree levels' worth of lookups per draw

Reviewer: cleanup, low. Verifier: **confirmed**, cleanup, low.

**Evidence.** Copies: `record` calls `strip_reply_flag`, which allocates a full copy of the command (src/venus/context.rs:1530-1534, 1679-1686), before deciding whether the command is kept at all. The journal then copies it again with `wire.to_vec()` (src/venus/journal.rs:317 and `push`). Skipped commands such as queue submits pay the first copy for nothing.

Lookups: a draw calls `drawer` (src/venus/driver.rs:6421-6438), which now does `pools.bound` (three BTreeMap lookups), `pipelines` (one), `pools.topology` (the same three again) and `recorder` (two in `device_of`, one in `devices`), so ten in all (driver.rs:857-862, 934-943). At fc066e9 it was six. All the tables added in this range are BTreeMaps (driver.rs:1301-1326). src/lib.rs:36-46 records that BTreeMap work was 23.9% of classic command time and why hashed maps are used for tables on the command path.

**Scenario.** A Vulkan game records tens of thousands of draws and binds a frame. Each one allocates and copies twice in the journal, and finds the same command-buffer record three times, on the ring thread with the context lock held. How much time this takes was not measured; `VIRGLRS_SUBMIT_STATS` on the vkmark or vkd3d corpus, before and after, would settle it.

**Recommendation.** Let the journal take the wire by value, and strip the reply flag only once the command is known to be kept. Resolve the command buffer's `Child` once per command and pass that reference to the pipeline, topology and device checks. Then measure, and only if it still shows, change the per-command tables to `crate::Map` where their order is not observed.

**Verifier.** Copies: `record` calls `strip_reply_flag`, which does `wire.to_vec()`, before the class of the command is known, so commands that end in `skip` pay for a copy that is thrown away. Only vkExecuteCommandStreamsMESA returns earlier. Kept commands are copied again in `recorded`, `push` or `ring_latest` (journal.rs).

Lookups: for a graphics draw, `drawer` (driver.rs:6421-6438) does `bound` (3), `pipelines` (1), `topology` (3) and `recorder` (2 + 1), ten BTreeMap lookups. At fc066e9 it was six. Dispatches and traces skip `topology`, so they do seven. The title's 'ten tree levels' should read ten map lookups.

The cost is not measured. The 23.9% in src/lib.rs is for classic GL commands, not venus. VIRGLRS_SUBMIT_STATS exists and covers venus (src/venus/tally.rs), so a run of vkmark or a vkd3d workload with it, before and after, would settle whether it matters.

### A8. The 'Owed' list and the crate's own status text describe work that is done, and omit what is really owed

Reviewer: cleanup, low. Verifier: **confirmed**, cleanup, low.

**Evidence.** docs/design.md:955-970 lists two items that are finished. The first says a promoted command resolves only by its core name; f804783 added the alias fallback (venus-gen/rustgen.py:2317-2327). The second says the opaque-journal branch is parked; a80416a2 is an ancestor of libkrun's head, and `limina_journal_restore` and `limina_journal_replay_upto` are in use there (virtio_gpu.rs:1892, 1955).

src/lib.rs:10-13 says both renderers are 'not' real and return -ENOTSUP. `unsupported_renderers` says vrend 'does not exist at all' and prints 'vrend serves resources and transfers' at every C ABI start (src/renderer.rs:2797-2812, src/ffi.rs:474-479).

Missing from the list: the native fence wait and per-context native budget (recorded only in docs/native-context.md under Open), and what a guest is owed after a fatal ring error. A grep of docs and harness/README.md for 'fatal' and 're-arm' finds no entry for the last.

**Scenario.** The next planner starts from the Owed list, as REVIEW.md tells a reviewer to, and schedules two finished items while missing the open ones. Someone reading a QEMU log is told that vrend serves only resources and transfers, and looks for a fault in the wrong place.

**Recommendation.** Delete the two finished items. Add the open ones: poison announcement and re-arming, native waits, journal retention, and what a new capset owes the snapshot. Rewrite the crate header to say what is served. Replace `unsupported_renderers` with a line built from what was actually brought up, or drop it.

**Verifier.** Both Owed items are finished. f804783 is an ancestor of the head, and `render_proc_table` now falls back through `ty.aliases` (venus-gen/rustgen.py), which is the fix the item asks for. a80416a2 ('gpu: hold the renderer's journal opaque') is an ancestor of the libkrun head, and `limina_journal_restore` and `limina_journal_replay_upto` are called at virtio_gpu.rs:1955 and :1892.

The stale text is there too. src/lib.rs:10-13 lists both renderers as not real. The doc comment of `unsupported_renderers` says vrend 'does not exist at all', and its string is printed at every C ABI init (src/ffi.rs).

The omissions hold: a grep for 're-arm' and 'rearm' in docs, harness/README.md and REVIEW.md finds nothing, and native waits and the per-context budget are recorded only under Open in docs/native-context.md. That is a legitimate home for them, so a pointer from the Owed list is enough.

**Verifier's recommendation.** Delete the two finished items, correct src/lib.rs and drop or rewrite `unsupported_renderers`. In the Owed list, point to native-context.md's Open section instead of copying it, so each item has one owner. Add the poison announcement and journal retention only if they are not fixed first.

## Tenets

Held against CLAUDE.md, REVIEW.md, docs/design.md, harness/README.md and limina's disciplines, all read at 62beee7. This was reading only; nothing was run.

**What holds up**
- **Unsafe is contained.** `#![deny(unsafe_code)]` in src/lib.rs lets the compiler enforce the module list. A script over the 14 modules allowed unsafe found no production unsafe block without a SAFETY comment within about ten lines. The other `allow`s are in test modules. venus/proto.rs is allowed but not on CLAUDE.md's list; it has no unsafe block in production code of its own. vaapi.rs contains none.
- **Trust boundary.** I listed all 713 assert/expect/unreachable/panic lines outside test modules and followed the ones that looked reachable from a guest: the video backends, amdgpu CS parsing, the response region, imports and codec creation. They are guarded, except for thread creation (finding 1).
- **Native contexts keep the spirit.** Handles are owned, requests are copied once, the response region is one value, and there is one map from resource to weak buffer.
- **Recorded exceptions.** I checked most of the ten against code (vertex-buffer count, sRGB features, dispatch reselect, blitter parameter restore, planar blob refusal) and found none false. sampled.score still pins the two double-draw pairs.

**What does not hold up**
- A guest can abort the worker by exhausting threads.
- The sabotage sweep exits before testing anything at this head, and large new areas have no entry in it.
- The exceptions list is far from complete, although REVIEW.md treats an unlisted difference as a mismatch.
- Several design and harness passages contradict the code. One pinned rebuild fixture looks stale since fd626a9.

**Not covered.** **Not run:** cargo test, the sabotage sweep, the replays and the Linux tests.
- Whether vrend-webgl.rebuild really fails needs the replay named in finding 4.
- The exact thread count at which spawning fails was not measured. `kern.num_taskthreads` reads 8192 on this host.

**Not read in full:**
- venus/driver.rs, including the 13k lines of validation added in the range. I sampled its panics and unsafe comments, not the correctness of each Vulkan rule.
- vrend/context.rs, the AV1/H.264/HEVC parsers, linux-port.md, and most of harness/README.md outside the classic fixtures and 'What the harness owes'.
- libkrun's side, beyond a search for its use of the crate.

The search for unrecorded differences from the C used comments and commit messages, so differences nobody commented on are not found. I checked that each sabotage target still matches, not that each witness fails.

### T1. A guest can abort the worker by creating rings, contexts or video codecs until a thread will not start

Reviewer: bug, high. Verifier: **confirmed**, bug, high.

**Evidence.** src/venus/ring_thread.rs:620-623 spawns a ring's thread with `.expect("the host can start a ring thread")`. vkCreateRingMESA (src/venus/context.rs:3763-3832) refuses only a duplicate id, a bad layout or non-zero control words. `Ring::create` (src/venus/ring.rs, `create`) does not refuse several rings in one resource, and nothing counts rings. src/vrend/video/mod.rs:1158-1161 does the same with `.expect("spawning a codec's decode thread")`, one thread per codec that decodes; `create_codec` (mod.rs:1959-2020) has no limit. The same `expect` is at src/venus/monitor.rs:102-105 (one per context) and src/venus/driver.rs:1738-1741 (one per bound ring). The crate builds with panic=abort. The C survives this: vkr_ring.c:811-813 sets `started = false` when `thrd_create` fails. The new native-context code is fallible: src/drm/timeline.rs:60-64 returns io::Result. A search of src for constants named MAX_*, *_CAP and *LIMIT* found no ring, codec or thread limit (control: it does find MAX_CHUNKS, MAX_INFO and MAX_SLOTS).

**Scenario.** A guest process that can open the render node creates one zeroed shm blob and sends vkCreateRingMESA thousands of times with different ids and offsets in it. Each batch promotes its rings to threads. At the per-process thread limit (8192 on this host) `spawn` returns EAGAIN, the `expect` fires, and the whole VM dies. CLAUDE.md forbids exactly this: 'One guest must not be able to take down the process.'

**Recommendation.** Make `ring_thread::spawn`, `Monitor::start`, `RingQueues::bind` and the decoder's first `send` return a Result, and poison the context that asked. Also bound rings per context and live codecs per context at the create, so one context cannot starve the others. Give each bound a test with a planted spawn failure and a sabotage entry.

**Verifier.** Read the whole path. src/venus/context.rs:3763-3832 refuses a ring made inside a ring, a duplicate id, a bad resource or layout, non-zero control words and a zero monitor period; it counts nothing. Ring::create (src/venus/ring.rs:422-452) and LayoutError (ring.rs:48-64) check one ring's own regions, never overlap or number across rings, so many small rings fit in one zeroed blob. Vkr::promote then calls ring_thread::spawn for every idle ring (src/venus/vkr.rs:439-453), which ends in `.expect("the host can start a ring thread")` (src/venus/ring_thread.rs:623). Cargo.toml:15 and :34 set panic=abort. This host reports kern.num_taskthreads 8192. A search of src and docs for thread limit, 'too many rings/threads/codecs' and MAX_*RING|CODEC|THREAD found only MAX_RINGS_PER_IP (drm/amdgpu/device.rs:33) and HEVC DPB fields, so the search works and no such limit exists. The same expect is at src/venus/monitor.rs:105, src/venus/driver.rs:1741 and src/vrend/video/mod.rs:1161; create_codec (mod.rs:1959-2020) has no count limit. The C tolerates a failed ring thread (vkr_ring.c:811-813) and a failed monitor thread (vkr_context.c:956-967). No document records an exception. The effect is limited to the guest's own VM, which is what CLAUDE.md forbids. The mechanism is settled by reading; only the exact count at which spawn fails would need a run.

**Verifier's recommendation.** As proposed, and include two sites the finding omits: the per-context present thread (src/venus/driver.rs:1920-1923), which a guest can also reach, and the classic fence waiter (src/vrend/waiter.rs:255-258) if it can be started after guest contexts exist. The per-context bounds matter most: without them a fallible spawn still lets one context use up the threads that other parts of the process need.

### T2. The sabotage sweep refuses to run at this head: one target no longer exists, and another edits the wrong function

Reviewer: bug, medium. Verifier: **confirmed**, bug, medium.

**Evidence.** harness/sabotage/sweep.py:1302-1306 looks for `self.replay.get_or_insert_with(Replay::default);` in src/venus/context.rs. That line became `get_or_insert_with(|| Replay { ghosted_at_begin, .. })` in c283c69 (now src/venus/context.rs:592-595), so the target matches zero times. `main()` in sweep.py checks every entry in SABOTAGES, not only the chosen ones, and exits with 'sabotage targets no longer in the tree'. I parsed all 748 entries and counted matches. This is the only one with none.

A second entry (sweep.py:2488-2492, 'an export of a handle naming nothing') matches three times in src/renderer.rs. The sweep replaces only the first match, which is now `resource_surface_port` (renderer.rs:2206), a macOS-only function. The witness `an_export_of_nothing_is_not_an_export_refused` (renderer.rs:4529) calls only `resource_export` (renderer.rs:2262).

**Scenario.** Anyone running `sweep.py`, even with a pattern for an unrelated entry, gets an exit before the baseline build. From c283c69 to the head is 36 commits, and no invariant can have been swept on any of them without a local edit. Once the first entry is fixed, the export entry reports SURVIVED, or on Linux edits code that is compiled out, while the guard it names is intact.

**Recommendation.** Retarget both entries. Make the up-front check require exactly one match rather than at least one, so an ambiguous target fails as loudly as a missing one. Expose that check as a `--check` mode that builds nothing, and call it from the pre-commit hook or a unit test.

**Verifier.** I parsed SABOTAGES with ast at the head: 748 entries, and only two do not match exactly once. The entry at harness/sabotage/sweep.py:1301-1307 matches 0 times, because src/venus/context.rs:592-595 now reads `get_or_insert_with(|| Replay { ghosted_at_begin, .. })`. The entry at sweep.py:2487-2493 matches 3 times in src/renderer.rs (2206, 2262, 2469). main() builds `stale` from every entry in SABOTAGES, not from `chosen`, and exits before the baseline build (sweep.py:6170-6175), so a pattern does not avoid it. c283c69 (2026-10-12) is later than the last sweep.py change (f683c82, 2026-10-09), and 36 commits follow it. The replacement edits only the first match (sweep.py:6204), which is resource_surface_port, under cfg(target_os = "macos") (renderer.rs:2201-2206), added by 3723439 on 2026-10-12. The witness (renderer.rs:4529) calls only resource_export and with_resource_dmabuf, so that entry would survive. It is a broken test instrument that fails loudly, not a fault in the product, so medium is right.

### T3. The range's largest new areas, and its latest fixes, have no sabotage entry

Reviewer: mismatch, medium. Verifier: **confirmed**, mismatch, medium.

**Evidence.** disciplines.md says 'An invariant gets a sabotage entry', and harness/README.md says 'Add an entry with each witness rather than after'. Grouping the 748 entries by target file gives none for src/drm/**, src/vrend/video/h264_slice.rs, src/vrend/video/h265_slice.rs, src/vrend/video/vaapi.rs or src/gbm.rs (control: the same grouping gives 384 for src/venus/driver.rs and 9 for src/vrend/video/mod.rs). src/drm has tests in eight files. Its framing, region and context parts build on every host (src/drm/mod.rs:10-12), so the macOS sweep could hold them.

sweep.py was last changed by f683c82 on 2026-10-09. These later fixes added guards without an entry: fd626a9 (`Objects::rebuilt`, src/vrend/context.rs:900), b9d75f1 (`texel_swizzle`, src/vrend/shader/glsl/tex.rs:506,788) and 49ddd13 (`Fault::Reset`, src/vrend/context.rs:1805). For the last, the only test checks that the EGL attribute was accepted (src/vrend/egl.rs:1972). `Fault::Reset` appears nowhere else in context.rs or vrend.rs, so no test shows that a reported reset poisons the context.

**Scenario.** A refactor of src/drm/region.rs loosens `holds`, or a change to submit handling drops the reset check after a batch. For the reset check the unit tests stay green, and a guest shader that hangs the GPU is served again and hangs it for every application on the host.

**Recommendation.** Add entries first for the native-context trust boundary: region bounds, request length, chunk checks, the one-second wait bound and the pstate refusal. Then cover the slice parsers' refusals and the three fixes above. Add a test that plants a reset status and expects the context to be poisoned. Say in sweep.py which entries need a Linux host.

**Verifier.** Grouping all 748 entries by target file gives none under src/drm, and none for h264_slice.rs, h265_slice.rs, vaapi.rs or gbm.rs (control: 384 for src/venus/driver.rs, 9 for src/vrend/video/mod.rs). Eight files under src/drm have tests, and src/drm/mod.rs:10-12 says the wire, capset and framing tests run on every host. The rule is in disciplines.md:27, and REVIEW.md:22 lists 'a guard without a sabotage entry' as something to look for. Fault::Reset appears only at src/vrend/context.rs:482 (Display) and 1805 (raise), plus two comments in egl.rs; reset_status is called only at context.rs:1803. The egl.rs:1956 test checks only the reset notification strategy, so deleting context.rs:1801-1806 leaves the unit tests green. 49ddd13 verified the poisoning only by hand with piglit in a guest. One qualification: fd626a9 and b9d75f1 each came with a unit test seen to fail without the change, so for those two only the entry is missing. The untested reset check is the substantive gap. b9d75f1 is also a translation fix rather than a guard.

**Verifier's recommendation.** Do the reset check first: make the reset status injectable in the test rig, assert that the context is poisoned, and add its entry. Then the portable drm guards (region, proto, context), then the slice-parser refusals. The pstate refusal (src/drm/amdgpu/device.rs:658) and other device.rs guards are Linux-only, so sweep.py needs a per-entry host marker before they are added. Otherwise they report SURVIVED on macOS.

### T4. The journal export now leaves out objects over freed resources, but design.md and the webgl rebuild pin still describe them as dropped

Reviewer: mismatch, medium. Verifier: **confirmed**, mismatch, medium.

**Evidence.** fd626a9 filters the export: src/vrend/context.rs:894-905 (`Objects::rebuilt`), with liveness taken from the resource table in src/vrend/vrend.rs:675-681. docs/design.md:1070-1079 still says the rebuild 'cannot replay a create over a resource that is gone, so the entry is dropped and named ... the drop stands and the harness pins which drops a corpus makes'. harness/replay/fixtures/vrend-webgl.rebuild pins 'ctx 2: 129 in, 124 out' and five dropped creates. harness/README.md says those five are sampler views that ctx 2 holds over buffers ctx 9 destroyed, which is exactly what the export now omits. The fixture was last changed by 6e4642e on 2026-10-06, before fd626a9 (2026-11-20), whose message mentions no replay.

**Scenario.** The documented gate, `./vrend-replay.sh ../vm/captures/vrend-webgl.bin --renderer rs --ctx 2,9 --rebuild-expect fixtures/vrend-webgl.rebuild`, should now report 124 in and 124 out with no drops, and fail against its pin. A reader of design.md is also told the KDE restore failure is an accepted cost, when it has been fixed.

**Recommendation.** Run that replay. If it reports no drops, re-pin the fixture and rewrite the 'Consequences to accept' entry to say the export asks the resource table and omits such creates. Correct the harness passages that call webgl the corpus whose rebuild loses entries.

**Verifier.** The document half is settled by reading. docs/design.md:1066-1079 says the rebuild cannot replay such a create, 'so the entry is dropped and named' and 'the drop stands'. At the head, Objects::rebuilt (src/vrend/context.rs:900-905) leaves the create out of the export, with liveness taken from the reconciled resource table (src/vrend/vrend.rs:675-681). harness/README.md:460 and 472-474 describe the five webgl drops as sampler views over buffers that ctx 9 destroyed, which is exactly the omitted class. The fixture still pins '129 in, 124 out' and five drops; it was last changed on 2026-10-06, before fd626a9 (2026-11-20). harness/README.md:73-75 says --rebuild-expect requires that exact report, so a report without drops fails the pin. The new counts are an inference: the filter asks only whether the resource is alive, not whether ctx 2 is still attached to it, so a drop caused by a detach would remain. The run that settles it: `./vrend-replay.sh ../vm/captures/vrend-webgl.bin --renderer rs --ctx 2,9 --expect fixtures/vrend-webgl.score --rebuild-expect fixtures/vrend-webgl.rebuild`.

**Verifier's recommendation.** As proposed, and run the sampled corpus against fixtures/sampled.rebuild too. Correct harness/README.md:76-86 as well as 460-478: the 'What earns a pin' paragraph gives this same case as its reason.

### T5. The list of deliberate differences from the C is missing most of the differences the code and harness call deliberate

Reviewer: mismatch, medium. Verifier: **confirmed**, mismatch, medium.

**Evidence.** REVIEW.md says 'A difference from the C that is not there is a mismatch.' docs/design.md:878-953 lists ten. These are described elsewhere as chosen and are absent from it:
- Three GLES shader departures 'where the C is not the golden': read-write images as two declarations, integer fragment outputs, and fixed point size (harness/README.md, on vrend-shaders-piglit.txt; 2a9803c, 8370e35, 74deca9).
- Guest GLSL 330 on a GLES 3.1 host, where the C says 310 (src/vrend/caps.rs, with a sabotage entry).
- A sampler operand's swizzle applied to the texel (src/vrend/shader/glsl/tex.rs:786-789; b9d75f1 says the C emits the invalid form).
- An indexed draw with no index buffer, or one past its end, is refused where the C skips it and succeeds (src/vrend/context/draw.rs:2167-2182).
- Re-creating a live video buffer replaces it, where the C keeps the old one (src/vrend/video/mod.rs:2034-2039).
- Any VA driver is accepted (src/vaapi.rs:16-18).
- Callback versions below 3 are refused (src/ffi.rs:402).
- A transport wait inside an executed stream is refused (docs/design.md:421).
- The two native-context fence departures (docs/native-context.md:124-131).

**Scenario.** A bulk re-record from the C, or a reviewer working by REVIEW.md, treats one of these as a port error and 'fixes' it back. For the swizzle, that brings back a shader the host refuses and a poisoned context on every VA-API post-process from Mesa 26.2.

**Recommendation.** Add one entry per difference, with its reason and the test or fixture that pins it. Where the detail lives in native-context.md or the harness README, a one-line entry with a pointer is enough. State whether the venus validation refusals are covered as one class.

**Verifier.** The section (docs/design.md:878-953) has eight entries, not ten, and none is among those the finding names. I checked these against the code and the C. The harness calls the three GLES shader departures deliberate, 'where the C is not the golden' (harness/README.md:691-694). GLSL 330 against 310: src/vrend/caps.rs:939-944 and vrend_renderer.c:13943. An indexed draw with no buffer, or past its end: refused at src/vrend/context/draw.rs:2168-2182, while the C logs and returns 0 (vrend_renderer.c:6621-6635). Re-creating a live video buffer: replaced per src/vrend/video/mod.rs:2034-2039, while the C returns early (vrend_video.c:884-885). Any VA driver: src/vaapi.rs:16-18 against virgl_video.c:573. Callback version below 3: src/ffi.rs:398-409 calls itself 'a deliberate deviation', while the C accepts 1 (virglrenderer.c:990). The sampler swizzle (tex.rs:786-789), the transport wait inside a stream (design.md:421) and the two native-context departures (docs/native-context.md:124-131) also check out. REVIEW.md says a difference not in that section is a mismatch. Each one is explained at its own site, which makes an accidental revert less likely, but the section REVIEW.md points to is still incomplete.

**Verifier's recommendation.** As proposed. Also move in the two EGL-image rules 'deliberately not carried' (docs/design.md:573-577), which sit in the P3 narrative instead of the section. An alternative that needs less upkeep is to relax REVIEW.md to accept a difference recorded at its code site or in native-context.md, and keep the section for those a fixture pins.

### T6. Design and harness documents state as current several things the code has changed

Reviewer: mismatch, low. Verifier: **confirmed**, mismatch, low.

**Evidence.** - docs/design.md:577-580 lists as 'Not served yet' advanced blend equations, layered images over a subset, the UBO 0 bridge, the copy fallback through guest memory, and video. They are served at src/vrend/context/draw.rs:2247-2255, draw.rs:2904-2912 (pinned by image.score), draw.rs:1521-1553, commit 9a71c3e, and src/vrend/video.
- docs/design.md:725 says H.264 field pictures and field-capable streams are refused under VA-API. 33bf854 decodes them.
- docs/design.md:960-966 books alias fallback in the proc table as owed. f804783 did it (venus-gen/rustgen.py:2317-2327).
- docs/design.md:74 lists GBM among what is deleted, while src/gbm.rs exists. docs/design.md:7-11 still gives a drop-in cdylib as the destination.
- src/lib.rs:6-12 says neither renderer is real and later entry points return -ENOTSUP.
- harness/README.md:1598-1599 says virglrs 'implements no push-descriptor command at all'; they are at src/venus/context.rs:6085 and 6096.
- harness/README.md:730 and 740 say every fixture except sampled.score is pinned from the C, while the same file says vrend-shaders-desktop-rs.txt is 'not the C's'.

**Scenario.** Someone planning work from 'Owed' or 'Not served yet' starts on something already finished. A reader of the crate's own front page concludes that neither renderer exists. REVIEW.md names these files as what a review is held against, so stale text turns into false findings.

**Recommendation.** Rewrite the P3 'Not served yet' sentence, the VA-API field sentence, the proc-table entry, the opening of design.md and the head of lib.rs to what is true now. Correct the two harness statements. The finished phase narratives (P1, P3, P6) are history and could shrink to their conclusions.

**Verifier.** Every item I checked is stale at the head. docs/design.md:577-580 lists as not served advanced blend (served at draw.rs:2247-2257), layered subsets (draw.rs:2904-2914), the UBO 0 bridge (draw.rs:1521-1555), the copy through guest pages (9a71c3e) and video (src/vrend/video). design.md:725-726 says field pictures and field-capable streams are refused under VA-API; 33bf854 decodes them, and h264_slice.rs:291-294 and vaapi.rs:656-695 handle them. design.md:960-966 books alias fallback as owed; venus-gen/rustgen.py:2317-2328 does it (f804783). design.md:74 lists GBM as deleted, while src/gbm.rs exists. design.md:7-11 gives a C-ABI cdylib with native Rust use as a follow-up, which contradicts lines 43-50 of the same file. src/lib.rs:6-12 says neither renderer is real. harness/README.md:1598-1599 denies any push-descriptor command, while src/venus/context.rs:6085 and 6096 dispatch them. harness/README.md:740 says every other fixture is pinned from the C, while line 700 says the desktop-rs fixture is 'not the C's'. Documentation only, so low.

### T7. Two more process-wide mutable hooks were added where the Renderer could own them

Reviewer: design-change, low. Verifier: **partly**, design-change, low.

**Evidence.** CLAUDE.md: 'No global mutable state ... State hangs off an explicitly owned root'. src/vrend/video/mod.rs:66-79 adds `static DECODE_OBSERVER: RwLock<Option<Arc<dyn DecodeObserver>>>` (43f9d1e). src/venus/present_copy.rs:233-243 adds `static COPIER` of the same shape (2efa024). Both follow `static PUBLISHER` (src/metal.rs:1243), and the observer's comment cites it as the reason. COPIER is read from a Renderer method on each embedder copy (src/renderer.rs:2603). DECODE_OBSERVER is read when a codec's decode thread starts (video/mod.rs:1157), though its comment says a codec keeps 'the observer it was created under'. `FenceSink` shows the owned alternative: the VMM hands it over at construction.

**Scenario.** Two renderers in one process, as in the test binary or an embedder with two VMs, share one observer and one copier, and the last install wins for both. An embedder that installs the observer after a guest has created a codec but before its first decode gets events that the comment says it will not.

**Recommendation.** For the owner: pass the observer and the copier to `Renderer::new` beside the fence sink, or set them through methods on the Renderer. The publisher and its registry have a better case for being process-wide, because `republish` is called off the renderer by surface id. If the globals stay, record them in CLAUDE.md as exceptions with that reason, and correct the observer's comment.

**Verifier.** The facts hold. DECODE_OBSERVER (src/vrend/video/mod.rs:66) and COPIER (src/venus/present_copy.rs:233) are process-wide and mutable, added by 43f9d1e and 2efa024 on the model of PUBLISHER (src/metal.rs:1243). CLAUDE.md:77-80 forbids that, and no document records an exception. COPIER is read inside a Renderer method (src/renderer.rs:2603), so the owned root is already at hand there. The observer's comment is wrong: mod.rs:69-72 says a codec keeps the observer it was created under, but it is read when the decode thread starts, on the first decode (mod.rs:1153-1157). The commit message states the real behaviour. The failure scenarios do not occur in production. The only embedder installs each hook once at worker start-up (limina-vmm/src/main.rs:907-914), video_state.rs says to install before the renderer starts, and there is one VMM per process. In the tests only one test installs a copier (src/renderer.rs:2894-2920). So this is a real departure from the rule plus a wrong comment, with no present malfunction.

**Verifier's recommendation.** Correct the observer comment now, as a cleanup: it is taken at a codec's first decode. For the owner: move the copier first, since its only reader is a Renderer method; the observer has to be passed through Video to the decoder. Leave the publisher global, because republish is called without a renderer, and record that one exception in CLAUDE.md.
