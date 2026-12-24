// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva
//! What a context would have to be told again to be rebuilt.
//!
//! A snapshot restores a guest's memory but not the renderer's: the GL objects a compositor built
//! over its lifetime live only here, and classic virgl reports nothing to the guest, so a context
//! that comes back empty is invisible from inside the VM -- the clients render into the void and
//! every process-survival signal stays green. The journal is what makes the world rebuildable.
//!
//! **A create is retained as the guest sent it.** [`ShaderText::Whole`](super::context::ShaderText)
//! holds parsed IR and the source text is gone the moment it completes, so the object class that
//! dominates the bill of materials cannot be written again from what the renderer holds. Every
//! class of object is therefore kept as its dwords.
//!
//! **What is bound is written from what is held.** The sampler units, the shader slots, the
//! buffers and the images are in the sub-context for its draws, in full, and a rebuild is given
//! those (`Units::rebuild`, `Bound::rebuild`, `SubContext::held`). The last command that set them
//! would be a second copy of the same fact, and the two disagree as soon as the guest frees
//! something bound. [`leaves`] has every command say which of the two it is.
//!
//! **The rest of the state is its last command per slot**: values that name nothing, and four that
//! name objects the sub-context does not keep by handle -- the framebuffer, whose slots hold the
//! surfaces' descriptions and outlive the objects, the capture, the render condition, and the
//! blend, depth-stencil, rasterizer and vertex-element binds.
//!
//! **The record belongs to the thing it created.** The C keeps a per-context log keyed by handle
//! and prunes it at each destroy site. That is a second table holding one fact, and it fails the
//! way those always fail: the destroy path nobody remembered leaves an entry naming an object that
//! is gone. Here a create's dwords live *inside* the object's own entry, so `DESTROY_OBJECT` drops
//! the record with the object and there is no pruning to forget. The same applies one level up:
//! a sub-context's latest-wins state goes with the sub-context, and a blob-defining resource
//! create goes with the resource.
//!
//! **What either names may be gone.** A guest frees a resource, or destroys an object, that a slot
//! or a last command still names: the live context keeps the state, which is harmless, but a
//! rebuild would name what nothing re-creates. Every handle exported is asked about, and one that
//! is gone is exported as an empty slot; [`Named`] does it for the retained commands.

use std::borrow::Cow;

use super::decode::Batch;
use super::encode::encode;
use super::pipe::ShaderStage;
use super::proto::{Cmd, Command, ObjectHandle};
use crate::ids::ResourceHandle;

/// A position in one context's journal.
///
/// Deliberately three things at once, because they are the same thing: the order a rebuild must
/// replay in, the guarantee that an object's create precedes every command naming it, and the
/// watermark the VMM fences its own blob creates against. Splitting them would be three counters
/// that have to agree.
///
/// Starts at one so that zero reads as "nothing retained yet", which is what a context with no
/// journal answers.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub struct Seq(pub u64);

impl Seq {
    /// The next position, for the command being retained now.
    pub fn advance(&mut self) -> Seq {
        self.0 += 1;
        *self
    }
}

impl std::fmt::Display for Seq {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The commands that built one thing, as the guest sent them.
///
/// `chunks` is a list because a create is not always one command: a shader's text arrives split
/// across as many `CREATE_OBJECT`s as it takes, and a rebuild needs all of them, in order. Every
/// other class has exactly one.
///
/// The seq is the *first* chunk's, so that an object created early and completed late still sorts
/// before whatever was bound against it in between.
#[derive(PartialEq, Eq, Debug)]
pub struct Retained {
    pub seq: Seq,
    pub chunks: Vec<Vec<u32>>,
}

impl Retained {
    /// Retain a command, at the position it was accepted.
    pub fn new(seq: Seq, wire: &[u32]) -> Retained {
        Retained { seq, chunks: vec![wire.to_vec()] }
    }

    /// Retain a continuation of the same create -- another chunk of a shader's text.
    pub fn extend(&mut self, wire: &[u32]) {
        self.chunks.push(wire.to_vec());
    }

    /// Re-retain a slot's command in place, keeping the buffer the slot already holds.
    ///
    /// Gallium re-emits a set whenever it changes, so a state slot is overwritten on most draws.
    /// Building a fresh [`Retained`] for it meant two allocations (the outer `Vec` and the wire)
    /// and, as the old value dropped, two frees -- per command, at millions of commands a second.
    /// The result is identical; only the allocator traffic is gone.
    pub fn reuse(&mut self, seq: Seq, wire: &[u32]) {
        self.seq = seq;
        // A re-retain replaces the whole command, so any continuation chunks go with it.
        self.chunks.truncate(1);
        match self.chunks.first_mut() {
            Some(first) => {
                first.clear();
                first.extend_from_slice(wire);
            }
            // `new` always leaves one chunk, so this is unreachable in practice -- but a
            // `Retained` with no chunks must still come out of this holding exactly `wire`.
            None => self.chunks.push(wire.to_vec()),
        }
    }

    /// Dwords retained, for the census.
    pub fn dwords(&self) -> usize {
        self.chunks.iter().map(Vec::len).sum()
    }
}

/// Which slot of a sub-context's current state a command sets.
///
/// Creates alone rebuild nothing usable. Gallium re-emits a bind or a set only when it *changes*,
/// so a client that bound its shader once and has drawn ever since never sends that bind again --
/// replaying only the creates would leave a world of objects with nothing bound. What has to be
/// kept is the last command per slot, and the slot is what stops two commands of the same kind
/// overwriting each other: a stage, a start slot, an index, an object type.
///
/// Taken from the decoded command rather than from dword offsets, so the discriminator is the
/// field the protocol names -- not a position that has to be kept in step with the encoder by
/// hand.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct StateKey {
    cmd: Cmd,
    slot: (u32, u32),
}

/// What a rebuild is owed for a command that ran.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Leaves {
    /// State kept as this command, the last one for its slot.
    Command(StateKey),
    /// State the sub-context holds and writes for itself. The command only takes a position, so
    /// that what is written stands after the creates it depends on.
    Held,
    /// Nothing, or something its own record accounts for.
    Nothing,
}

/// What this command leaves for a rebuild.
///
/// The match is exhaustive and has no catch-all: every command answers the question, and a
/// command added to the protocol does not compile until it answers too. The arms below say which
/// kind of [`Leaves::Nothing`] each one is.
pub fn leaves(cmd: &Command<'_>) -> Leaves {
    let stage_slot = |s: &ShaderStage, n: &u32| (s.index() as u32, *n);
    let (cmd, slot) = match cmd {
        // Per object type: one bind of each kind is current at a time.
        Command::BindObject { kind, .. } => (Cmd::BindObject, (kind.wire(), 0)),
        // Per stage and index.
        Command::SetConstantBuffer { stage, index, .. } => {
            (Cmd::SetConstantBuffer, stage_slot(stage, index))
        }
        // Per first slot.
        Command::SetViewportState { start_slot, .. } => (Cmd::SetViewportState, (*start_slot, 0)),
        Command::SetScissorState { start_slot, .. } => (Cmd::SetScissorState, (*start_slot, 0)),
        // Per tweak.
        Command::SetTweaks { id, .. } => (Cmd::SetTweaks, (*id, 0)),
        // One of each per sub-context.
        Command::SetFramebufferState { .. } => (Cmd::SetFramebufferState, (0, 0)),
        Command::SetFramebufferStateNoAttach { .. } => (Cmd::SetFramebufferStateNoAttach, (0, 0)),
        Command::SetStencilRef { .. } => (Cmd::SetStencilRef, (0, 0)),
        Command::SetBlendColor(_) => (Cmd::SetBlendColor, (0, 0)),
        Command::SetClipState(_) => (Cmd::SetClipState, (0, 0)),
        Command::SetSampleMask(_) => (Cmd::SetSampleMask, (0, 0)),
        Command::SetMinSamples(_) => (Cmd::SetMinSamples, (0, 0)),
        Command::SetPolygonStipple(_) => (Cmd::SetPolygonStipple, (0, 0)),
        Command::SetStreamoutTargets { .. } => (Cmd::SetStreamoutTargets, (0, 0)),
        Command::SetTessState(_) => (Cmd::SetTessState, (0, 0)),
        Command::SetRenderCondition { .. } => (Cmd::SetRenderCondition, (0, 0)),

        // The sampler units, buffers and images are written from what they hold when the journal is
        // (`Context::journal`). A view or a sampler state destroyed while bound leaves its slot
        // live, and its handle free for the guest's next create, so the last command sent names
        // objects the units no longer hold -- replayed, it binds nothing past the dead view and
        // binds a reused handle into a slot that was empty.
        Command::SetSamplerViews { .. } | Command::BindSamplerStates { .. } => return Leaves::Held,
        // Likewise the shader slots (`Bound::rebuild`): a shader destroyed while bound stays
        // bound, and the C ignores a bind naming no shader of the stage, so the last bind sent can
        // name what the slot does not hold.
        Command::BindShader { .. } => return Leaves::Held,
        // And the buffers and images (`SubContext::held`), one set of which can cover part of
        // another's slots.
        Command::SetVertexBuffers(_)
        | Command::SetIndexBuffer(_)
        | Command::SetUniformBuffer { .. }
        | Command::SetShaderBuffers { .. }
        | Command::SetShaderImages { .. }
        | Command::SetAtomicBuffers { .. } => return Leaves::Held,

        // Everything below rebuilds nothing, and each says which of the three kinds it is. The
        // arms are spelled out because the catch-all they replace was a silent one: a command
        // added to the protocol fell into it and was never retained, and nothing said so until a
        // restored context died on the state it had lost. Now the build refuses the new variant
        // until someone answers the question for it.

        // Work, not state: the client re-issues these every frame, so a rebuild that starts with
        // none of them is a rebuild that is simply between frames.
        Command::Clear { .. }
        | Command::ClearTexture { .. }
        | Command::ClearSurface { .. }
        | Command::DrawVbo { .. }
        | Command::LaunchGrid { .. }
        | Command::Blit { .. }
        | Command::ResourceCopyRegion { .. }
        | Command::ResourceInlineWrite { .. }
        | Command::Transfer3d { .. }
        | Command::CopyTransfer3d { .. }
        | Command::EndTransfers { .. }
        | Command::MemoryBarrier { .. }
        | Command::TextureBarrier { .. } => return Leaves::Nothing,

        // A question and its answer. Nothing is left behind to restore, and a query the guest
        // opened across the rebuild has lost what it was counting either way.
        Command::BeginQuery { .. }
        | Command::EndQuery { .. }
        | Command::GetQueryResult { .. }
        | Command::GetQueryResultQbo { .. }
        | Command::GetMemoryInfo { .. }
        | Command::GetPipeResourceLayout { .. } => return Leaves::Nothing,

        // A frame's worth of decoding. The codec and the target are retained on the records
        // themselves; what happens between BEGIN_FRAME and END_FRAME is one picture, and a
        // rebuild mid-picture has no reference frames to finish it with anyway.
        Command::BeginFrame { .. }
        | Command::DecodeMacroblock { .. }
        | Command::DecodeBitstream { .. }
        | Command::EncodeBitstream { .. }
        | Command::EndFrame { .. } => return Leaves::Nothing,

        // Structural: retained by whatever owns the thing itself, so that a destroy prunes the
        // journal by dropping rather than by remembering to.
        Command::CreateObject { .. }
        | Command::DestroyObject { .. }
        | Command::CreateSubCtx { .. }
        | Command::DestroySubCtx { .. }
        | Command::SetSubCtx { .. }
        | Command::PipeResourceCreate { .. }
        | Command::PipeResourceSetType { .. }
        | Command::CreateVideoCodec { .. }
        | Command::DestroyVideoCodec { .. }
        | Command::CreateVideoBuffer { .. }
        | Command::DestroyVideoBuffer { .. } => return Leaves::Nothing,

        // Neither. `LINK_SHADER` assembles early a program a draw would assemble on demand,
        // restoring the previous binds when it is done; a marker is a name for a human; debug
        // flags and a nop are not context state at all.
        Command::LinkShader { .. }
        | Command::SendStringMarker { .. }
        | Command::SetDebugFlags { .. }
        | Command::Nop { .. } => return Leaves::Nothing,
    };
    Leaves::Command(StateKey { cmd, slot })
}

/// Which handles a rebuild will find something under, asked of every one an exported command
/// carries.
pub struct Named<'a> {
    /// Whether a resource of this name is alive, and so re-created before the replay. Whether it is
    /// the one the command named is not known: the guest kernel gives a name out again only when
    /// told to (`virglhack`), and what is lost then is a slot the guest had let go of.
    pub resource: &'a mut dyn FnMut(ResourceHandle) -> bool,
    /// Whether the object is exported, and made before the command that names it.
    pub object: &'a dyn Fn(ObjectHandle) -> bool,
}

impl Named<'_> {
    /// Empty `slot` if the object in it is gone.
    fn keep_object(&self, slot: &mut Option<ObjectHandle>) {
        *slot = slot.filter(|h| (self.object)(*h));
    }

    /// Empty the slots of `cmd`, a state command, whose resource or object is gone.
    ///
    /// Exhaustive over what [`leaves`] has retained: a command that sets state answers here which
    /// handles it carries, and one added to the protocol does not compile until it does.
    fn keep(&mut self, cmd: &mut Command<'_>) {
        match cmd {
            Command::BindObject { handle, .. } => self.keep_object(handle),
            Command::SetFramebufferState { zsurf, cbufs } => {
                self.keep_object(zsurf);
                cbufs.iter_mut().for_each(|c| self.keep_object(c));
            }
            // Destroying one target takes the capture with it, so what stands is no capture.
            Command::SetStreamoutTargets { append_bitmask, targets } => {
                if targets.iter().flatten().any(|t| !(self.object)(*t)) {
                    targets.clear();
                    *append_bitmask = 0;
                }
            }
            Command::SetRenderCondition { query, .. } => self.keep_object(query),

            // State that names nothing.
            Command::SetConstantBuffer { .. }
            | Command::SetViewportState { .. }
            | Command::SetScissorState { .. }
            | Command::SetTweaks { .. }
            | Command::SetFramebufferStateNoAttach { .. }
            | Command::SetStencilRef { .. }
            | Command::SetBlendColor(_)
            | Command::SetClipState(_)
            | Command::SetSampleMask(_)
            | Command::SetMinSamples(_)
            | Command::SetPolygonStipple(_)
            | Command::SetTessState(_) => {}

            // Not retained as state: see `leaves`.
            Command::SetVertexBuffers(_)
            | Command::SetIndexBuffer(_)
            | Command::SetUniformBuffer { .. }
            | Command::SetShaderBuffers { .. }
            | Command::SetShaderImages { .. }
            | Command::SetAtomicBuffers { .. }
            | Command::SetSamplerViews { .. }
            | Command::BindSamplerStates { .. }
            | Command::BindShader { .. }
            | Command::Clear { .. }
            | Command::ClearTexture { .. }
            | Command::ClearSurface { .. }
            | Command::DrawVbo { .. }
            | Command::LaunchGrid { .. }
            | Command::Blit { .. }
            | Command::ResourceCopyRegion { .. }
            | Command::ResourceInlineWrite { .. }
            | Command::Transfer3d { .. }
            | Command::CopyTransfer3d { .. }
            | Command::EndTransfers { .. }
            | Command::MemoryBarrier { .. }
            | Command::TextureBarrier { .. }
            | Command::BeginQuery { .. }
            | Command::EndQuery { .. }
            | Command::GetQueryResult { .. }
            | Command::GetQueryResultQbo { .. }
            | Command::GetMemoryInfo { .. }
            | Command::GetPipeResourceLayout { .. }
            | Command::BeginFrame { .. }
            | Command::DecodeMacroblock { .. }
            | Command::DecodeBitstream { .. }
            | Command::EncodeBitstream { .. }
            | Command::EndFrame { .. }
            | Command::CreateObject { .. }
            | Command::DestroyObject { .. }
            | Command::CreateSubCtx { .. }
            | Command::DestroySubCtx { .. }
            | Command::SetSubCtx { .. }
            | Command::PipeResourceCreate { .. }
            | Command::PipeResourceSetType { .. }
            | Command::CreateVideoCodec { .. }
            | Command::DestroyVideoCodec { .. }
            | Command::CreateVideoBuffer { .. }
            | Command::DestroyVideoBuffer { .. }
            | Command::LinkShader { .. }
            | Command::SendStringMarker { .. }
            | Command::SetDebugFlags { .. }
            | Command::Nop { .. } => {}
        }
    }

    /// A retained state command as a rebuild can run it, or `None` for a framebuffer left with no
    /// surface at all: that is a command the renderer refuses, and a fresh context has none.
    ///
    /// Always written again from what it decodes to, not only when a slot was emptied: the two
    /// are the same dwords (`encode`'s contract), and one path is one thing to be wrong.
    pub fn state(&mut self, at: &Retained) -> Option<Vec<u32>> {
        let mut wire = Vec::new();
        for framed in at.chunks.iter().flat_map(|c| Batch::new(c)) {
            // Framed once already, when it was accepted.
            let mut cmd = framed.expect("a retained command decodes as it did when it ran").cmd;
            self.keep(&mut cmd);
            if let Command::SetFramebufferState { zsurf: None, cbufs } = &cmd
                && cbufs.iter().all(Option::is_none)
            {
                continue;
            }
            encode(&cmd, &mut wire);
        }
        (!wire.is_empty()).then_some(wire)
    }

    /// Whether every resource a retained video create names is alive. A codec names none; a
    /// decode target is made over its planes, and is no target with one of them gone.
    pub fn video(&mut self, at: &Retained) -> bool {
        at.chunks.iter().flat_map(|c| Batch::new(c)).all(|framed| match framed.map(|f| f.cmd) {
            Ok(Command::CreateVideoBuffer(target)) => {
                target.planes.iter().all(|p| (self.resource)(*p))
            }
            _ => true,
        })
    }
}

/// What one context has retained: creates, current-state slots, and the dwords behind them.
///
/// The point of counting is that the answer must be bounded by the world that is *live*, not by
/// how long the guest has been running: destroys prune by dropping, and state overwrites in
/// place, so a desktop left alone for a day must not have a larger journal than one just seated.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Census {
    pub creates: usize,
    pub slots: usize,
    pub dwords: usize,
}

impl Census {
    pub fn add(&mut self, at: &Retained, create: bool) {
        self.add_wire(at.dwords(), create);
    }

    /// Count something retained as bare dwords -- a blob's type, which keeps no position.
    pub fn add_wire(&mut self, dwords: usize, create: bool) {
        if create {
            self.creates += 1;
        } else {
            self.slots += 1;
        }
        self.dwords += dwords;
    }
}

impl std::ops::AddAssign for Census {
    fn add_assign(&mut self, o: Census) {
        self.creates += o.creates;
        self.slots += o.slots;
        self.dwords += o.dwords;
    }
}

impl std::fmt::Display for Census {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} creates + {} state slots, {} KiB of wire",
            self.creates,
            self.slots,
            self.dwords * 4 / 1024
        )
    }
}

/// One thing a rebuild has to do, and where it sits in the order.
///
/// The sub-context is data here rather than a `SET_SUB_CTX` command in the stream because both
/// ends of this journal are this renderer: nothing outside reads it, so the switch is applied at
/// replay from the field instead of being encoded, decoded and re-applied.
pub enum Step<'a> {
    /// Make this sub-context. Sub-context 0 is never emitted -- a fresh context has it.
    CreateSub(u32),
    /// Feed these dwords with that sub-context current. Borrowed from what the context retained,
    /// or owned when the export writes the command itself.
    Feed { sub: u32, chunks: Cow<'a, [Vec<u32>]> },
}

/// One entry of a context's export, before it is written out.
pub struct Entry<'a> {
    pub seq: Seq,
    pub step: Step<'a>,
}

/// Order a context's retained commands into the one sequence that rebuilds it.
///
/// Sorting is global across sub-contexts, not grouped by them. Grouping reads more naturally and
/// is what the C's design proposes, but it reorders commands against the seq the VMM fences its
/// own control-queue replay on, so a blob create waiting on wire position N can be fed entries
/// from a different sub-context that were never what it was waiting for. One order, and it is the
/// order the commands were accepted in -- which is also what makes a create always precede the
/// binds that name it.
pub fn order<'a>(entries: impl Iterator<Item = Entry<'a>>) -> Vec<Entry<'a>> {
    let mut all: Vec<Entry<'a>> = entries.collect();
    all.sort_by_key(|e| e.seq);
    all
}

/// Magic for a classic journal export: "VRJ1", little-endian.
///
/// Its own format rather than the venus journal's `VKJR`, because nothing outside this renderer
/// reads it. `VKJR` carries a `klass` taxonomy and a `ring_key` that exist so the VMM can route
/// entries it has parsed; the VMM no longer parses this one, so neither field has anything to
/// say, and inventing values for them would be describing the C's design rather than ours.
const MAGIC: u32 = 0x314a_5256;
const VERSION: u32 = 1;

/// Write a context's ordered journal as the bytes the VMM will hand back.
pub fn serialize(entries: &[Entry<'_>]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut w = |v: u32| out.extend_from_slice(&v.to_le_bytes());
    w(MAGIC);
    w(VERSION);
    w(entries.len() as u32);
    w(0);
    for e in entries {
        out.extend_from_slice(&e.seq.0.to_le_bytes());
        match &e.step {
            Step::CreateSub(id) => {
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&id.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            Step::Feed { sub, chunks } => {
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&sub.to_le_bytes());
                out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
                for c in chunks.iter() {
                    out.extend_from_slice(&(c.len() as u32).to_le_bytes());
                    for d in c {
                        out.extend_from_slice(&d.to_le_bytes());
                    }
                }
            }
        }
    }
    out
}

/// A parsed entry, owning its dwords: the bytes it came from are the VMM's and do not outlive the
/// call that handed them over.
pub struct Parsed {
    pub seq: Seq,
    pub sub: u32,
    /// Empty for "create this sub-context", which has nothing to feed.
    pub chunks: Vec<Vec<u32>>,
}

/// Read back what [`serialize`] wrote.
///
/// Every length is checked against what is actually there. The blob has been round-tripped
/// through a snapshot file and a VMM, so however much this renderer wrote it, by the time it
/// comes back it is input -- and input is not trusted just because we recognise the magic.
pub fn parse(bytes: &[u8]) -> Result<Vec<Parsed>, &'static str> {
    let mut at = 0usize;
    let u32_at = |at: &mut usize| -> Result<u32, &'static str> {
        let end = at.checked_add(4).ok_or("truncated")?;
        let b = bytes.get(*at..end).ok_or("truncated")?;
        *at = end;
        Ok(u32::from_le_bytes(b.try_into().expect("four bytes")))
    };
    if u32_at(&mut at)? != MAGIC {
        return Err("not a vrend journal");
    }
    if u32_at(&mut at)? != VERSION {
        return Err("a vrend journal from another version");
    }
    let count = u32_at(&mut at)? as usize;
    let _reserved = u32_at(&mut at)?;
    let mut out = Vec::with_capacity(count.min(1 << 16));
    for _ in 0..count {
        let lo = u32_at(&mut at)? as u64;
        let hi = u32_at(&mut at)? as u64;
        let seq = Seq(lo | (hi << 32));
        let kind = u32_at(&mut at)?;
        let sub = u32_at(&mut at)?;
        let n = u32_at(&mut at)? as usize;
        if kind > 1 {
            return Err("an entry of no known kind");
        }
        let mut chunks = Vec::with_capacity(n.min(1 << 12));
        for _ in 0..n {
            let len = u32_at(&mut at)? as usize;
            let mut c = Vec::with_capacity(len.min(1 << 16));
            for _ in 0..len {
                c.push(u32_at(&mut at)?);
            }
            chunks.push(c);
        }
        out.push(Parsed { seq, sub, chunks });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(seq: u64, sub: u32, chunks: &[Vec<u32>]) -> Entry<'_> {
        Entry { seq: Seq(seq), step: Step::Feed { sub, chunks: Cow::Borrowed(chunks) } }
    }

    /// Destroying one target ends the capture it was part of. A rebuild that bound the others, with
    /// a hole where it was, would have the next draw capture into nothing.
    #[test]
    fn a_capture_that_lost_a_target_is_exported_as_none() {
        let h = |n| ObjectHandle::new(n).expect("non-zero");
        let export = |there: &dyn Fn(ObjectHandle) -> bool| {
            let mut cmd = Command::SetStreamoutTargets {
                append_bitmask: 3,
                targets: vec![Some(h(1)), None, Some(h(2))],
            };
            Named { resource: &mut |_| true, object: there }.keep(&mut cmd);
            cmd
        };
        assert!(matches!(
            export(&|_| true),
            Command::SetStreamoutTargets { append_bitmask: 3, targets } if targets.len() == 3
        ));
        assert!(matches!(
            export(&|t| t != h(2)),
            Command::SetStreamoutTargets { append_bitmask: 0, targets } if targets.is_empty()
        ));
    }

    /// `reuse` is an allocation optimization and nothing else: whatever it leaves behind must be
    /// what `new` would have built. That includes dropping a continuation the old command had --
    /// a re-retain replaces the command, it does not append to it.
    #[test]
    fn reuse_leaves_what_new_would_have_built() {
        for old in [vec![7u32], vec![7, 8, 9, 10], vec![]] {
            for fresh in [vec![1u32, 2, 3], vec![4], vec![]] {
                let mut at = Retained::new(Seq(1), &old);
                // A continuation, to prove a re-retain does not keep it.
                at.extend(&[99, 98]);
                at.reuse(Seq(5), &fresh);
                assert_eq!(at, Retained::new(Seq(5), &fresh), "old {old:?} -> fresh {fresh:?}");
                assert_eq!(at.dwords(), fresh.len());
            }
        }
    }

    /// The buffer is refilled, not reallocated -- that is the whole point. Growing past it is
    /// still correct, it just reallocates once like any `Vec`.
    #[test]
    fn reuse_keeps_the_slots_capacity() {
        let mut at = Retained::new(Seq(1), &[1, 2, 3, 4, 5, 6, 7, 8]);
        let cap = at.chunks[0].capacity();
        let ptr = at.chunks[0].as_ptr();
        at.reuse(Seq(2), &[9, 10]);
        assert_eq!(at.chunks[0].capacity(), cap, "a shorter command reuses the buffer");
        assert!(std::ptr::eq(at.chunks[0].as_ptr(), ptr), "and does not move it");
        assert_eq!(at.chunks[0], vec![9, 10]);
    }

    #[test]
    fn a_journal_round_trips() {
        let one = vec![vec![0x1234_5678, 9]];
        let long = vec![vec![1, 2, 3], vec![4], vec![]];
        let entries = vec![
            Entry { seq: Seq(1), step: Step::CreateSub(3) },
            feed(2, 0, &one),
            feed(7, 3, &long),
        ];
        let back = parse(&serialize(&entries)).expect("what we just wrote");
        assert_eq!(back.len(), 3);
        assert_eq!(back[0].seq, Seq(1));
        assert_eq!(back[0].sub, 3);
        assert!(back[0].chunks.is_empty(), "a sub-context create feeds nothing");
        assert_eq!(back[1].chunks, one);
        assert_eq!(back[2].seq, Seq(7));
        assert_eq!(back[2].sub, 3);
        assert_eq!(back[2].chunks, long, "a shader's chunks keep their order and their count");
    }

    #[test]
    fn a_seq_past_four_billion_survives() {
        // The counter is 64-bit and a long-lived context will pass 2^32; a journal that wrapped
        // there would replay creates after the binds that name them.
        let entries = vec![Entry { seq: Seq(0x1_0000_0007), step: Step::CreateSub(1) }];
        assert_eq!(parse(&serialize(&entries)).unwrap()[0].seq, Seq(0x1_0000_0007));
    }

    #[test]
    fn nothing_retained_is_still_a_journal() {
        let back = parse(&serialize(&[])).expect("an empty journal is a journal");
        assert!(back.is_empty());
    }

    #[test]
    fn a_blob_that_is_not_ours_is_refused() {
        assert!(parse(&[]).is_err(), "no header at all");
        assert!(parse(&[0; 16]).is_err(), "the wrong magic");
        let mut wrong_version = serialize(&[]);
        wrong_version[4] = 2;
        assert!(parse(&wrong_version).is_err());
    }

    #[test]
    fn a_length_the_blob_does_not_have_is_refused() {
        // The count says one entry and the bytes stop short: this has been through a snapshot
        // file and a VMM, so it is input, and input is not trusted for recognising the magic.
        let chunks = vec![vec![1, 2, 3]];
        let full = serialize(&[feed(1, 0, &chunks)]);
        for cut in 1..full.len() {
            assert!(parse(&full[..cut]).is_err(), "truncated at {cut} was accepted");
        }
    }

    #[test]
    fn the_order_is_by_seq_across_sub_contexts() {
        // Grouping per sub-context would put 9 before 4 here; the fence the VMM feeds against is
        // a seq, so the order has to be global.
        let a = vec![vec![0xaa]];
        let b = vec![vec![0xbb]];
        let c = vec![vec![0xcc]];
        let got = order(vec![feed(9, 1, &a), feed(4, 2, &b), feed(6, 1, &c)].into_iter());
        let seqs: Vec<u64> = got.iter().map(|e| e.seq.0).collect();
        assert_eq!(seqs, vec![4, 6, 9]);
    }
}
