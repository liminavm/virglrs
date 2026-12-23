// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! The venus snapshot journal: what a context has to be told again to be itself.
//!
//! A context's host-side world is not a thing that can be copied — it is Vulkan objects inside a
//! driver we do not own. What *can* be copied is the guest's own words for building it, so the
//! journal keeps the wire bytes of every command that still describes live state, and a restore
//! replays them through the ordinary decoder. Guest-assigned object ids make that id-faithful:
//! the rebuilt world answers to the same names the guest still holds.
//!
//! **An entry lives exactly as long as what it is about.** Every entry names the objects it
//! describes by [`ObjectKey`], and a key to a destroyed object stops resolving on its own — so a
//! destroy prunes nothing, a cascading destroy prunes nothing, and there is no destroy site that
//! can be forgotten. This is where the C's journal spends most of its size: an explicit prune on
//! removal, a pin/unpin protocol so a blob's memory can outlive its free, and a `noted_multi_key`
//! counter for the times its "prune when ANY key dies" rule is a guess. None of that has anything
//! to do here.
//!
//! Entries are dropped, but never *at* a destroy: [`Journal::compact`] asks the same question the
//! export asks, in the one place that can see everything at once, and it runs when the journal has
//! grown rather than when an object has died. So there is still no site to forget — a compaction
//! that never ran would cost memory and never correctness, which is the whole difference between
//! this and a prune.
//!
//! **Except in one direction, which is not liveness but reachability.** A create may name objects
//! it does not own: a pipeline names its layout and its shader modules, and the guest may destroy
//! a shader module the moment the pipeline exists. The pipeline's create still has to replay, so
//! the module's create has to survive its object. Entries therefore record what they *referenced*
//! as well as what they are about, and the export takes the closure: a retained entry drags in the
//! creates of everything it named, alive or not. The C reaches the same place by pinning at
//! create time and unpinning at destroy; taking the closure once, at export, needs no protocol and
//! cannot leak a pin.
//!
//! **And what a later command replaces is dropped when it is replaced**: a buffer's recording at the
//! next begin, a ring's reply window at the next set, a descriptor update once nothing in any set is
//! what it wrote. Those have no object whose end would end them, and a guest sends them every frame.

use std::collections::{BTreeMap, BTreeSet};

use super::objects::ObjectKey;
use super::updates::{Update, Updates};
use crate::ids::{ResourceHandle, RingId};

/// Where a command sat in the stream. The VMM fences its own rebuilding against these.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub struct Seq(pub u64);

impl Seq {
    fn advance(&mut self) -> Seq {
        self.0 += 1;
        *self
    }
}

impl std::fmt::Display for Seq {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// What an entry is about, which is what decides when it stops being true.
#[derive(Clone, Debug)]
enum About {
    /// It created these. It is true while any of them lives — a batch allocation whose ids died
    /// one at a time is still the command that made the survivors.
    Created(Vec<ObjectKey>),
    /// It wrote into these and owns none of them — a bind, a descriptor-set update. True while
    /// *any* of them lives, for the same reason a batch create is: one command may write into
    /// several objects, and it goes on describing the ones that are still there.
    ///
    /// Only what the command wrote into is named here. What it merely pointed at — the memory a
    /// bind binds, the buffers a descriptor write points a set at — is a reference, because the
    /// entry does not stop being true when one of those is destroyed. Keying on both together is
    /// what made a `vkBindBufferMemory2` over two buffers vanish when either went, and a binding
    /// is never sent a second time.
    Mutated(Vec<ObjectKey>),
    /// It freed these, and is true exactly when the command that created them is.
    ///
    /// The one entry whose truth is about another entry rather than about an object, and it has
    /// to be: everything it names is gone by definition, so no key can answer for it. A batch
    /// allocate is retained while *any* of its objects lives, which means replaying it remakes the
    /// ones the guest freed as well -- and in a pool sized for exactly what the guest holds, those
    /// extra objects are what make the next allocate fail. Replaying the free too is what keeps the
    /// id space the one the guest actually has.
    ///
    /// It is tied to the create rather than to the pool for safety, not tidiness: a free replayed
    /// when its create was not names objects that do not exist, and a lookup miss poisons the whole
    /// restore.
    Undoes(Vec<ObjectKey>),
    /// It belongs to a ring rather than to any object, and is true until that ring is gone.
    ///
    /// The ring named here is the one the entry *dies with*, which is not the one it replays on:
    /// `vkCreateRingMESA` is owned by the ring it makes and must replay on the context's decoder,
    /// because at the moment it replays that ring does not exist yet. Keeping the two apart is why
    /// this holds an owner and `Entry::ring_key` holds a route.
    Ring(RingId),
    /// It is the context's own stream state -- a reply window set on the context's decoder rather
    /// than on a ring's -- and is true as long as the context is.
    Context,
}

/// Whose latest-wins state an entry is: the context's own stream, or one ring's.
///
/// The context's reply window is state too, and it dies with nothing but the context. That is an
/// owner, not the absence of one, which is why this is an enum rather than an `Option<RingId>`
/// whose `None` would have to be read as "the context" in one place and "no route" in another.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Owner {
    Context,
    Ring(RingId),
}

#[derive(Clone, Debug)]
pub(super) struct Entry {
    pub(super) seq: Seq,
    cmd_type: u32,
    /// The ring this must replay *on*, or `None` for the context's own decoder. The one
    /// classification the wire format still carries, because it is the only one replay acts on.
    /// Not the same question as which ring the entry belongs to -- see [`About::Ring`].
    ring_key: Option<RingId>,
    wire: Vec<u8>,
    about: About,
    /// Objects the command named but does not own. Only creates need dragging in, so this holds
    /// the referenced keys and the export resolves them against the creates it knows.
    refs: Vec<ObjectKey>,
    /// The resource whose bytes the memory this made is an alias of. The allocate replays only
    /// while there is one, and the guest may let go of it once it has freed the memory.
    imports: Option<ResourceHandle>,
}

#[cfg(test)]
impl Entry {
    /// An entry that says nothing but where it is.
    pub(super) fn for_test(seq: Seq) -> Entry {
        let (wire, refs) = (Vec::new(), Vec::new());
        let about = About::Mutated(Vec::new());
        Entry { seq, cmd_type: 0, ring_key: None, wire, about, refs, imports: None }
    }
}

/// One command of a command buffer's recording.
///
/// Deliberately not an [`Entry`]. An entry carries what it is about, and a recording's subject is
/// the buffer it is filed under — so an `Entry` here would state the buffer twice, once as the map
/// key and once inside itself, and the two would be free to disagree. It carries no `ring_key`
/// either: a recording always replays on the context's own decoder, so there is no route to store
/// and the export writes the 0 it would have held.
#[derive(Clone, Debug)]
struct Recorded {
    seq: Seq,
    cmd_type: u32,
    wire: Vec<u8>,
    /// Objects the command named but does not own, exactly as on an [`Entry`]: a recorded
    /// `vkCmdBindPipeline` names a pipeline the guest may destroy while the buffer still holds
    /// the recording, and the pipeline's create has to replay for this to.
    refs: Vec<ObjectKey>,
}

/// How a command changes the recording of the buffer it is filed under.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Recording {
    /// It adds to the recording.
    Adds,
    /// It starts the recording over: `vkBeginCommandBuffer` and `vkResetCommandBuffer`.
    Resets,
    /// It adds to the recording and runs other buffers' recordings from it:
    /// `vkCmdExecuteCommands`, whose references are the buffers it executes.
    Executes,
}

/// One recording of a command buffer: its commands, which recording it is, and the recordings
/// it depends on to still be one.
#[derive(Debug)]
struct Tape {
    /// The seq of the command this recording began at: a begin or a reset, or the first command
    /// filed under the buffer. No two recordings share one and a buffer's only ever grows, so it
    /// names this recording and never a later one of the same buffer.
    began: Seq,
    commands: Vec<Recorded>,
    /// Each buffer this recording executed, and the recording that buffer held when it did --
    /// `None` when it held none. Vulkan invalidates a primary when a buffer it executes is begun
    /// again, reset or freed, and replaying it then would run the secondary's *newer* recording
    /// from a primary the guest can no longer submit. So a recording is only replayable while
    /// every buffer it executed still holds the recording it saw.
    executed: Vec<(ObjectKey, Option<Seq>)>,
}

impl Tape {
    fn new(began: Seq) -> Tape {
        Tape { began, commands: Vec::new(), executed: Vec::new() }
    }
}

/// One retained command, wherever it is filed, as the export writes it.
#[derive(Clone, Copy, Debug)]
struct Out<'a> {
    seq: Seq,
    cmd_type: u32,
    ring_key: Option<RingId>,
    wire: &'a [u8],
}

/// What [`Journal::retained`] reasons over: the two places a command can live, behind one set of
/// questions. It exists so that reachability is asked once over everything, while the storage
/// stays split by what can discard it.
enum Item<'a> {
    Kept(&'a Entry),
    /// A descriptor update, kept while some set's contents come from it. See [`super::updates`].
    Update(&'a Entry),
    /// A recording, and the buffer it is filed under — which is its subject, so it is read from
    /// the map rather than from the command.
    Recording(ObjectKey, &'a Recorded),
}

impl<'a> Item<'a> {
    fn refs(&self) -> &'a [ObjectKey] {
        match self {
            Item::Kept(e) | Item::Update(e) => &e.refs,
            Item::Recording(_, r) => &r.refs,
        }
    }

    fn out(&self) -> Out<'a> {
        match self {
            Item::Kept(e) | Item::Update(e) => {
                Out { seq: e.seq, cmd_type: e.cmd_type, ring_key: e.ring_key, wire: &e.wire }
            }
            Item::Recording(_, r) => {
                Out { seq: r.seq, cmd_type: r.cmd_type, ring_key: None, wire: &r.wire }
            }
        }
    }
}

/// A latest-wins slot: state a later command replaces rather than adds to.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct RingSlot {
    owner: Owner,
    cmd_type: u32,
}

/// One context's journal.
#[derive(Default)]
pub struct Journal {
    seq: Seq,
    /// Append-ordered. Nothing an *object* destroy does removes an entry from here — it stops
    /// being exported, which is the same thing said in the one place that can see all of them at
    /// once. A ring is the exception, and only because it has no key to stop resolving: see
    /// [`Journal::ring_gone`], the sole line that takes anything out of this vector.
    entries: Vec<Entry>,
    /// A command buffer's recording, held under the buffer it belongs to.
    ///
    /// Recordings are the one kind of entry something *discards* rather than outlives: a begin or
    /// a reset throws away what the buffer had recorded, and no key can say so because the buffer
    /// is still the same live object. Held here rather than in `entries` so that discarding one
    /// buffer's recording costs a lookup instead of a walk of the whole journal — which was a
    /// linear scan per `vkBeginCommandBuffer`, on the ring thread, in the guest's submit path, and
    /// so grew with the session while a video decode began a buffer per frame.
    ///
    /// The buffer is named once, by the key it is filed under: a [`Recorded`] carries no subject
    /// of its own, so a recording cannot claim to belong to a buffer other than the one holding
    /// it, and a recording in `entries` does not typecheck. The export sees one stream either way,
    /// the same way it already does for `ring_state` — the merge is `seq`, which everything here
    /// carries and no two share.
    recordings: BTreeMap<ObjectKey, Tape>,
    /// The descriptor updates, which a later one supersedes descriptor by descriptor.
    updates: Updates,
    /// How much was worth keeping at the last compaction, and the baseline the next one is due
    /// against. See [`Journal::due`].
    kept: usize,
    /// Ring state a later command supersedes: reply-stream set/seek, per ring and command.
    ring_state: BTreeMap<RingSlot, Entry>,
    /// What went by without being retained, counted per command type.
    ///
    /// A count alone would say how much we drop and never what, which is the question worth
    /// asking: a type showing up here is either genuinely transient or a hole in the recorder, and
    /// the two are only told apart by name. A fact about the recorder, reported by the census and
    /// never inferred from a count of what survived.
    transient: BTreeMap<u32, u64>,
}

impl Journal {
    pub fn new() -> Journal {
        Journal::default()
    }

    /// The watermark, for the VMM's cross-layer fence.
    pub fn seq(&self) -> Seq {
        self.seq
    }

    /// What was dropped, by command type and how often.
    pub fn transient(&self) -> &BTreeMap<u32, u64> {
        &self.transient
    }

    /// Note a command that built nothing durable.
    pub fn skip(&mut self, cmd_type: u32) {
        self.seq.advance();
        *self.transient.entry(cmd_type).or_default() += 1;
    }

    /// Retain a command as the record of what it created.
    pub fn created(
        &mut self,
        cmd_type: u32,
        wire: impl Into<Vec<u8>>,
        keys: Vec<ObjectKey>,
        refs: Vec<ObjectKey>,
    ) {
        self.push(cmd_type, None, wire, About::Created(keys), refs);
    }

    /// Retain an allocation that is an alias of `resource`, as [`Journal::created`] does any other.
    pub fn imported(
        &mut self,
        cmd_type: u32,
        wire: impl Into<Vec<u8>>,
        keys: Vec<ObjectKey>,
        refs: Vec<ObjectKey>,
        resource: ResourceHandle,
    ) {
        self.created(cmd_type, wire, keys, refs);
        self.entries.last_mut().expect("just pushed").imports = Some(resource);
    }

    /// Retain a command as part of a command buffer's recording.
    ///
    /// [`Recording::Resets`] is `vkBeginCommandBuffer` and `vkResetCommandBuffer`, which discard
    /// whatever was recorded before them — the one prune the keys cannot do, because the buffer
    /// outlives it. [`Recording::Executes`] notes which recording each executed buffer holds now,
    /// which is what the export judges this recording by.
    ///
    /// `refs` matters as much here as on a create. A recorded `vkCmdBindPipeline` names a pipeline
    /// the guest is free to destroy the moment the submission it belongs to has completed, leaving
    /// a live buffer whose recording names a dead object; replaying that without rebuilding the
    /// pipeline first is a lookup miss, and a lookup miss poisons the whole restore.
    pub fn recorded(
        &mut self,
        cmd_type: u32,
        wire: impl Into<Vec<u8>>,
        buffer: ObjectKey,
        how: Recording,
        refs: Vec<ObjectKey>,
    ) {
        let seq = self.seq.advance();
        let executed: Vec<(ObjectKey, Option<Seq>)> = match how {
            Recording::Executes => {
                refs.iter().map(|b| (*b, self.recordings.get(b).map(|t| t.began))).collect()
            }
            Recording::Adds | Recording::Resets => Vec::new(),
        };
        let tape = self.recordings.entry(buffer).or_insert_with(|| Tape::new(seq));
        if how == Recording::Resets {
            *tape = Tape::new(seq);
        }
        tape.executed.extend(executed);
        tape.commands.push(Recorded { seq, cmd_type, wire: wire.into(), refs });
    }

    /// Discard every recording made from a command pool, which is what `vkResetCommandPool` does.
    ///
    /// The second prune the keys cannot do, and for a sharper reason than a buffer reset: a pool
    /// reset recycles every buffer it handed out *without invalidating any of them*, so not one
    /// key changes and the arena has nothing to say. The pool is found the way the closure finds
    /// anything — a buffer's allocate is the entry that named the pool.
    pub fn pool_reset(&mut self, buffers: &[ObjectKey]) {
        for b in buffers {
            self.recordings.remove(b);
        }
    }

    /// Retain a command that wrote into objects it does not own.
    pub fn mutated(
        &mut self,
        cmd_type: u32,
        wire: impl Into<Vec<u8>>,
        keys: Vec<ObjectKey>,
        refs: Vec<ObjectKey>,
    ) {
        self.push(cmd_type, None, wire, About::Mutated(keys), refs);
    }

    /// Retain a descriptor update: a command that wrote into sets, kept only while something in
    /// one of them is what it last wrote. See [`super::updates`].
    pub fn updated(
        &mut self,
        cmd_type: u32,
        wire: impl Into<Vec<u8>>,
        sets: Vec<ObjectKey>,
        refs: Vec<ObjectKey>,
        update: &Update,
    ) {
        let seq = self.seq.advance();
        let about = About::Mutated(sets);
        let entry =
            Entry { seq, cmd_type, ring_key: None, wire: wire.into(), about, refs, imports: None };
        self.updates.add(entry, update);
    }

    /// Retain a command that freed objects, against the creates it undoes.
    pub fn undid(
        &mut self,
        cmd_type: u32,
        wire: impl Into<Vec<u8>>,
        freed: Vec<ObjectKey>,
        refs: Vec<ObjectKey>,
    ) {
        self.push(cmd_type, None, wire, About::Undoes(freed), refs);
    }

    /// Retain a ring-scoped command, replayed on that ring's own decoder.
    pub fn ring(&mut self, cmd_type: u32, wire: impl Into<Vec<u8>>, ring: RingId) {
        self.push(cmd_type, Some(ring), wire, About::Ring(ring), Vec::new());
    }

    /// Retain the command that made a ring: owned by it, and replayed before it exists.
    pub fn ring_created(&mut self, cmd_type: u32, wire: impl Into<Vec<u8>>, ring: RingId) {
        self.push(cmd_type, None, wire, About::Ring(ring), Vec::new());
    }

    /// Retain ring state that a later command of the same kind replaces.
    ///
    /// `owner` is the ring the state belongs to and dies with; `route` is the decoder it replays
    /// on. They are usually the same — a reply stream is set on the ring it is about — but not
    /// always, and the pair is not interchangeable in either direction. `vkSubmitVirtqueueSeqnoMESA`
    /// is about a ring it names in its arguments while arriving on the *context's* stream, and it
    /// is refused outright on a ring's own stream, so replaying it with `route = owner` replays it
    /// into that refusal and abandons the rest of the journal. Keying the slot by `owner` is what
    /// keeps two rings' state apart, and what lets [`Self::ring_gone`] take it away with its ring.
    /// Same split, same reason, as [`About::Ring`] against [`Entry::ring_key`].
    pub fn ring_latest(
        &mut self,
        cmd_type: u32,
        wire: impl Into<Vec<u8>>,
        owner: Owner,
        route: Option<RingId>,
    ) {
        let seq = self.seq.advance();
        let about = match owner {
            Owner::Context => About::Context,
            Owner::Ring(ring) => About::Ring(ring),
        };
        let entry = Entry {
            seq,
            cmd_type,
            ring_key: route,
            wire: wire.into(),
            about,
            refs: Vec::new(),
            imports: None,
        };
        self.ring_state.insert(RingSlot { owner, cmd_type }, entry);
    }

    /// Forget everything a ring owned. Called when the ring is destroyed: unlike an object, a ring
    /// has no key whose generation can answer for it.
    pub fn ring_gone(&mut self, ring: RingId) {
        self.entries.retain(|e| !matches!(e.about, About::Ring(r) if r == ring));
        self.ring_state.retain(|slot, _| slot.owner != Owner::Ring(ring));
    }

    fn push(
        &mut self,
        cmd_type: u32,
        ring_key: Option<RingId>,
        wire: impl Into<Vec<u8>>,
        about: About,
        refs: Vec<ObjectKey>,
    ) {
        let seq = self.seq.advance();
        let wire = wire.into();
        self.entries.push(Entry { seq, cmd_type, ring_key, wire, about, refs, imports: None });
    }
}

/// Whether an entry still describes something that exists.
///
/// Taken as a closure rather than a table reference so the journal never borrows the object table:
/// the table is inside a `RefCell` the handlers hold across a dispatch, and a journal that reached
/// into it would deadlock exactly when a command is being recorded.
pub trait Live {
    fn holds(&self, key: ObjectKey) -> bool;

    /// Whether memory can still be made an alias of `resource`.
    fn importable(&self, resource: ResourceHandle) -> bool;
}

impl Journal {
    /// How many commands this journal is holding, wherever they are filed.
    fn len(&self) -> usize {
        self.entries.len()
            + self.updates.len()
            + self.recordings.values().map(|t| t.commands.len()).sum::<usize>()
    }

    /// Is there enough dead weight here to be worth a pass over it?
    ///
    /// Amortised doubling: compaction runs when the journal has grown to twice what survived the
    /// last one, so the work is linear in what has been added and the journal stays within about
    /// twice its live size. The floor keeps a small context from compacting over and over while
    /// it is still being built.
    ///
    /// Cheap on purpose -- two lengths and no `Live` -- because it is asked after every batch and
    /// the answer is almost always no. Finding out for real costs a walk of everything.
    pub fn due(&self) -> bool {
        const FLOOR: usize = 4096;
        self.len() > 2 * self.kept + FLOOR
    }

    /// Drop everything an export would no longer carry.
    ///
    /// **Sound because retention only ever falls.** An [`ObjectKey`] carries a generation, so a
    /// destroyed object's key never resolves again; no command can name an object that is gone, so
    /// no future entry can reference a dead key and nothing can drag a currently-unreachable
    /// create back into the closure; and a share nothing holds is never held again, because taking
    /// one means naming a live allocation. So what is not retained now is not retained ever, and
    /// dropping it changes no export that could still happen.
    ///
    /// This is the one thing that takes an entry out of the journal for a reason other than a ring
    /// dying, and it is deliberately not a prune at a destroy site: it asks the same question the
    /// export asks, in the one place that can see everything at once, and a pass that never ran
    /// would cost memory and never correctness.
    pub fn compact(&mut self, live: &dyn Live) {
        let keep = {
            let (_, keep) = self.keep_set(live);
            keep
        };
        // `keep_set` walked `entries` and then `recordings` in this order, and a `BTreeMap` walks
        // its keys the same way twice, so the index each item was given is the index it gets here.
        let mut i = 0;
        self.entries.retain(|_| {
            let live = keep.contains(&i);
            i += 1;
            live
        });
        self.recordings.retain(|b, t| {
            t.commands.retain(|_| {
                let live = keep.contains(&i);
                i += 1;
                live
            });
            // A live buffer keeps its tape even with nothing on it worth replaying: which
            // recording it is and what it executed are what a later export judges the commands
            // it goes on to record by. A dead buffer's key never resolves again, so its tape can go.
            !t.commands.is_empty() || live.holds(*b)
        });
        self.updates.compact(live);
        self.kept = self.len();
    }

    /// The entries a restore would replay, in seq order.
    ///
    /// Two passes, because reachability is not liveness: first every entry still true of a live
    /// object, then the creates those entries referenced — which may name objects that are gone,
    /// and must replay anyway or the entry that needs them cannot.
    fn retained(&self, live: &dyn Live) -> Vec<Out<'_>> {
        let (all, keep) = self.keep_set(live);
        let mut out: Vec<Out<'_>> = keep.iter().map(|i| all[*i].out()).collect();
        out.extend(self.ring_state.values().map(|e| Item::Kept(e).out()));
        out.sort_by_key(|e| e.seq);
        out
    }

    /// Which commands are still worth keeping, as indices into the one stream they were asked
    /// over. Split out from [`Journal::retained`] because [`Journal::compact`] needs the answer
    /// as positions to drop from, and the projection to [`Out`] has thrown those away.
    fn keep_set(&self, live: &dyn Live) -> (Vec<Item<'_>>, BTreeSet<usize>) {
        let alive = |keys: &[ObjectKey]| keys.iter().any(|k| live.holds(*k));

        // One stream to reason over. Recordings are kept under their buffer so that discarding one
        // is a lookup, but reachability is a question about the whole journal, so it is asked here
        // over everything at once. Order does not matter: `keep` holds indices into this, and the
        // export sorts by `seq` at the end.
        let all: Vec<Item<'_>> = self
            .entries
            .iter()
            .map(Item::Kept)
            .chain(
                self.recordings
                    .iter()
                    .flat_map(|(b, t)| t.commands.iter().map(move |r| Item::Recording(*b, r))),
            )
            // Last, so that the positions `compact` counts are those of the two above.
            .chain(self.updates.entries().map(Item::Update))
            .collect();

        // Which buffers' recordings can still replay. The buffer has to live, and every buffer it
        // executed has to live and still hold the recording it executed. Then to a fixed point,
        // because a secondary that can no longer replay takes down whatever executed it -- Vulkan
        // invalidates the whole chain, and a primary replayed against a recording that is not
        // there is the replay running commands the guest never ran.
        let holds = |b: &ObjectKey, began: &Option<Seq>| {
            live.holds(*b) && began.is_some() && self.recordings.get(b).map(|t| t.began) == *began
        };
        let mut replayable: BTreeSet<ObjectKey> = self
            .recordings
            .iter()
            .filter(|(b, t)| live.holds(**b) && t.executed.iter().all(|(e, s)| holds(e, s)))
            .map(|(b, _)| *b)
            .collect();
        loop {
            let broken: Vec<ObjectKey> = replayable
                .iter()
                .filter(|b| {
                    self.recordings[*b].executed.iter().any(|(e, _)| !replayable.contains(e))
                })
                .copied()
                .collect();
            if broken.is_empty() {
                break;
            }
            for b in broken {
                replayable.remove(&b);
            }
        }

        // Which entries make a given key what it was, so a reference can be resolved to the
        // commands that would rebuild it: the one that created it, and the binds that gave it
        // memory. A buffer or an image made again without its bind is one the driver was never
        // asked to serve, and what named it would read through memory that is not there. A
        // recording is never either.
        let mut creator: BTreeMap<ObjectKey, usize> = BTreeMap::new();
        let mut binds: BTreeMap<ObjectKey, Vec<usize>> = BTreeMap::new();
        for (i, it) in all.iter().enumerate() {
            if let Item::Kept(e) = it {
                match &e.about {
                    About::Created(keys) => creator.extend(keys.iter().map(|k| (*k, i))),
                    About::Mutated(keys) => {
                        for k in keys {
                            binds.entry(*k).or_default().push(i);
                        }
                    }
                    About::Undoes(_) | About::Ring(_) | About::Context => {}
                }
            }
        }

        // Memory the guest freed that aliased a resource it then let go of too. Nothing can make
        // that again, and a replay that lost a command is refused whole, so an object the guest
        // destroyed comes back without it.
        let gone: BTreeSet<ObjectKey> = self
            .entries
            .iter()
            .filter(|e| e.imports.is_some_and(|r| !live.importable(r)))
            .filter_map(|e| match &e.about {
                About::Created(keys) if !alive(keys) => Some(keys),
                _ => None,
            })
            .flatten()
            .copied()
            .collect();
        let can_bind = |i: &usize| all[*i].refs().iter().all(|k| !gone.contains(k));

        let standing = self.updates.standing(live);
        let mut keep: BTreeSet<usize> = BTreeSet::new();
        let mut queue: Vec<usize> = Vec::new();
        for (i, it) in all.iter().enumerate() {
            let true_still = match it {
                // A recording is true while the buffer it is filed under lives and everything it
                // executed still holds what it executed -- read from the key, because that is the
                // only place the buffer is written down.
                Item::Recording(b, _) => replayable.contains(b),
                Item::Update(e) => standing.contains(&e.seq),
                Item::Kept(e) => match &e.about {
                    About::Created(keys) | About::Mutated(keys) => alive(keys),
                    About::Ring(_) | About::Context => true,
                    // Decided below, once it is known which creates survived.
                    About::Undoes(_) => false,
                },
            };
            if true_still && keep.insert(i) {
                queue.push(i);
            }
        }
        // The closure: everything a kept entry named has to be creatable, transitively.
        //
        // Both halves of "named", not just the references. An entry kept because one of the
        // objects it wrote into survived still replays the whole command, so the objects that did
        // *not* survive have to be rebuilt too -- otherwise the survivor's half of the command
        // fails on a lookup for the other half. This is the price of one command being about more
        // than one object, and it is the right way round: rebuilding an object the guest destroyed
        // costs memory, and not rebuilding it costs the command.
        while let Some(i) = queue.pop() {
            let it = &all[i];
            let subject: &[ObjectKey] = match it {
                Item::Recording(b, _) => std::slice::from_ref(b),
                Item::Kept(e) | Item::Update(e) => match &e.about {
                    About::Created(keys) | About::Mutated(keys) => keys,
                    // A free names only objects that are gone; the creates that would remake them
                    // are exactly the ones it depends on, and they are kept on their own account
                    // or the free is not kept at all.
                    About::Undoes(_) | About::Ring(_) | About::Context => &[],
                },
            };
            for r in it.refs().iter().chain(subject) {
                for &c in creator
                    .get(r)
                    .into_iter()
                    .chain(binds.get(r).into_iter().flatten().filter(|i| can_bind(i)))
                {
                    if keep.insert(c) {
                        queue.push(c);
                    }
                }
            }
        }

        // A free replays exactly when the create it undoes does. Last, because it is the only
        // question here whose answer is another entry's -- and it adds nothing to the closure,
        // since the creates it names are the ones already being kept.
        let undone: Vec<usize> = all
            .iter()
            .enumerate()
            .filter(|(_, it)| {
                matches!(it, Item::Kept(e) if matches!(&e.about, About::Undoes(freed)
                    if freed.iter().any(|k| creator.get(k).is_some_and(|c| keep.contains(c)))))
            })
            .map(|(i, _)| i)
            .collect();
        keep.extend(undone);

        (all, keep)
    }
}

// ---- the wire format -------------------------------------------------------------------------
//
// 'VKJR', which the harness's pinned corpora carry as per-context prologues and which the C
// recorded. It is not ours to change: those fixtures can only be re-recorded by the C reference,
// and they are what score the venus replay path.
//
//   u32 magic 'VKJR', u32 version=1, u32 entry_count, u32 reserved
//   per entry: u64 seq, u32 cmd_type, u8 klass, u8 pad[3], u64 ring_key, u32 size, bytes (4-aligned)

const MAGIC: u32 = 0x524a_4b56;
const VERSION: u32 = 1;
/// The only klass replay acts on: this entry belongs to a ring's decoder. The C spells eight more
/// and libkrun sorted its drops by them; nothing reads those now, and a classification nobody acts
/// on is a claim waiting to be believed. Rings are told apart by `ring_key` either way.
const KLASS_RING_STREAM: u8 = 8;

impl Journal {
    /// Serialize what a restore would need. `None` when there is nothing to say.
    pub fn export(&self, live: &dyn Live) -> Option<Vec<u8>> {
        let entries = self.retained(live);
        if entries.is_empty() {
            return None;
        }
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC.to_le_bytes());
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for e in entries {
            out.extend_from_slice(&e.seq.0.to_le_bytes());
            out.extend_from_slice(&e.cmd_type.to_le_bytes());
            out.push(if e.ring_key.is_some() { KLASS_RING_STREAM } else { 0 });
            out.extend_from_slice(&[0; 3]);
            out.extend_from_slice(&e.ring_key.map_or(0, RingId::get).to_le_bytes());
            out.extend_from_slice(&(e.wire.len() as u32).to_le_bytes());
            out.extend_from_slice(e.wire);
            out.resize(out.len() + (4 - (e.wire.len() % 4)) % 4, 0);
        }
        Some(out)
    }
}

/// One entry as it comes back out of a snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parsed {
    pub seq: Seq,
    /// The ring to replay on, or `None` for the context's own decoder: the blob writes 0 there.
    pub ring_key: Option<RingId>,
    pub wire: Vec<u8>,
}

struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let end = self.at.checked_add(n).ok_or("length overflows the blob")?;
        let out = self.data.get(self.at..end).ok_or("blob ends mid-entry")?;
        self.at = end;
        Ok(out)
    }
    fn u32(&mut self) -> Result<u32, &'static str> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("four bytes")))
    }
    fn u64(&mut self) -> Result<u64, &'static str> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("eight bytes")))
    }
}

/// Read a journal a snapshot carried.
///
/// Total: every length is checked against what is actually there. The blob has been through a
/// file since we wrote it, and a guest's memory before that, so it is untrusted in exactly the
/// sense the tenets mean — a malformed one is refused with a reason, never a short read.
pub fn parse(data: &[u8]) -> Result<Vec<Parsed>, &'static str> {
    let mut c = Cursor { data, at: 0 };
    if c.u32()? != MAGIC {
        return Err("not a venus journal");
    }
    if c.u32()? != VERSION {
        return Err("journal version this build does not read");
    }
    let count = c.u32()?;
    let _reserved = c.u32()?;
    let mut out = Vec::new();
    for _ in 0..count {
        let seq = Seq(c.u64()?);
        let _cmd_type = c.u32()?;
        let _klass_and_pad = c.u32()?;
        let ring_key = RingId::new(c.u64()?);
        let size = c.u32()? as usize;
        let wire = c.take(size)?.to_vec();
        c.take((4 - (size % 4)) % 4)?;
        out.push(Parsed { seq, ring_key, wire });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::updates::Run;
    use super::*;

    fn r(id: u64) -> RingId {
        RingId::new(id).expect("a test names no ring 0")
    }

    /// A `Live` that answers from a set, so retention can be tested without a driver.
    struct Some_(Vec<ObjectKey>);
    /// A resource the guest has let go of. Every other is there.
    const GONE: ResourceHandle = ResourceHandle::new(404).unwrap();

    impl Live for Some_ {
        fn holds(&self, key: ObjectKey) -> bool {
            self.0.contains(&key)
        }

        fn importable(&self, resource: ResourceHandle) -> bool {
            resource != GONE
        }
    }

    fn keys(n: usize) -> Vec<ObjectKey> {
        let mut t = super::super::objects::Table::new();
        let mut out = Vec::new();
        for i in 1..=n {
            let id = super::super::cs::ObjectId(i as u64);
            let ty = super::super::proto::types::VkObjectType::VK_OBJECT_TYPE_BUFFER;
            t.add(id, ty, super::super::cs::HostHandle::forged(i as u64 + 100), None).expect("add");
            out.push(t.key_of(id).expect("just added"));
        }
        out
    }

    #[test]
    fn an_entry_goes_when_what_it_describes_does() {
        let k = keys(2);
        let mut j = Journal::new();
        j.created(1, [1, 2, 3, 4], vec![k[0]], Vec::new());
        j.created(2, [5, 6, 7, 8], vec![k[1]], Vec::new());
        assert_eq!(j.retained(&Some_(vec![k[0], k[1]])).len(), 2);
        assert_eq!(j.retained(&Some_(vec![k[1]])).len(), 1);
        assert_eq!(j.retained(&Some_(vec![])).len(), 0);
    }

    #[test]
    fn a_create_drags_in_what_it_referenced_even_when_that_is_gone() {
        let k = keys(2);
        let mut j = Journal::new();
        // A shader module, then a pipeline naming it. The guest destroys the module.
        j.created(1, [1; 4], vec![k[0]], Vec::new());
        j.created(2, [2; 4], vec![k[1]], vec![k[0]]);
        let out = j.retained(&Some_(vec![k[1]]));
        assert_eq!(out.len(), 2, "the module's create has to replay for the pipeline's to");
        assert_eq!(out[0].seq, Seq(1), "and it has to replay first");
    }

    /// The structural fact that makes a begin cheap: a begin does not touch the vector at all.
    ///
    /// Asserted rather than timed on purpose. The bug this guards was a linear scan and compaction
    /// of every entry per `vkBeginCommandBuffer`, on the ring thread, inside the guest's submit
    /// path -- so its cost grew with the session, and a video decode, which begins a buffer per
    /// frame, drove the worker to 161% CPU against an idle guest. A timing threshold would be a
    /// proxy for that, and one tuned close enough to catch it is also close enough to fire on a
    /// loaded machine.
    ///
    /// Half of the property is now the type system's: a [`Recorded`] has no `about`, so a
    /// recording cannot be in `entries` and no scan of `entries` can be how one is discarded.
    /// What is left to assert is the other half -- that a begin leaves the vector alone.
    #[test]
    fn beginning_a_buffer_does_not_touch_the_vector() {
        let k = keys(3);
        let mut j = Journal::new();
        j.created(1, [1; 4], vec![k[0]], Vec::new());
        for b in [k[1], k[2]] {
            j.recorded(10, [1; 4], b, Recording::Resets, Vec::new());
            j.recorded(11, [2; 4], b, Recording::Adds, Vec::new());
        }
        let before = j.entries.len();
        j.recorded(10, [7; 4], k[1], Recording::Resets, Vec::new());
        assert_eq!(j.entries.len(), before, "a begin that grew or shrank the vector walked it");
        assert_eq!(before, 1, "and the vector holds only the create; recordings are not in it");
        assert_eq!(j.recordings.len(), 2, "one recording per buffer, held under it");
        // The export still sees them: the split is where they live, not whether they count.
        assert_eq!(j.retained(&Some_(vec![k[0], k[1], k[2]])).len(), 4);
    }

    /// Discarding one buffer's recording leaves every other buffer's alone.
    ///
    /// The cheap version of this passes by accident when a begin scans everything, because a scan
    /// that matches on the buffer key is also correct -- just slow. It is here because the map has
    /// a failure the scan did not: a wrong key drops the wrong buffer's work, and the guest would
    /// see a restored command buffer replay somebody else's recording.
    #[test]
    fn beginning_one_buffer_leaves_the_others_recorded() {
        let k = keys(3);
        let mut j = Journal::new();
        for b in [k[0], k[1], k[2]] {
            j.recorded(10, [1; 4], b, Recording::Resets, Vec::new());
            j.recorded(11, [2; 4], b, Recording::Adds, Vec::new());
        }
        j.recorded(10, [9; 4], k[1], Recording::Resets, Vec::new());
        let out = j.retained(&Some_(vec![k[0], k[1], k[2]]));
        assert_eq!(out.len(), 5, "k[1] is back to one entry; the other two keep both");
        let wires: Vec<&[u8]> = out.iter().map(|e| e.wire).collect();
        assert_eq!(wires.iter().filter(|w| **w == [9; 4]).count(), 1);
        assert_eq!(
            wires.iter().filter(|w| **w == [2; 4]).count(),
            2,
            "the two buffers nobody began still hold their second command"
        );
    }

    #[test]
    fn beginning_a_buffer_discards_what_it_had_recorded() {
        let k = keys(1);
        let mut j = Journal::new();
        j.recorded(10, [1; 4], k[0], Recording::Resets, Vec::new());
        j.recorded(11, [2; 4], k[0], Recording::Adds, Vec::new());
        j.recorded(10, [3; 4], k[0], Recording::Resets, Vec::new());
        let out = j.retained(&Some_(vec![k[0]]));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].wire, vec![3; 4]);
    }

    /// A primary that executed a secondary replays with it, while the secondary still holds the
    /// recording the primary executed.
    #[test]
    fn a_primary_replays_with_the_secondary_it_executed() {
        let k = keys(2);
        let (secondary, primary) = (k[0], k[1]);
        let mut j = Journal::new();
        j.recorded(1, [1; 4], secondary, Recording::Resets, Vec::new());
        j.recorded(2, [2; 4], secondary, Recording::Adds, Vec::new());
        j.recorded(3, [3; 4], primary, Recording::Resets, Vec::new());
        j.recorded(4, [4; 4], primary, Recording::Executes, vec![secondary]);
        let out = j.retained(&Some_(vec![secondary, primary]));
        let wires: Vec<&[u8]> = out.iter().map(|e| e.wire).collect();
        assert_eq!(wires, [&[1; 4][..], &[2; 4], &[3; 4], &[4; 4]], "both, in the guest's order");
    }

    /// Recording the secondary again invalidates the primary that executed it, and the primary's
    /// recording goes -- all of it, not only the execute.
    ///
    /// Kept, it would replay its `vkCmdExecuteCommands` before the secondary's new recording
    /// exists, against a buffer in its initial state; or, had the order fallen the other way,
    /// run commands from a primary the guest can no longer submit. Dropping only the execute
    /// would leave a primary that replays something the guest never recorded.
    #[test]
    fn recording_the_secondary_again_drops_the_primary_that_executed_it() {
        let k = keys(2);
        let (secondary, primary) = (k[0], k[1]);
        let mut j = Journal::new();
        j.recorded(1, [1; 4], secondary, Recording::Resets, Vec::new());
        j.recorded(3, [3; 4], primary, Recording::Resets, Vec::new());
        j.recorded(4, [4; 4], primary, Recording::Executes, vec![secondary]);
        j.recorded(1, [5; 4], secondary, Recording::Resets, Vec::new());
        j.recorded(2, [6; 4], secondary, Recording::Adds, Vec::new());
        let out = j.retained(&Some_(vec![secondary, primary]));
        let wires: Vec<&[u8]> = out.iter().map(|e| e.wire).collect();
        assert_eq!(wires, [&[5; 4][..], &[6; 4]], "the secondary's new recording, and no primary");

        // Beginning the primary again is a new recording, judged on its own.
        j.recorded(3, [7; 4], primary, Recording::Resets, Vec::new());
        j.recorded(4, [8; 4], primary, Recording::Executes, vec![secondary]);
        let out = j.retained(&Some_(vec![secondary, primary]));
        assert_eq!(out.len(), 4, "the re-recorded primary executes what the secondary holds now");
    }

    /// A pool reset and a free end the secondary's recording too, and take the primary with it.
    ///
    /// Neither leaves the secondary a recording for the primary's to name: the reset discards it
    /// and the free takes the key. A secondary executed while it held no recording at all is the
    /// same case from the other end.
    #[test]
    fn a_secondary_reset_with_its_pool_or_freed_drops_the_primary() {
        let k = keys(3);
        let (secondary, primary, empty) = (k[0], k[1], k[2]);
        let record = || {
            let mut j = Journal::new();
            j.recorded(1, [1; 4], secondary, Recording::Resets, Vec::new());
            j.recorded(3, [3; 4], primary, Recording::Resets, Vec::new());
            j.recorded(4, [4; 4], primary, Recording::Executes, vec![secondary]);
            j
        };
        let all = Some_(vec![secondary, primary, empty]);

        let mut j = record();
        j.pool_reset(&[secondary]);
        assert!(j.retained(&all).is_empty(), "the pool reset discarded what the primary executed");

        let j = record();
        let out = j.retained(&Some_(vec![primary, empty]));
        assert!(out.is_empty(), "a freed secondary invalidates the primary: {out:?}");

        let mut j = Journal::new();
        j.recorded(3, [3; 4], primary, Recording::Resets, Vec::new());
        j.recorded(4, [4; 4], primary, Recording::Executes, vec![empty]);
        assert!(j.retained(&all).is_empty(), "a secondary with no recording executes nothing");
    }

    /// Invalidation runs up the chain: a primary is only as replayable as what it executed is.
    #[test]
    fn an_invalid_secondary_takes_everything_that_executed_it() {
        let k = keys(3);
        let (inner, middle, outer) = (k[0], k[1], k[2]);
        let mut j = Journal::new();
        j.recorded(1, [1; 4], inner, Recording::Resets, Vec::new());
        j.recorded(1, [2; 4], middle, Recording::Resets, Vec::new());
        j.recorded(4, [3; 4], middle, Recording::Executes, vec![inner]);
        j.recorded(1, [4; 4], outer, Recording::Resets, Vec::new());
        j.recorded(4, [5; 4], outer, Recording::Executes, vec![middle]);
        let live = Some_(vec![inner, middle, outer]);
        assert_eq!(j.retained(&live).len(), 5, "the whole chain replays while it holds");

        j.recorded(1, [6; 4], inner, Recording::Resets, Vec::new());
        let out = j.retained(&live);
        let wires: Vec<&[u8]> = out.iter().map(|e| e.wire).collect();
        assert_eq!(
            wires,
            [&[6; 4][..]],
            "the middle executed a recording that is gone, and the outer executed the middle"
        );
    }

    /// Compaction changes nothing a later export would say about a primary it found invalid.
    ///
    /// Compacting drops an invalid primary's commands. If it dropped the tape with them, the
    /// primary's next command would start a fresh tape that names nothing it executed, and the
    /// compacted journal would replay it where the uncompacted one would not.
    #[test]
    fn compacting_an_invalid_primary_keeps_it_invalid() {
        let k = keys(2);
        let (secondary, primary) = (k[0], k[1]);
        let live = Some_(vec![secondary, primary]);
        let world = || {
            let mut j = Journal::new();
            j.recorded(1, [1; 4], secondary, Recording::Resets, Vec::new());
            j.recorded(3, [3; 4], primary, Recording::Resets, Vec::new());
            j.recorded(4, [4; 4], primary, Recording::Executes, vec![secondary]);
            j.recorded(1, [5; 4], secondary, Recording::Resets, Vec::new());
            j
        };
        let mut compacted = world();
        let mut twin = world();
        compacted.compact(&live);
        for j in [&mut compacted, &mut twin] {
            j.recorded(9, [9; 4], primary, Recording::Adds, Vec::new());
        }
        assert_eq!(compacted.export(&live), twin.export(&live));
        let out = twin.retained(&live);
        assert!(!out.iter().any(|e| e.wire == vec![9; 4]), "the primary is still invalid");
    }

    /// The pipeline is destroyed and the buffer that binds it is not. Replaying the bind without
    /// rebuilding the pipeline would be a lookup miss, which poisons the restore -- so the create
    /// has to come back even though nothing alive is that pipeline any more.
    #[test]
    fn a_recording_drags_in_what_it_bound_after_the_guest_dropped_it() {
        let k = keys(2);
        let (pipeline, buffer) = (k[0], k[1]);
        let mut j = Journal::new();
        j.created(1, [1; 4], vec![pipeline], Vec::new());
        j.recorded(2, [2; 4], buffer, Recording::Resets, Vec::new());
        j.recorded(3, [3; 4], buffer, Recording::Adds, vec![pipeline]);
        let out = j.retained(&Some_(vec![buffer]));
        assert_eq!(out.len(), 3, "the pipeline's create has to replay for the bind to");
        assert_eq!(out[0].seq, Seq(1));
    }

    /// A bind naming two buffers survives one of them being destroyed.
    ///
    /// The entry is about what it wrote into, so it stays true for the buffer that is still there.
    /// Keyed on everything it named -- the old rule -- destroying either buffer, or the memory,
    /// dropped the whole entry and took the survivor's binding with it. A binding is never sent
    /// again, so that loss is permanent in a way a descriptor write's is not.
    #[test]
    fn a_bind_survives_one_of_its_targets_going() {
        let k = keys(3);
        let (memory, a, b) = (k[0], k[1], k[2]);
        let mut j = Journal::new();
        j.created(1, [1; 4], vec![memory], Vec::new());
        j.created(2, [2; 4], vec![a], Vec::new());
        j.created(3, [3; 4], vec![b], Vec::new());
        // One command binding both, as `vkBindBufferMemory2` does.
        j.mutated(4, [4; 4], vec![a, b], vec![memory]);

        let out = j.retained(&Some_(vec![memory, b]));
        assert!(
            out.iter().any(|e| e.wire == vec![4; 4]),
            "the bind is still true of the buffer that is still there"
        );
        // And the buffer that is gone comes back, because the retained command names it: replaying
        // a bind of {A, B} with no A is a lookup miss, which poisons the whole restore.
        assert_eq!(out.len(), 4, "the destroyed buffer's create is dragged in with the bind");
        assert!(out.iter().any(|e| e.wire == vec![2; 4]), "A's create replays");
        // And it goes when nothing it wrote into is left.
        let out = j.retained(&Some_(vec![memory]));
        assert!(!out.iter().any(|e| e.wire == vec![4; 4]), "a bind of nothing describes nothing");
    }

    fn run(set: ObjectKey, first: u32, len: u32) -> Run {
        Run { set, binding: 0, first, len }
    }

    fn wires<'a>(j: &'a Journal, live: &[ObjectKey]) -> Vec<&'a [u8]> {
        j.retained(&Some_(live.to_vec())).iter().map(|e| e.wire).collect()
    }

    /// A set rewritten every frame costs what one frame's writes cost, however long it lives: the
    /// journal holds the updates its contents come from, and neither the ones they replaced nor
    /// the buffers only those named.
    #[test]
    fn a_descriptor_set_rewritten_for_ever_keeps_its_last_writes_only() {
        let k = keys(3);
        let (set, was, is) = (k[0], k[1], k[2]);
        let mut j = Journal::new();
        j.created(1, [1; 4], vec![set], Vec::new());
        j.created(2, [2; 4], vec![was], Vec::new());
        j.created(3, [3; 4], vec![is], Vec::new());
        for frame in 0..20_000u32 {
            for slot in 0..2 {
                let update = Update { writes: vec![run(set, slot, 1)], copies: Vec::new() };
                j.updated(4, frame.to_le_bytes(), vec![set], vec![was], &update);
            }
        }
        let update = Update { writes: vec![run(set, 0, 2)], copies: Vec::new() };
        j.updated(4, [4; 4], vec![set], vec![is], &update);
        assert_eq!(j.len(), 4, "with no compaction asked for");
        assert_eq!(wires(&j, &[set, is]), [&[1u8; 4][..], &[3; 4], &[4; 4]]);
    }

    /// An update written over in part still describes the rest, on either side.
    #[test]
    fn an_update_partly_written_over_is_kept_for_the_rest() {
        let k = keys(1);
        let mut j = Journal::new();
        j.created(1, [1; 4], vec![k[0]], Vec::new());
        for (wire, first, len) in [(2u8, 0, 8), (3, 2, 3), (4, 0, 2), (5, 6, 2)] {
            let update = Update { writes: vec![run(k[0], first, len)], copies: Vec::new() };
            j.updated(9, [wire; 4], vec![k[0]], Vec::new(), &update);
        }
        let last = |j: &Journal| wires(j, &[k[0]]).iter().map(|w| w[0]).collect::<Vec<_>>();
        assert_eq!(last(&j), [1, 2, 3, 4, 5], "descriptor 5 is still the first update's");
        let update = Update { writes: vec![run(k[0], 5, 1)], copies: Vec::new() };
        j.updated(9, [6; 4], vec![k[0]], Vec::new(), &update);
        assert_eq!(last(&j), [1, 3, 4, 5, 6], "and now nothing is");
    }

    /// What a copy put in a set came from the updates of the set it read, so those stay for as
    /// long as the copy does, though the guest has written over them since -- and go with it.
    #[test]
    fn a_copy_keeps_the_updates_it_read_from() {
        let k = keys(2);
        let (staging, set) = (k[0], k[1]);
        let mut j = Journal::new();
        j.created(1, [1; 4], vec![staging], Vec::new());
        j.created(1, [2; 4], vec![set], Vec::new());
        let write = |set| Update { writes: vec![run(set, 0, 1)], copies: Vec::new() };
        let copy = Update {
            writes: Vec::new(),
            copies: vec![(vec![run(staging, 0, 1)], vec![run(set, 3, 1)])],
        };
        j.updated(9, [3; 4], vec![staging], Vec::new(), &write(staging));
        j.updated(9, [4; 4], vec![staging, set], Vec::new(), &copy);
        j.updated(9, [5; 4], vec![staging], Vec::new(), &write(staging));
        let last = |j: &Journal, live: &[ObjectKey]| {
            wires(j, live).iter().map(|w| w[0]).collect::<Vec<_>>()
        };
        assert_eq!(last(&j, &[staging, set]), [1, 2, 3, 4, 5]);
        assert_eq!(last(&j, &[set]), [1, 2, 3, 4], "the set it read is made again to read it");
        j.compact(&Some_(vec![set]));
        assert_eq!(last(&j, &[set]), [1, 2, 3, 4], "and a compaction agrees with the export");
        let update = Update { writes: vec![run(set, 3, 1)], copies: Vec::new() };
        j.updated(9, [6; 4], vec![set], Vec::new(), &update);
        assert_eq!(last(&j, &[set]), [2, 6], "written over, it needs neither");
    }

    /// Updates of a set that is gone are dropped at a compaction, as an entry about anything gone
    /// is.
    #[test]
    fn the_updates_of_a_set_that_is_gone_are_compacted_away() {
        let k = keys(2);
        let mut j = Journal::new();
        for set in &k {
            j.created(1, [1; 4], vec![*set], Vec::new());
            let update = Update { writes: vec![run(*set, 0, 4)], copies: Vec::new() };
            j.updated(9, [2; 4], vec![*set], Vec::new(), &update);
        }
        assert_eq!(j.len(), 4);
        j.compact(&Some_(vec![k[0]]));
        assert_eq!(j.len(), 2);
    }

    /// A buffer the guest is done with comes back bound, for whatever still names it: a copy left
    /// recorded in a command buffer, or a live object made from it.
    #[test]
    fn what_a_kept_entry_names_comes_back_with_its_memory_bound() {
        let k = keys(3);
        let (memory, staging, buffer) = (k[0], k[1], k[2]);
        let mut j = Journal::new();
        j.created(1, [1; 4], vec![memory], Vec::new());
        j.created(2, [2; 4], vec![staging], Vec::new());
        j.mutated(3, [3; 4], vec![staging], vec![memory]);
        j.recorded(4, [4; 4], buffer, Recording::Resets, Vec::new());
        j.recorded(5, [5; 4], buffer, Recording::Adds, vec![staging]);
        j.undid(6, [6; 4], vec![memory], Vec::new());
        let all: [&[u8]; 6] = [&[1; 4], &[2; 4], &[3; 4], &[4; 4], &[5; 4], &[6; 4]];
        assert_eq!(wires(&j, &[buffer]), all);
        j.compact(&Some_(vec![buffer]));
        assert_eq!(wires(&j, &[buffer]), all, "and a compaction keeps what an export would");
        assert!(wires(&j, &[]).is_empty(), "with nothing naming it, none of it is wanted");
    }

    /// The same, where the memory was a client's window: once that is gone too, the image comes
    /// back without it, for a replay that asks for it loses the command and the whole restore.
    #[test]
    fn memory_whose_resource_is_gone_is_not_asked_for_again() {
        let k = keys(3);
        let (memory, image, view) = (k[0], k[1], k[2]);
        let journal = |resource| {
            let mut j = Journal::new();
            j.imported(1, [1; 4], vec![memory], Vec::new(), resource);
            j.created(2, [2; 4], vec![image], Vec::new());
            j.mutated(3, [3; 4], vec![image], vec![memory]);
            j.created(4, [4; 4], vec![view], vec![image]);
            j.undid(5, [5; 4], vec![memory], Vec::new());
            j
        };
        let there = journal(ResourceHandle::new(7).unwrap());
        let all: [&[u8]; 5] = [&[1; 4], &[2; 4], &[3; 4], &[4; 4], &[5; 4]];
        assert_eq!(wires(&there, &[view]), all);
        let mut gone = journal(GONE);
        let rest: [&[u8]; 2] = [&[2; 4], &[4; 4]];
        assert_eq!(wires(&gone, &[view]), rest);
        // Memory the guest still holds is asked for, and its loss told: that is a real one.
        assert_eq!(wires(&gone, &[memory, image]).len(), 4);
        gone.compact(&Some_(vec![view]));
        assert_eq!(wires(&gone, &[view]), rest);
    }

    /// The memory a bind names is a reference, so its allocate is dragged in rather than being
    /// what keeps the bind alive.
    #[test]
    fn a_bind_drags_in_the_memory_it_named() {
        let k = keys(2);
        let (memory, buffer) = (k[0], k[1]);
        let mut j = Journal::new();
        j.created(1, [1; 4], vec![memory], Vec::new());
        j.created(2, [2; 4], vec![buffer], Vec::new());
        j.mutated(3, [3; 4], vec![buffer], vec![memory]);

        let out = j.retained(&Some_(vec![buffer]));
        assert_eq!(out.len(), 3, "the allocate has to replay for the bind to");
        assert_eq!(out[0].seq, Seq(1), "and it has to replay first");
    }

    /// A pool reset recycles every buffer without invalidating one, so no key changes and only
    /// this can answer.
    /// A pool reset discards exactly the recordings of the buffers it is given, and nothing else.
    ///
    /// Which buffers those are is no longer this file's question: the handler asks the driver,
    /// which is the only thing that knows what a pool handed out, and hands the answer down. That
    /// moved a scan of every entry ever kept off a command a compositor can send every frame.
    #[test]
    fn resetting_a_pool_discards_the_recordings_it_names() {
        let k = keys(4);
        let (pool, other_pool, mine, theirs) = (k[0], k[1], k[2], k[3]);
        let mut j = Journal::new();
        j.created(1, [1; 4], vec![pool], Vec::new());
        j.created(2, [2; 4], vec![other_pool], Vec::new());
        j.created(3, [3; 4], vec![mine], vec![pool]);
        j.created(4, [4; 4], vec![theirs], vec![other_pool]);
        j.recorded(5, [5; 4], mine, Recording::Resets, Vec::new());
        j.recorded(6, [6; 4], theirs, Recording::Resets, Vec::new());

        j.pool_reset(&[mine]);

        let live = Some_(vec![pool, other_pool, mine, theirs]);
        let out = j.retained(&live);
        let wires: Vec<&[u8]> = out.iter().map(|e| e.wire).collect();
        assert!(!wires.contains(&&[5; 4][..]), "the named buffer's recording is gone");
        assert!(wires.contains(&&[6; 4][..]), "and a buffer it did not name is untouched");
        assert_eq!(out.len(), 5, "every allocate survives -- a reset frees nothing");
    }

    /// A free replays when the allocate it undoes does, so the pool ends holding what the guest
    /// holds -- not everything the guest ever allocated.
    ///
    /// A pool sized for exactly four sets, four allocated, two freed. The allocate is retained
    /// because two survive, and replaying it alone remakes all four; the next allocate then has
    /// nowhere to come from and Vulkan answers `VK_ERROR_OUT_OF_POOL_MEMORY`.
    #[test]
    fn a_free_replays_with_the_allocate_it_undoes() {
        let k = keys(5);
        let (pool, sets) = (k[0], &k[1..5]);
        let mut j = Journal::new();
        j.created(1, [1; 4], vec![pool], Vec::new());
        j.created(2, [2; 4], sets.to_vec(), vec![pool]);
        j.undid(3, [3; 4], vec![sets[0], sets[1]], vec![pool]);

        // Two of the four survive, so the allocate is kept -- and so must the free be.
        let out = j.retained(&Some_(vec![pool, sets[2], sets[3]]));
        assert!(out.iter().any(|e| e.wire == vec![2; 4]), "the allocate is kept");
        assert!(out.iter().any(|e| e.wire == vec![3; 4]), "and the free that trimmed it");
        assert_eq!(out.last().expect("entries").wire, vec![3; 4], "the free replays after");
    }

    /// And it is not kept when its allocate is not. Replaying a free of objects nothing recreated
    /// is a lookup miss, which poisons the entire restore -- so this is a safety property, not a
    /// tidiness one.
    #[test]
    fn a_free_whose_allocate_is_gone_does_not_replay() {
        let k = keys(3);
        let (pool, a, b) = (k[0], k[1], k[2]);
        let mut j = Journal::new();
        j.created(1, [1; 4], vec![pool], Vec::new());
        j.created(2, [2; 4], vec![a, b], vec![pool]);
        j.undid(3, [3; 4], vec![a, b], vec![pool]);

        // Every set is gone, so the allocate describes nothing and neither does the free.
        let out = j.retained(&Some_(vec![pool]));
        assert!(!out.iter().any(|e| e.wire == vec![2; 4]), "the allocate goes");
        assert!(!out.iter().any(|e| e.wire == vec![3; 4]), "and the free goes with it");
        assert_eq!(out.len(), 1, "only the pool's own create is left");
    }

    /// An allocation a blob resource still holds survives the guest's own free, and the free
    /// replays after the blob has taken its share.
    ///
    /// The compositor case: a client allocates memory, exports it as a blob, the compositor holds
    /// the buffer, and the client frees -- or exits. The share keeps the bytes alive and the blob
    /// goes on working, so a restore that dropped the allocation would rebuild a dead blob where
    /// the original had a live one. Keeping the allocation alone is not enough either: the
    /// restored world would then hold an allocation the guest had freed, one more of them per
    /// suspend/resume cycle.
    #[test]
    fn an_allocation_a_resource_holds_survives_the_guests_free() {
        let k = keys(1);
        let memory = k[0];
        let mut j = Journal::new();
        j.created(1, [1; 4], vec![memory], Vec::new());
        j.undid(2, [2; 4], vec![memory], Vec::new());

        // The object is gone from the table, and nothing holds it: neither entry describes
        // anything, which is the ordinary allocate-then-free.
        assert!(j.retained(&Some_(vec![])).is_empty(), "an allocation nobody holds leaves nothing");

        // A resource holds a share of its storage. `Live` answers for that as well as for the
        // table -- see `LiveObjects` -- so both come back, in the order the guest sent them.
        let out = j.retained(&Some_(vec![memory]));
        assert_eq!(out.len(), 2, "the allocate is kept, and the free that must follow it");
        assert_eq!(out[0].wire, vec![1; 4], "allocate first");
        assert_eq!(out[1].wire, vec![2; 4], "then the free, once the blob has its share");
    }

    /// A ring's create replays on the context's decoder, because at that moment the ring it makes
    /// does not exist to replay on -- and still dies with it.
    #[test]
    fn a_rings_create_routes_to_the_context_and_dies_with_the_ring() {
        let mut j = Journal::new();
        j.ring_created(1, [1; 4], r(0xaa));
        j.ring(2, [2; 4], r(0xaa));
        let out = j.retained(&Some_(vec![]));
        assert_eq!(out.len(), 2);
        assert!(out[0].ring_key.is_none(), "the create replays before the ring exists");
        assert_eq!(out[1].ring_key, Some(r(0xaa)));
        j.ring_gone(r(0xaa));
        assert!(j.retained(&Some_(vec![])).is_empty(), "both belong to the ring");
    }

    #[test]
    fn the_census_says_what_was_dropped_and_not_merely_how_much() {
        let mut j = Journal::new();
        j.skip(42);
        j.skip(42);
        j.skip(7);
        assert_eq!(j.transient().get(&42), Some(&2));
        assert_eq!(j.transient().get(&7), Some(&1));
    }

    #[test]
    fn ring_state_is_latest_wins_and_dies_with_its_ring() {
        let mut j = Journal::new();
        j.ring_latest(7, [1; 4], Owner::Ring(r(0xaa)), Some(r(0xaa)));
        j.ring_latest(7, [2; 4], Owner::Ring(r(0xaa)), Some(r(0xaa)));
        j.ring_latest(7, [3; 4], Owner::Ring(r(0xbb)), Some(r(0xbb)));
        assert_eq!(j.retained(&Some_(vec![])).len(), 2);
        j.ring_gone(r(0xaa));
        let out = j.retained(&Some_(vec![]));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].ring_key, Some(r(0xbb)));
    }

    /// Two rings' state, both replaying on the context's decoder, must stay two slots.
    ///
    /// Keyed by route instead of owner they would be one slot and the last writer would take the
    /// other ring's, which is how `vkSubmitVirtqueueSeqnoMESA` state would be lost: it names its
    /// ring in its arguments and always routes to 0.
    #[test]
    fn ring_state_of_two_rings_sharing_a_route_stays_apart() {
        let mut j = Journal::new();
        j.ring_latest(7, [0xaa; 4], Owner::Ring(r(0xaa)), None);
        j.ring_latest(7, [0xbb; 4], Owner::Ring(r(0xbb)), None);
        let out = j.retained(&Some_(vec![]));
        assert_eq!(out.len(), 2, "one slot per owner, not per route");
        assert!(out.iter().all(|e| e.ring_key.is_none()), "both replay on the context: {out:?}");
    }

    /// ...and each still dies with its own ring, which is what stops a slot outliving the ring it
    /// names and replaying into "a ring that was never created".
    #[test]
    fn ring_state_sharing_a_route_still_dies_with_its_own_ring() {
        let mut j = Journal::new();
        j.ring_latest(7, [0xaa; 4], Owner::Ring(r(0xaa)), None);
        j.ring_latest(7, [0xbb; 4], Owner::Ring(r(0xbb)), None);
        j.ring_gone(r(0xaa));
        let out = j.retained(&Some_(vec![]));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].wire, vec![0xbb; 4], "the surviving ring's own state");
    }

    #[test]
    fn a_journal_round_trips_through_its_own_format() {
        let k = keys(1);
        let mut j = Journal::new();
        j.created(1, [1, 2, 3, 4, 5, 6], vec![k[0]], Vec::new());
        j.ring(2, [9; 8], r(0xdead_beef));
        let blob = j.export(&Some_(vec![k[0]])).expect("something to say");
        let back = parse(&blob).expect("parses");
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].wire, vec![1, 2, 3, 4, 5, 6]);
        assert!(back[0].ring_key.is_none());
        assert_eq!(back[1].ring_key, Some(r(0xdead_beef)));
    }

    /// The exported stream is in `seq` order whichever container an entry came out of.
    ///
    /// This is the one thing the split could have broken. Recordings live under their buffer,
    /// creates in the vector and reply-stream state in `ring_state`, so the export reads three
    /// containers and the guest must still be told things in the order it said them — a restore
    /// replays this stream. `seq` is one counter advanced once per command, so no two entries
    /// share one and the sort is a total order; this asserts that rather than trusting it.
    #[test]
    fn the_export_is_in_seq_order_across_all_three_containers() {
        let k = keys(3);
        let (buf_a, buf_b) = (k[1], k[2]);
        let mut j = Journal::new();
        // Interleaved on purpose: buffer A, a create, buffer B, A again, then ring state. Held
        // apart by container, these come back out in none of their storage orders.
        j.recorded(10, [1; 4], buf_a, Recording::Resets, Vec::new()); // seq 1
        j.created(20, [2; 4], vec![k[0]], Vec::new()); // seq 2
        j.recorded(11, [3; 4], buf_b, Recording::Resets, Vec::new()); // seq 3
        j.recorded(12, [4; 4], buf_a, Recording::Adds, Vec::new()); // seq 4
        j.ring(30, [5; 4], r(0xfeed)); // seq 5

        let back = parse(&j.export(&Some_(vec![k[0], buf_a, buf_b])).expect("something to say"))
            .expect("parses");
        let seqs: Vec<u64> = back.iter().map(|p| p.seq.0).collect();
        assert_eq!(seqs, vec![1, 2, 3, 4, 5], "the stream is in the order the guest spoke");
        let wires: Vec<&[u8]> = back.iter().map(|p| &p.wire[..]).collect();
        assert_eq!(wires, vec![&[1; 4][..], &[2; 4], &[3; 4], &[4; 4], &[5; 4]]);
        assert!(
            back[0].ring_key.is_none(),
            "a recording replays on the context's own decoder, and carries the 0 to say so"
        );
        assert_eq!(back[4].ring_key, Some(r(0xfeed)));
    }

    /// A journal with every kind of entry in it, for the compaction tests.
    ///
    /// `k` is eight keys: 0-2 are objects that survive, 3-5 objects the guest destroys, 6-7 the
    /// command buffers. What it builds hits every `About` variant, both containers, `ring_state`,
    /// a create kept only by reference from a live entry, and a free kept only by its create.
    fn a_journal_of_everything(k: &[ObjectKey]) -> Journal {
        let mut j = Journal::new();
        j.created(1, [1; 4], vec![k[0]], Vec::new()); // plain live create
        j.created(2, [2; 4], vec![k[3]], Vec::new()); // dead, but referenced below
        j.created(3, [3; 4], vec![k[1]], vec![k[3]]); // drags the dead one in
        j.created(4, [4; 4], vec![k[4]], Vec::new()); // dead and referenced by nothing
        j.created(5, [5; 4], vec![k[6], k[7]], Vec::new()); // the buffers' allocate
        j.mutated(6, [6; 4], vec![k[2]], vec![k[0]]); // a bind into a live object
        j.mutated(7, [7; 4], vec![k[5]], Vec::new()); // a bind into a dead one
        j.undid(8, [8; 4], vec![k[3]], Vec::new()); // a free whose create is kept
        j.undid(9, [9; 4], vec![k[4]], Vec::new()); // a free whose create is not
        j.recorded(10, [10; 4], k[6], Recording::Resets, Vec::new());
        j.recorded(11, [11; 4], k[6], Recording::Adds, vec![k[0]]);
        j.recorded(12, [12; 4], k[7], Recording::Resets, Vec::new());
        j.ring_created(13, [13; 4], r(0xaa));
        j.ring_latest(14, [14; 4], Owner::Ring(r(0xaa)), Some(r(0xaa)));
        j
    }

    /// Compaction changes nothing an export would say. The whole safety property, in one line.
    #[test]
    fn compacting_does_not_change_what_an_export_carries() {
        let k = keys(8);
        let live = Some_(vec![k[0], k[1], k[2], k[6], k[7]]);
        let mut j = a_journal_of_everything(&k);

        let before = j.export(&live).expect("something to say");
        j.compact(&live);
        let after = j.export(&live).expect("still something to say");
        assert_eq!(before, after, "an export must not be able to tell that a compaction happened");
        assert!(j.len() < 14, "and it must actually have dropped something: {}", j.len());
    }

    /// And it changes nothing a LATER export would say either.
    ///
    /// The first test only shows compaction is invisible right now. This one lets the world move
    /// on afterwards -- more objects destroyed, a recording discarded, more commands recorded --
    /// and compares against a twin that was never compacted. If compaction had dropped anything a
    /// later export still needed, only this would catch it.
    #[test]
    fn a_compacted_journal_exports_what_an_uncompacted_one_would_later() {
        let k = keys(8);
        let at_first = Some_(vec![k[0], k[1], k[2], k[6], k[7]]);
        let mut compacted = a_journal_of_everything(&k);
        let mut twin = a_journal_of_everything(&k);

        compacted.compact(&at_first);

        // The world moves on, identically for both.
        for j in [&mut compacted, &mut twin] {
            j.recorded(20, [20; 4], k[6], Recording::Resets, Vec::new());
            j.mutated(21, [21; 4], vec![k[2]], vec![k[1]]);
        }

        // ...and more of it dies: k[1] and one of the buffers are gone by the second export.
        let later = Some_(vec![k[0], k[2], k[6]]);
        assert_eq!(
            compacted.export(&later),
            twin.export(&later),
            "a compaction must not change what a later export carries either"
        );
    }

    #[test]
    fn a_length_the_blob_does_not_have_is_refused() {
        let k = keys(1);
        let mut j = Journal::new();
        j.created(1, [1, 2, 3, 4, 5, 6], vec![k[0]], Vec::new());
        let blob = j.export(&Some_(vec![k[0]])).expect("something to say");
        for n in 0..blob.len() {
            assert!(parse(&blob[..n]).is_err(), "a blob cut at {n} must be refused");
        }
        assert!(parse(&blob).is_ok());
    }

    #[test]
    fn an_empty_journal_says_nothing_rather_than_an_empty_blob() {
        let j = Journal::new();
        assert!(j.export(&Some_(vec![])).is_none());
    }
}
