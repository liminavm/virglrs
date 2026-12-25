// SPDX-License-Identifier: MIT
//! One context's state, taken for a snapshot and put back.
//!
//! What a context needs to be rebuilt differs by renderer: a classic one is its journal and the
//! contents of its resources, a venus one its journal, its sync objects and its device memory. The
//! VMM stores all of it and understands none of it. [`Renderer::context_snapshot`] hands it over
//! as named parts, and the names are the only thing the two sides share, so which context has
//! which parts is decided here and nowhere else.
//!
//! The parts stay apart, rather than being one blob, for two reasons. Device memory runs to
//! hundreds of megabytes and is read straight into the VMM's own buffer. And a rebuild has an
//! order that spans both sides: the VMM creates blobs between a journal's commands, and the
//! renderer writes contents between the last command and the first ring that starts.
//!
//! A restore is [`Renderer::context_restore_begin`], then [`Renderer::replay_upto`] as the VMM's
//! own rebuild reaches each point the journal was fenced at, then
//! [`Renderer::context_restore_end`]; and, when every context is through that,
//! [`Renderer::context_restore_contents`].

use crate::ids::ContextId;
use crate::renderer::{Bound, Error, Renderer};
use crate::venus::cs::ObjectId;

/// What the VMM files a part under. Opaque to it; the numbers are in snapshot files, so one is
/// never given a second meaning.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PartName {
    /// Which kind of part.
    pub tag: u32,
    /// Which one of its kind, for a kind with several.
    pub key: u64,
}

/// The kinds of part, spelled once as what the renderer means and once as what the file says.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// The commands to run again.
    Journal,
    /// Which fences were signaled and how far each timeline had counted.
    Sync,
    /// The bytes of one `VkDeviceMemory`.
    Memory(ObjectId),
    /// The bytes of a classic context's resources.
    Content,
}

impl Kind {
    fn name(self) -> PartName {
        match self {
            Kind::Journal => PartName { tag: 1, key: 0 },
            Kind::Sync => PartName { tag: 2, key: 0 },
            Kind::Memory(id) => PartName { tag: 3, key: id.0 },
            Kind::Content => PartName { tag: 4, key: 0 },
        }
    }

    fn from_name(name: PartName) -> Result<Kind, Error> {
        match name {
            PartName { tag: 1, key: 0 } => Ok(Kind::Journal),
            PartName { tag: 2, key: 0 } => Ok(Kind::Sync),
            PartName { tag: 3, key } => Ok(Kind::Memory(ObjectId(key))),
            PartName { tag: 4, key: 0 } => Ok(Kind::Content),
            _ => Err(Error::UnknownPart(name)),
        }
    }
}

/// One part, as the VMM hands it back.
#[derive(Clone, Copy, Debug)]
pub struct Part<'a> {
    pub name: PartName,
    pub bytes: &'a [u8],
}

/// Where a snapshot's parts go.
pub trait PartSink {
    /// A part the renderer has already made.
    fn part(&mut self, name: PartName, bytes: Vec<u8>);

    /// A part of `len` bytes that `fill` writes, into memory the sink provides. The part is kept
    /// only if `fill` answers true.
    fn part_filled_by(
        &mut self,
        name: PartName,
        len: usize,
        fill: &mut dyn FnMut(&mut [u8]) -> bool,
    );
}

/// What was taken of a context that can be snapshotted.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Captured {
    /// Parts handed to the sink. Zero is a context with nothing to rebuild.
    pub parts: u32,
    /// Pieces of its contents that could not be read, and are not in the snapshot.
    pub unread: u32,
    /// The guest's stream had already poisoned the context. Its state is taken all the same: the
    /// guest still holds its resources, and a rebuild without them fails for the whole VM.
    pub poisoned: bool,
}

/// Why a context's state cannot be taken.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NotSnapshottable {
    /// No context under that id.
    NoContext,
    /// A native context's state is the host kernel's, and the kernel does not give it out.
    Native,
}

impl std::fmt::Display for NotSnapshottable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            NotSnapshottable::NoContext => "no such context",
            NotSnapshottable::Native => "a native context's state is the host kernel's",
        })
    }
}

/// What one step of a rebuild put back, and what it did not.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Rebuilt {
    /// Contents and sync states put back.
    pub contents: u32,
    /// Contents and sync states that could not be. The objects are blank, or in another state.
    pub contents_lost: u32,
    /// Journaled commands that could not be used or were never fed. The guest holds what they
    /// made, so the context is not the one that was snapshotted.
    pub commands_lost: u64,
}

impl Renderer {
    /// Take one context's state, handing each part of it to `sink`.
    ///
    /// Call [`Renderer::settle_video`] first, once for the whole snapshot.
    pub fn context_snapshot(
        &mut self,
        ctx: ContextId,
        sink: &mut dyn PartSink,
    ) -> Result<Captured, NotSnapshottable> {
        let mut took = Captured::default();
        let venus = match self.bound(ctx).map_err(|_| NotSnapshottable::NoContext)? {
            Bound::Venus(_) => true,
            Bound::Classic(_) => false,
            Bound::Native(_) => return Err(NotSnapshottable::Native),
            // It answers no command, so nothing was ever built in it.
            Bound::Unserved => return Ok(took),
        };
        // A venus context that retained nothing has no memory and no sync objects either: each
        // of them is made by a command its journal keeps.
        let Some(journal) = self.journal_export(ctx) else { return Ok(took) };
        took.poisoned = self.context_poisoned(ctx);
        sink.part(Kind::Journal.name(), journal);
        took.parts += 1;
        if !venus {
            if let Some((bytes, account)) = self.vrend_content_export(ctx) {
                sink.part(Kind::Content.name(), bytes);
                took.parts += 1;
                took.unread += account.skipped;
            }
            return Ok(took);
        }
        match self.venus_sync_export(ctx) {
            Ok(bytes) => {
                sink.part(Kind::Sync.name(), bytes);
                took.parts += 1;
            }
            Err(e) => {
                eprintln!("[virglrs] ctx {ctx}: sync state not taken: {e}");
                took.unread += 1;
            }
        }
        let census = match self.venus_memory_census(ctx) {
            Ok(census) => census,
            Err(e) => {
                eprintln!("[virglrs] ctx {ctx}: device memory not taken: {e}");
                took.unread += 1;
                return Ok(took);
            }
        };
        for memory in census {
            let mut read = false;
            let len = usize::try_from(memory.size).expect("an allocation this process holds");
            sink.part_filled_by(Kind::Memory(memory.id).name(), len, &mut |buf| {
                match self.venus_memory_read(ctx, memory.id, buf) {
                    Ok(_) => read = true,
                    Err(e) => eprintln!(
                        "[virglrs] ctx {ctx}: memory {} ({len} bytes) not taken: {e}",
                        memory.id.0
                    ),
                }
                read
            });
            if read {
                took.parts += 1;
            } else {
                took.unread += 1;
            }
        }
        Ok(took)
    }

    /// Begin rebuilding a fresh context from its parts. Nothing runs until
    /// [`Renderer::replay_upto`] says how far, because what the commands name is created on the
    /// VMM's side as its own rebuild goes on.
    ///
    /// Refused for a part this renderer has no meaning for: leaving one out would be a loss nobody
    /// is told of.
    pub fn context_restore_begin(
        &mut self,
        ctx: ContextId,
        parts: &[Part<'_>],
    ) -> Result<(), Error> {
        let venus = match self.bound(ctx)? {
            Bound::Venus(_) => true,
            Bound::Classic(_) => false,
            Bound::Native(_) | Bound::Unserved => return Err(Error::RendererUnimplemented),
        };
        let mut journal = None;
        for part in parts {
            match (Kind::from_name(part.name)?, venus) {
                (Kind::Journal, _) if journal.is_none() => journal = Some(part.bytes),
                (Kind::Sync | Kind::Memory(_), true) | (Kind::Content, false) => {}
                _ => return Err(Error::UnknownPart(part.name)),
            }
        }
        self.replay_begin(ctx)?;
        if let Some(bytes) = journal {
            self.journal_restore(ctx, bytes)?;
        }
        Ok(())
    }

    /// Run what is left of a context's journal, put back its memory and its sync states, and let
    /// its rings start -- in that order, since a ring goes on at once with whatever the guest left
    /// in it, and may read the one or wait on the other.
    pub fn context_restore_end(
        &mut self,
        ctx: ContextId,
        parts: &[Part<'_>],
    ) -> Result<Rebuilt, Error> {
        let mut done = Rebuilt::default();
        // Held, not returned: a context whose feed stopped still has to leave its rebuild.
        let fed = self.replay_upto(ctx, u64::MAX);
        for part in parts {
            let Kind::Memory(id) = Kind::from_name(part.name)? else { continue };
            match self.venus_memory_write(ctx, id, part.bytes) {
                Ok(_) => done.contents += 1,
                Err(_) => done.contents_lost += 1,
            }
        }
        for part in parts.iter().filter(|p| p.name == Kind::Sync.name()) {
            match self.venus_sync_restore(ctx, part.bytes) {
                Ok(account) => {
                    done.contents += account.agreed + account.applied;
                    done.contents_lost += account.failed.len() as u32;
                }
                Err(e) => {
                    eprintln!("[virglrs] ctx {ctx}: sync state not put back: {e}");
                    done.contents_lost += 1;
                }
            }
        }
        done.commands_lost = self.replay_end(ctx)?;
        fed?;
        Ok(done)
    }

    /// Put back what a context's resources held. For after every context's
    /// [`Renderer::context_restore_end`]: contexts share resources, and a journal may still make
    /// one that another context's contents name.
    pub fn context_restore_contents(
        &mut self,
        ctx: ContextId,
        parts: &[Part<'_>],
    ) -> Result<Rebuilt, Error> {
        let mut done = Rebuilt::default();
        for part in parts.iter().filter(|p| p.name == Kind::Content.name()) {
            let account = self.vrend_content_restore(ctx, part.bytes)?;
            done.contents += account.entries;
            done.contents_lost += account.skipped;
        }
        Ok(done)
    }
}
