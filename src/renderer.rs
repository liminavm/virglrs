// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! The renderer root: the resource table, the context table, and fence tracking.
//!
//! Everything the renderer owns hangs off one `Renderer` reached through the shim's single
//! `static`. There are no file-scope mutables and no implicit current context -- `force_ctx_0`,
//! the C's implicit global, is a no-op here because nothing reads such a thing.

use crate::abi::{GuestIov, VmmPtr};
use crate::config::{CapsetId, Config};
use crate::embedder::Embedder;
use crate::fence::{FenceSink, Retirement};
use crate::guest_mem::{GuestMap, Iov, PixelSource};
use crate::ids::{
    BlobId, ClientFenceId, ContextId, FenceId, ResourceHandle, RingId, RingIdx, SurfaceId,
};
use crate::venus;
use crate::venus::context::Submitted;
use crate::venus::cs::ObjectId;
use crate::venus::driver::{Allocation, Answered, Exported, MemoryError, Storage};
use crate::venus::objects::ObjectKey;
use crate::venus::ring::ResourceBytes;
use crate::venus::vkr::ContextKey;
use crate::vrend;
use crate::vrend::content;
use crate::vrend::context::Guest;
use crate::vrend::proto::Box3;
use crate::vrend::resource::{Args as ClassicArgs, Refusal};
use crate::vrend::transfer;
use crate::vrend::vrend::{ClaimRefused, ReplayRefused};
use std::os::fd::{AsFd, OwnedFd};
#[cfg(test)]
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd};
use std::sync::{Arc, RwLock};

/// Why a call failed.
///
/// Named causes, not error codes: the C ABI answers in `errno`, and translating to it is the
/// shim's job -- see `ffi::errno`. A Rust caller gets to tell "that id is already live" from
/// "there is no renderer for that capset" without consulting a table of negative integers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// The guest reused a resource handle that is still live.
    ResourceExists,
    /// No resource under that handle.
    NoResource,
    /// The resource is live, but not attached to the context that named it.
    NotAttached,
    /// The guest reused a context id that is still live.
    ContextExists,
    /// No context under that id.
    NoContext,
    /// The context bound a capset this build was not initialized to serve.
    RendererAbsent,
    /// The context bound a capset no build serves yet.
    RendererUnimplemented,
    /// The resource has no descriptor another process could import it by: this host mints its
    /// storage rather than exporting it, or the resource has no presentable storage at all.
    ///
    /// Not a failure to report. A VMM asks this of every resource it is about to publish and
    /// handles "no descriptor" as a matter of course -- rutabaga reads it as "no handle" and
    /// carries on -- so it is an answer, and the renderer says which answer rather than a
    /// generic refusal a caller would have to guess the meaning of.
    NotExportable,
    /// The stream violated the protocol; its context is poisoned and accepts nothing further.
    Poisoned,
    /// A submission waited on a ring that is not running in that context.
    NoRing,
    /// Nothing is allocated under that id in that context.
    NoAllocation,
    /// The allocation exists but the driver would not map it; see [`MemoryError::NotMappable`].
    NotMappable,
    /// A restore carries more bytes than the allocation it is being put back into holds; see
    /// [`MemoryError::LargerThanAllocation`].
    ContentLargerThanAllocation,
    /// The allocation is already published as some other resource's blob. A memory backs one
    /// blob: two resources over one storage is a state neither of them could detect.
    AlreadyExported,
    /// The host cannot address the allocation, so there is nothing to publish into the guest.
    NotHostVisible,
    /// The blob is larger than the allocation behind it. Mapping it would publish whatever
    /// follows the allocation in this process.
    BlobLargerThanAllocation,
    /// An import of zero bytes, which names no memory.
    ZeroSize,
    /// An shm descriptor the host could not map. A resource whose memory we cannot reach is one
    /// no ring can live in, so this fails at import rather than at the first command that needs
    /// it -- the guest gets the refusal while it is still holding the thing that caused it.
    Unmappable,
    /// vrend refused to create a classic resource, for the reason given.
    ClassicRefused(Refusal),
    /// vrend refused to publish the resource a classic context described, for the reason given.
    ClaimRefused(ClaimRefused),
    /// A classic transfer did not happen, for the reason given.
    Transfer(transfer::Error),
    /// A restore was handed something that is not a classic content blob.
    MalformedContent(content::Malformed),
    /// A restore was handed something that is not a venus sync blob.
    MalformedSync(venus::sync::Malformed),
    /// A restore was handed a journal its renderer would not read, or fed one to a context that
    /// is not being rebuilt, for the reason given.
    JournalRefused(&'static str),
    /// A restore was handed a part of a snapshot this renderer has no meaning for, or none for
    /// this kind of context.
    UnknownPart(crate::snapshot::PartName),
    /// The host memory budget refused memory a context asked the host to mint.
    OverBudget(crate::budget::Refused),
    /// A native context refused what the guest asked of it, for the reason given.
    Native(crate::drm::Refused),
    /// The host would not mint the surface the embedder asked for.
    SurfaceRefused,
    /// Rows handed to a surface are not laid out as the surface is: another pitch, another
    /// height, or fewer bytes than that many rows hold.
    SurfaceLayout,
    /// The surface would not take the rows: it would not lock, or has no base address.
    SurfaceUnwritable,
}

/// A native context's refusal, said where the guest's operator will see it, as the renderer's
/// error. Not under [`crate::REFUSED`]: the context is not finished, only the submission.
fn native_refused(ctx: ContextId, r: crate::drm::Refused) -> Error {
    eprintln!("[virglrs] ctx {ctx}: native: {r}");
    Error::Native(r)
}

/// A read or a write of an allocation's bytes, in the renderer's vocabulary. One function for
/// both, because a route one of them refuses is a route the other refuses for the same reason.
fn memory_error(e: MemoryError) -> Error {
    match e {
        MemoryError::NoSuchAllocation => Error::NoAllocation,
        MemoryError::NotMappable => Error::NotMappable,
        MemoryError::LargerThanAllocation => Error::ContentLargerThanAllocation,
    }
}

/// An export's refusals in the renderer's vocabulary, for the reason [`venus_error`] gives.
fn export_error(e: venus::driver::ExportError) -> Error {
    use venus::driver::ExportError as E;
    match e {
        E::NoSuchAllocation => Error::NoAllocation,
        E::AlreadyExported => Error::AlreadyExported,
        E::NotHostVisible => Error::NotHostVisible,
        E::LargerThanAllocation => Error::BlobLargerThanAllocation,
        E::NotMappable => Error::NotMappable,
    }
}

/// venus's own refusals in the renderer's vocabulary. One function, because every venus entry
/// point owes the same translation and a second copy is a second chance to disagree.
fn venus_error(e: venus::vkr::Error) -> Error {
    match e {
        venus::vkr::Error::NoContext => Error::NoContext,
        venus::vkr::Error::NoRing => Error::NoRing,
        venus::vkr::Error::Poisoned => Error::Poisoned,
        venus::vkr::Error::NotReplaying => Error::JournalRefused(venus::context::NOT_REPLAYING),
        venus::vkr::Error::JournalRefused(why) => Error::JournalRefused(why),
    }
}

/// A classic replay step's refusal, as the renderer reports it.
fn replay_error(e: ReplayRefused) -> Error {
    match e {
        ReplayRefused::NoContext => Error::NoContext,
        ReplayRefused::NotReplaying => Error::JournalRefused(vrend::context::NOT_REPLAYING),
        ReplayRefused::Poisoned => Error::Poisoned,
        ReplayRefused::JournalRefused(why) => Error::JournalRefused(why),
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Error::ResourceExists => "that resource handle is already live",
            Error::NoResource => "no such resource",
            Error::NotAttached => "the resource is not attached to that context",
            Error::ContextExists => "that context id is already live",
            Error::NoContext => "no such context",
            Error::RendererAbsent => "this build was not initialized to serve that capset",
            Error::RendererUnimplemented => "no renderer serves that capset yet",
            Error::OverBudget(_) => "the host memory budget refused the allocation",
            Error::NotExportable => "the resource has no descriptor to export",
            Error::Poisoned => "the context is poisoned",
            Error::NoRing => "no such running ring in that context",
            Error::NoAllocation => "no such allocation in that context",
            Error::NotMappable => "that allocation cannot be mapped for reading",
            Error::AlreadyExported => "that allocation is already published as a blob",
            Error::NotHostVisible => "that allocation is not addressable by the host",
            Error::BlobLargerThanAllocation => "the blob is larger than the allocation behind it",
            Error::ContentLargerThanAllocation => {
                "the restored contents are larger than the allocation they go back into"
            }
            Error::ZeroSize => "an import of zero bytes names no memory",
            Error::Unmappable => "that shm descriptor could not be mapped",
            Error::SurfaceRefused => "the host would not mint that surface",
            Error::SurfaceLayout => "the rows are not laid out as the surface is",
            Error::SurfaceUnwritable => "the surface would not take the rows",
            Error::ClassicRefused(r) => return write!(f, "vrend refused the resource: {r}"),
            Error::ClaimRefused(r) => return write!(f, "vrend refused the blob: {r}"),
            Error::Transfer(e) => return write!(f, "the transfer failed: {e}"),
            Error::MalformedContent(m) => return write!(f, "the contents were refused: {m}"),
            Error::MalformedSync(m) => return write!(f, "the sync state was refused: {m}"),
            Error::JournalRefused(why) => return write!(f, "the journal was refused: {why}"),
            Error::UnknownPart(name) => {
                let crate::snapshot::PartName { tag, key } = name;
                return write!(f, "part {tag}:{key} of the snapshot means nothing to this context");
            }
            Error::Native(r) => return write!(f, "the native context refused: {r}"),
        };
        f.write_str(s)
    }
}

impl std::error::Error for Error {}

/// Where a blob's storage comes from.
///
/// The wire discriminates on `blob_id == 0`, one magic number standing between two operations that
/// have nothing in common: one asks this renderer to supply memory, the other names memory a
/// context already holds and asks for it to be published. Naming them separates the two, and
/// carries the context the id means something in -- without which the id names nothing at all.
///
/// What a nonzero id names is the *context's* to say, and there is nothing in the number to tell
/// the two cases apart: in a venus context it is a `VkDeviceMemory` the guest allocated, and in a
/// classic one it is a resource that context's own command stream described with
/// `PIPE_RESOURCE_CREATE`. So this says what the guest said -- a context and an id -- and
/// [`Renderer::resource_create_blob`] resolves it against the context's capset, which is the only
/// place that knows. What it resolves *to* is spelled out: see [`BlobStorage`] and [`Backing`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlobSource {
    /// The guest's own pages, described by the resource's iov: there is nothing host-side to
    /// mint or to publish.
    Guest,
    /// `ctx` asks the host for memory it does not yet have -- the shared memory a venus ring or
    /// reply stream lives in. The context is named because it pays: minted pages are host memory
    /// held on a guest's behalf, and a guest that could mint them for free could take the host
    /// past any cap.
    HostMinted { ctx: ContextId },
    /// A context publishes something it already holds, under the id it holds it by.
    InContext { ctx: ContextId, id: BlobId },
}

/// Host memory the guest maps, or a handle a context exported.
///
/// `blob_flags` stays a bare integer until the blob path is served: naming its values means
/// rejecting the ones we do not know, and a rejection nothing exercises is a rejection nobody has
/// checked. The ABI's `blob_mem` is not here at all: all it decides is which [`BlobSource`] this
/// is, and the shim spends it deciding that.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BlobDesc {
    pub blob_flags: u32,
    pub source: BlobSource,
    pub size: u64,
}

impl std::fmt::Display for BlobDesc {
    /// What the guest asked for, in the renderer's own words -- for a caller that has to explain
    /// a refusal to somebody. Not the ABI's fields: `blob_mem` and `blob_flags` say which of
    /// these two things was asked for and are already spent by the time anyone reads this.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.source {
            BlobSource::Guest => write!(f, "{} bytes of the guest's own pages", self.size),
            BlobSource::HostMinted { ctx } => {
                write!(f, "{} bytes of new host memory for ctx {ctx}", self.size)
            }
            BlobSource::InContext { ctx, id } => {
                write!(f, "{} bytes of ctx {ctx}'s blob {id}", self.size)
            }
        }
    }
}

/// Which memory an imported blob lives in.
///
/// Named, where [`BlobDesc`]'s `blob_mem` is not, because the import path has a defined
/// accept-set: the C refuses everything outside it, so there is a rejection here to check. The two
/// sets differ -- `BLOB_MEM_GUEST` and `BLOB_MEM_HOST3D_GUEST` are creatable but not importable --
/// which is exactly the distinction a bare `u32` in this position would lose.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlobMem {
    Host3d,
    GuestVram,
}

/// What kind of descriptor an import arrived on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FdType {
    DmaBuf,
    Opaque,
    Shm,
}

/// An imported blob as the VMM described it -- everything except the descriptor itself, which is
/// passed separately because passing it is a transfer of ownership and the type says so.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ImportDesc {
    pub blob_mem: BlobMem,
    pub fd_type: FdType,
    pub size: u64,
}

/// A refused import, handing the descriptor back to the caller that still owns it.
///
/// An import that fails must not close the descriptor: the caller passed it expecting the transfer
/// to happen only on success, and a caller that then closes what we already closed is corrupting
/// whatever has since been opened under that number. Returning it in the error makes forgetting
/// impossible -- there is no path that yields an `Err` without also yielding the descriptor.
#[derive(Debug)]
pub struct Rejected {
    pub error: Error,
    pub fd: OwnedFd,
}

/// Memory this renderer minted for a blob, and the descriptor that names it.
///
/// Only a [`BlobSource::HostMinted`] blob has one; an export names memory that already exists, and
/// minting for it would hand the guest fresh zeroed pages where it expected a `VkDeviceMemory`'s
/// contents.
///
/// The descriptor is kept rather than closed. The C hands it straight to the VMM in `out_blob` and
/// keeps only the mapping; there is no `out_blob` here yet, and closing it now would make the
/// export path impossible to add without re-plumbing this.
pub struct HostShm {
    pub fd: OwnedFd,
    pub map: Arc<GuestMap>,
}

impl HostShm {
    /// Mint `len` bytes for a blob, rounded up to whole pages, and charge them.
    ///
    /// Mirrors the C's `vkr_context_create_resource_from_shm`, which charges nothing: the pages
    /// are the host's all the same, and a guest minting them in a loop would otherwise hold host
    /// memory no cap sees. The charge goes into the mapping, so it is credited when the last
    /// share of the pages goes -- a running ring holds one past the resource's unref.
    fn mint(
        handle: ResourceHandle,
        len: u64,
        charge: impl FnOnce(u64) -> Result<crate::budget::Charge, Error>,
    ) -> Result<HostShm, Error> {
        let len = usize::try_from(len)
            .ok()
            .and_then(crate::guest_mem::page_round)
            .ok_or(Error::Unmappable)?;
        let charge = charge(len as u64)?;
        match crate::guest_mem::anonymous_shm(len, "virglrs-shmem") {
            Ok((fd, map)) => Ok(HostShm { fd, map: Arc::new(map.charged(charge)) }),
            Err(e) => {
                eprintln!("[virglrs] resource {handle}: cannot mint {len} shm bytes: {e}");
                Err(Error::Unmappable)
            }
        }
    }
}

/// What a blob resource's bytes are. Exactly one of these, decided when the blob is created and
/// never revisited: every path that asks about a blob's bytes -- who may reach them, where they
/// are, whether they are a surface -- is one match on this.
pub enum BlobStorage {
    /// The guest's own pages, described by the resource's iov. Nothing host-side to publish.
    Guest,
    /// Memory this renderer minted for the blob, which the guest asked the host to supply.
    Minted(HostShm),
    /// A share of storage a venus allocation was published from -- a surface, a descriptor, or
    /// pages this renderer minted. Holding it is what makes the resource resolvable from any
    /// context the guest attached it to, and what keeps the bytes alive for as long as the
    /// resource stands, including after the context that minted them is gone. `published` is what
    /// the exporter could offer, decided at the export.
    Shared { storage: Storage, published: Published, from: Exporter },
    /// A share of a buffer a native context made. The context names it for its commands; this
    /// keeps it for mapping and export, and keeps it alive past the context.
    Native(crate::drm::Buffer),
}

/// What a shared blob offers the guest: an address to map, or a buffer to share and no address.
///
/// The distinction is the storage's, settled at the export, and it is a shape rather than an
/// address that might be zero -- see [`crate::venus::driver::Exported`]. Every path that wants to
/// hand the VMM a mapping matches on this, so there is no arm for storage that has none and no
/// way to publish `0` as though it were somewhere.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Published {
    /// The host has an address, and `caching` is how it reaches the bytes through it. The guest's
    /// mapping has to be no weaker.
    Mapped { caching: Caching },
    /// The host holds a descriptor and no address. The blob can be shared and not mapped.
    Descriptor,
}

/// `VIRTGPU_BLOB_FLAG_USE_MAPPABLE`: the guest means to map the blob into its own address space.
pub const BLOB_FLAG_USE_MAPPABLE: u32 = 1;

/// The allocation a blob was exported from: whose it is, and which object it was.
///
/// One value rather than a context beside a key, because neither means anything without the other:
/// an [`ObjectKey`] indexes one context's arena, so the same key names a different object in every
/// other context. Passing them separately would let a caller ask one context's table about another
/// context's key and get a confident wrong answer.
///
/// Both halves are generational, and for one reason: a blob outlives what it was exported from.
/// The object goes when the guest frees it, and the context goes when the guest destroys it -- and
/// the VMM is free to stand a new context up under the same id straight afterwards. A bare
/// [`ContextId`] here would let that new context find this blob among its own and be told about an
/// allocation belonging to a guest that is gone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Exporter {
    pub ctx: ContextKey,
    pub key: ObjectKey,
}

/// How a guest may cache memory the host published to it.
///
/// Decided by how the *host* reaches the same bytes: the guest's mapping has to be no weaker.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Caching {
    /// Write-back, coherent without explicit flushes.
    Cached,
    /// Write-combining: the guest must not read back through the cache.
    WriteCombining,
}

/// How a surface handed to an embedder is laid out, as its importer needs it.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SurfaceShape {
    pub width: u32,
    pub height: u32,
    pub format: crate::surface::PixelFormat,
    pub bytes_per_row: u32,
}

#[cfg(target_os = "macos")]
impl SurfaceShape {
    /// The shape `surface` has, or `None` for a planar one, which has no single shape.
    fn of(surface: &crate::surface::Surface) -> Option<SurfaceShape> {
        Some(SurfaceShape {
            width: surface.width(),
            height: surface.height(),
            format: surface.pixel_format()?,
            bytes_per_row: surface.bytes_per_row(),
        })
    }
}

/// What a surface lent to an embedder is, as its importer needs it: [`SurfaceShape`], and the
/// picture with two planes that shape has no format for.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LentShape {
    pub width: u32,
    pub height: u32,
    /// `NV12` for a surface of two planes, one or two 8-bit channels each.
    pub drm_fourcc: crate::vrend::formats::DrmFourcc,
    /// The first plane's, where there are planes. An importer lays a texture over a plane at the
    /// plane's own pitch, which the surface knows.
    pub bytes_per_row: u32,
}

#[cfg(target_os = "macos")]
impl LentShape {
    /// `None` for a layout no importer is told how to read.
    fn of(surface: &crate::surface::Surface) -> Option<LentShape> {
        let (drm_fourcc, bytes_per_row) = match SurfaceShape::of(surface) {
            Some(shape) => (shape.format.drm_fourcc(), shape.bytes_per_row),
            None => (surface.planar_format()?.drm_fourcc(), surface.plane(0)?.1),
        };
        Some(LentShape {
            width: surface.width(),
            height: surface.height(),
            drm_fourcc,
            bytes_per_row,
        })
    }
}

/// A blob resource's home in this process, as a VMM needs it to publish the blob to its guest.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostMapping {
    /// Where it starts.
    pub addr: usize,
    /// How far it runs. Not the blob's requested size but the mapping's own extent, taken from
    /// whatever owns the memory -- which is the only thing that knows how much of it there is.
    pub size: u64,
    pub caching: Caching,
}

/// What a resource is backed by. A resource is exactly one of these for its whole life; the C
/// keeps overlapping fields and a set of flags saying which are meaningful.
pub enum Backing {
    /// Created from `virgl_renderer_resource_create` -- a classic texture or buffer. Its host
    /// side, when this build serves vrend, is vrend's under the same handle.
    ///
    /// `surface` is a share of the IOSurface that host side's storage is, when it is one, taken
    /// at the create because that is when the surface is minted and there is no later moment one
    /// appears. It is what a venus context imports the resource by: a share held here resolves
    /// without asking vrend's table, which is what lets a compositor keep a client's last frame
    /// after the client's context is gone.
    Classic { args: ClassicArgs, surface: Option<Arc<dyn crate::surface::Held>> },
    /// Created from `virgl_renderer_resource_create_blob`. `desc` is what the guest asked for;
    /// `storage` is what it got, settled once at the create -- see [`BlobStorage`].
    Blob { desc: BlobDesc, storage: BlobStorage },
    /// Imported from a descriptor the VMM opened and handed over. The resource owns it now, and
    /// closing it is what dropping this does.
    ///
    /// `map` is `Some` exactly when `desc.fd_type` is [`FdType::Shm`], and it is established at
    /// the one place that builds this variant so no other code has to keep the two in step. Only
    /// shm is host-addressable: a dma-buf or an opaque handle names memory belonging to a driver,
    /// which the host reaches through Vulkan and never through a pointer.
    Imported { desc: ImportDesc, fd: OwnedFd, map: Option<Arc<GuestMap>> },
    /// A surface this renderer minted for the embedder, which renders into it with a renderer of
    /// its own (limina's Metal transport). Every context sees it as a share of that surface, the
    /// way it sees a classic resource's: vrend adopts it as a texture's storage, venus imports it.
    /// Nothing maps it, because the embedder's renderer is the only one that writes it.
    Embedder { surface: Arc<dyn crate::surface::Held> },
}

pub struct Resource {
    pub handle: ResourceHandle,
    /// The claim on vrend's half of this resource, when this build has a vrend to hold one.
    ///
    /// It carries no data and is never read: dropping it is its whole purpose. Vrend keeps the
    /// host storage under this handle, and this is what says that storage lives exactly as long as
    /// the entry holding it -- so an id is free again the moment this table lets go of it, by
    /// whatever route. See [`crate::vrend::resource::Claim`].
    pub host: Option<crate::vrend::resource::Claim>,
    pub backing: Backing,
    /// The guest pages behind the resource, when it has any. Owned by the VMM, valid until it
    /// detaches them; we keep the description, never a copy.
    pub iov: Vec<GuestIov>,
    /// The VMM's opaque per-resource token (`resource_set_priv`/`get_priv`).
    pub priv_: VmmPtr,
    /// Contexts this resource is attached to. A resource outlives the contexts that used it, so
    /// this is what says whether an unref may actually free it.
    pub attached: Vec<ContextId>,
    /// This resource's storage imported into native contexts, for one that is not a native
    /// buffer itself (which keeps its own). Owned here so it goes with the resource.
    pub native_imports: crate::drm::Imports,
}

// The resource table is shared with every ring thread, so it must be safe to read from more than
// one at a time. Checked by the compiler rather than asserted in prose: a raw pointer or a `Cell`
// appearing anywhere under `Resource` names itself here instead of at the refactor that assumed it.
const _: () = {
    const fn is_send_sync<T: Send + Sync>() {}
    is_send_sync::<crate::Map<ResourceHandle, Resource>>();
};

/// The resource table answering the only question venus asks of it.
///
/// On the table rather than on `Renderer`, because a venus submission needs the renderer's venus
/// state mutably and its resources shared at the same time. Those are sibling fields, so the
/// borrow is only disjoint if each is named separately -- a trait on the whole struct would make
/// every submission borrow all of it.
impl venus::ring::ShmResources for crate::Map<ResourceHandle, Resource> {
    fn shm(&self, handle: ResourceHandle) -> Option<Arc<GuestMap>> {
        self.get(&handle)?.shm().map(Arc::clone)
    }

    fn bytes(&self, ctx: ContextId, handle: ResourceHandle) -> Option<ResourceBytes> {
        let Some(res) = self.get(&handle) else {
            eprintln!("[virglrs] ctx {}: resource {handle:?} is not in the table", ctx.get());
            return None;
        };
        // What the guest kernel attached, which is the decision virtio-gpu already made about
        // who may reach this resource. Gating on it delegates that decision rather than inventing
        // a second one; gating on who *created* the resource invents a rule the protocol has not
        // got, and a compositor importing a client's buffer trips over it. Every kind of backing
        // is behind it, a ring's shared memory included: a ring is the one resource a context
        // reads *from*, and the one it must least be able to reach by guessing a handle.
        if !res.attached.contains(&ctx) {
            eprintln!(
                "[virglrs] ctx {}: resource {handle:?} is not attached to this context",
                ctx.get(),
            );
            return None;
        }
        if let Some(map) = res.shm() {
            return Some(ResourceBytes::Host(Arc::clone(map)));
        }
        match &res.backing {
            Backing::Blob { storage, .. } => match storage {
                // A share resolves for anyone holding it: no table is asked.
                BlobStorage::Shared { storage, .. } => Some(ResourceBytes::Shared(storage.clone())),
                BlobStorage::Minted(_) => unreachable!("answered as shared memory above"),
                // Another context reaches a native buffer through its dma-buf, which the
                // import is the native context's to make.
                BlobStorage::Native(_) => {
                    eprintln!(
                        "[virglrs] ctx {}: resource {handle:?} is a native buffer, which only its \
                         own context can use",
                        ctx.get(),
                    );
                    None
                }
                BlobStorage::Guest => {
                    eprintln!(
                        "[virglrs] ctx {}: resource {handle:?} is a blob with no host storage",
                        ctx.get(),
                    );
                    None
                }
            },
            // A classic resource whose storage is an IOSurface lends a share of it, which is how
            // a GL client's window buffer reaches the Vulkan compositor importing it. The share
            // travels, never the surface's id: an id names whatever the system last minted under
            // it, so an import holding one would resolve to a stranger's surface the moment this
            // resource died. Anything else classic is a GL object with no host address at all.
            Backing::Classic { surface, .. } => match surface {
                Some(held) => Some(ResourceBytes::Shared(Storage::lent(Arc::clone(held)))),
                None => {
                    eprintln!(
                        "[virglrs] ctx {}: resource {handle:?} is a classic resource with no \
                         IOSurface storage, so there is nothing to import",
                        ctx.get(),
                    );
                    None
                }
            },
            Backing::Embedder { surface } => {
                Some(ResourceBytes::Shared(Storage::lent(Arc::clone(surface))))
            }
            Backing::Imported { .. } => {
                eprintln!(
                    "[virglrs] ctx {}: resource {handle:?} is not host-addressable",
                    ctx.get(),
                );
                None
            }
        }
    }
}

/// The resource table answering what vrend asks of the guest side: whether a context may reach
/// a resource, and the pages behind it. Attachment is the gate here for the reason it is in
/// `ShmResources`: it is the decision virtio-gpu already made.
impl Guest for crate::Map<ResourceHandle, Resource> {
    fn attached(&self, ctx: ContextId, handle: ResourceHandle) -> bool {
        self.get(&handle).is_some_and(|r| r.attached.contains(&ctx))
    }

    fn pages(&self, ctx: ContextId, handle: ResourceHandle) -> Option<Iov<'_>> {
        let r = self.get(&handle)?;
        if !r.attached.contains(&ctx) || r.iov.is_empty() {
            return None;
        }
        Some(Iov::new(&r.iov))
    }

    fn blob_pixels(&self, ctx: ContextId, handle: ResourceHandle) -> Option<PixelSource<'_>> {
        let r = self.get(&handle)?;
        if !r.attached.contains(&ctx) {
            return None;
        }
        let Backing::Blob { storage, .. } = &r.backing else {
            // Only a blob is typed after the fact; a classic resource was made from a description
            // and has never been in the state this answers for.
            return None;
        };
        match storage {
            // The guest's own pages. `iov` is the VMM's list, borrowed for this call only.
            BlobStorage::Guest => {
                (!r.iov.is_empty()).then(|| PixelSource::Scattered(Iov::new(&r.iov)))
            }
            BlobStorage::Minted(h) => Some(PixelSource::Mapped(&h.map)),
            // `pixels()` is `None` for a surface, which is not a gap: a surface is adopted whole
            // and the texture's storage becomes it, so reading its bytes here would mint exactly
            // the copy the adopt exists to avoid.
            BlobStorage::Shared { storage, .. } => storage.pixels(),
            BlobStorage::Native(_) => None,
        }
    }
}

impl Resource {
    /// The host mapping of this resource, for the only backing that has one.
    ///
    /// Cloning the `Arc` is how a ring takes a share of it: the resource stops being the sole
    /// owner, so a guest that unrefs the resource while a ring still lives in it loses the handle
    /// and keeps the memory, instead of leaving the ring pointing at a freed mapping.
    pub fn shm(&self) -> Option<&Arc<GuestMap>> {
        match &self.backing {
            Backing::Imported { map, .. } => map.as_ref(),
            Backing::Blob { storage: BlobStorage::Minted(h), .. } => Some(&h.map),
            Backing::Blob { .. } | Backing::Classic { .. } | Backing::Embedder { .. } => None,
        }
    }
}

pub struct Context {
    pub id: ContextId,
    /// The renderer this context bound. It is the only thing that says which one a submission
    /// belongs to, and it cannot change once the context exists.
    pub capset: CapsetId,
    pub name: String,
}

/// A context resolved to the renderer that serves it.
///
/// A context binds one renderer for its whole life -- the capset is fixed at create -- so the
/// resolution is made once, at this renderer's table, and travels from there as a witness. Every
/// vrend entry point that acts on a context takes a [`ClassicCtx`] and every venus one a
/// [`VenusCtx`]: a call site holding a bare [`ContextId`] has to resolve it and match, and the
/// arm for the other renderer has no witness to hand over. The C keeps the same split with a
/// per-context vtable (`ctx->attach_resource`, `ctx->submit_cmd`); this is that dispatch, checked
/// when the tree builds rather than remembered at each site. A site that forgets is how vrend
/// came to hold a share of every venus blob (2d8436b).
///
/// The witness carries no borrow. The kind cannot change, and the only way a witness goes stale
/// is its context being destroyed, which each renderer already answers from its own table.
#[derive(Clone, Copy, Debug)]
pub enum Bound {
    Classic(ClassicCtx),
    Venus(VenusCtx),
    Native(NativeCtx),
    /// A capset this build serves with nothing: the context exists and answers no command.
    Unserved,
}

/// A context the classic renderer serves; see [`Bound`]. Only [`Renderer::bound`] makes one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassicCtx(ContextId);

impl ClassicCtx {
    pub fn id(self) -> ContextId {
        self.0
    }

    /// A witness with no table behind it, for a test that stands up vrend on its own.
    #[cfg(test)]
    pub fn for_test(id: ContextId) -> Self {
        Self(id)
    }
}

/// A context the venus renderer serves; see [`Bound`]. Only [`Renderer::bound`] makes one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VenusCtx(ContextId);

impl VenusCtx {
    pub fn id(self) -> ContextId {
        self.0
    }

    /// A witness with no table behind it, for a test that stands up venus on its own.
    #[cfg(test)]
    pub fn for_test(id: ContextId) -> Self {
        Self(id)
    }
}

/// A DRM native context; see [`Bound`]. Only [`Renderer::bound`] makes one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeCtx(ContextId);

impl NativeCtx {
    pub fn id(self) -> ContextId {
        self.0
    }
}

/// One capset, as the guest reads it: which one decides both its layout and the version a
/// caller may ask for.
// A capset is built once per request and copied straight out to the caller's buffer; the size
// difference between the sets is the sets' own, not an indirection worth adding.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, Debug)]
pub enum Capset {
    Venus(venus::capset::Capset),
    Virgl(vrend::caps::CapsV1),
    Virgl2(vrend::caps::CapsV2),
    Drm(crate::drm::Capset),
}

impl Capset {
    /// Which capset this is.
    pub fn id(&self) -> CapsetId {
        match self {
            Capset::Venus(_) => CapsetId::Venus,
            Capset::Virgl(_) => CapsetId::Virgl,
            Capset::Virgl2(_) => CapsetId::Virgl2,
            Capset::Drm(_) => CapsetId::Drm,
        }
    }

    /// The newest version of a capset and the size of its struct -- what a caller sizes its
    /// buffer from, and the most a `fill_caps` may ask for.
    ///
    /// A layout, and only a layout: `size_of` of a struct and the newest version we describe, both
    /// compile-time facts. Neither depends on what the host GL turned out to support, and neither
    /// depends on a renderer existing -- which is what lets the shim answer before `init`, as the
    /// C ABI's callers require. Whether a capset is SERVED is a different question with a
    /// different answer, and [`Renderer::capset`] is the one that answers it.
    pub fn layout(set: CapsetId) -> Option<(u32, u32)> {
        let (version, size) = match set {
            CapsetId::Venus => (venus::capset::VERSION, venus::capset::size()),
            CapsetId::Virgl => {
                (vrend::caps::VIRGL_VERSION, size_of::<vrend::caps::CapsV1>() as u32)
            }
            CapsetId::Virgl2 => {
                (vrend::caps::VIRGL2_VERSION, size_of::<vrend::caps::CapsV2>() as u32)
            }
            CapsetId::Drm => (crate::drm::capset::VERSION, size_of::<crate::drm::Capset>() as u32),
            CapsetId::Unknown(_) => return None,
        };
        Some((version, size))
    }

    /// The newest version a caller may ask `fill_caps` for.
    pub fn version(&self) -> u32 {
        Capset::layout(self.id()).expect("a capset that exists has a layout").0
    }

    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Capset::Venus(c) => c.as_bytes(),
            Capset::Virgl(c) => c.as_bytes(),
            Capset::Virgl2(c) => c.as_bytes(),
            Capset::Drm(c) => c.as_bytes(),
        }
    }
}

pub struct Renderer {
    pub config: Config,
    /// Shared with every ring thread, which reads it to resolve a reply stream's resource while
    /// the caller's thread may be creating another. A read-write lock rather than a mutex because
    /// that is the actual access pattern: many readers looking up a handle, one writer when the
    /// VMM creates or unrefs. See the lock order in `venus::vkr`.
    resources: Arc<RwLock<crate::Map<ResourceHandle, Resource>>>,
    /// Where a dropped [`Resource`]'s claim on vrend's half goes. Vrend drains it; see
    /// [`crate::vrend::resource::Slots`].
    condemned: crate::vrend::resource::Condemned,
    contexts: crate::Map<ContextId, Context>,
    /// The host memory both arms are answerable for, and the cap on it -- see [`crate::budget`].
    /// It is the renderer's because the cap is on the process total: venus charges its
    /// allocations against it and classic its IOSurfaces, and a ledger owned by either would be
    /// blind to the other's half of the number the host kills this process for.
    budget: Arc<crate::budget::Budget>,
    /// The venus renderer, present only when this build was initialized to serve it.
    venus: Option<venus::vkr::Vkr>,
    /// The classic renderer, likewise.
    vrend: Option<vrend::vrend::Vrend>,
    /// DRM native contexts, present when asked for and the host has a GPU with a backend.
    native: Option<crate::drm::Native>,
    /// limina's trace knobs, read once here and handed to the classic renderer with the rest.
    traces: vrend::debug::Traces,
    /// `VIRGLRS_DEBUG`'s switches, read once here and handed to every thread that logs by them.
    debug: vrend::debug::Switches,
    /// The copy rings of embedder surfaces, which no context owns: see
    /// [`crate::venus::present_copy`].
    #[cfg(target_os = "macos")]
    embedder_copies: venus::present_copy::Ring,
    /// Retirement outlives whoever can still retire through it, including the classic fence waiter
    /// `vrend` owns -- a `fence::Handle` keeps the thread alive, so the order these fields are
    /// declared or dropped in does not decide whether a fence in flight is delivered.
    fences: Retirement,
}

/// What a capture of a classic context's contents does with one resource.
enum ContentPlan {
    /// Read these levels, and how many bytes each needs.
    Levels(Vec<(u32, Box3, usize)>),
    /// Left out on purpose: nothing is lost by it.
    Excluded,
    /// It holds something only this renderer has, and there is no way to read it out.
    Unreadable,
}

impl Renderer {
    /// Bring up the renderers the config asks for. vrend needs a GL context on the calling
    /// thread, and a host that cannot give it one is a host this renderer cannot serve the
    /// classic protocol on -- so that is a failure to initialise, as it is in the C.
    /// Everything the embedder has a say in comes in `embedder`: see [`Embedder`].
    pub fn new(embedder: Embedder, config: Config) -> Result<Renderer, vrend::vrend::InitError> {
        let Embedder { fences, contexts, callbacks } = embedder;
        // Before either arm, and once: a build serving only classic has a cap too, and two
        // ledgers would be two answers to the one question the cap is asked.
        Renderer::with_budget(fences, config, contexts, crate::budget::Budget::from_env(callbacks))
    }

    /// [`Renderer::new`] with the budget given rather than the one configured -- the tests' way
    /// to a cap, for the reason [`crate::budget::Budget::with_cap`] gives. The callbacks are the
    /// budget's.
    fn with_budget(
        fences: Box<dyn FenceSink>,
        config: Config,
        contexts: Option<Box<dyn vrend::egl::GlContexts>>,
        budget: Arc<crate::budget::Budget>,
    ) -> Result<Renderer, vrend::vrend::InitError> {
        // Built here and shared into venus, rather than reached through the renderer: a ring
        // thread needs the table long after the call that created its ring returned, and it must
        // not need the renderer to get it.
        let resources: Arc<RwLock<crate::Map<ResourceHandle, Resource>>> = Arc::default();
        let condemned = vrend::resource::Condemned::default();
        let traces = vrend::debug::Traces::from_env();
        let debug = vrend::debug::Switches::from_env();
        let fences = Retirement::recording(fences, debug, traces.stream.clone());
        let vrend = if config.vrend {
            Some(vrend::vrend::Vrend::new(
                config.clone(),
                &budget,
                fences.handle(),
                contexts,
                condemned.clone(),
                traces.clone(),
                debug,
            )?)
        } else {
            None
        };
        let venus = config.venus.then(|| {
            venus::vkr::Vkr::new(config.clone(), resources.clone(), &budget, fences.handle())
        });
        let native = config
            .native_context
            .then(|| crate::drm::Native::probe(&budget, &fences.handle(), config.native_pstate))
            .flatten();
        match (&native, config.native_context) {
            (Some(n), _) => eprintln!("[virglrs] native contexts: {}", n.describe()),
            (None, true) => eprintln!(
                "[virglrs] native contexts were asked for, and no GPU here has a backend in this build"
            ),
            (None, false) => {}
        }
        Ok(Renderer {
            config,
            resources: Arc::clone(&resources),
            condemned,
            contexts: crate::Map::default(),
            venus,
            budget,
            vrend,
            native,
            traces,
            debug,
            #[cfg(target_os = "macos")]
            embedder_copies: venus::present_copy::Ring::new(venus::present_copy::Knobs::from_env()),
            fences,
        })
    }

    /// `VIRGLRS_DEBUG`'s switches, as read when this renderer was built.
    pub fn debug(&self) -> vrend::debug::Switches {
        self.debug
    }

    /// What this process holds on the guest's behalf, and the cap on it.
    ///
    /// The renderer's rather than either arm's, because the cap is on the total -- see
    /// [`crate::budget`]. Reachable from outside because this is the only route to that number:
    /// a VMM chasing a worker that is growing asks here, and gets one answer covering both arms
    /// rather than venus's half of it.
    pub fn budget(&self) -> &Arc<crate::budget::Budget> {
        &self.budget
    }

    /// What this build advertises for a capset, or `None` for one it does not serve.
    ///
    /// Honest by construction: a capset appears only when the renderer that serves it is present.
    /// A skeleton that claimed VIRGL2 would have the guest bind a classic context and submit
    /// commands into a renderer that cannot answer them.
    ///
    /// The struct, not its bytes. A caller that wants to read a field reads a field, and one about
    /// to hand the image to a guest asks for the bytes at that moment -- which is the only point
    /// at which the layout matters, and is never here. The version a C caller names is checked at
    /// the shim, where a requested version is a thing that exists.
    pub fn capset(&self, set: CapsetId) -> Option<Capset> {
        match set {
            CapsetId::Venus => {
                self.venus.as_ref().map(|_| Capset::Venus(venus::capset::Capset::new(&self.config)))
            }
            CapsetId::Virgl => self.vrend.as_ref().map(|v| Capset::Virgl(v.caps().v1())),
            CapsetId::Virgl2 => self.vrend.as_ref().map(|v| Capset::Virgl2(*v.caps())),
            CapsetId::Drm => self.native.as_ref().map(|n| Capset::Drm(n.capset())),
            CapsetId::Unknown(_) => None,
        }
    }

    // ---- resources ----

    pub fn resource_create(
        &mut self,
        handle: ResourceHandle,
        args: ClassicArgs,
        iov: Vec<GuestIov>,
    ) -> Result<(), Error> {
        // A guest-chosen handle that is already live is the guest's error, not ours: reject it
        // rather than replacing an entry something else still holds.
        self.free_handle(handle)?;
        // vrend's half first, because it is the half that can refuse; without vrend the resource
        // is a table entry and nothing more, which is all a venus-only build owes it.
        // The share is taken here and not looked up later: the surface is minted inside the
        // create, and a resource that got one has it from this moment to its last.
        let surface = match self.vrend.as_mut() {
            Some(v) => {
                v.resource_create(handle, args).map_err(Error::ClassicRefused)?;
                v.resource_surface_share(handle)
            }
            None => None,
        };
        self.insert(handle, Backing::Classic { args, surface }, iov);
        self.traces.stream.resource(crate::trace::ResEvent::Create {
            handle,
            target: args.target.wire(),
            format: args.format.wire(),
            bind: args.bind.0,
            width: args.width,
            height: args.height,
            depth: args.depth,
            array_size: args.array_size,
            last_level: args.last_level,
            nr_samples: args.nr_samples,
            flags: args.flags.0,
        });
        Ok(())
    }

    /// Create a resource backed by a blob: memory this renderer mints, or memory a venus context
    /// already holds and is publishing.
    ///
    /// The export happens here, before the resource exists, because it is the half that can fail
    /// on the guest's account -- naming memory it never allocated, exporting the same memory
    /// twice, or asking for a blob bigger than what backs it. Failing before the insert is what
    /// leaves nothing behind to clean up.
    pub fn resource_create_blob(
        &mut self,
        handle: ResourceHandle,
        desc: BlobDesc,
        iov: Vec<GuestIov>,
    ) -> Result<(), Error> {
        self.free_handle(handle)?;
        // Recorded before the paths below, which have many exits: a create that then fails is
        // one a replay skips, where a missed one is a resource it never builds.
        let (blob_mem, blob_id, ctx) = match desc.source {
            BlobSource::Guest => (crate::trace::BlobMem::Guest, 0, None),
            BlobSource::HostMinted { ctx } => (crate::trace::BlobMem::Host3d, 0, Some(ctx)),
            BlobSource::InContext { ctx, id } => (crate::trace::BlobMem::Host3d, id.0, Some(ctx)),
        };
        self.traces.stream.resource(crate::trace::ResEvent::Blob {
            handle,
            size: desc.size,
            blob_mem,
            blob_flags: desc.blob_flags,
            blob_id,
            ctx,
        });
        let storage = match desc.source {
            BlobSource::Guest => BlobStorage::Guest,
            BlobSource::HostMinted { ctx } => {
                let shm = match self.bound(ctx)? {
                    Bound::Venus(v) => {
                        let venus = self.venus.as_ref().ok_or(Error::RendererAbsent)?;
                        HostShm::mint(handle, desc.size, |size| {
                            venus
                                .with_context(v, |c| c.admit_host_shm(size))
                                .ok_or(Error::NoContext)?
                                .map_err(Error::OverBudget)
                        })?
                    }
                    // Classic cannot refuse -- see [`crate::budget::Classic`] -- so it counts.
                    Bound::Classic(_) => HostShm::mint(handle, desc.size, |size| {
                        Ok(crate::budget::Classic::open(&self.budget).charge("host shm", size))
                    })?,
                    // A native context's one minted blob is its response region, which it takes a
                    // share of before the resource exists: a region it refuses is never a resource.
                    Bound::Native(n) => {
                        let native = self.native.as_mut().ok_or(Error::RendererAbsent)?;
                        let shm = HostShm::mint(handle, desc.size, |size| {
                            Ok(crate::budget::Classic::open(&self.budget)
                                .charge("native response region", size))
                        })?;
                        native
                            .attach_region(n.id(), Arc::clone(&shm.map), desc.size, desc.blob_flags)
                            .ok_or(Error::NoContext)?
                            .map_err(|r| native_refused(n.id(), r))?;
                        shm
                    }
                    Bound::Unserved => return Err(Error::RendererUnimplemented),
                };
                BlobStorage::Minted(shm)
            }
            BlobSource::InContext { ctx, id } => match self.bound(ctx)? {
                Bound::Classic(ctx) => {
                    return self.claim_described(handle, ctx, id, desc, iov);
                }
                // A context whose capset names no renderer we have holds nothing, so its ids
                // name nothing either.
                Bound::Unserved => return Err(Error::RendererUnimplemented),
                // The id is the one the guest gave a buffer in `GEM_NEW`.
                Bound::Native(n) => {
                    let native = self.native.as_mut().ok_or(Error::RendererAbsent)?;
                    let buffer = native
                        .get_blob(n.id(), handle, id, desc.size, desc.blob_flags)
                        .ok_or(Error::NoContext)?
                        .map_err(|r| native_refused(n.id(), r))?;
                    BlobStorage::Native(buffer)
                }
                // The id is a `VkDeviceMemory` the guest allocated. Every way this can fail is
                // a distinct `Error` and the caller is told which; the C ABI's single errno for
                // all of them is `ffi.rs`'s problem and not this function's.
                Bound::Venus(ctx) => {
                    // What the guest asked for travels *into* the export, because the export is
                    // what spends the allocation's one publication. A guest that asks to map
                    // memory the host has no address for would otherwise create the blob, map it,
                    // and get nothing -- and the refusal it needs would arrive at the map, by
                    // which time the resource exists and the guest has been told the allocation
                    // was fine.
                    let route = if desc.blob_flags & BLOB_FLAG_USE_MAPPABLE != 0 {
                        venus::driver::Route::Mapping
                    } else {
                        venus::driver::Route::Any
                    };
                    let (exported, storage, from) =
                        self.venus_memory_export(ctx, id, desc.size, route)?;
                    let published = match exported {
                        venus::driver::Exported::Mapped { write_back, .. } => Published::Mapped {
                            caching: if write_back {
                                Caching::Cached
                            } else {
                                Caching::WriteCombining
                            },
                        },
                        venus::driver::Exported::Descriptor => Published::Descriptor,
                    };
                    BlobStorage::Shared { storage, published, from }
                }
            },
        };
        self.insert(handle, Backing::Blob { desc, storage }, iov);
        Ok(())
    }

    /// The classic half of a nonzero `blob_id`: adopt the resource `ctx`'s command stream
    /// described under it, and publish its pages.
    ///
    /// It becomes an ordinary classic resource -- [`Backing::Classic`], vrend's host side under
    /// the same handle -- because that is what it is. Transfers, draws and views over it work
    /// with nothing new: the only thing the blob path added was a second way for the guest to
    /// learn its handle, and a mapping.
    fn claim_described(
        &mut self,
        handle: ResourceHandle,
        ctx: ClassicCtx,
        id: BlobId,
        desc: BlobDesc,
        iov: Vec<GuestIov>,
    ) -> Result<(), Error> {
        let v = self.vrend.as_mut().ok_or(Error::RendererAbsent)?;
        let args = v.claim_described(ctx, id, handle, desc.size).map_err(Error::ClaimRefused)?;
        self.insert(handle, Backing::Classic { args, surface: None }, iov);
        Ok(())
    }

    /// Take over a descriptor the VMM opened.
    ///
    /// The descriptor is *taken*: once this returns `Ok`, closing it is ours to do, and
    /// [`Self::resource_unref`] does it by dropping the resource. Every refusal hands it back --
    /// see [`Rejected`].
    pub fn resource_import(
        &mut self,
        handle: ResourceHandle,
        desc: ImportDesc,
        fd: OwnedFd,
    ) -> Result<(), Rejected> {
        if let Err(error) = self.free_handle(handle) {
            return Err(Rejected { error, fd });
        }
        if desc.size == 0 {
            return Err(Rejected { error: Error::ZeroSize, fd });
        }
        // Map shm here, once, so that everything downstream holds a mapping rather than a
        // descriptor plus a promise to map it later. A ring created from this resource clones the
        // `Arc`, which is what lets the ring keep working after the resource is unref'd -- the C
        // keeps a bare `const struct vkr_resource *` in the ring and is a use-after-free waiting
        // on the guest to get the order wrong.
        let map = match desc.fd_type {
            FdType::Shm => {
                let len = match usize::try_from(desc.size) {
                    Ok(len) => len,
                    Err(_) => return Err(Rejected { error: Error::Unmappable, fd }),
                };
                match GuestMap::shm(fd.as_fd(), len) {
                    Ok(m) => Some(Arc::new(m)),
                    Err(e) => {
                        eprintln!("[virglrs] resource {handle}: cannot map {len} shm bytes: {e}");
                        return Err(Rejected { error: Error::Unmappable, fd });
                    }
                }
            }
            FdType::DmaBuf | FdType::Opaque => None,
        };
        self.insert(handle, Backing::Imported { desc, fd, map }, Vec::new());
        Ok(())
    }

    /// Mint a surface of `shape` for the embedder and file it as a resource: see
    /// [`Backing::Embedder`].
    ///
    /// The surface's rows are `shape.bytes_per_row` apart exactly, or it is refused: the
    /// embedder's renderer lays its texture over these bytes at the pitch the guest was told, so
    /// a surface IOSurface laid out its own way would shear. The port is the embedder's to send
    /// on.
    #[cfg(target_os = "macos")]
    pub fn resource_create_surface(
        &mut self,
        handle: ResourceHandle,
        shape: SurfaceShape,
    ) -> Result<crate::metal::SurfacePort, Error> {
        let SurfaceShape { width, height, format, bytes_per_row } = shape;
        self.free_handle(handle)?;
        let surface = crate::metal::Surface::scanout(
            width,
            height,
            format,
            bytes_per_row,
            self.budget.callbacks().publisher.as_ref(),
        )
        .map_err(|e| {
            eprintln!("[virglrs] resource {handle}: no {width}x{height} surface: {e:?}");
            Error::SurfaceRefused
        })?;
        if surface.bytes_per_row() != bytes_per_row {
            eprintln!(
                "[virglrs] resource {handle}: IOSurface laid {width}x{height} out at {} bytes a \
                 row, not {bytes_per_row}",
                surface.bytes_per_row()
            );
            return Err(Error::SurfaceRefused);
        }
        let port = surface.port().ok_or(Error::SurfaceRefused)?;
        let charge =
            crate::budget::Classic::open(&self.budget).charge("IOSurface", surface.alloc_size());
        let surface: Arc<dyn crate::surface::Held> =
            Arc::new(crate::budget::Charged::new(surface, charge));
        self.insert(handle, Backing::Embedder { surface }, Vec::new());
        Ok(port)
    }

    /// The claim a new resource carries: `Some` exactly when there is a vrend holding a half to
    /// claim. One place decides it, so a resource cannot come into the table without one.
    fn claim(&self, handle: ResourceHandle) -> Option<crate::vrend::resource::Claim> {
        self.vrend.as_ref().map(|_| crate::vrend::resource::Claim::new(handle, &self.condemned))
    }

    /// File a resource under a handle `free_handle` has already cleared.
    fn insert(&mut self, handle: ResourceHandle, backing: Backing, iov: Vec<GuestIov>) {
        let r = Resource {
            handle,
            backing,
            iov,
            priv_: VmmPtr::NULL,
            attached: Vec::new(),
            native_imports: Default::default(),
            host: self.claim(handle),
        };
        self.resources.write().expect("the resource lock is never poisoned").insert(handle, r);
    }

    /// Check a guest-chosen resource handle before anything is inserted under it.
    ///
    /// Zero is not among the answers: [`ResourceHandle`] cannot hold one, so the shim that parsed
    /// the guest's integer has already refused it.
    fn free_handle(&self, handle: ResourceHandle) -> Result<(), Error> {
        if self.resources.read().expect("the resource lock is never poisoned").contains_key(&handle)
        {
            return Err(Error::ResourceExists);
        }
        Ok(())
    }

    /// Look at one resource, for as long as the closure runs and no longer.
    ///
    /// The table is shared, so a `&Resource` cannot outlive the lock that made it safe to read;
    /// scoping it to a closure is what says so in the type. `None` is a handle that names nothing,
    /// which stays distinguishable from a closure that returned nothing.
    pub fn with_resource<R>(
        &self,
        handle: ResourceHandle,
        f: impl FnOnce(&Resource) -> R,
    ) -> Option<R> {
        self.resources.read().expect("the resource lock is never poisoned").get(&handle).map(f)
    }

    /// Change one resource, under the same scoping and for the same reason.
    ///
    /// `&self`, because the lock is what grants the mutation -- not an exclusive borrow of the
    /// renderer, which the ring threads make impossible to hand out anyway.
    pub fn with_resource_mut<R>(
        &self,
        handle: ResourceHandle,
        f: impl FnOnce(&mut Resource) -> R,
    ) -> Option<R> {
        self.resources.write().expect("the resource lock is never poisoned").get_mut(&handle).map(f)
    }

    pub fn resource_unref(&mut self, handle: ResourceHandle) {
        // Vrend's half is not told: dropping the entry below is what condemns it, the same as
        // every other way an entry leaves this table. Telling it here as well would make two
        // writers of one fact, and the day they disagree is a handle naming storage that is gone.
        // Detach from every context first. A context holding a dangling handle is how the C's
        // use-after-free reached the command stream.
        let mut resources = self.resources.write().expect("the resource lock is never poisoned");
        if let Some(r) = resources.get_mut(&handle) {
            r.attached.clear();
            self.traces.stream.resource(crate::trace::ResEvent::Unref(handle));
        }
        resources.remove(&handle);
    }

    /// The VMM attached guest pages to a resource. `Err` if it has none, or already has some:
    /// the C refuses a second attach, and a VMM that attaches twice has lost track of what it
    /// gave.
    pub fn resource_attach_iov(
        &mut self,
        handle: ResourceHandle,
        iov: Vec<GuestIov>,
    ) -> Result<(), Error> {
        let already = self.with_resource(handle, |r| !r.iov.is_empty()).ok_or(Error::NoResource)?;
        if already {
            return Err(Error::ResourceExists);
        }
        if let Some(v) = self.vrend.as_mut() {
            v.resource_attached(handle, &Iov::new(&iov));
        }
        self.with_resource_mut(handle, |r| r.iov = iov);
        Ok(())
    }

    /// The VMM is taking a resource's pages back; how many entries it had.
    pub fn resource_detach_iov(&mut self, handle: ResourceHandle) -> usize {
        let iov =
            self.with_resource_mut(handle, |r| std::mem::take(&mut r.iov)).unwrap_or_default();
        if let Some(v) = self.vrend.as_mut() {
            v.resource_detaching(handle, &Iov::new(&iov));
        }
        iov.len()
    }

    /// A classic transfer between a resource and guest pages, on the API path: the resource's
    /// own pages when `iov` is empty.
    ///
    /// `ctx` names the context the transfer runs on, or the VMM's own (ctx 0) when `None`. A
    /// named context must exist and must have the resource attached, as in the C's per-context
    /// lookup.
    ///
    /// **A refusal here is answered to the caller and never poisons `ctx`.** Poisoning is the
    /// answer to a guest that asked for something impossible, and on this path the guest did not
    /// ask -- the VMM did, naming a context only to reach its resources. The C conflates the two:
    /// its planar refusal calls `vrend_report_context_error`, so a VMM readback of a planar
    /// resource marks that guest's context in error and every later submit on it is dropped. It
    /// survives that only because vrend exempts ctx 0 from the gate and its one host-side reader
    /// happens to pass 0. Here the separation is structural instead: the command handlers turn a
    /// transfer failure into a `Fault`, which poisons, and this function returns a
    /// `transfer::Error`, which cannot. A host-initiated transfer has no way to kill a guest.
    pub fn transfer(
        &mut self,
        handle: ResourceHandle,
        ctx: Option<ContextId>,
        direction: transfer::Direction,
        info: &transfer::Info,
        iov: Vec<GuestIov>,
    ) -> Result<(), Error> {
        let (own, attached) = self
            .with_resource(handle, |r| (r.iov.clone(), r.attached.clone()))
            .ok_or(Error::NoResource)?;
        // The other door into a resource, and the one a guest's CPU write to a scanout arrives
        // through: the context stream's transfer is traced in `vrend::context`, and a transfer
        // named by the VMM never touches it. Both have to be silent for "nothing wrote it" to
        // mean anything.
        if direction == transfer::Direction::ToHost && self.traces.readback {
            // Filtered on the resource resolving to a classic IOSurface, the same resolution the
            // blank-readback trace makes -- so the two name the same surfaces or neither does.
            if let Some(surface) = self.classic_surface(handle) {
                let id = surface.id().0;
                eprintln!(
                    "[virglrs] scanout write: ctx {ctx:?} transfer into resource {handle:?} \
                     (IOSurface {id}) from the VMM"
                );
            }
        }
        // A transfer runs on the named context's GL context, so only a classic one can be named;
        // a venus context has none, and naming it is answered as naming no context at all.
        let ctx = match ctx {
            Some(c) => {
                if !attached.contains(&c) {
                    return Err(Error::NotAttached);
                }
                Some(self.classic_ctx(c)?)
            }
            None => None,
        };
        let v = self.vrend.as_mut().ok_or(Error::RendererAbsent)?;
        let own = Iov::new(&own);
        let given = Iov::new(&iov);
        let pages = if iov.is_empty() { &own } else { &given };
        let pages = match direction {
            transfer::Direction::ToHost => transfer::Through::ToHost(pages.source()),
            transfer::Direction::ToGuest => transfer::Through::ToGuest(pages),
        };
        v.transfer(ctx, handle, Some(&own), pages, info).map_err(Error::Transfer)
    }

    // ---- contexts ----

    pub fn context_create(
        &mut self,
        id: ContextId,
        capset: CapsetId,
        name: String,
    ) -> Result<(), Error> {
        // A guest reusing a live id is the guest's error, not ours: rejected rather than
        // replacing an entry it still holds. Zero needs no check -- `ContextId` cannot be zero.
        if self.contexts.contains_key(&id) {
            return Err(Error::ContextExists);
        }
        // The name arrives in a fixed-width guest buffer and comes padded to it -- measured
        // through rutabaga as `python3` followed by 54 spaces. Trimmed here, at the one door
        // every caller comes through, so no reader downstream has to know the buffer's width or
        // remember to do it: what a log line prints in brackets is a name, not a field.
        let name = name.trim_matches(|c: char| c.is_whitespace() || c == '\0').to_owned();
        self.contexts.insert(id, Context { id, capset, name: name.clone() });
        // A venus context gets venus state, a classic one vrend's; anything else gets a context
        // and nothing behind it, and finds out when it submits.
        match self.bound(id).expect("inserted just above") {
            Bound::Venus(ctx) => {
                if let Some(v) = self.venus.as_mut() {
                    v.context_create(ctx, name);
                }
            }
            Bound::Classic(ctx) => {
                let table = self.resources.read().expect("the resource lock is never poisoned");
                if let Some(v) = self.vrend.as_mut()
                    && let Err(e) = v.context_create(ctx, &*table)
                {
                    drop(table);
                    eprintln!("[virglrs] ctx {}: no GL context: {e}", id.get());
                    self.contexts.remove(&id);
                    return Err(Error::RendererAbsent);
                }
            }
            Bound::Native(n) => {
                if let Some(native) = self.native.as_mut()
                    && let Err(r) = native.context_create(n.id(), name)
                {
                    self.contexts.remove(&id);
                    return Err(native_refused(id, r));
                }
            }
            Bound::Unserved => {}
        }
        let ctx = &self.contexts[&id];
        self.traces.stream.context_create(id, u32::from(ctx.capset.raw()), &ctx.name);
        Ok(())
    }

    pub fn context_destroy(&mut self, id: ContextId) {
        let Ok(bound) = self.bound(id) else {
            return;
        };
        self.traces.stream.context_destroy(id);
        self.contexts.remove(&id);
        // The renderer that served it tears its half down; the other never had one.
        match bound {
            Bound::Venus(ctx) => {
                if let Some(v) = self.venus.as_mut() {
                    v.context_destroy(ctx);
                }
            }
            Bound::Classic(ctx) => {
                if let Some(v) = self.vrend.as_mut() {
                    let table = self.resources.read().expect("the resource lock is never poisoned");
                    v.context_destroy(ctx, &*table);
                }
            }
            Bound::Native(n) => {
                if let Some(native) = self.native.as_mut() {
                    native.context_destroy(n.id());
                }
            }
            Bound::Unserved => {}
        }
        // A destroyed context releases its claim on every resource; the resources themselves
        // survive, because the VMM unrefs them separately and may still be holding one.
        for r in self.resources.write().expect("the resource lock is never poisoned").values_mut() {
            r.attached.retain(|c| *c != id);
        }
    }

    /// Destroy every context and drop every resource, leaving the renderer as new.
    ///
    /// Contexts go first, and one at a time through the same path a single destroy takes: that
    /// path is where a venus context's rings are stopped, and a bulk clear of the map would drop
    /// the contexts while their ring threads were still running against them. The resources
    /// outlive no one afterwards, so they go once nothing is attached to them.
    ///
    /// What is left is a renderer that has been initialized and nothing more -- the config, the
    /// retirement thread and the venus renderer stay, and an id used before this call is free
    /// again. Free on *both* halves: dropping an entry condemns the host storage vrend holds under
    /// its handle, so clearing the table is the whole of it and there is no vrend-specific step to
    /// remember here. A guest reboot is what reaches this, and a device that came back to a
    /// half-empty table aborted the process on the first handle the guest reused.
    pub fn reset(&mut self) {
        for id in self.contexts.keys().copied().collect::<Vec<_>>() {
            self.context_destroy(id);
        }
        self.resources.write().expect("the resource lock is never poisoned").clear();
    }

    pub fn context(&self, id: ContextId) -> Option<&Context> {
        self.contexts.get(&id)
    }

    pub fn ctx_attach_resource(&mut self, ctx: ContextId, handle: ResourceHandle) {
        let Ok(bound) = self.bound(ctx) else {
            return;
        };
        self.with_resource_mut(handle, |r| {
            if !r.attached.contains(&ctx) {
                r.attached.push(ctx);
            }
        });
        // A native context names the resource's storage, imported onto its own device file when
        // it is not there already: a native buffer from another context, or the dma-buf of what
        // classic or venus holds. Storage with no dma-buf is not importable, and the C passes
        // over it the same way; a command that names it later is refused then.
        if let Bound::Native(n) = bound {
            let native_buffer = self
                .with_resource(handle, |r| {
                    matches!(r.backing, Backing::Blob { storage: BlobStorage::Native(_), .. })
                })
                .unwrap_or(false);
            let dmabuf = if native_buffer {
                None
            } else {
                match self.resource_export(handle) {
                    Ok((fd, _, _)) => Some(fd),
                    Err(_) => return,
                }
            };
            let Some(native) = self.native.as_mut() else { return };
            let mut table = self.resources.write().expect("the resource lock is never poisoned");
            let Some(r) = table.get_mut(&handle) else { return };
            let source = match (dmabuf, &mut r.backing) {
                (None, Backing::Blob { storage: BlobStorage::Native(b), .. }) => {
                    crate::drm::Source::Native(b)
                }
                (Some(dmabuf), _) => {
                    crate::drm::Source::Foreign { imports: &mut r.native_imports, dmabuf }
                }
                (None, _) => unreachable!("decided above, under the same handle"),
            };
            if let Some(Err(refused)) = native.attach(n.id(), handle, source) {
                native_refused(ctx, refused);
            }
            return;
        }
        // Only a classic context's attach reaches vrend, as the C's does: its attach dispatches
        // to the attaching context's own renderer, so vrend never hears of a venus context
        // attaching its own blob. Told anyway it would park a share of every venus blob in its
        // table, and those slots are only swept ahead of classic work -- a venus-only guest
        // would hold every freed window buffer until its context died.
        let Bound::Classic(classic) = bound else {
            return;
        };
        // A blob has no host side until something types it, so this is where vrend hears about
        // one. The share travels rather than an id: an id stops naming this surface the moment
        // the surface dies, and the whole point of holding storage across contexts is that it
        // cannot. `None` is a blob with no surface to adopt -- the reason stays with the storage
        // that refused, which says it once itself.
        let blob = self
            .with_resource(handle, |r| match &r.backing {
                Backing::Blob { storage: BlobStorage::Shared { storage, .. }, .. } => {
                    Some(storage.adoptable())
                }
                Backing::Blob { .. } => Some(None),
                Backing::Embedder { surface } => {
                    Some(Some(crate::surface::Adoptable::of(Arc::clone(surface))))
                }
                Backing::Classic { .. } | Backing::Imported { .. } => None,
            })
            .flatten();
        if let Some(held) = blob
            && let Some(v) = self.vrend.as_mut()
        {
            v.resource_attach_blob(classic, handle, held);
        }
    }

    pub fn ctx_detach_resource(&mut self, ctx: ContextId, handle: ResourceHandle) {
        self.with_resource_mut(handle, |r| r.attached.retain(|c| *c != ctx));
        // A native context names the buffer for its commands until the guest closes it there.
        if let Ok(Bound::Native(n)) = self.bound(ctx)
            && let Some(native) = self.native.as_mut()
        {
            native.detach(n.id(), handle);
        }
    }

    // ---- fences ----

    pub fn context_create_fence(
        &mut self,
        ctx: ContextId,
        ring: RingIdx,
        fence: FenceId,
    ) -> Result<(), Error> {
        if !self.contexts.contains_key(&ctx) {
            return Err(Error::NoContext);
        }
        // Each renderer orders the fence behind the work it answers for, and each does it off
        // this thread: `Vrend` takes a sync for the GL work, venus puts an empty submit on the
        // queue the ring names. Retirement going through a thread whatever satisfied the fence
        // is the contract, not an optimization.
        //
        // What is left is the fence neither can order: a venus ring the guest never bound a
        // queue to -- ring 0, which is the context's own stream and retires on the CPU timeline
        // as the C does, and the VMM's own present ring. Those retire here.
        let bound = self.bound(ctx).expect("found just above");
        let table = self.resources.read().expect("the resource lock is never poisoned");
        let ordered = match (bound, self.vrend.as_mut()) {
            (Bound::Classic(classic), Some(v)) => {
                v.fence_context(classic, ring, fence, &*table);
                true
            }
            (Bound::Venus(vctx), _) => {
                self.venus.as_ref().is_some_and(|v| v.ring_fence(vctx, ring, fence))
            }
            // A hardware ring's fence waits for the ring's newest submission on the context's
            // own waiter; ring 0, the CPU's, retires here.
            (Bound::Native(n), _) => {
                drop(table);
                let native = self.native.as_mut().ok_or(Error::RendererAbsent)?;
                native
                    .submit_fence(n.id(), ring, fence)
                    .ok_or(Error::NoContext)?
                    .map_err(|r| native_refused(ctx, r))?
            }
            _ => false,
        };
        if !ordered {
            self.fences.retire_context(ctx, ring, fence);
        }
        Ok(())
    }

    /// The descriptor to watch for [`Renderer::poll`], or `None` when nothing will ever need it.
    ///
    /// Taking it is a promise: from then on, call [`Renderer::poll`] whenever it is readable. A
    /// classic fence covering a GL query whose result was not ready when the guest asked for it
    /// is held until a poll has written that result, because the guest reads the result the
    /// moment the fence retires and never asks again. A VMM that never takes the descriptor is
    /// still served correctly, by finishing the GL work inline when such a fence is taken -- at
    /// the cost of a GPU wait on the calling thread. Take it once, before the first context.
    pub fn poll_descriptor(&self) -> std::io::Result<Option<std::os::fd::OwnedFd>> {
        match &self.vrend {
            Some(v) => v.poll_descriptor(),
            None => Ok(None),
        }
    }

    /// Do the work [`Renderer::poll_descriptor`] asked for, on the thread that submits, and
    /// silence the descriptor. A poll with nothing to do is cheap and harmless.
    pub fn poll(&mut self) {
        let table = self.resources.read().expect("the resource lock is never poisoned");
        if let Some(v) = self.vrend.as_mut() {
            v.poll(&*table);
        }
    }

    /// A fence on the legacy global ring, which names the context it is for from outside.
    ///
    /// `on` is that context. It is not decoration: the sync that answers this fence is taken on
    /// one context, so a fence that cannot name its own is answered by finishing everything
    /// instead. The C ignores this argument and syncs on whatever context happens to be current,
    /// which is the implicit-global habit this renderer exists to be rid of.
    pub fn create_fence(&mut self, fence: ClientFenceId, on: Option<ContextId>) {
        // A context vrend does not serve has no GL work to sync on, so a fence naming one is
        // answered the way one naming no context is: by its place in the queue.
        let on = on.and_then(|c| match self.bound(c) {
            Ok(Bound::Classic(classic)) => Some(classic),
            _ => None,
        });
        let table = self.resources.read().expect("the resource lock is never poisoned");
        match self.vrend.as_mut() {
            Some(v) => v.fence_global(on, fence, &*table),
            None => self.fences.retire_global(fence),
        }
    }

    // ---- venus ----

    /// Route a submission to the renderer the context bound. `Err` is a context that named no
    /// renderer we have, or a stream that poisoned the one it named.
    ///
    /// A submission does not always finish: a `vkWaitRingSeqnoMESA` in the stream suspends it,
    /// and so does a driver wait the driver cannot answer at once (`vkWaitForFences` and its
    /// kin); the answer says how much ran and what to wait for. The caller waits -- holding none
    /// of this renderer, which is the whole reason the wait is not taken here -- and comes back
    /// with the remainder: through [`Renderer::submit_cmd`] again after a transport wait, through
    /// [`Renderer::resume_cmd`] with the driver's answer after a driver wait. See [`Submitted`]
    /// and [`Renderer::ring_waiter`].
    pub fn submit_cmd(&mut self, ctx: ContextId, buf: &[u8]) -> Result<Submitted, Error> {
        match self.bound(ctx)? {
            Bound::Venus(ctx) => self.venus_mut()?.submit(ctx, buf).map_err(venus_error),
            Bound::Classic(ctx) => {
                // The classic wire is dwords; a stream that is not whole dwords is not a stream.
                if !buf.len().is_multiple_of(4) {
                    return Err(Error::Poisoned);
                }
                let words: Vec<u32> =
                    buf.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
                self.traces.stream.submit(ctx.id(), buf.len());
                let table = self.resources.read().expect("the resource lock is never poisoned");
                let v = self.vrend.as_mut().ok_or(Error::RendererAbsent)?;
                match v.submit(ctx, &words, &*table) {
                    None => Err(Error::NoContext),
                    Some(Ok(())) => Ok(Submitted::Done),
                    Some(Err(_fault)) => Ok(Submitted::Poisoned),
                }
            }
            // A refused request drops the rest of its submission and nothing else: the context
            // stays open, as the C leaves it.
            Bound::Native(n) => {
                let native = self.native.as_mut().ok_or(Error::RendererAbsent)?;
                match native.submit(n.id(), buf).ok_or(Error::NoContext)? {
                    Ok(()) => Ok(Submitted::Done),
                    Err(r) => Err(native_refused(n.id(), r)),
                }
            }
            Bound::Unserved => Err(Error::RendererUnimplemented),
        }
    }

    /// Offer the remainder of a submission that suspended on a driver wait, with what running it
    /// answered. `buf` starts at the wait command, exactly as `Submitted::Waiting` said.
    ///
    /// Only a venus stream suspends on one; a classic stream never suspends at all, so a resume of
    /// one answers nothing. Refused rather than asserted because the VMM is the caller: a wrong
    /// call there should fail its submission, not the process.
    pub fn resume_cmd(
        &mut self,
        ctx: ContextId,
        buf: &[u8],
        answered: Answered,
    ) -> Result<Submitted, Error> {
        match self.bound(ctx)? {
            Bound::Venus(ctx) => self.venus_mut()?.resume(ctx, buf, answered).map_err(venus_error),
            Bound::Classic(_) | Bound::Native(_) => Err(Error::Poisoned),
            Bound::Unserved => Err(Error::RendererUnimplemented),
        }
    }

    /// The wait a suspended submission named, ready to be waited on with nothing of this renderer
    /// held. See [`Submitted::Waiting`].
    pub fn ring_waiter(
        &self,
        ctx: ContextId,
        ring: RingId,
        seqno: u32,
    ) -> Result<venus::ring_thread::RingWaiter, Error> {
        let ctx = self.venus_ctx(ctx)?;
        self.venus
            .as_ref()
            .ok_or(Error::RendererAbsent)?
            .ring_waiter(ctx, ring, seqno)
            .map_err(venus_error)
    }

    /// The venus renderer, or the error a caller gets when this build has none.
    ///
    /// Venus takes the resource lock itself, inside `on_context`, because it is the side that
    /// knows the order the ring threads have to agree with. Taking it here as well would be the
    /// same thread reading twice, which a writer arriving in between is allowed to deadlock.
    fn venus_mut(&mut self) -> Result<&mut venus::vkr::Vkr, Error> {
        self.venus.as_mut().ok_or(Error::RendererAbsent)
    }

    /// Feed one replay journal entry to a context's default stream.
    pub(crate) fn venus_replay_cmd(&mut self, ctx: ContextId, buf: &[u8]) -> Result<(), Error> {
        // A journal entry never suspends: `Context::submit_ring` and the replay path refuse a
        // wait outright, because there is no thread on the other side of one during a replay.
        let ctx = self.venus_ctx(ctx)?;
        match self.venus_mut()?.submit(ctx, buf).map_err(venus_error)? {
            Submitted::Done => Ok(()),
            Submitted::Poisoned => Err(Error::Poisoned),
            Submitted::Waiting { .. } => Err(Error::Poisoned),
        }
    }

    /// Feed one replay journal entry to a named ring's stream.
    pub(crate) fn venus_replay_ring_cmd(
        &mut self,
        ctx: ContextId,
        ring: RingId,
        buf: &[u8],
    ) -> Result<(), Error> {
        let ctx = self.venus_ctx(ctx)?;
        self.venus_mut()?.submit_ring(ctx, ring, buf).map_err(venus_error)
    }

    /// Which renderer serves a context. `Err` for an id the guest never created.
    ///
    /// The one place a context's capset is read for dispatch; see [`Bound`] for what the answer
    /// is good for. This is the split the C makes by having `limina_classic_ctx_lookup` answer
    /// NULL for a venus capset, said once as a question about the context rather than
    /// rediscovered at each entry point.
    pub fn bound(&self, ctx: ContextId) -> Result<Bound, Error> {
        let c = self.contexts.get(&ctx).ok_or(Error::NoContext)?;
        Ok(match c.capset {
            CapsetId::Virgl | CapsetId::Virgl2 => Bound::Classic(ClassicCtx(ctx)),
            CapsetId::Venus => Bound::Venus(VenusCtx(ctx)),
            CapsetId::Drm => Bound::Native(NativeCtx(ctx)),
            CapsetId::Unknown(_) => Bound::Unserved,
        })
    }

    /// The classic witness for `ctx`, or `NoContext` for a context vrend does not serve: to the
    /// classic renderer, a venus context is not there.
    fn classic_ctx(&self, ctx: ContextId) -> Result<ClassicCtx, Error> {
        match self.bound(ctx)? {
            Bound::Classic(c) => Ok(c),
            Bound::Venus(_) | Bound::Native(_) | Bound::Unserved => Err(Error::NoContext),
        }
    }

    /// The venus witness for `ctx`, by the same rule.
    fn venus_ctx(&self, ctx: ContextId) -> Result<VenusCtx, Error> {
        match self.bound(ctx)? {
            Bound::Venus(c) => Ok(c),
            Bound::Classic(_) | Bound::Native(_) | Bound::Unserved => Err(Error::NoContext),
        }
    }

    // ---- journals ----

    /// Bring every hardware decode and encode to rest: wait for each codec's thread to finish what
    /// it was given, deliver every picture still in flight into its target, and write every encoded
    /// frame into the guest's memory.
    ///
    /// For a VMM about to snapshot. With decodes running on their own threads, a quiesced guest
    /// no longer means a quiet renderer -- a decode thread may still be writing a surface while the
    /// snapshot reads the state around it. Nothing is lost by calling it when nothing decodes.
    pub fn settle_video(&mut self) {
        if let Some(vrend) = self.vrend.as_mut() {
            let table = self.resources.read().expect("the resource lock is never poisoned");
            vrend.settle_video(&*table);
        }
    }

    /// One context's journal, for the VMM to store beside its own -- from whichever renderer
    /// keeps it. `None` for a context that is not here or has nothing retained, which is
    /// deliberately not an empty blob: a VMM that stored zero bytes and restored them later would
    /// have rebuilt nothing and been told it succeeded.
    pub(crate) fn journal_export(&mut self, ctx: ContextId) -> Option<Vec<u8>> {
        match self.bound(ctx).ok()? {
            Bound::Classic(c) => {
                let table = self.resources.read().expect("the resource lock is never poisoned");
                self.vrend.as_mut()?.journal_export(c, &*table)
            }
            Bound::Venus(c) => self.venus.as_ref()?.journal_export(c),
            // A native context keeps no journal: its state is the kernel's.
            Bound::Native(_) | Bound::Unserved => None,
        }
    }

    /// Hand a context the journal it will be rebuilt from, in the format of the renderer that
    /// keeps it. `Ok` is how many entries it read.
    pub(crate) fn journal_restore(&mut self, ctx: ContextId, bytes: &[u8]) -> Result<usize, Error> {
        let (which, restored) = match self.bound(ctx)? {
            Bound::Classic(c) => (
                "vrend",
                self.vrend
                    .as_mut()
                    .ok_or(Error::RendererAbsent)?
                    .journal_restore(c, bytes)
                    .map_err(replay_error),
            ),
            Bound::Venus(c) => {
                ("venus", self.venus_mut()?.journal_restore(c, bytes).map_err(venus_error))
            }
            Bound::Native(_) | Bound::Unserved => return Err(Error::RendererUnimplemented),
        };
        restored.inspect_err(|e| {
            // The blob has been through a snapshot file since it was written. Saying which way it
            // is wrong is the difference between a bug that can be found and a resume that is
            // merely black.
            if let Error::JournalRefused(why) = e {
                eprintln!("[virglrs] {which}: ctx {}: journal refused: {why}", ctx.get());
            }
        })
    }

    /// Whether the guest's own stream has poisoned `ctx`.
    pub(crate) fn context_poisoned(&self, ctx: ContextId) -> bool {
        match self.bound(ctx) {
            Ok(Bound::Classic(c)) => self.vrend.as_ref().is_some_and(|v| v.poisoned(c)),
            Ok(Bound::Venus(c)) => self
                .venus
                .as_ref()
                .and_then(|v| v.with_context(c, |ctx| ctx.fatal()))
                .unwrap_or(false),
            Ok(Bound::Native(_) | Bound::Unserved) | Err(_) => false,
        }
    }

    /// Begin rebuilding a context from its journal.
    pub(crate) fn replay_begin(&mut self, ctx: ContextId) -> Result<(), Error> {
        match self.bound(ctx)? {
            Bound::Classic(c) => self
                .vrend
                .as_mut()
                .ok_or(Error::RendererAbsent)?
                .replay_begin(c)
                .map_err(replay_error),
            Bound::Venus(c) => self.venus_mut()?.replay_begin(c).map_err(venus_error),
            Bound::Native(_) | Bound::Unserved => Err(Error::RendererUnimplemented),
        }
    }

    /// Feed a context's retained commands up to `upto`.
    pub fn replay_upto(&mut self, ctx: ContextId, upto: u64) -> Result<(), Error> {
        match self.bound(ctx)? {
            Bound::Classic(c) => {
                let table = self.resources.read().expect("the resource lock is never poisoned");
                let v = self.vrend.as_mut().ok_or(Error::RendererAbsent)?;
                v.replay_upto(c, &*table, crate::vrend::journal::Seq(upto)).map_err(replay_error)
            }
            Bound::Venus(c) => self
                .venus_mut()?
                .replay_upto(c, crate::venus::journal::Seq(upto))
                .map_err(venus_error),
            Bound::Native(_) | Bound::Unserved => Err(Error::RendererUnimplemented),
        }
    }

    /// Finish rebuilding a context, and start whatever the journal built. Answers how many of
    /// the journal's commands the rebuild lost, each named in the log: the ones it fed and could
    /// not use, plus the ones it was handed and never fed. Zero is a whole restore, on either
    /// leg; anything else is a context that is not the one the journal recorded.
    pub(crate) fn replay_end(&mut self, ctx: ContextId) -> Result<u64, Error> {
        match self.bound(ctx)? {
            Bound::Classic(c) => self
                .vrend
                .as_mut()
                .ok_or(Error::RendererAbsent)?
                .replay_end(c)
                .map_err(replay_error),
            Bound::Venus(c) => self.venus_mut()?.replay_end(c).map_err(venus_error),
            Bound::Native(_) | Bound::Unserved => Err(Error::RendererUnimplemented),
        }
    }

    /// One classic context's resource contents, for the VMM to store beside its journal.
    ///
    /// `None` for a context this renderer does not serve as a classic one; an empty world is a
    /// blob with no entries, which is a different answer and says so.
    ///
    /// The walk is over the resources attached to the context, which is the classic analogue of
    /// the C's `ctx->res_hash` -- and attachment lives here rather than in vrend, so the loop does
    /// too. What it costs is a full readback of every level of every attached resource; that is
    /// the price of the textures whose only copy is on the host, and a snapshot is not a hot path.
    pub(crate) fn vrend_content_export(
        &mut self,
        ctx: ContextId,
    ) -> Option<(Vec<u8>, content::Account)> {
        let classic = self.classic_ctx(ctx).ok()?;
        let handles: Vec<ResourceHandle> = self
            .resources
            .read()
            .expect("the resource lock is never poisoned")
            .iter()
            .filter(|(_, r)| r.attached.contains(&ctx))
            .map(|(h, _)| *h)
            .collect();

        let plans: Vec<_> = handles.into_iter().map(|h| (h, self.content_plan(h))).collect();
        let sizes = || {
            plans.iter().flat_map(|(_, p)| match p {
                ContentPlan::Levels(levels) => levels.as_slice(),
                ContentPlan::Excluded | ContentPlan::Unreadable => &[],
            })
        };
        let bytes = sizes().map(|(_, _, size)| size).sum();
        let mut capture = content::Capture::sized(sizes().count(), bytes);
        for (handle, plan) in plans {
            let plan = match plan {
                ContentPlan::Levels(levels) => levels,
                ContentPlan::Excluded => {
                    capture.excluded();
                    continue;
                }
                ContentPlan::Unreadable => {
                    capture.skipped();
                    continue;
                }
            };
            let own = self.with_resource(handle, |r| r.iov.clone()).unwrap_or_default();
            let own = Iov::new(&own);
            for (level, region, size) in plan {
                let info = transfer::Info {
                    level,
                    stride: 0,
                    layer_stride: 0,
                    offset: 0,
                    region,
                    synchronized: true,
                };
                let v = self.vrend.as_mut().expect("a classic context needs vrend");
                // A level that cannot be read back is counted, and nothing written: zeros in its
                // place would restore over whatever the guest still holds. The C writes them,
                // having called `calloc` so at least they are deterministic zeros rather than
                // heap garbage -- which is the tell that the entry should not have been there at
                // all.
                capture.push(handle, level, region, size, |bytes| {
                    let span = crate::guest_mem::HostSpanMut::new(bytes);
                    let to = transfer::Through::ToGuest(&span.iov());
                    v.transfer(Some(classic), handle, Some(&own), to, &info)
                });
            }
        }
        let account = capture.account();
        // Said here, for a caller that has nowhere to put a loss that is not the whole context's.
        // A healthy capture leaves a few resources out on purpose and says nothing.
        if account.skipped > 0 {
            eprintln!(
                "[virglrs] classic content ctx {ctx}: {} entries, {} SKIPPED, {} excluded -- what \
                 was skipped has no content in this snapshot",
                account.entries, account.skipped, account.excluded
            );
        }
        Some((capture.into_bytes(), account))
    }

    /// What a capture does with a resource.
    fn content_plan(&mut self, handle: ResourceHandle) -> ContentPlan {
        // One classic never made has no content of classic's.
        let Some(res) = self.vrend.as_mut().and_then(|v| v.resource(handle)) else {
            return ContentPlan::Excluded;
        };
        // A multisample surface cannot be read back at all, and is a render target the compositor
        // draws again anyway. A resource whose only storage is the guest's pages holds nothing
        // this renderer could restore -- the VMM's RAM dump carries those bytes.
        //
        // The C excludes one more: an immutable buffer created without `GL_MAP_READ_BIT`, which
        // its readback path would log and then capture uninitialised. This tree cannot make one
        // -- `alloc_buffer` sets `GL_MAP_READ_BIT` whenever it sets any storage flag at all -- so
        // porting the exclusion would carry a rule that guards nothing.
        if res.args.nr_samples > 0 || matches!(res.storage, vrend::resource::Storage::Guest) {
            return ContentPlan::Excluded;
        }
        let last = if res.args.target == crate::vrend::pipe::TextureTarget::Buffer {
            0
        } else {
            res.args.last_level
        };
        let mut plan = Vec::new();
        for level in 0..=last {
            let region = transfer::level_region(res, level);
            // A format this tree cannot describe is a resource sized by guessing, which is worse
            // than one left out.
            let Some(size) = transfer::level_span(res, level) else {
                return ContentPlan::Unreadable;
            };
            // The blob's header field is a dword, so a level that does not fit one cannot be
            // written down. Refused rather than truncated: a length that wrapped would name a
            // fraction of the bytes that follow it and every entry after would parse as garbage.
            let Ok(size) = usize::try_from(size)
                .map_err(|_| ())
                .and_then(|n| if n > u32::MAX as usize { Err(()) } else { Ok(n) })
            else {
                return ContentPlan::Unreadable;
            };
            plan.push((level, region, size));
        }
        ContentPlan::Levels(plan)
    }

    /// Put a captured blob back into a classic context, after its journal has rebuilt the world
    /// the resources hang in.
    ///
    /// An entry naming a resource this context cannot reach is `dropped`, not an error: the
    /// journal is allowed to lose a create whose resource died around the snapshot, and this is
    /// that loss seen from the other side. What is an error is a blob that is not one.
    pub(crate) fn vrend_content_restore(
        &mut self,
        ctx: ContextId,
        blob: &[u8],
    ) -> Result<content::Account, Error> {
        let classic = self.classic_ctx(ctx)?;
        let entries = content::entries(blob).map_err(Error::MalformedContent)?;
        let mut account = content::Account::default();
        for e in entries {
            let own =
                match self.with_resource(e.res, |r| (r.iov.clone(), r.attached.contains(&ctx))) {
                    Some((own, true)) => own,
                    _ => {
                        account.dropped += 1;
                        continue;
                    }
                };
            let own = Iov::new(&own);
            let span = crate::guest_mem::HostSpan::new(e.bytes);
            let info = transfer::Info {
                level: e.level,
                stride: 0,
                layer_stride: 0,
                offset: 0,
                region: e.region,
                synchronized: true,
            };
            let v = self.vrend.as_mut().expect("a classic context needs vrend");
            match v.transfer(
                Some(classic),
                e.res,
                Some(&own),
                transfer::Through::ToHost(span.source()),
                &info,
            ) {
                Ok(()) => account.entries += 1,
                Err(_) => account.skipped += 1,
            }
        }
        // A dropped entry is a resource that died around the snapshot. A skipped one is a loss:
        // the resource is there and its bytes did not go in.
        if account.skipped > 0 || account.dropped > 0 {
            eprintln!(
                "[virglrs] classic content ctx {ctx}: {} restored, {} refused, {} named no \
                 resource this context can reach",
                account.entries, account.skipped, account.dropped
            );
        }
        Ok(account)
    }

    /// How many of `ctx`'s allocations a resource still holds a share of.
    ///
    /// Diagnostic. The harness's rebuild gate asks because it cannot compare a journal against a
    /// rebuilt one while this is non-zero: those entries are retained on the strength of resources
    /// holding the *original* context's allocations, and reproducing them in the rebuilt context
    /// means replaying the VMM's blob creates against it -- the fence, which that gate does not
    /// exercise. Better to decline the comparison and say why than to report a difference that is
    /// the gate's own gap.
    pub fn venus_held_allocations(&self, ctx: ContextId) -> usize {
        let Ok(ctx) = self.venus_ctx(ctx) else {
            return 0;
        };
        self.venus.as_ref().map_or(0, |v| v.held_allocations(ctx))
    }

    /// How far a venus context's journal has been written, for the VMM's fence. `None` for a
    /// context venus does not serve: a classic journal is fenced on its own sequence numbers,
    /// through [`Renderer::replay_upto`].
    pub fn venus_journal_seq(&self, id: ContextId) -> Option<u64> {
        let ctx = self.venus_ctx(id).ok()?;
        Some(self.venus.as_ref()?.journal_seq(ctx)?.0)
    }

    /// What the venus recorder dropped, by command name, most-dropped first.
    pub fn venus_journal_transient(&self) -> Vec<(&'static str, u64)> {
        self.venus.as_ref().map(|v| v.journal_transient()).unwrap_or_default()
    }

    /// Each classic context's journal size and entry count, round-tripped.
    pub fn vrend_journal_report(&mut self) -> Vec<(ContextId, usize, Result<usize, &'static str>)> {
        let table = self.resources.read().expect("the resource lock is never poisoned");
        self.vrend.as_mut().map(|v| v.journal_report(&*table)).unwrap_or_default()
    }

    /// What the classic renderer has retained for a rebuild.
    pub fn journal_census(&mut self) -> crate::vrend::journal::Census {
        let table = self.resources.read().expect("the resource lock is never poisoned");
        self.vrend.as_mut().map(|v| v.journal_census(&*table)).unwrap_or_default()
    }

    pub fn counts(&self) -> (usize, usize) {
        (
            self.resources.read().expect("the resource lock is never poisoned").len(),
            self.contexts.len(),
        )
    }

    /// The venus commands a run asked for and this build did not serve, most-used first.
    ///
    /// This is the implementation order, and it has to come from a corpus rather than from
    /// intuition: the commands a real desktop leans on are not the ones a reading of the Vulkan
    /// spec would rank first.
    pub fn venus_todo(&self) -> Vec<(&'static str, u64)> {
        self.venus.as_ref().map(|v| v.todo.by_frequency()).unwrap_or_default()
    }

    /// One venus context's live device memory.
    ///
    /// An empty census and a census that could not be taken are different answers, and the VMM
    /// decides whether to snapshot on the difference -- so the failure says which it was.
    pub(crate) fn venus_memory_census(&self, ctx_id: ContextId) -> Result<Vec<Allocation>, Error> {
        self.venus_context(ctx_id, |ctx| ctx.driver().memory_census())
    }

    /// Publish one venus allocation to the VMM: the host address, the storage behind it, and the
    /// generational name of the object that lent it.
    ///
    /// All three, because a blob resource needs all three and none of them can be derived from
    /// another later. The address is what the VMM maps; the storage is a share of the pages
    /// themselves, so the mapping stays good after the guest's `vkFreeMemory` retires the
    /// allocation; and the key is what a journal entry and a held-allocation census name the
    /// object by, which an id alone cannot do once the guest reuses it.
    pub fn venus_memory_export(
        &mut self,
        ctx_id: VenusCtx,
        mem: BlobId,
        blob_size: u64,
        route: venus::driver::Route,
    ) -> Result<(Exported, Storage, Exporter), Error> {
        let v = self.venus.as_ref().ok_or(Error::RendererAbsent)?;
        // The exporter is named here and not by the caller, because this is where the live
        // context is in hand: an id the caller passed says which context it *meant*, and the key
        // says which one it got.
        v.with_context_mut(ctx_id, |ctx| {
            let ctx_key = ctx.key();
            ctx.memory_export(ObjectId(mem.0), blob_size, route)
                .map(|(exported, storage, key)| (exported, storage, Exporter { ctx: ctx_key, key }))
        })
        .ok_or(Error::NoContext)?
        .map_err(export_error)
    }

    /// A name for the surface a resource is presented from, or `None` when it is not presented
    /// from one.
    ///
    /// **What the name is worth differs by host, and no caller may assume the better half.** On
    /// Apple it is an `IOSurfaceGetID`: a system-global handle another process can resolve, which
    /// is what the Mach-port publish carries. On a host that exports its storage there is no such
    /// registry, so it is a counter this renderer keeps and it names nothing outside this
    /// process. What every generic caller actually wants of it is whether it is there at all --
    /// both replayers test it for non-zero -- and the handle that does travel is
    /// [`Self::resource_export`]. So read this as a presence bit unless the code is already
    /// Apple-only.
    ///
    /// Resolved the whole way down on every call, exactly like [`Self::resource_host_mapping`]:
    /// resource, to the allocation it was published from, to the surface that allocation is. The
    /// id is never cached anywhere along that path -- the system recycles ids immediately, so a
    /// remembered one names whoever minted next, and releasing it would free *their* surface.
    /// A resource whose surface has gone answers `None` because there is no longer a surface to
    /// ask, which is the same thing said once instead of purged at each destroy site.
    ///
    /// A share of pages has no surface, and a compositor presenting from one gets a black
    /// window with nothing to say why. The pages know why -- which question the image failed
    /// at allocate -- and say it here, once, the first time they are asked.
    pub fn resource_surface_id(&mut self, handle: ResourceHandle) -> Option<SurfaceId> {
        if let Some(surface) = self.classic_surface(handle) {
            return Some(surface.id());
        }
        let id = self.resource_storage(handle)?.surface().ok().map(|s| s.id());
        if id.is_none() {
            self.note_no_surface(handle, "to present");
        }
        id
    }

    /// Says why a resource with storage of its own has none `for_what` a caller wanted: once per
    /// storage, the first time anyone asks. The pages know which question their image failed at
    /// allocation, and a caller refused here has otherwise only a black window or a bare error.
    fn note_no_surface(&self, handle: ResourceHandle, for_what: &str) {
        let Some(storage) = self.resource_storage(handle) else {
            return;
        };
        if let Err(why) = storage.surface()
            && storage.first_refusal()
        {
            eprintln!("[virglrs] resource {}: has no surface {for_what} -- {why}", handle.get());
        }
    }

    /// Do something with the surface a resource is presented from, wherever it came from.
    ///
    /// Classic resources keep theirs in vrend and venus-exported ones in the storage a blob holds
    /// a share of, and callers want the same answer either way -- so it is resolved once here.
    /// Two callers resolving it two different ways would make "it has an id" and "it can be
    /// read" separately derivable facts about one resource.
    ///
    /// A closure rather than a borrow, because one of the two answers lives in a share this call
    /// resolves and the caller does not hold: returning a reference into it would mean handing
    /// back a borrow of something already dropped. The closure is where the share is still alive.
    fn with_surface<T>(
        &mut self,
        handle: ResourceHandle,
        f: impl FnOnce(&crate::surface::Surface) -> T,
    ) -> Option<T> {
        if let Some(surface) = self.classic_surface(handle) {
            return Some(f(surface));
        }
        let storage = self.resource_storage(handle)?;
        let surface = storage.surface().ok()?;
        Some(f(surface))
    }

    /// A send right to the surface a resource is presented from, with its shape, for an embedder
    /// whose own renderer imports it: the same pages, whichever of vrend, venus or the embedder
    /// made them.
    ///
    /// The 32-bit formats, a video plane's R8 or RG8, and a decode target of two planes.
    /// `Err(NotExportable)` for a resource with no surface or another kind of one,
    /// `Err(NoResource)` when the handle names nothing. `&mut self` because a classic resource's
    /// surface is settled before it is handed out, and a decode may still be landing in it. The
    /// surface is marked lent: the embedder reads it with nothing on this side in between.
    #[cfg(target_os = "macos")]
    pub fn resource_surface_port(
        &mut self,
        handle: ResourceHandle,
    ) -> Result<(crate::metal::SurfacePort, LentShape), Error> {
        self.with_resource(handle, |_| ()).ok_or(Error::NoResource)?;
        let port = self
            .with_surface(handle, |surface| {
                let lent = (surface.port()?, LentShape::of(surface)?);
                surface.mark_lent();
                Some(lent)
            })
            .flatten();
        if port.is_none() {
            self.note_no_surface(handle, "to import");
        }
        port.ok_or(Error::NotExportable)
    }

    /// Every surface [`Self::resource_create_surface`] minted, by resource, with its shape: what
    /// an embedder snapshotting its own renderer needs to make them again.
    ///
    /// The shape is read from the surface, not kept beside it, so it goes when the resource goes
    /// and an embedder holding only resource ids has nothing of its own to forget.
    #[cfg(target_os = "macos")]
    pub fn embedder_surfaces(&self) -> Vec<(ResourceHandle, SurfaceShape)> {
        let table = self.resources.read().expect("the resource lock is never poisoned");
        let mut surfaces: Vec<_> = table
            .iter()
            .filter_map(|(&handle, r)| match &r.backing {
                Backing::Embedder { surface } => {
                    let shape = SurfaceShape::of(surface.surface())
                        .expect("an embedder surface is minted in a single-plane format");
                    Some((handle, shape))
                }
                _ => None,
            })
            .collect();
        surfaces.sort_by_key(|&(handle, _)| handle.get());
        surfaces
    }

    /// A descriptor of a resource's storage, for a VMM that composites by importing rather than
    /// by reading an address.
    ///
    /// The export direction, at the API's edge. What comes back is a descriptor the caller owns
    /// -- a *new* reference, duplicated from the renderer's, so the resource goes on naming its
    /// own storage and closing one does not close the other. Handing over the renderer's own
    /// would make every export the last one.
    ///
    /// The layout is `None` for a descriptor nobody has described yet: a venus allocation the
    /// driver laid out as a buffer, whose shape arrives only with the guest's `SET_TYPE`, or a
    /// dma-buf the VMM imported. The bytes are still exportable -- a VMM that takes its layout
    /// from the guest's scanout command needs nothing more -- and a caller that does need one is
    /// told there is none rather than handed a plausible one.
    ///
    /// `Err(NotExportable)` is the answer on a host that mints storage instead of exporting it,
    /// and for a resource that has no descriptor at all. Neither is a failure to report: the
    /// caller asked how this could be exported and was told it could not, which is what it has
    /// to handle anyway. `Err(NoResource)` is the other answer, about the question rather than
    /// the resource: the handle names nothing.
    pub fn resource_export(
        &mut self,
        handle: ResourceHandle,
    ) -> Result<(std::os::fd::OwnedFd, FdType, Option<crate::surface::Layout>), Error> {
        self.with_resource(handle, |_| ()).ok_or(Error::NoResource)?;
        // A surface first: a classic resource's lives in vrend, and so does the one `SET_TYPE`
        // describes over an undescribed descriptor -- either way it is the one with a layout.
        let described = self
            .with_surface(handle, |surface| {
                let (fd, layout) = surface.export()?;
                Some((fd, FdType::DmaBuf, Some(layout)))
            })
            .flatten();
        if let Some(it) = described {
            return Ok(it);
        }
        let held = self
            .with_resource_dmabuf(handle, |fd, layout| {
                Some((fd.try_clone_to_owned().ok()?, FdType::DmaBuf, layout.cloned()))
            })
            .flatten();
        if let Some(it) = held {
            return Ok(it);
        }
        // A native buffer the guest did not share at the create is exported when asked, as the
        // C's `export_opaque_handle` does. Most of radeonsi's cannot be, and the kernel says so.
        self.with_resource(handle, |r| match &r.backing {
            Backing::Blob { storage: BlobStorage::Native(b), .. } => b
                .export()
                .inspect_err(|e| eprintln!("[virglrs] resource {handle}: no dma-buf: {e}"))
                .ok()
                .map(|fd| (fd, FdType::DmaBuf, None)),
            Backing::Blob { .. }
            | Backing::Classic { .. }
            | Backing::Imported { .. }
            | Backing::Embedder { .. } => None,
        })
        .flatten()
        .ok_or(Error::NotExportable)
    }

    /// The dma-buf a resource holds for as long as it stands, lent to `f` with the driver's
    /// layout when there is one: the descriptor a venus allocation's storage is, or one the VMM
    /// imported. `None` for every other resource -- guest pages, pages this renderer minted, a
    /// descriptor of another kind, and a classic texture, whose storage is vrend's and travels
    /// through [`Self::resource_export`].
    ///
    /// Lent and not duplicated, because this is the answer to "which buffer is this resource"
    /// and not a reference to take away: the C ABI hands the number out under the contract that
    /// it stays valid until the resource is unreferenced, and the share the resource holds is
    /// what keeps that true. A caller that wants its own reference exports one.
    pub fn with_resource_dmabuf<T>(
        &self,
        handle: ResourceHandle,
        f: impl FnOnce(std::os::fd::BorrowedFd<'_>, Option<&crate::surface::Layout>) -> T,
    ) -> Option<T> {
        self.with_resource(handle, |r| match &r.backing {
            Backing::Blob { storage: BlobStorage::Shared { storage, .. }, .. } => {
                storage.descriptor().map(|(fd, layout)| f(fd, layout))
            }
            Backing::Imported { desc, fd, .. } if desc.fd_type == FdType::DmaBuf => {
                Some(f(fd.as_fd(), None))
            }
            Backing::Blob { storage: BlobStorage::Native(b), .. } => {
                b.descriptor().map(|fd| f(fd, None))
            }
            Backing::Blob { .. }
            | Backing::Classic { .. }
            | Backing::Imported { .. }
            | Backing::Embedder { .. } => None,
        })?
    }

    /// The surface a classic resource is presented from, when vrend gave it one. Asked of vrend,
    /// which owns the resource's host side, rather than mirrored in the table: the surface lives
    /// and dies with the texture whose storage it is.
    fn classic_surface(&mut self, handle: ResourceHandle) -> Option<&crate::surface::Surface> {
        self.vrend.as_mut()?.resource_surface(handle)
    }

    /// The GL texture a classic resource's storage is. Asked of vrend, which owns it.
    pub fn classic_texture(
        &mut self,
        handle: ResourceHandle,
    ) -> Option<crate::vrend::gl::TextureName> {
        self.vrend.as_mut()?.resource_texture(handle)
    }

    /// The pixels behind a classic cursor resource, for a VMM that draws the pointer itself.
    ///
    /// Asked of vrend, which owns the texture the cursor lives in. `None` when nothing holds the
    /// handle, when the resource is not shaped like a cursor, or when the driver would not read
    /// it back -- all of which a VMM reads the same way: no pointer this frame.
    pub fn classic_cursor(
        &mut self,
        handle: ResourceHandle,
    ) -> Option<crate::vrend::vrend::Cursor> {
        self.vrend.as_mut()?.cursor_contents(handle)
    }

    /// The share of storage a resource holds, for the paths that act on the bytes themselves.
    ///
    /// One resolution, so the id a frame is published under and the pixels read out of it cannot
    /// come from two different surfaces. The share is cloned out and the resource lock released
    /// before anything is done with it: holding a read lock across work that may reach a context
    /// is how a ring thread ends up waiting on us while we wait on it.
    fn resource_storage(&self, handle: ResourceHandle) -> Option<Storage> {
        self.with_resource(handle, |r| match &r.backing {
            Backing::Blob { storage: BlobStorage::Shared { storage, .. }, .. } => {
                Some(storage.clone())
            }
            Backing::Embedder { surface } => Some(Storage::lent(Arc::clone(surface))),
            Backing::Blob { .. } | Backing::Classic { .. } | Backing::Imported { .. } => None,
        })?
    }

    /// Whether END_FRAME into context `ctx`'s video target `handle` would wait for the picture,
    /// or `None` for a context or target vrend does not have.
    #[cfg(all(test, target_os = "macos"))]
    fn video_settles_at_end_frame(
        &self,
        ctx: ContextId,
        handle: crate::vrend::proto::VideoBufferHandle,
    ) -> Option<bool> {
        self.vrend.as_ref()?.video_settles_at_end_frame(ctx, handle)
    }

    /// Copy a scanout resource's presented pixels into a caller's buffer, `stride` bytes per row.
    ///
    /// The headless display sink's only way to see a frame: a venus scanout blob has no CPU
    /// transfer path, because the frame exists nowhere but the surface's shared storage.
    ///
    /// The count of rows that landed, so a caller that asked for more than the surface holds is
    /// told so rather than handed a buffer with a stale tail in it.
    ///
    /// Storage the CPU cannot read in row order -- a tiled dma-buf, which is what an Intel
    /// scanout exports as -- is read by importing the descriptor back and letting the GPU detile.
    /// Not by reading the resource's texture, which would be cheaper and would answer a different
    /// question: it would pass just as happily if the descriptor named the wrong memory. See
    /// [`crate::vrend::vrend::Vrend::read_scanout_through_export`].
    ///
    /// `None` when there is no way to read it at all. That is *not* the same answer as zero rows:
    /// a caller reads `None` as "take your slow path" and a zero as "there was nothing there".
    pub fn resource_read_surface(
        &mut self,
        handle: ResourceHandle,
        dst: &mut [u8],
        stride: usize,
        height: u32,
    ) -> Option<u32> {
        let traces = self.traces.clone();
        if let Some(surface) = self.classic_surface(handle) {
            if !surface.readable() {
                // The minting host has nowhere else to go: an IOSurface that will not map is the
                // end of the road, and the caller is told so rather than handed tiled bytes,
                // which hash and are picture-shaped and say nothing about not being the picture.
                #[cfg(target_os = "macos")]
                return None;
                #[cfg(not(target_os = "macos"))]
                {
                    // Read while the surface is borrowed; the round trip below needs `&mut self`.
                    let id = surface.id().0;
                    let rows = self.read_classic_through_export(handle, dst, stride, height)?;
                    trace_blank_readback(&traces, "exported", handle, id, dst, stride, rows);
                    return Some(rows);
                }
            }
            let rows = surface.read_rows(dst, stride, height);
            trace_blank_readback(&traces, "classic", handle, surface.id().0, dst, stride, rows);
            return Some(rows);
        }
        let storage = self.resource_storage(handle)?;
        let surface = storage.surface().ok()?;
        if !surface.readable() {
            return None;
        }
        let rows = surface.read_rows(dst, stride, height);
        trace_blank_readback(&traces, "shared", handle, surface.id().0, dst, stride, rows);
        Some(rows)
    }

    /// Write a surface-backed resource's rows from a caller's buffer: the inverse of
    /// [`Self::resource_read_surface`], at the surface's own layout (`stride` its bytes per row,
    /// `height` its height), which is refused rather than clamped.
    ///
    /// A CPU write with no ordering against GL, Vulkan or the embedder's renderer: the caller
    /// makes sure nothing is drawing into the surface or reading it meanwhile, as for a read.
    #[cfg(target_os = "macos")]
    pub fn resource_write_surface(
        &mut self,
        handle: ResourceHandle,
        src: &[u8],
        stride: usize,
        height: u32,
    ) -> Result<(), Error> {
        let write = |surface: &crate::surface::Surface| {
            if stride != surface.bytes_per_row() as usize
                || height != surface.height()
                || src.len() < stride * height as usize
            {
                return Err(Error::SurfaceLayout);
            }
            if surface.write_rows(src, stride, height, stride) {
                Ok(())
            } else {
                Err(Error::SurfaceUnwritable)
            }
        };
        if let Some(surface) = self.classic_surface(handle) {
            return write(surface);
        }
        self.with_resource(handle, |_| ()).ok_or(Error::NoResource)?;
        let storage = self.resource_storage(handle).ok_or(Error::NotExportable)?;
        let surface = storage.surface().map_err(|_| Error::NotExportable)?;
        write(surface)
    }

    /// The round trip through a classic resource's exported descriptor.
    ///
    /// Split out for one reason: the read needs `&mut self` and the caller is holding a borrow of
    /// the surface that told it to come here. Taking the mutable borrow there would be a second
    /// resolution of the same resource, which is the shape this file keeps collapsing.
    #[cfg(not(target_os = "macos"))]
    fn read_classic_through_export(
        &mut self,
        handle: ResourceHandle,
        dst: &mut [u8],
        stride: usize,
        height: u32,
    ) -> Option<u32> {
        self.vrend.as_mut()?.read_scanout_through_export(handle, dst, stride, height)
    }

    /// Complete a classic scanout's renders before the surface they landed in is presented.
    ///
    /// Classic only: a venus scanout renders into its surface on the guest's own timeline and
    /// must never be synced from here. `false` for a resource that has no surface -- the VMM's
    /// cue to read its pixels back the slow way.
    pub fn resource_sync_surface(&mut self, handle: ResourceHandle) -> bool {
        // Who the guest kernel attached it to is who is allowed to have rendered into it, so it
        // is also the set whose work has to be complete. Delegating to that decision beats
        // inventing a second one here, and it is what keeps a page-flip from waiting on contexts
        // that never touched the surface.
        let attached = self.with_resource(handle, |r| r.attached.clone()).unwrap_or_default();
        self.vrend.as_mut().is_some_and(|v| v.resource_sync_surface(handle, &attached))
    }

    /// Which context's completion a classic scanout's contents wait on, so the caller can wait for
    /// it asynchronously instead of asking this thread to.
    ///
    /// This is [`Self::resource_sync_surface`] asked as a question rather than given as an order,
    /// and it exists because that order is expensive in the wrong place: the renders are finished
    /// on the thread that services virtio-gpu for every guest context, so one surface's GPU
    /// completion stalls all of them. A caller that takes the context named here, fences it, and
    /// presents when the fence retires waits for exactly the same work on a thread of its own.
    ///
    /// `None` means this thread has to do the waiting after all, and the caller should fall back to
    /// [`Self::resource_sync_surface`]. Three different reasons, none of which the caller can act
    /// on differently: the resource has no surface, nothing has it attached, or more than one
    /// context has -- a single fence names one context, and picking one of several would answer for
    /// work the other still has outstanding.
    pub fn resource_present_waits_on(&mut self, handle: ResourceHandle) -> Option<ContextId> {
        // Who the guest kernel attached it to is who is allowed to have rendered into it, which is
        // the same set `resource_sync_surface` finishes. One place decides it.
        let attached = self.with_resource(handle, |r| r.attached.clone())?;
        let [only] = attached[..] else { return None };
        // A resource with no surface is the readback case, and has no fence to offer either.
        self.vrend.as_mut()?.resource_surface(handle).map(|_| only)
    }

    /// Fence the work that produced `handle`'s current contents, and retire `fence` through
    /// [`FenceSink::present_fence`] once that work has actually finished on the host.
    ///
    /// This is what a VMM parking a frame asks for: it has been told to flush a resource to a
    /// scanout, and it wants to show the frame when the renders behind it are done rather than
    /// when the flush arrived. Both the waiting and the fencing happen off this thread, which is
    /// the entire point -- this thread services virtio-gpu for every guest context, and the
    /// synchronous alternative ([`Self::resource_sync_surface`]) stalls all of them.
    ///
    /// The context is derived from the resource rather than passed in, because the resource is
    /// what the caller is actually talking about and a context given alongside it would be a
    /// second value that has to agree. It is the one the guest attached the resource to, which is
    /// the same rule [`Self::resource_present_waits_on`] answers by.
    ///
    /// `false` means this present cannot be answered by a fence, and the caller should present as
    /// it did before. The reasons are the ones that make a single fence the wrong answer rather
    /// than a slow one: nothing has the resource attached, or more than one context has -- a
    /// fence names one context, and picking one of several would answer for work the other still
    /// has outstanding -- or the named context has nothing that can carry a fence.
    ///
    /// **Not a ring fence.** The C asks for this by minting a guest ring fence on a ring index it
    /// reserves by convention (63) in the guest's own space, which holds only because mesa
    /// happens to allocate low ones. Nothing here reserves anything: a present fence has no ring
    /// because it never came from one.
    pub fn resource_present_fence(&mut self, handle: ResourceHandle, fence: FenceId) -> bool {
        // Who the guest kernel attached it to is who is allowed to have rendered into it -- the
        // same rule `resource_sync_surface` finishes by and `resource_present_waits_on` names by.
        let Some(attached) = self.with_resource(handle, |r| r.attached.clone()) else {
            return false;
        };
        let [ctx] = attached[..] else { return false };
        let Ok(bound) = self.bound(ctx) else {
            return false;
        };
        let table = self.resources.read().expect("the resource lock is never poisoned");
        match (bound, self.vrend.as_mut()) {
            (Bound::Classic(classic), Some(v)) => {
                v.present_fence(classic, fence, &*table);
                true
            }
            (Bound::Venus(vctx), _) => {
                self.venus.as_ref().is_some_and(|v| v.present_fence(vctx, fence))
            }
            _ => false,
        }
    }

    /// [`Self::resource_present_fence`] for a venus scanout, copying it as part of the fence.
    ///
    /// The copy goes on the rendering context's queue behind the frame's own work and ahead of
    /// whatever the guest submits after it, so a guest that is not held off its scanout -- its
    /// flushes carry no fence -- cannot draw its next frame into the bytes before they are read.
    /// The fence retires once the copy is done, and the surface returned is what to show. The
    /// copy lands in `scanout`'s own ring of surfaces. See [`crate::venus::present_copy`].
    ///
    /// An embedder's surface is copied by the embedder's [`venus::present_copy::Copier`] instead,
    /// and the fence retires when it says the copy is done; `NotOrderable` without one.
    ///
    /// Refused -- nothing fenced -- when there is no ordered copy to take: `Busy` when every
    /// surface of that scanout's ring is still pending or on glass, which passes, and `NotOrderable`
    /// when the resource is not a venus scanout attached to one context or its context has other
    /// than one queue, where the caller should fall back to [`Self::resource_present_fence`].
    #[cfg(target_os = "macos")]
    pub fn resource_present_copy(
        &mut self,
        handle: ResourceHandle,
        scanout: crate::ids::ScanoutId,
        fence: FenceId,
    ) -> Result<crate::ids::SurfaceId, crate::venus::present_copy::CopyRefused> {
        use crate::venus::present_copy::CopyRefused;
        if self.with_resource(handle, |r| matches!(r.backing, Backing::Embedder { .. }))
            == Some(true)
        {
            // Rendered out of this process and finished before the flush: no queue here to order
            // the copy on, and nothing to order it against. The embedder's GPU makes it.
            let copier = self.budget.callbacks().copier.clone().ok_or(CopyRefused::NotOrderable)?;
            let src = self.resource_storage(handle).ok_or(CopyRefused::NotOrderable)?;
            let job = self.embedder_copies.job(scanout, src)?;
            let job = venus::present_copy::CopyJob::new(job, fence, self.fences.handle());
            let target = job.target_id();
            copier.copy(job);
            return Ok(target);
        }
        let attached =
            self.with_resource(handle, |r| r.attached.clone()).ok_or(CopyRefused::NotOrderable)?;
        let [ctx] = attached[..] else { return Err(CopyRefused::NotOrderable) };
        let Ok(Bound::Venus(vctx)) = self.bound(ctx) else {
            return Err(CopyRefused::NotOrderable);
        };
        let src = self.resource_storage(handle).ok_or(CopyRefused::NotOrderable)?;
        self.venus
            .as_ref()
            .ok_or(CopyRefused::NotOrderable)?
            .present_copy(vctx, fence, scanout, src)
    }

    /// Where a blob resource lives in this process, for a VMM about to publish it to the guest.
    ///
    /// The one question the mapping calls ask, in one answer: an address on its own is not enough
    /// to publish memory, and a size or a caching mode fetched separately is a second lookup that
    /// can land on a different resource -- or on one that has since been freed.
    ///
    /// Answered from what the resource holds, and from nothing else. Both shapes are things the
    /// resource keeps alive -- its own pages, or a share of an allocation's storage -- so the
    /// address is good for as long as the resource is, whatever the guest has since done to the
    /// allocation it was published from. There is no longer a case that has to be re-checked
    /// against the exporting context, because there is no longer an address this renderer
    /// hands out without owning.
    pub fn resource_host_mapping(&mut self, handle: ResourceHandle) -> Result<HostMapping, Error> {
        // Asked of vrend before the table is borrowed, because the answer for a classic resource
        // is vrend's and the closure below holds the table while it runs. A handle vrend has no
        // buffer for answers `None`, which is every backing the arms below serve themselves.
        let classic = self.vrend.as_mut().and_then(|v| v.resource_mapping(handle));
        self.with_resource(handle, |r| match &r.backing {
            Backing::Blob { desc, storage } => match storage {
                // The mapping answers for its own extent: `desc.size` is what was asked for,
                // this is what was mapped, and it is what bounds what may be read. The host
                // maps its own shm write-back and coherent, like any anonymous page.
                BlobStorage::Minted(h) => Some(HostMapping {
                    addr: h.map.host_addr(),
                    size: h.map.len() as u64,
                    caching: Caching::Cached,
                }),
                // The blob's size, not the storage's: the export held the one to the other.
                BlobStorage::Shared {
                    storage, published: Published::Mapped { caching }, ..
                } => {
                    Some(HostMapping { addr: storage.span().0, size: desc.size, caching: *caching })
                }
                // Storage with no address is not a mapping that failed: there is nothing to map
                // and the guest was told so at the create.
                BlobStorage::Shared { published: Published::Descriptor, .. } => None,
                BlobStorage::Guest => None,
                // The buffer's own extent, which covers the blob: the bind refused one it did not.
                BlobStorage::Native(b) => b.host_mapping().map(|(addr, size)| HostMapping {
                    addr,
                    size,
                    caching: if b.write_combining() {
                        Caching::WriteCombining
                    } else {
                        Caching::Cached
                    },
                }),
            },
            // A classic resource is mappable only when something took its mapping, which only
            // the blob claim does. Asked of vrend rather than kept here: vrend owns the buffer,
            // so it owns the address into it, and a copy on this side would outlive the
            // buffer by exactly as long as it took someone to forget to clear it.
            Backing::Classic { .. } => classic.map(|(addr, size)| {
                // Write-back: these are ordinary driver pages the host reaches through a
                // coherent mapping, which is the C's `inferred_gl_caching_type` for a buffer
                // it did not get from gbm.
                HostMapping { addr, size, caching: Caching::Cached }
            }),
            Backing::Imported { .. } | Backing::Embedder { .. } => None,
        })
        .ok_or(Error::NoResource)?
        .ok_or(Error::NotMappable)
    }

    /// Copy one allocation's contents out, returning how many bytes landed in `buf`.
    ///
    /// Named by the same [`ObjectId`] the census reported it under, and not by a bare integer:
    /// the two are one value, and the shim is where it is spelled as a number.
    pub(crate) fn venus_memory_read(
        &self,
        ctx_id: ContextId,
        mem: ObjectId,
        buf: &mut [u8],
    ) -> Result<usize, Error> {
        self.venus_context(ctx_id, |ctx| ctx.memory_read(mem, buf))?.map_err(memory_error)
    }

    /// Copy one allocation's contents back in, returning how many bytes landed.
    ///
    /// The restore half of [`Self::venus_memory_read`], and the only writer of an allocation's
    /// bytes that is not the guest. What it puts back is what that read handed out, so the two
    /// reach the memory by the same routes and neither knows a route the other does not.
    pub(crate) fn venus_memory_write(
        &self,
        ctx_id: ContextId,
        mem: ObjectId,
        src: &[u8],
    ) -> Result<usize, Error> {
        self.venus_context(ctx_id, |ctx| ctx.memory_write(mem, src))?.map_err(memory_error)
    }

    /// One venus context's sync objects, for the VMM to store beside its journal.
    ///
    /// Cannot fail beyond "no such context": everything it reads is a poll or a record this
    /// renderer already keeps, so a suspend is never refused on account of the GPU being busy.
    pub(crate) fn venus_sync_export(&self, ctx_id: ContextId) -> Result<Vec<u8>, Error> {
        self.venus_context(ctx_id, venus::context::Context::sync_export)
    }

    /// Put a captured sync state back, after the context's journal has replayed and before its
    /// rings start.
    pub(crate) fn venus_sync_restore(
        &self,
        ctx_id: ContextId,
        blob: &[u8],
    ) -> Result<venus::sync::Account, Error> {
        let ctx = self.venus_ctx(ctx_id)?;
        let v = self.venus.as_ref().ok_or(Error::RendererAbsent)?;
        v.with_context_mut(ctx, |ctx| ctx.sync_restore(blob))
            .ok_or(Error::NoContext)?
            .map_err(Error::MalformedSync)
    }

    /// The venus context under an id, distinguishing "no venus in this build" from "no such
    /// context" -- which a caller asking for a snapshot needs to tell apart.
    fn venus_context<R>(
        &self,
        ctx_id: ContextId,
        f: impl FnOnce(&venus::context::Context) -> R,
    ) -> Result<R, Error> {
        let ctx = self.venus_ctx(ctx_id)?;
        let v = self.venus.as_ref().ok_or(Error::RendererAbsent)?;
        v.with_context(ctx, f).ok_or(Error::NoContext)
    }
}

/// Name the surface a scanout readback came out of, when what came out of it was blank.
///
/// `LIMINA_READBACK_TRACE=1`. Off by default, and self-limiting when on: it prints only for a
/// readback whose first row is entirely zero, which is the symptom under investigation, so a
/// healthy desktop stays silent instead of drowning the log at flip rate. Blank rather than
/// every-flush is deliberate -- the diagnostic that logged this path at 60 Hz is what made the
/// supervisor's retained tail useless for reading anything else.
///
/// The id is a diagnostic, never a decision: an IOSurface id names a surface only while that
/// surface lives, and a released one's id is free to come back on a different surface. Two ids
/// that match are therefore not proof that two surfaces are the same one, and nothing here may
/// grow into a lookup by id.
fn trace_blank_readback(
    traces: &vrend::debug::Traces,
    kind: &str,
    handle: ResourceHandle,
    surface_id: u32,
    dst: &[u8],
    stride: usize,
    rows: u32,
) {
    if !traces.readback {
        return;
    }
    // Sampled across the height, not just row 0: a frame painted below the top row is a picture
    // this trace would otherwise report as blank, and "blank" is the whole claim it carries.
    if stride == 0 || rows == 0 {
        return;
    }
    let sampled = (0..16)
        .map(|i| i * (rows as usize).max(1) / 16)
        .filter_map(|row| dst.get(row * stride..(row + 1) * stride));
    let mut looked = 0;
    for row in sampled {
        looked += 1;
        if row.iter().any(|&b| b != 0) {
            return;
        }
    }
    if looked > 0 {
        eprintln!(
            "[virglrs] readback: resource {handle:?} resolved a {kind} IOSurface (id \
             {surface_id}) blank in all {looked} sampled rows; {rows} rows read"
        );
    }
}

/// Which renderers a configuration asked for, for the startup log.
pub fn asked_for(config: &Config) -> &'static str {
    match (config.venus, config.vrend) {
        (true, true) => "venus and vrend",
        (true, false) => "venus",
        (false, true) => "vrend",
        (false, false) => "no renderer",
    }
}

#[cfg(test)]
mod tests {
    // A pipe and its descriptors are how these tests watch a file descriptor change hands.
    #![allow(unsafe_code)]

    /// Some allocation key, for the tests whose subject is not an allocation's lifetime.
    ///
    /// `Exporter` names the allocation a blob came from, and every blob has one -- but a test about
    /// which contexts may reach a share does not care which allocation that was. Minting one here
    /// keeps those tests saying only what they are about.
    fn any_key() -> super::ObjectKey {
        let mut t = crate::venus::objects::Table::new();
        t.add(
            crate::venus::cs::ObjectId(1),
            crate::venus::proto::types::VkObjectType::VK_OBJECT_TYPE_DEVICE_MEMORY,
            crate::venus::cs::HostHandle::forged(1),
            None,
        )
        .expect("a fresh table takes any id");
        t.key_of(crate::venus::cs::ObjectId(1)).expect("just added")
    }

    use super::*;

    /// A sink that goes nowhere. Nothing here retires a fence; the renderer needs one to exist.
    struct NoSink;
    impl FenceSink for NoSink {
        fn context_fence(&mut self, _ctx: ContextId, _ring: RingIdx, _fence: FenceId) {}
        fn present_fence(&mut self, _: FenceId) {}

        fn global_fence(&mut self, _fence: ClientFenceId) {}
    }

    fn renderer(config: Config) -> Renderer {
        Renderer::new(Embedder::new(Box::new(NoSink)), config).expect("no vrend is asked for")
    }

    /// An embedder's surface is presented through a copy the embedder makes, into a surface of
    /// the renderer's own, and its fence retires when the embedder says the copy is done -- or
    /// when a copier drops the job unfinished, which must not strand the frame. With no copier it
    /// is refused, and the caller presents the surface itself.
    #[cfg(target_os = "macos")]
    #[test]
    fn an_embedder_surface_is_presented_through_the_embedders_copy() {
        use crate::embedder::Callbacks;
        use crate::venus::present_copy::{Copier, CopyJob, CopyRefused};
        use std::sync::mpsc::{Sender, channel};

        struct Presents(Sender<u64>);
        impl FenceSink for Presents {
            fn context_fence(&mut self, _: ContextId, _: RingIdx, _: FenceId) {}
            fn present_fence(&mut self, fence: FenceId) {
                let _ = self.0.send(fence.0);
            }
            fn global_fence(&mut self, _: ClientFenceId) {}
        }
        /// Hands each job to the test, on another thread, as an embedder's GPU would answer.
        struct Later(std::sync::Mutex<Sender<CopyJob>>);
        impl Copier for Later {
            fn copy(&self, job: CopyJob) {
                let _ = self.0.lock().unwrap().send(job);
            }
        }

        let shape = SurfaceShape {
            width: 64,
            height: 8,
            format: crate::surface::PixelFormat::Bgra,
            bytes_per_row: 256,
        };
        let surface = ResourceHandle::new(1).unwrap();
        let scanout = crate::ids::ScanoutId(0);
        let wait = std::time::Duration::from_secs(5);

        let mut bare = Renderer::new(Embedder::new(Box::new(NoSink)), Config::default())
            .expect("no vrend is asked for");
        bare.resource_create_surface(surface, shape).expect("an embedder's surface");

        let (tx, presents) = channel();
        let (jobs_tx, jobs) = channel();
        let callbacks = Callbacks {
            copier: Some(Arc::new(Later(std::sync::Mutex::new(jobs_tx)))),
            ..Callbacks::default()
        };
        let embedder = Embedder { callbacks, ..Embedder::new(Box::new(Presents(tx))) };
        let mut r = Renderer::new(embedder, Config::default()).expect("no vrend is asked for");
        r.resource_create_surface(surface, shape).expect("an embedder's surface");

        // Asked with the other renderer's copier there: a copier is its own renderer's.
        assert_eq!(
            bare.resource_present_copy(surface, scanout, FenceId(1)),
            Err(CopyRefused::NotOrderable),
            "no copier, no copy"
        );

        let own = r.resource_surface_id(surface).expect("its own surface");
        let shown = r.resource_present_copy(surface, scanout, FenceId(7)).expect("a copy");
        assert_ne!(shown, own, "the display is handed a copy, not the guest's surface");
        let job = jobs.recv_timeout(wait).expect("the copier was asked");
        assert_eq!(job.target_id(), shown);
        assert!(job.source().is_some_and(|p| p.resolves_to(own.0)), "copied from the surface");
        assert!(job.target().is_some_and(|p| p.resolves_to(shown.0)), "into what is shown");
        assert!(
            presents.recv_timeout(std::time::Duration::from_millis(50)).is_err(),
            "the fence waits for the copy"
        );
        std::thread::spawn(move || job.finish(true)).join().unwrap();
        assert_eq!(presents.recv_timeout(wait), Ok(7), "retired once the copy is done");

        r.resource_present_copy(surface, scanout, FenceId(8)).expect("a second copy");
        drop(jobs.recv_timeout(wait).expect("the copier was asked"));
        assert_eq!(presents.recv_timeout(wait), Ok(8), "a dropped copy still retires");
    }

    /// A surface goes to the publisher of the renderer that minted it, the copy it is presented
    /// as included, and another renderer's in the same process hears of neither.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_surface_is_published_to_its_own_renderers_embedder() {
        use crate::embedder::Callbacks;
        use crate::metal::{Publisher, SurfacePort};
        use crate::venus::present_copy::{Copier, CopyJob};

        #[derive(Default)]
        struct Heard(std::sync::Mutex<Vec<u32>>);
        impl Publisher for Heard {
            fn publish(&self, id: u32, _: SurfacePort) {
                self.0.lock().unwrap().push(id);
            }
            fn release(&self, _: u32) {}
        }
        struct Done;
        impl Copier for Done {
            fn copy(&self, job: CopyJob) {
                job.finish(true);
            }
        }

        let heard = [Arc::new(Heard::default()), Arc::new(Heard::default())];
        let mut renderers = heard.each_ref().map(|heard| {
            let callbacks = Callbacks {
                publisher: Some(heard.clone()),
                copier: Some(Arc::new(Done)),
                ..Callbacks::default()
            };
            let embedder = Embedder { callbacks, ..Embedder::new(Box::new(NoSink)) };
            Renderer::new(embedder, Config::default()).expect("no vrend is asked for")
        });
        let surface = ResourceHandle::new(1).unwrap();
        let shape = SurfaceShape {
            width: 64,
            height: 8,
            format: crate::surface::PixelFormat::Bgra,
            bytes_per_row: 256,
        };
        let [first, second] = &mut renderers;
        first.resource_create_surface(surface, shape).expect("an embedder's surface");
        second.resource_create_surface(surface, shape).expect("an embedder's surface");
        let shown = first
            .resource_present_copy(surface, crate::ids::ScanoutId(0), FenceId(1))
            .expect("a copy");

        let own = |r: &mut Renderer| r.resource_surface_id(surface).expect("its own surface").0;
        assert_eq!(*heard[0].0.lock().unwrap(), [own(first), shown.0]);
        assert_eq!(*heard[1].0.lock().unwrap(), [own(second)]);
    }

    /// A reset frees every handle, vrend's half of them included.
    ///
    /// `Renderer::reset` says an id used before it is free again, and that is a claim about both
    /// halves of a resource: the table's entry and the GL storage vrend holds under the same
    /// handle. Nothing else in the tree reaches a device reset -- a replay never resets, so no
    /// corpus can score this -- and the failure it guards is not a wrong pixel but an abort: the
    /// next create of a reused handle finds vrend's half still there and trips the assert that
    /// trusts this call. A guest reboot is what does it on a VMM, which makes it a guest taking
    /// the host down.
    #[test]
    fn a_reset_frees_the_handles_vrend_held() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut r = Renderer::new(
            Embedder::new(Box::new(NoSink)),
            Config { vrend: true, ..Config::default() },
        )
        .expect("vrend comes up");

        let ctx = ContextId::new(1).expect("a context id");
        let handle = ResourceHandle::new(1).expect("a handle");
        let args = || ClassicArgs {
            target: crate::vrend::pipe::TextureTarget::Texture2d,
            format: crate::vrend::proto::Format::from_wire(1).expect("a format"),
            bind: crate::vrend::resource::Bind::SAMPLER_VIEW,
            width: 64,
            height: 64,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: crate::vrend::resource::ResourceFlags::default(),
        };

        r.context_create(ctx, CapsetId::Virgl, "drawing".into()).expect("a context");
        r.resource_create(handle, args(), Vec::new()).expect("a classic resource");
        r.ctx_attach_resource(ctx, handle);

        r.reset();

        // The table's half is free -- this much was always true.
        assert!(r.with_resource(handle, |_| ()).is_none(), "the reset emptied the table");
        // And vrend's half with it, which is what the create proves: it asserts on a handle it
        // still holds, so a reset that freed only the table aborts here rather than failing.
        r.resource_create(handle, args(), Vec::new())
            .expect("the handle is free again, on both halves");
    }

    /// A venus blob attached only to the venus context that created it is released by its
    /// unref, with vrend around and no classic work ever run.
    ///
    /// Every exportable window buffer a Vulkan client allocates is attached to its own
    /// context, and the C's attach dispatches to that context's own renderer, so vrend never
    /// hears of it. Told anyway, vrend keeps a share of the storage in a slot it only sweeps
    /// ahead of classic work; a guest with no classic context -- a Vulkan client whose
    /// compositor is gone -- then holds one IOSurface per freed buffer until the budget
    /// refuses the context. A minted surface is the storage that matters here: pages carry no
    /// adoptable share, so vrend would have held nothing of them either way.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_venus_contexts_own_blob_is_released_by_its_unref_without_classic_work() {
        use crate::budget::Account;

        let _display = crate::vrend::one_display_at_a_time();
        let mut r = Renderer::new(
            Embedder::new(Box::new(NoSink)),
            Config { vrend: true, venus: true, ..Config::default() },
        )
        .expect("vrend comes up");
        let one = ContextId::new(1).unwrap();
        r.context_create(one, CapsetId::Venus, "client".into()).expect("a fresh id");

        let surface =
            crate::surface::Surface::scanout(64, 8, crate::surface::PixelFormat::Bgra, 256, None)
                .expect("the system minted a surface");
        let account = Account::for_test(None);
        let share = Storage::minted_for_test(surface, &account);
        let witness = share.witness();

        let blob = ResourceHandle::new(5).unwrap();
        r.insert(
            blob,
            Backing::Blob {
                desc: BlobDesc {
                    blob_flags: 1,
                    source: BlobSource::InContext { ctx: one, id: BlobId(66) },
                    size: 2048,
                },
                storage: BlobStorage::Shared {
                    storage: share,
                    published: Published::Mapped { caching: Caching::Cached },
                    from: Exporter { ctx: ContextKey::for_test(one), key: any_key() },
                },
            },
            Vec::new(),
        );
        r.ctx_attach_resource(one, blob);
        r.resource_unref(blob);

        assert!(
            !witness.held(),
            "the resource was the last holder of the share; vrend was never a party to a venus \
             context attaching its own blob"
        );
    }

    /// A present is only handed to the caller to fence when exactly one context could have
    /// rendered into the surface.
    ///
    /// A single fence names one context. Offering one where two are attached would answer the
    /// present for one context's work while the other's renders were still outstanding -- the same
    /// defect as fencing one sub-context of several, one level up, and the frame would be presented
    /// half-drawn. So the several-context case declines and the caller finishes instead, which is
    /// slow and right. The counts either side of one are what pin it: nothing attached declines
    /// too, because there is no context to name.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_present_is_only_fenceable_when_one_context_could_have_drawn_it() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut r = Renderer::new(
            Embedder::new(Box::new(NoSink)),
            Config { vrend: true, ..Config::default() },
        )
        .expect("vrend comes up");

        let one = ContextId::new(1).expect("a context id");
        let two = ContextId::new(2).expect("a context id");
        let scanout = ResourceHandle::new(1).expect("a handle");
        for c in [one, two] {
            r.context_create(c, CapsetId::Virgl, "drawing".into()).expect("a context");
        }
        // SHARED is what mints the surface: without one there is nothing to present and nothing to
        // fence, which is the third way this declines.
        r.resource_create(
            scanout,
            ClassicArgs {
                target: crate::vrend::pipe::TextureTarget::Texture2d,
                // Wire 1 is B8G8R8A8_UNORM, the only shape a surface is minted for.
                format: crate::vrend::proto::Format::from_wire(1).expect("a format"),
                bind: crate::vrend::resource::Bind::SHARED,
                width: 64,
                height: 64,
                depth: 1,
                array_size: 1,
                last_level: 0,
                nr_samples: 0,
                flags: crate::vrend::resource::ResourceFlags::default(),
            },
            Vec::new(),
        )
        .expect("a surface-backed resource");

        assert_eq!(
            r.resource_present_waits_on(scanout),
            None,
            "attached to nothing, there is no context to fence"
        );
        r.ctx_attach_resource(one, scanout);
        assert_eq!(
            r.resource_present_waits_on(scanout),
            Some(one),
            "one context could have drawn it, so its fence answers the present"
        );
        r.ctx_attach_resource(two, scanout);
        assert_eq!(
            r.resource_present_waits_on(scanout),
            None,
            "two could have, and one fence cannot answer for both"
        );
    }

    /// A transfer named on a context answers for that context: a resource it has not attached is
    /// not one it can reach, and saying so is a different answer from there being no resource.
    #[test]
    fn a_transfer_on_a_context_the_resource_is_not_attached_to_is_refused_as_such() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut r = Renderer::new(
            Embedder::new(Box::new(NoSink)),
            Config { vrend: true, ..Config::default() },
        )
        .expect("vrend comes up");
        let ctx = ContextId::new(1).expect("a context id");
        r.context_create(ctx, CapsetId::Virgl, "reading".into()).expect("a context");
        let res = ResourceHandle::new(1).expect("a handle");
        r.resource_create(
            res,
            ClassicArgs {
                target: crate::vrend::pipe::TextureTarget::Texture2d,
                format: crate::vrend::proto::Format::from_wire(1).expect("a format"),
                bind: crate::vrend::resource::Bind::SAMPLER_VIEW,
                width: 4,
                height: 4,
                depth: 1,
                array_size: 1,
                last_level: 0,
                nr_samples: 0,
                flags: crate::vrend::resource::ResourceFlags::default(),
            },
            Vec::new(),
        )
        .expect("a texture");
        let info = transfer::Info {
            level: 0,
            stride: 0,
            layer_stride: 0,
            offset: 0,
            region: crate::vrend::proto::Box3 { x: 0, y: 0, z: 0, width: 4, height: 4, depth: 1 },
            synchronized: false,
        };
        let read = transfer::Direction::ToGuest;
        assert_eq!(
            r.transfer(res, Some(ctx), read, &info, Vec::new()),
            Err(Error::NotAttached),
            "the context never attached it"
        );
        let nothing = ResourceHandle::new(2).expect("a handle");
        assert_eq!(
            r.transfer(nothing, Some(ctx), read, &info, Vec::new()),
            Err(Error::NoResource),
            "a handle naming nothing is still that"
        );
    }

    /// Whether a blob is given memory, decided from its source alone.
    ///
    /// One entry point serves three different guest requests: one asks the renderer to supply
    /// memory, one names memory a context already has and asks for it to be published, and one
    /// brings the guest's own pages. Minting for the second kind would hand the guest fresh zeroed
    /// pages where it expected the contents of a `VkDeviceMemory` -- a wrong answer that looks
    /// like a working one.
    #[test]
    fn only_a_blob_that_asks_the_host_for_memory_is_given_any() {
        let mut r = renderer(Config::default());
        // Classic, so no renderer has to come up: a mint only needs a context to charge.
        let payer = ContextId::new(2).unwrap();
        r.context_create(payer, CapsetId::Virgl, "minting".into()).expect("a context");

        let minted = BlobDesc {
            blob_flags: 1,
            source: BlobSource::HostMinted { ctx: payer },
            // The size the venus corpus asks for a ring resource: not a whole number of pages.
            size: 0x24000 - 1,
        };
        r.resource_create_blob(ResourceHandle::new(1).unwrap(), minted, Vec::new())
            .expect("created");
        let map = r
            .with_resource(ResourceHandle::new(1).unwrap(), |res| res.shm().cloned())
            .expect("there")
            .expect("has memory");

        // Page-rounded, because the VMM maps with MAP_FIXED and because the ring layout is
        // validated against this length -- un-rounded, a layout the C accepts would be refused.
        let page = crate::guest_mem::page_size();
        assert_eq!(map.len() % page, 0, "the mapping is a whole number of pages");
        assert!(map.len() >= 0x24000 - 1, "and covers everything that was asked for");
        assert_eq!(r.budget().classic(), map.len() as u64, "and classic is charged for it");

        // A blob naming something a context already holds gets no memory of its own. There is
        // no such context in this build, so the resolution is refused before either renderer is
        // reached -- what is being asked here is that the refusal came from resolving the id and
        // not from minting something first.
        let exported = BlobDesc {
            source: BlobSource::InContext { ctx: ContextId::new(1).unwrap(), id: BlobId(9) },
            ..minted
        };
        assert_eq!(
            r.resource_create_blob(ResourceHandle::new(2).unwrap(), exported, Vec::new()),
            Err(Error::NoContext),
            "an id means what its context says; minting would answer with the wrong bytes"
        );
        assert!(
            r.with_resource(ResourceHandle::new(2).unwrap(), |res| res.shm().cloned()).is_none(),
            "and a create that failed leaves no resource behind"
        );

        // And so does a blob in memory that is not the host's to mint.
        let vram = BlobDesc { source: BlobSource::Guest, ..minted };
        r.resource_create_blob(ResourceHandle::new(3).unwrap(), vram, Vec::new()).expect("created");
        assert!(
            r.with_resource(ResourceHandle::new(3).unwrap(), |res| res.shm().cloned())
                .expect("there")
                .is_none()
        );
    }

    /// What a context may reach is what the guest kernel attached to it, and nothing else.
    ///
    /// Resource ids are device-wide -- the C keeps one table for the whole device -- so "which
    /// context created it" is not a permission, and a compositor sampling a client's window is
    /// the ordinary case rather than an error. `CTX_ATTACH_RESOURCE` is where that decision is
    /// actually made, so this gate delegates it instead of inventing a second one.
    ///
    /// No corpus can reach this: the captures are one guest, replayed one context at a time.
    #[test]
    fn a_context_reaches_the_resources_the_guest_attached_to_it() {
        use crate::budget::Account;
        use crate::venus::ring::ShmResources;

        let one = ContextId::new(1).unwrap();
        let two = ContextId::new(2).unwrap();
        let blob = ResourceHandle::new(1).unwrap();

        // The exporting allocation, as its context's object table holds it: what a borrowed
        // mapping is keyed to.
        let mut objects = crate::venus::objects::Table::new();
        objects
            .add(
                ObjectId(66),
                crate::venus::proto::types::VkObjectType::VK_OBJECT_TYPE_DEVICE_MEMORY,
                crate::venus::cs::HostHandle::forged(0x9000),
                None,
            )
            .unwrap();
        let key = objects.key_of(ObjectId(66)).unwrap();
        let pages = Storage::pages_for_test(4096, &Account::for_test(None));
        let exported = |attached: Vec<ContextId>| Resource {
            handle: blob,
            host: None,
            backing: Backing::Blob {
                desc: BlobDesc {
                    blob_flags: 1,
                    source: BlobSource::InContext { ctx: one, id: BlobId(66) },
                    size: 4096,
                },
                storage: BlobStorage::Shared {
                    storage: pages.clone(),
                    published: Published::Mapped { caching: Caching::Cached },
                    from: Exporter { ctx: ContextKey::for_test(one), key },
                },
            },
            iov: Vec::new(),
            priv_: VmmPtr(core::ptr::null_mut()),
            attached,
            native_imports: Default::default(),
        };

        let mut table = crate::Map::default();
        table.insert(blob, exported(vec![one]));
        assert!(
            matches!(table.bytes(one, blob), Some(ResourceBytes::Shared(s)) if s == pages),
            "the context it is attached to finds the storage the resource holds"
        );
        assert!(
            table.bytes(two, blob).is_none(),
            "a context the guest never attached it to reaches nothing, whoever exported it"
        );

        // Attached to both, and reached by both. Attachment is the whole gate: the storage is a
        // share, so it is not the exporting context's to be the only one that can resolve it.
        table.insert(blob, exported(vec![one, two]));
        assert!(
            matches!(table.bytes(two, blob), Some(ResourceBytes::Shared(s)) if s == pages),
            "and once the guest attaches it, the other context reaches the same bytes"
        );

        assert!(
            table.bytes(one, ResourceHandle::new(2).unwrap()).is_none(),
            "a resource that is not here is not reachable by anyone"
        );

        // Shared memory -- what a ring lives in -- is behind the same gate. It is the resource a
        // context reads commands from, so a context reaching one it was never attached to would
        // be reading another guest process's ring.
        let shm = ResourceHandle::new(4).unwrap();
        let map = Arc::new(crate::guest_mem::GuestMap::anonymous(4096).expect("minted"));
        table.insert(
            shm,
            Resource {
                handle: shm,
                host: None,
                backing: Backing::Imported {
                    desc: ImportDesc {
                        blob_mem: BlobMem::Host3d,
                        fd_type: FdType::Shm,
                        size: 4096,
                    },
                    fd: crate::guest_mem::anonymous_shm(4096, "virglrs-attach-test")
                        .expect("minted")
                        .0,
                    map: Some(Arc::clone(&map)),
                },
                iov: Vec::new(),
                priv_: VmmPtr(core::ptr::null_mut()),
                attached: vec![one],
                native_imports: Default::default(),
            },
        );
        assert!(
            matches!(table.bytes(one, shm), Some(ResourceBytes::Host(m)) if Arc::ptr_eq(&m, &map)),
            "the context it is attached to reaches the shared memory"
        );
        assert!(
            table.bytes(two, shm).is_none(),
            "a context the guest never attached it to reaches no shared memory either"
        );

        // A blob the host minted and never mapped publishes no storage either: there is memory
        // somewhere, but nothing here can say where, and saying so would be inventing it.
        let minted = ResourceHandle::new(3).unwrap();
        table.insert(
            minted,
            Resource {
                handle: minted,
                host: None,
                backing: Backing::Blob {
                    desc: BlobDesc {
                        blob_flags: 1,
                        source: BlobSource::HostMinted { ctx: one },
                        size: 4096,
                    },
                    storage: BlobStorage::Guest,
                },
                iov: Vec::new(),
                priv_: VmmPtr(core::ptr::null_mut()),
                attached: vec![one],
                native_imports: Default::default(),
            },
        );
        assert!(
            table.bytes(one, minted).is_none(),
            "a blob with no host storage resolves to nothing"
        );
    }

    #[cfg(target_os = "macos")]
    /// A classic resource whose storage is an IOSurface lends a share of it to a venus context,
    /// and one whose storage is an ordinary GL texture lends nothing.
    ///
    /// This is the classic-into-venus import: a GL client's window buffer reaching the Vulkan
    /// compositor that composites it. What it must lend is the surface itself and not its id --
    /// the system recycles ids, so an importer holding one would resolve to a stranger's surface
    /// the moment this resource died -- and the span it lends must be the surface's own, because
    /// that is what the driver is handed as a host pointer.
    #[test]
    fn a_classic_resource_lends_the_surface_its_storage_is() {
        use crate::surface::{Held, PixelFormat, Surface};
        use crate::venus::driver::Storage;
        use crate::venus::ring::ShmResources;

        let one = ContextId::new(1).unwrap();
        let two = ContextId::new(2).unwrap();
        let window = ResourceHandle::new(1).unwrap();
        let plain = ResourceHandle::new(2).unwrap();

        let surface = Surface::plain(800, 600, PixelFormat::Bgra, None).expect("the system minted");
        let (addr, extent) = (surface.host_addr(), surface.alloc_size());
        // A share of a real surface, which is what vrend's EGL image holds. No EGL here: the
        // image is how the classic side comes by the share, not what makes it one.
        let held: Arc<dyn Held> = Arc::new(surface);

        let args = ClassicArgs {
            target: crate::vrend::pipe::TextureTarget::Texture2d,
            format: crate::vrend::proto::Format::from_wire(1).expect("a format"),
            bind: crate::vrend::resource::Bind::SHARED,
            width: 800,
            height: 600,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: crate::vrend::resource::ResourceFlags::default(),
        };
        let classic = |handle, surface, attached| Resource {
            handle,
            host: None,
            backing: Backing::Classic { args, surface },
            iov: Vec::new(),
            priv_: VmmPtr(core::ptr::null_mut()),
            attached,
            native_imports: Default::default(),
        };

        let mut table = crate::Map::default();
        table.insert(window, classic(window, Some(Arc::clone(&held)), vec![one, two]));
        table.insert(plain, classic(plain, None, vec![one, two]));

        let Some(ResourceBytes::Shared(lent)) = table.bytes(two, window) else {
            panic!("the compositor's context imports the client's window buffer");
        };
        assert_eq!(lent.span(), (addr, extent), "and it is the surface's own pages it imports");
        assert_eq!(
            lent,
            Storage::lent(Arc::clone(&held)),
            "the same storage, not a second one describing the same surface"
        );
        assert!(
            matches!(lent.adoptable(), Some(crate::surface::Adoptable::Minted(_))),
            "a share, so the surface outlives the classic context that made it -- and one that \
             carries its own layout, because a minted surface knows what it is"
        );

        assert!(
            table.bytes(two, plain).is_none(),
            "a classic resource with GL storage has no host address to import"
        );
    }

    /// Whichever renderer made a resource's surface, the embedder can have it to import: a gbm
    /// buffer vrend minted one for, and one the embedder minted itself. A resource with GL storage
    /// has none to give.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_resources_surface_goes_to_the_embedder_with_its_shape() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut r = Renderer::new(
            Embedder::new(Box::new(NoSink)),
            Config { vrend: true, ..Config::default() },
        )
        .expect("vrend comes up");
        let args = |bind| ClassicArgs {
            target: crate::vrend::pipe::TextureTarget::Texture2d,
            format: crate::vrend::proto::Format::from_wire(1).expect("B8G8R8A8_UNORM"),
            bind,
            width: 64,
            height: 8,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: crate::vrend::resource::ResourceFlags::default(),
        };
        let shared = ResourceHandle::new(1).unwrap();
        let embedded = ResourceHandle::new(2).unwrap();
        let plain = ResourceHandle::new(3).unwrap();
        r.resource_create(shared, args(crate::vrend::resource::Bind::SHARED), Vec::new())
            .expect("a shared resource");
        r.resource_create_surface(
            embedded,
            SurfaceShape {
                width: 32,
                height: 4,
                format: crate::surface::PixelFormat::Rgba,
                bytes_per_row: 256,
            },
        )
        .expect("an embedder's surface");
        r.resource_create(plain, args(crate::vrend::resource::Bind::SAMPLER_VIEW), Vec::new())
            .expect("a texture");

        let id = r.resource_surface_id(shared).expect("vrend minted a surface for gbm's buffer");
        let (port, shape) = r.resource_surface_port(shared).expect("the embedder gets it");
        assert!(port.resolves_to(id.0), "the surface vrend renders into");
        assert_eq!(shape.width, 64);
        assert_eq!(shape.height, 8);
        assert_eq!(shape.drm_fourcc, crate::surface::PixelFormat::Bgra.drm_fourcc());
        assert!(shape.bytes_per_row >= 64 * 4, "a whole row");

        let (_, shape) = r.resource_surface_port(embedded).expect("its own surface comes back");
        assert_eq!(
            (shape.width, shape.height, shape.drm_fourcc, shape.bytes_per_row),
            (32, 4, crate::surface::PixelFormat::Rgba.drm_fourcc(), 256)
        );

        assert_eq!(r.resource_surface_port(plain).err(), Some(Error::NotExportable));
        assert_eq!(
            r.resource_surface_port(ResourceHandle::new(9).unwrap()).err(),
            Some(Error::NoResource)
        );
    }

    /// A guest's video decoder shares its picture plane by plane, each plane a resource of its
    /// own: a shared luma plane and a shared chroma plane each go to the embedder as a surface in
    /// that plane's own format, so another driver can import them. A plane nobody shares keeps
    /// GL storage, as does a one-channel scanout, which no compositor makes.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_shared_video_plane_goes_to_the_embedder_as_a_surface_of_its_own() {
        use crate::vrend::resource::Bind;
        let _display = crate::vrend::one_display_at_a_time();
        let mut r = Renderer::new(
            Embedder::new(Box::new(NoSink)),
            Config { vrend: true, ..Config::default() },
        )
        .expect("vrend comes up");
        if skips_without_plane_surfaces(
            &r,
            "a_shared_video_plane_goes_to_the_embedder_as_a_surface_of_its_own",
        ) {
            return;
        }
        let by_name = |name: &str| {
            (0..1024)
                .filter_map(crate::vrend::proto::Format::from_wire)
                .find(|f| f.describe().is_some_and(|d| d.name == name))
                .unwrap_or_else(|| panic!("no format {name}"))
        };
        let args = |format, bind, width, height| ClassicArgs {
            target: crate::vrend::pipe::TextureTarget::Texture2d,
            format,
            bind,
            width,
            height,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: crate::vrend::resource::ResourceFlags::default(),
        };
        let (luma, chroma, private, scanout) = (
            ResourceHandle::new(1).unwrap(),
            ResourceHandle::new(2).unwrap(),
            ResourceHandle::new(3).unwrap(),
            ResourceHandle::new(4).unwrap(),
        );
        let decoded = Bind::SAMPLER_VIEW.0 | Bind::RENDER_TARGET.0;
        r.resource_create(
            luma,
            args(by_name("R8_UNORM"), Bind(decoded | Bind::SHARED.0), 100, 16),
            vec![],
        )
        .expect("a luma plane");
        r.resource_create(
            chroma,
            args(by_name("R8G8_UNORM"), Bind(decoded | Bind::SHARED.0), 50, 8),
            vec![],
        )
        .expect("a chroma plane");
        r.resource_create(private, args(by_name("R8_UNORM"), Bind(decoded), 100, 16), vec![])
            .expect("an unshared plane");
        r.resource_create(
            scanout,
            args(by_name("R8_UNORM"), Bind(decoded | Bind::SCANOUT.0), 100, 16),
            vec![],
        )
        .expect("a one-channel scanout");

        let (_, shape) = r.resource_surface_port(luma).expect("the luma plane is a surface");
        assert_eq!(
            (shape.width, shape.height, shape.drm_fourcc),
            (100, 16, crate::surface::PixelFormat::R8.drm_fourcc())
        );
        assert!(shape.bytes_per_row >= 100, "a whole row");
        let (_, shape) = r.resource_surface_port(chroma).expect("the chroma plane is a surface");
        assert_eq!(
            (shape.width, shape.height, shape.drm_fourcc),
            (50, 8, crate::surface::PixelFormat::Rg8.drm_fourcc())
        );
        assert!(shape.bytes_per_row >= 100, "a whole row");

        assert_eq!(r.resource_surface_port(private).err(), Some(Error::NotExportable));
        assert_eq!(r.resource_surface_port(scanout).err(), Some(Error::NotExportable));
    }

    /// A decode target that is one resource with two planes goes to the embedder whole, as NV12,
    /// and its next picture is settled before END_FRAME returns: the embedder reads the planes on
    /// a queue of its own, where no barrier here stands.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_two_plane_decode_target_goes_to_the_embedder_and_then_decodes_in_step() {
        use crate::vrend::encode::encode;
        use crate::vrend::proto::{Command, VideoBuffer, VideoBufferHandle};
        use crate::vrend::resource::Bind;
        const W: u32 = 100;
        const H: u32 = 16;
        let _display = crate::vrend::one_display_at_a_time();
        let (mut r, ctx, ..) = video_planes(W, H);
        let target = ResourceHandle::new(3).unwrap();
        let nv12 = format_named("Y8_U8V8_420_UNORM");
        r.resource_create(
            target,
            ClassicArgs {
                target: crate::vrend::pipe::TextureTarget::Texture2d,
                format: nv12,
                bind: Bind(Bind::SAMPLER_VIEW.0 | Bind::RENDER_TARGET.0),
                width: W,
                height: H,
                depth: 1,
                array_size: 1,
                last_level: 0,
                nr_samples: 0,
                flags: crate::vrend::resource::ResourceFlags::default(),
            },
            Vec::new(),
        )
        .expect("a composite decode target");
        r.ctx_attach_resource(ctx, target);
        let mut wire = Vec::new();
        encode(
            &Command::CreateVideoBuffer(VideoBuffer {
                handle: VideoBufferHandle(1),
                format: nv12.wire(),
                width: W,
                height: H,
                planes: vec![target],
            }),
            &mut wire,
        );
        let wire: Vec<u8> = wire.iter().flat_map(|d| d.to_le_bytes()).collect();
        assert!(matches!(r.submit_cmd(ctx, &wire), Ok(Submitted::Done)), "accepted");
        assert_eq!(
            r.video_settles_at_end_frame(ctx, VideoBufferHandle(1)),
            Some(false),
            "nobody outside has it yet"
        );

        let id = r.resource_surface_id(target).expect("it is a surface");
        let (port, shape) = r.resource_surface_port(target).expect("the embedder gets it");
        assert!(port.resolves_to(id.0), "the surface the decoder writes");
        assert_eq!(
            (shape.width, shape.height, shape.drm_fourcc.get()),
            (W, H, u32::from_le_bytes(*b"NV12"))
        );
        assert!(shape.bytes_per_row >= W, "a whole row of luma");
        assert_eq!(
            r.video_settles_at_end_frame(ctx, VideoBufferHandle(1)),
            Some(true),
            "the embedder may be reading it"
        );
    }

    /// A guest maps a decoded picture a plane at a time: the box is in the plane's pixels and the
    /// offset into the target's own pages says which plane. Refused, `vaGetImage` handed out
    /// zeros -- a green picture -- and mpv lost its GL context.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_transfer_of_a_two_plane_decode_target_moves_the_plane_its_offset_names() {
        use crate::vrend::encode::encode;
        use crate::vrend::pipe::TransferDirection;
        use crate::vrend::proto::{Box3, Command, Transfer};
        use crate::vrend::resource::Bind;
        const W: u32 = 102;
        const H: u32 = 18;
        const LUMA: usize = (W * H) as usize;
        const CHROMA: usize = LUMA / 2;
        let _display = crate::vrend::one_display_at_a_time();
        let (mut r, ctx, ..) = video_planes(W, H);
        let target = ResourceHandle::new(3).unwrap();
        let args = ClassicArgs {
            target: crate::vrend::pipe::TextureTarget::Texture2d,
            format: format_named("Y8_U8V8_420_UNORM"),
            bind: Bind(Bind::SAMPLER_VIEW.0 | Bind::RENDER_TARGET.0),
            width: W,
            height: H,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: crate::vrend::resource::ResourceFlags::default(),
        };
        // Pages past the picture, as the guest kernel rounds an allocation up.
        let picture: Vec<u8> = (0..LUMA + CHROMA).map(|i| (i % 251) as u8).collect();
        let mut pages = picture.clone();
        pages.resize(4096, 0);
        let iov = vec![GuestIov { base: crate::abi::VmmPtr(pages.as_mut_ptr().cast()), len: 4096 }];
        r.resource_create(target, args, iov).expect("a composite decode target");
        r.ctx_attach_resource(ctx, target);

        let mut go = |offset: usize, [x, y, w, h]: [i32; 4], direction| {
            let mut wire = Vec::new();
            encode(
                &Command::Transfer3d {
                    transfer: Transfer {
                        resource: target,
                        level: 0,
                        usage: 0,
                        stride: 0,
                        layer_stride: 0,
                        region: Box3 { x, y, z: 0, width: w, height: h, depth: 1 },
                    },
                    offset: offset as u32,
                    direction,
                },
                &mut wire,
            );
            let wire: Vec<u8> = wire.iter().flat_map(|d| d.to_le_bytes()).collect();
            matches!(r.submit_cmd(ctx, &wire), Ok(Submitted::Done))
        };
        let (w, h) = (W as i32, H as i32);
        let (up, down) = (TransferDirection::ToHost, TransferDirection::FromHost);
        assert!(go(0, [0, 0, w, h], up), "the luma goes up");
        assert!(go(LUMA, [0, 0, w / 2, h / 2], up), "the chroma goes up");
        // SAFETY: the pages are this test's own, and nothing else is using them.
        let page = |at: usize| unsafe { (pages.as_ptr() as *mut u8).add(at) };
        let blank = || (0..4096).for_each(|i| unsafe { page(i).write_volatile(0xfe) });
        let held = |from: usize, n: usize| -> Vec<u8> {
            (from..from + n).map(|i| unsafe { page(i).read_volatile() }).collect()
        };
        blank();
        assert!(go(0, [0, 0, w, h], down), "the luma comes back");
        assert_eq!(held(0, LUMA), picture[..LUMA], "the luma as written");
        assert!(held(LUMA, CHROMA).iter().all(|&b| b == 0xfe), "and nothing past it");
        assert!(go(LUMA, [0, 0, w / 2, h / 2], down), "the chroma comes back");
        assert_eq!(held(LUMA, CHROMA), picture[LUMA..], "the chroma as written");

        // A box of four pixels by two, from the chroma's (3, 2).
        blank();
        let at = |row: usize| LUMA + (2 + row) * W as usize + 3 * 2;
        assert!(go(at(0), [3, 2, 4, 2], down), "a box of the chroma comes back");
        for row in 0..2 {
            assert_eq!(held(at(row), 8), picture[at(row)..at(row) + 8], "row {row} of the box");
            assert_eq!(held(at(row) - 1, 1), [0xfe], "nothing left of it");
            assert_eq!(held(at(row) + 8, 1), [0xfe], "nothing right of it");
        }

        // The chroma is half the picture's size: a box that fits the luma alone is no box of it.
        assert!(!go(LUMA, [0, 0, w, h / 2], down), "a box wider than the chroma");
    }

    /// A guest's VA driver writes a picture into its shared planes with ordinary transfers
    /// (`vaPutImage`, a software decoder's output): the bytes land in the plane's surface, where
    /// another driver importing it reads them.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_write_into_a_shared_video_plane_lands_in_its_surface() {
        use crate::vrend::encode::encode;
        use crate::vrend::proto::{Box3, Command, Transfer};
        use crate::vrend::resource::Bind;
        const W: u32 = 100;
        const H: u32 = 16;
        let _display = crate::vrend::one_display_at_a_time();
        let mut r = Renderer::new(
            Embedder::new(Box::new(NoSink)),
            Config { vrend: true, ..Config::default() },
        )
        .expect("vrend comes up");
        let ctx = ContextId::new(1).unwrap();
        r.context_create(ctx, CapsetId::Virgl, "va".into()).expect("a context");
        if skips_without_plane_surfaces(
            &r,
            "a_write_into_a_shared_video_plane_lands_in_its_surface",
        ) {
            return;
        }
        let format = (0..1024)
            .filter_map(crate::vrend::proto::Format::from_wire)
            .find(|f| f.describe().is_some_and(|d| d.name == "R8_UNORM"))
            .expect("R8_UNORM");
        let luma = ResourceHandle::new(1).unwrap();
        let args = ClassicArgs {
            target: crate::vrend::pipe::TextureTarget::Texture2d,
            format,
            bind: Bind(Bind::SAMPLER_VIEW.0 | Bind::RENDER_TARGET.0 | Bind::SHARED.0),
            width: W,
            height: H,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: crate::vrend::resource::ResourceFlags::default(),
        };
        r.resource_create(luma, args, Vec::new()).expect("a luma plane");
        r.ctx_attach_resource(ctx, luma);
        assert!(r.resource_surface_port(luma).is_ok(), "the plane is a surface");

        let pixel = |x: u32, y: u32| (x * 3 + y * 7) as u8;
        let bytes: Vec<u8> = (0..H).flat_map(|y| (0..W).map(move |x| pixel(x, y))).collect();
        let words: Vec<u32> = bytes
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("whole words")))
            .collect();
        let mut wire = Vec::new();
        encode(
            &Command::ResourceInlineWrite {
                transfer: Transfer {
                    resource: luma,
                    level: 0,
                    usage: 0,
                    stride: 0,
                    layer_stride: 0,
                    region: Box3 { x: 0, y: 0, z: 0, width: W as i32, height: H as i32, depth: 1 },
                },
                data: &words,
            },
            &mut wire,
        );
        let wire: Vec<u8> = wire.iter().flat_map(|d| d.to_le_bytes()).collect();
        assert!(matches!(r.submit_cmd(ctx, &wire), Ok(Submitted::Done)), "the write is accepted");

        let pitch =
            r.resource_surface_port(luma).expect("still a surface").1.bytes_per_row as usize;
        let mut read = vec![0u8; pitch * H as usize];
        assert_eq!(r.resource_read_surface(luma, &mut read, pitch, H), Some(H), "every row");
        let wrong = (0..H)
            .flat_map(|y| (0..W).map(move |x| (x, y)))
            .filter(|&(x, y)| read[y as usize * pitch + x as usize] != pixel(x, y))
            .count();
        assert_eq!(wrong, 0, "every byte of the plane as written");
    }

    /// A video surface's planes are plain textures when made -- ffmpeg and GStreamer ask for no
    /// exportable memory -- and become surfaces when the guest makes them a video buffer, so a
    /// player's frames can be imported by another driver. A write after that lands in the
    /// surface.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_video_buffers_planes_become_surfaces() {
        use crate::vrend::encode::encode;
        use crate::vrend::proto::{Box3, Command, Transfer, VideoBuffer, VideoBufferHandle};
        use crate::vrend::resource::Bind;
        const W: u32 = 112;
        const H: u32 = 16;
        let _display = crate::vrend::one_display_at_a_time();
        let mut r = Renderer::new(
            Embedder::new(Box::new(NoSink)),
            Config { vrend: true, ..Config::default() },
        )
        .expect("vrend comes up");
        let ctx = ContextId::new(1).unwrap();
        r.context_create(ctx, CapsetId::Virgl, "va".into()).expect("a context");
        if skips_without_plane_surfaces(&r, "a_video_buffers_planes_become_surfaces") {
            return;
        }
        let by_name = |name: &str| {
            (0..1024)
                .filter_map(crate::vrend::proto::Format::from_wire)
                .find(|f| f.describe().is_some_and(|d| d.name == name))
                .unwrap_or_else(|| panic!("no format {name}"))
        };
        let plane = |format, width, height| ClassicArgs {
            target: crate::vrend::pipe::TextureTarget::Texture2d,
            format,
            bind: Bind(Bind::SAMPLER_VIEW.0 | Bind::RENDER_TARGET.0),
            width,
            height,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: crate::vrend::resource::ResourceFlags::default(),
        };
        let (luma, chroma) = (ResourceHandle::new(1).unwrap(), ResourceHandle::new(2).unwrap());
        r.resource_create(luma, plane(by_name("R8_UNORM"), W, H), Vec::new()).expect("luma");
        r.resource_create(chroma, plane(by_name("R8G8_UNORM"), W / 2, H / 2), Vec::new())
            .expect("chroma");
        r.ctx_attach_resource(ctx, luma);
        r.ctx_attach_resource(ctx, chroma);
        assert_eq!(
            r.resource_surface_port(luma).err(),
            Some(Error::NotExportable),
            "plain at first"
        );

        let pixel = |x: u32, y: u32| (x * 5 + y * 3) as u8;
        let bytes: Vec<u8> = (0..H).flat_map(|y| (0..W).map(move |x| pixel(x, y))).collect();
        let words: Vec<u32> = bytes
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("whole words")))
            .collect();
        let mut wire = Vec::new();
        encode(
            &Command::CreateVideoBuffer(VideoBuffer {
                handle: VideoBufferHandle(1),
                format: by_name("Y8_U8V8_420_UNORM").wire(),
                width: W,
                height: H,
                planes: vec![luma, chroma],
            }),
            &mut wire,
        );
        encode(
            &Command::ResourceInlineWrite {
                transfer: Transfer {
                    resource: luma,
                    level: 0,
                    usage: 0,
                    stride: 0,
                    layer_stride: 0,
                    region: Box3 { x: 0, y: 0, z: 0, width: W as i32, height: H as i32, depth: 1 },
                },
                data: &words,
            },
            &mut wire,
        );
        let wire: Vec<u8> = wire.iter().flat_map(|d| d.to_le_bytes()).collect();
        assert!(matches!(r.submit_cmd(ctx, &wire), Ok(Submitted::Done)), "accepted");

        let (_, shape) = r.resource_surface_port(luma).expect("the luma plane is now a surface");
        assert_eq!(
            (shape.width, shape.height, shape.drm_fourcc),
            (W, H, crate::surface::PixelFormat::R8.drm_fourcc())
        );
        let (_, shape) =
            r.resource_surface_port(chroma).expect("the chroma plane is now a surface");
        assert_eq!(
            (shape.width, shape.height, shape.drm_fourcc),
            (W / 2, H / 2, crate::surface::PixelFormat::Rg8.drm_fourcc())
        );
        let pitch = r.resource_surface_port(luma).expect("a surface").1.bytes_per_row as usize;
        let mut read = vec![0u8; pitch * H as usize];
        assert_eq!(r.resource_read_surface(luma, &mut read, pitch, H), Some(H), "every row");
        let wrong = (0..H)
            .flat_map(|y| (0..W).map(move |x| (x, y)))
            .filter(|&(x, y)| read[y as usize * pitch + x as usize] != pixel(x, y))
            .count();
        assert_eq!(wrong, 0, "the write landed in the surface");
    }

    /// Whether a test about a promoted video plane must skip on `r`'s host, said loudly when it
    /// must: see [`crate::vrend::Vrend::plane_surface_refusal`].
    #[cfg(target_os = "macos")]
    fn skips_without_plane_surfaces(r: &Renderer, test: &str) -> bool {
        let Some(why) = r.vrend.as_ref().expect("vrend").plane_surface_refusal() else {
            return false;
        };
        eprintln!("SKIPPED {test}: {why}; it needs a host GL that takes R8 and RG8 IOSurfaces");
        true
    }

    /// The format named `name`, by its description.
    #[cfg(target_os = "macos")]
    fn format_named(name: &str) -> crate::vrend::proto::Format {
        (0..1024)
            .filter_map(crate::vrend::proto::Format::from_wire)
            .find(|f| f.describe().is_some_and(|d| d.name == name))
            .unwrap_or_else(|| panic!("no format {name}"))
    }

    /// A vrend renderer with one context, holding the planes of a `w` x `h` 4:2:0 picture made
    /// as players make them: a plain R8 luma and RG8 chroma texture, attached to the context.
    #[cfg(target_os = "macos")]
    fn video_planes(w: u32, h: u32) -> (Renderer, ContextId, ResourceHandle, ResourceHandle) {
        let mut r = Renderer::new(
            Embedder::new(Box::new(NoSink)),
            Config { vrend: true, ..Config::default() },
        )
        .expect("vrend comes up");
        let ctx = ContextId::new(1).unwrap();
        r.context_create(ctx, CapsetId::Virgl, "va".into()).expect("a context");
        let (luma, chroma) = (ResourceHandle::new(1).unwrap(), ResourceHandle::new(2).unwrap());
        add_video_planes(&mut r, ctx, (w, h), luma, chroma);
        (r, ctx, luma, chroma)
    }

    /// The planes of a `w` x `h` 4:2:0 picture, made as [`video_planes`] makes them under
    /// `luma` and `chroma` and attached to `ctx`.
    #[cfg(target_os = "macos")]
    fn add_video_planes(
        r: &mut Renderer,
        ctx: ContextId,
        (w, h): (u32, u32),
        luma: ResourceHandle,
        chroma: ResourceHandle,
    ) {
        use crate::vrend::resource::Bind;
        let plane = |format, width, height| ClassicArgs {
            target: crate::vrend::pipe::TextureTarget::Texture2d,
            format,
            bind: Bind(Bind::SAMPLER_VIEW.0 | Bind::RENDER_TARGET.0),
            width,
            height,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: crate::vrend::resource::ResourceFlags::default(),
        };
        r.resource_create(luma, plane(format_named("R8_UNORM"), w, h), Vec::new()).expect("luma");
        r.resource_create(chroma, plane(format_named("R8G8_UNORM"), w / 2, h / 2), Vec::new())
            .expect("chroma");
        r.ctx_attach_resource(ctx, luma);
        r.ctx_attach_resource(ctx, chroma);
    }

    /// CREATE_VIDEO_BUFFER `handle` for a `w` x `h` 4:2:0 picture over `luma` and `chroma`.
    #[cfg(target_os = "macos")]
    fn create_video_buffer(
        r: &mut Renderer,
        ctx: ContextId,
        handle: u32,
        (w, h): (u32, u32),
        luma: ResourceHandle,
        chroma: ResourceHandle,
    ) {
        use crate::vrend::encode::encode;
        use crate::vrend::proto::{Command, VideoBuffer, VideoBufferHandle};
        let mut wire = Vec::new();
        encode(
            &Command::CreateVideoBuffer(VideoBuffer {
                handle: VideoBufferHandle(handle),
                format: format_named("Y8_U8V8_420_UNORM").wire(),
                width: w,
                height: h,
                planes: vec![luma, chroma],
            }),
            &mut wire,
        );
        let wire: Vec<u8> = wire.iter().flat_map(|d| d.to_le_bytes()).collect();
        assert!(matches!(r.submit_cmd(ctx, &wire), Ok(Submitted::Done)), "accepted");
    }

    /// A plane whose copy into its new surface fails keeps the storage it has: the surface would
    /// hold none of the plane's pixels, and the swap would report success for a plane it emptied.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_plane_whose_copy_into_its_surface_fails_keeps_its_storage() {
        let _display = crate::vrend::one_display_at_a_time();
        crate::vrend::resource::plane_faults::fail_copies();
        let (mut r, ctx, luma, chroma) = video_planes(112, 16);
        create_video_buffer(&mut r, ctx, 1, (112, 16), luma, chroma);
        for (name, plane) in [("luma", luma), ("chroma", chroma)] {
            assert_eq!(
                r.resource_surface_port(plane).err(),
                Some(Error::NotExportable),
                "the {name} plane kept its plain texture"
            );
        }
    }

    /// A host GL that takes one plane format and refuses the other is asked for the refused one
    /// once: it answers the same way every time, and asking again only mints a surface to free
    /// it. The accepted format goes on being asked, and goes on being a surface.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_refused_plane_format_is_not_asked_for_again_when_the_other_is_taken() {
        use crate::surface::PixelFormat;
        use crate::vrend::resource::plane_faults;
        let _display = crate::vrend::one_display_at_a_time();
        plane_faults::refuse(PixelFormat::Rg8);
        let (mut r, ctx, luma, chroma) = video_planes(112, 16);
        if skips_without_plane_surfaces(
            &r,
            "a_refused_plane_format_is_not_asked_for_again_when_the_other_is_taken",
        ) {
            return;
        }
        create_video_buffer(&mut r, ctx, 1, (112, 16), luma, chroma);
        let (luma2, chroma2) = (ResourceHandle::new(3).unwrap(), ResourceHandle::new(4).unwrap());
        add_video_planes(&mut r, ctx, (112, 16), luma2, chroma2);
        create_video_buffer(&mut r, ctx, 2, (112, 16), luma2, chroma2);
        assert_eq!(plane_faults::asked(PixelFormat::R8), 2, "the taken format, once per buffer");
        assert_eq!(plane_faults::asked(PixelFormat::Rg8), 1, "the refused format, once");
        assert!(r.resource_surface_port(luma2).is_ok(), "the second luma plane is a surface");
        assert_eq!(
            r.resource_surface_port(chroma2).err(),
            Some(Error::NotExportable),
            "the second chroma plane stays plain"
        );
    }

    /// A host GL that takes no plane surface leaves a video buffer's planes as they were made:
    /// plain textures, written and read back as before, and a decode into them that END_FRAME
    /// does not wait for. This is the path every stock guest takes on such a host.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_host_gl_refusing_plane_surfaces_leaves_the_planes_plain() {
        use crate::abi::{GuestIov, VmmPtr};
        use crate::surface::PixelFormat;
        use crate::vrend::encode::encode;
        use crate::vrend::proto::{Box3, Command, Transfer, VideoBufferHandle};
        use crate::vrend::resource::plane_faults;
        const W: u32 = 112;
        const H: u32 = 16;
        let _display = crate::vrend::one_display_at_a_time();
        plane_faults::refuse(PixelFormat::R8);
        plane_faults::refuse(PixelFormat::Rg8);
        let (mut r, ctx, luma, chroma) = video_planes(W, H);
        create_video_buffer(&mut r, ctx, 1, (W, H), luma, chroma);
        assert_eq!(plane_faults::asked(PixelFormat::R8), 1, "the host GL was asked, and refused");
        for (name, plane) in [("luma", luma), ("chroma", chroma)] {
            assert_eq!(
                r.resource_surface_port(plane).err(),
                Some(Error::NotExportable),
                "the {name} plane is still a plain texture"
            );
        }
        assert_eq!(
            r.video_settles_at_end_frame(ctx, VideoBufferHandle(1)),
            Some(false),
            "a decode into plain planes lands without END_FRAME waiting for it"
        );

        let pixel = |x: u32, y: u32| (x * 7 + y * 11) as u8;
        let bytes: Vec<u8> = (0..H).flat_map(|y| (0..W).map(move |x| pixel(x, y))).collect();
        let words: Vec<u32> = bytes
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("whole words")))
            .collect();
        let region = Box3 { x: 0, y: 0, z: 0, width: W as i32, height: H as i32, depth: 1 };
        let mut wire = Vec::new();
        encode(
            &Command::ResourceInlineWrite {
                transfer: Transfer {
                    resource: luma,
                    level: 0,
                    usage: 0,
                    stride: 0,
                    layer_stride: 0,
                    region,
                },
                data: &words,
            },
            &mut wire,
        );
        let wire: Vec<u8> = wire.iter().flat_map(|d| d.to_le_bytes()).collect();
        assert!(matches!(r.submit_cmd(ctx, &wire), Ok(Submitted::Done)), "the write is taken");

        let mut read = vec![0u8; (W * H) as usize];
        let iov = vec![GuestIov { base: VmmPtr(read.as_mut_ptr().cast()), len: read.len() }];
        let info = transfer::Info {
            level: 0,
            stride: W,
            layer_stride: 0,
            offset: 0,
            region,
            synchronized: false,
        };
        r.transfer(luma, Some(ctx), transfer::Direction::ToGuest, &info, iov)
            .expect("the plain plane reads back");
        assert_eq!(read, bytes, "and reads back what was written");
    }

    /// Rows written into an embedder's surface read back the same, before vrend adopts it and
    /// after, and a write laid out otherwise than the surface is refused.
    #[cfg(target_os = "macos")]
    #[test]
    fn an_embedders_surface_takes_rows_and_gives_them_back() {
        use crate::vrend::encode::encode;
        use crate::vrend::proto::Command;

        let _display = crate::vrend::one_display_at_a_time();
        let mut r = Renderer::new(
            Embedder::new(Box::new(NoSink)),
            Config { vrend: true, ..Config::default() },
        )
        .expect("vrend comes up");
        let compositor = ContextId::new(1).unwrap();
        r.context_create(compositor, CapsetId::Virgl, "compositor".into()).expect("a context");
        let window = ResourceHandle::new(1).unwrap();
        const W: u32 = 64;
        const H: u32 = 8;
        const PITCH: usize = 256;
        r.resource_create_surface(
            window,
            SurfaceShape {
                width: W,
                height: H,
                format: crate::surface::PixelFormat::Bgra,
                bytes_per_row: PITCH as u32,
            },
        )
        .expect("a surface");
        let pattern: Vec<u8> = (0..PITCH * H as usize).map(|i| (i * 7 + 3) as u8).collect();
        let read = |r: &mut Renderer| {
            let mut rows = vec![0u8; PITCH * H as usize];
            assert_eq!(r.resource_read_surface(window, &mut rows, PITCH, H), Some(H));
            rows
        };

        r.resource_write_surface(window, &pattern, PITCH, H).expect("the rows are taken");
        assert_eq!(read(&mut r), pattern, "read back from the embedder's surface");

        assert_eq!(
            r.resource_write_surface(window, &pattern, PITCH - 4, H),
            Err(Error::SurfaceLayout),
            "another pitch"
        );
        assert_eq!(
            r.resource_write_surface(window, &pattern, PITCH, H - 1),
            Err(Error::SurfaceLayout),
            "another height"
        );
        assert_eq!(
            r.resource_write_surface(window, &pattern[1..], PITCH, H),
            Err(Error::SurfaceLayout),
            "too few bytes"
        );
        assert_eq!(
            r.resource_write_surface(ResourceHandle::new(9).unwrap(), &pattern, PITCH, H),
            Err(Error::NoResource)
        );

        r.ctx_attach_resource(compositor, window);
        let mut wire = Vec::new();
        encode(
            &Command::PipeResourceSetType {
                resource: window,
                format: crate::vrend::proto::Format::from_wire(1).expect("B8G8R8A8_UNORM"),
                bind: crate::vrend::resource::Bind::SAMPLER_VIEW.0,
                width: W,
                height: H,
                usage: 0,
                modifier: 0,
                planes: vec![crate::vrend::proto::Plane { stride: PITCH as u32, offset: 0 }],
            },
            &mut wire,
        );
        let bytes: Vec<u8> = wire.iter().flat_map(|d| d.to_le_bytes()).collect();
        assert!(matches!(r.submit_cmd(compositor, &bytes), Ok(Submitted::Done)));
        assert!(
            r.vrend.as_mut().expect("vrend").resource_surface_share(window).is_some(),
            "vrend adopted the surface"
        );
        assert_eq!(read(&mut r), pattern, "vrend's texture is the same pages");
        let again: Vec<u8> = pattern.iter().map(|b| !b).collect();
        r.resource_write_surface(window, &again, PITCH, H).expect("written through vrend's share");
        assert_eq!(read(&mut r), again);
    }

    /// A restore that leaves out a resource a classic context's journal names says how many of
    /// its commands it dropped, so the VMM can refuse the restore there rather than at the next
    /// frame; one that re-creates it drops nothing. The resource is an embedder's surface, the
    /// one kind of resource the VMM, not the guest's commands, must put back.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_replay_counts_what_a_missing_surface_cost_it() {
        use crate::vrend::encode::encode;
        use crate::vrend::pipe::{Swizzle, TextureTarget};
        use crate::vrend::proto::{Command, Object, SamplerView};

        let _display = crate::vrend::one_display_at_a_time();
        let compositor = ContextId::new(1).unwrap();
        let window = ResourceHandle::new(1).unwrap();
        let shape = SurfaceShape {
            width: 64,
            height: 8,
            format: crate::surface::PixelFormat::Bgra,
            bytes_per_row: 256,
        };
        let fresh = |with_surface: bool| {
            let mut r = Renderer::new(
                Embedder::new(Box::new(NoSink)),
                Config { vrend: true, ..Config::default() },
            )
            .expect("vrend comes up");
            r.context_create(compositor, CapsetId::Virgl, "compositor".into()).expect("a context");
            if with_surface {
                r.resource_create_surface(window, shape).expect("a surface");
                r.ctx_attach_resource(compositor, window);
            }
            r
        };
        let mut live = fresh(true);
        let mut wire = Vec::new();
        encode(
            &Command::PipeResourceSetType {
                resource: window,
                format: crate::vrend::proto::Format::from_wire(1).expect("B8G8R8A8_UNORM"),
                bind: crate::vrend::resource::Bind::SAMPLER_VIEW.0,
                width: 64,
                height: 8,
                usage: 0,
                modifier: 0,
                planes: vec![crate::vrend::proto::Plane { stride: 256, offset: 0 }],
            },
            &mut wire,
        );
        encode(
            &Command::CreateObject {
                handle: crate::vrend::proto::ObjectHandle::new(5).unwrap(),
                object: Object::SamplerView(SamplerView {
                    resource: window,
                    format: crate::vrend::proto::Format::from_wire(1).expect("B8G8R8A8_UNORM"),
                    target: TextureTarget::Texture2d,
                    first_element_or_layers: 0,
                    last_element_or_levels: 0,
                    swizzle: [Swizzle::X, Swizzle::Y, Swizzle::Z, Swizzle::W],
                }),
            },
            &mut wire,
        );
        let bytes: Vec<u8> = wire.iter().flat_map(|d| d.to_le_bytes()).collect();
        assert!(matches!(live.submit_cmd(compositor, &bytes), Ok(Submitted::Done)));
        let journal = live.journal_export(compositor).expect("a classic context journals");
        drop(live);

        let replay = |r: &mut Renderer| {
            r.replay_begin(compositor).expect("rebuilding");
            r.journal_restore(compositor, &journal).expect("the journal reads");
            r.replay_upto(compositor, u64::MAX).expect("a dropped command does not poison");
            r.replay_end(compositor).expect("the context is here")
        };
        let mut lossy = fresh(false);
        assert!(replay(&mut lossy) > 0, "the commands that named the surface are counted");
        drop(lossy);
        let mut whole = fresh(true);
        assert_eq!(replay(&mut whole), 0, "with the surface back, nothing is dropped");
        drop(whole);
        let mut early = fresh(true);
        early.replay_begin(compositor).expect("rebuilding");
        early.journal_restore(compositor, &journal).expect("the journal reads");
        assert!(
            early.replay_end(compositor).expect("the context is here") > 0,
            "entries handed over and never fed are lost too"
        );
    }

    /// A guest may free a resource while an object over it lives on: Mesa queues the view's
    /// `DESTROY_OBJECT` in a command buffer it has not flushed yet and drops its last reference
    /// to the texture at once, so `RESOURCE_UNREF` reaches the host first. A snapshot taken in
    /// between holds the object and not the resource, and the VMM, rightly, does not re-create
    /// what the guest freed. The export leaves that object's create out, so the rebuild drops
    /// nothing, and the guest's `DESTROY_OBJECT` when it does arrive is a no-op.
    #[cfg(target_os = "macos")]
    #[test]
    fn an_object_over_a_freed_resource_is_not_exported() {
        use crate::vrend::encode::encode;
        use crate::vrend::pipe::{Swizzle, TextureTarget};
        use crate::vrend::proto::{Command, Object, ObjectHandle, ObjectType, SamplerView};

        let _display = crate::vrend::one_display_at_a_time();
        let compositor = ContextId::new(1).unwrap();
        let window = ResourceHandle::new(1).unwrap();
        let view = ObjectHandle::new(5).unwrap();
        let shape = SurfaceShape {
            width: 64,
            height: 8,
            format: crate::surface::PixelFormat::Bgra,
            bytes_per_row: 256,
        };
        let fresh = |with_surface: bool| {
            let mut r = Renderer::new(
                Embedder::new(Box::new(NoSink)),
                Config { vrend: true, ..Config::default() },
            )
            .expect("vrend comes up");
            r.context_create(compositor, CapsetId::Virgl, "compositor".into()).expect("a context");
            if with_surface {
                r.resource_create_surface(window, shape).expect("a surface");
                r.ctx_attach_resource(compositor, window);
            }
            r
        };
        let submit = |r: &mut Renderer, commands: &[Command]| {
            let mut wire = Vec::new();
            for c in commands {
                encode(c, &mut wire);
            }
            let bytes: Vec<u8> = wire.iter().flat_map(|d| d.to_le_bytes()).collect();
            r.submit_cmd(compositor, &bytes)
        };
        let mut live = fresh(true);
        let made = submit(
            &mut live,
            &[
                Command::PipeResourceSetType {
                    resource: window,
                    format: crate::vrend::proto::Format::from_wire(1).expect("B8G8R8A8_UNORM"),
                    bind: crate::vrend::resource::Bind::SAMPLER_VIEW.0,
                    width: 64,
                    height: 8,
                    usage: 0,
                    modifier: 0,
                    planes: vec![crate::vrend::proto::Plane { stride: 256, offset: 0 }],
                },
                Command::CreateObject {
                    handle: view,
                    object: Object::SamplerView(SamplerView {
                        resource: window,
                        format: crate::vrend::proto::Format::from_wire(1).expect("B8G8R8A8_UNORM"),
                        target: TextureTarget::Texture2d,
                        first_element_or_layers: 0,
                        last_element_or_levels: 0,
                        swizzle: [Swizzle::X, Swizzle::Y, Swizzle::Z, Swizzle::W],
                    }),
                },
            ],
        );
        assert!(matches!(made, Ok(Submitted::Done)));
        live.resource_unref(window);
        let journal = live.journal_export(compositor).expect("a classic context journals");
        drop(live);

        let mut restored = fresh(false);
        restored.replay_begin(compositor).expect("rebuilding");
        restored.journal_restore(compositor, &journal).expect("the journal reads");
        restored.replay_upto(compositor, u64::MAX).expect("nothing poisons");
        assert_eq!(
            restored.replay_end(compositor).expect("the context is here"),
            0,
            "the view over a resource the guest freed is not part of the world to rebuild"
        );
        let destroyed = submit(
            &mut restored,
            &[Command::DestroyObject { kind: ObjectType::SamplerView, handle: view }],
        );
        assert!(
            matches!(destroyed, Ok(Submitted::Done)),
            "the guest's late destroy of the view is harmless: {destroyed:?}"
        );
    }

    /// A classic context's journal types only the resources attached to it. Another context
    /// that never held the embedder's surface is rebuilt whole before the VMM has given the
    /// surface back to its holder -- the order a restore runs in when the holder's journal is fed
    /// last -- and the holder, rebuilt without the surface, still counts what that cost it.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_replay_types_only_what_its_context_holds() {
        use crate::vrend::encode::encode;
        use crate::vrend::proto::Command;

        let _display = crate::vrend::one_display_at_a_time();
        let holder = ContextId::new(1).unwrap();
        let other = ContextId::new(2).unwrap();
        let window = ResourceHandle::new(1).unwrap();
        let shape = SurfaceShape {
            width: 64,
            height: 8,
            format: crate::surface::PixelFormat::Bgra,
            bytes_per_row: 256,
        };
        let fresh = || {
            let mut r = Renderer::new(
                Embedder::new(Box::new(NoSink)),
                Config { vrend: true, ..Config::default() },
            )
            .expect("vrend comes up");
            r.context_create(holder, CapsetId::Virgl, "holder".into()).expect("a context");
            r.context_create(other, CapsetId::Virgl, "other".into()).expect("a context");
            r
        };
        let mut live = fresh();
        live.resource_create_surface(window, shape).expect("a surface");
        live.ctx_attach_resource(holder, window);
        let mut wire = Vec::new();
        encode(
            &Command::PipeResourceSetType {
                resource: window,
                format: crate::vrend::proto::Format::from_wire(1).expect("B8G8R8A8_UNORM"),
                bind: crate::vrend::resource::Bind::SAMPLER_VIEW.0,
                width: 64,
                height: 8,
                usage: 0,
                modifier: 0,
                planes: vec![crate::vrend::proto::Plane { stride: 256, offset: 0 }],
            },
            &mut wire,
        );
        let bytes: Vec<u8> = wire.iter().flat_map(|d| d.to_le_bytes()).collect();
        assert!(matches!(live.submit_cmd(holder, &bytes), Ok(Submitted::Done)));
        let holders = live.journal_export(holder).expect("a classic context journals");
        let others = live.journal_export(other).expect("a classic context journals");
        drop(live);

        let replay = |r: &mut Renderer, ctx: ContextId, journal: &[u8]| {
            r.replay_begin(ctx).expect("rebuilding");
            r.journal_restore(ctx, journal).expect("the journal reads");
            r.replay_upto(ctx, u64::MAX).expect("a dropped command does not poison");
            r.replay_end(ctx).expect("the context is here")
        };
        let mut r = fresh();
        r.resource_create_surface(window, shape).expect("the surface back");
        assert_eq!(replay(&mut r, other, &others), 0, "nothing of the holder's is the other's");
        r.ctx_attach_resource(holder, window);
        assert_eq!(replay(&mut r, holder, &holders), 0, "the holder types its surface again");
        drop(r);

        let mut lossy = fresh();
        assert!(
            replay(&mut lossy, holder, &holders) > 0,
            "a holder rebuilt without its surface counts the typing it lost"
        );
    }

    /// One classic context over a window's surface, resource 1, and two buffers, resources 2 and
    /// 3, for what a snapshot does with state whose resources or objects are gone.
    #[cfg(target_os = "macos")]
    struct Rebuild {
        r: Renderer,
    }

    #[cfg(target_os = "macos")]
    impl Rebuild {
        const WINDOW: u32 = 1;
        const BUFFER: u32 = 2;
        const OTHER: u32 = 3;

        fn ctx() -> ContextId {
            ContextId::new(1).unwrap()
        }

        fn res(id: u32) -> ResourceHandle {
            ResourceHandle::new(id).unwrap()
        }

        fn obj(id: u32) -> crate::vrend::proto::ObjectHandle {
            crate::vrend::proto::ObjectHandle::new(id).unwrap()
        }

        /// A context attached to those of the three resources that `alive` names, as the VMM
        /// makes them before it feeds a journal.
        fn new(alive: &[u32]) -> Rebuild {
            use crate::vrend::resource::Bind;
            let mut r = Renderer::new(
                Embedder::new(Box::new(NoSink)),
                Config { vrend: true, ..Config::default() },
            )
            .expect("vrend comes up");
            r.context_create(Self::ctx(), CapsetId::Virgl, "client".into()).expect("a context");
            for id in alive {
                if *id == Self::WINDOW {
                    let shape = SurfaceShape {
                        width: 64,
                        height: 8,
                        format: crate::surface::PixelFormat::Bgra,
                        bytes_per_row: 256,
                    };
                    r.resource_create_surface(Self::res(*id), shape).expect("a surface");
                } else {
                    let args = ClassicArgs {
                        target: crate::vrend::pipe::TextureTarget::Buffer,
                        format: crate::vrend::proto::Format::from_wire(64).expect("R8_UNORM"),
                        bind: Bind::INDEX_BUFFER,
                        width: 256,
                        height: 1,
                        depth: 1,
                        array_size: 1,
                        last_level: 0,
                        nr_samples: 0,
                        flags: crate::vrend::resource::ResourceFlags(0),
                    };
                    r.resource_create(Self::res(*id), args, Vec::new()).expect("a buffer");
                }
                r.ctx_attach_resource(Self::ctx(), Self::res(*id));
            }
            Rebuild { r }
        }

        fn submit(&mut self, commands: &[crate::vrend::proto::Command]) {
            let mut wire = Vec::new();
            for c in commands {
                crate::vrend::encode::encode(c, &mut wire);
            }
            let bytes: Vec<u8> = wire.iter().flat_map(|d| d.to_le_bytes()).collect();
            let ran = self.r.submit_cmd(Self::ctx(), &bytes);
            assert!(matches!(ran, Ok(Submitted::Done)), "the live context takes it: {ran:?}");
        }

        /// Snapshot, and rebuild where `alive` are the resources the guest still holds. How many
        /// commands the rebuild lost.
        fn dropped_on_resume(mut self, alive: &[u32]) -> u64 {
            let ctx = Self::ctx();
            let journal = self.r.journal_export(ctx).expect("a classic context journals");
            drop(self);
            let mut to = Rebuild::new(alive).r;
            to.replay_begin(ctx).expect("rebuilding");
            to.journal_restore(ctx, &journal).expect("the journal reads");
            to.replay_upto(ctx, u64::MAX).expect("nothing poisons");
            to.replay_end(ctx).expect("the context is here")
        }

        /// The window typed, and a sampler view (5) and a surface (6) over it.
        fn over_the_window() -> Vec<crate::vrend::proto::Command<'static>> {
            use crate::vrend::pipe::{Swizzle, TextureTarget};
            use crate::vrend::proto::{Command, Format, Object, Plane, SamplerView, Surface};
            use crate::vrend::resource::Bind;
            let format = Format::from_wire(1).expect("B8G8R8A8_UNORM");
            let resource = Self::res(Self::WINDOW);
            vec![
                Command::PipeResourceSetType {
                    resource,
                    format,
                    bind: Bind::SAMPLER_VIEW.0 | Bind::RENDER_TARGET.0,
                    width: 64,
                    height: 8,
                    usage: 0,
                    modifier: 0,
                    planes: vec![Plane { stride: 256, offset: 0 }],
                },
                Command::CreateObject {
                    handle: Self::obj(5),
                    object: Object::SamplerView(SamplerView {
                        resource,
                        format,
                        target: TextureTarget::Texture2d,
                        first_element_or_layers: 0,
                        last_element_or_levels: 0,
                        swizzle: [Swizzle::X, Swizzle::Y, Swizzle::Z, Swizzle::W],
                    }),
                },
                Command::CreateObject {
                    handle: Self::obj(6),
                    object: Object::Surface(Surface {
                        resource,
                        format,
                        first_element_or_level: 0,
                        last_element_or_layers: 0,
                        samples: 0,
                    }),
                },
            ]
        }
    }

    /// The parts of a snapshot, kept as a VMM keeps them: by name, understood by nobody.
    #[derive(Default)]
    struct Parts(Vec<(crate::snapshot::PartName, Vec<u8>)>);

    impl crate::snapshot::PartSink for Parts {
        fn part(&mut self, name: crate::snapshot::PartName, bytes: Vec<u8>) {
            self.0.push((name, bytes));
        }
        fn part_filled_by(
            &mut self,
            name: crate::snapshot::PartName,
            len: usize,
            fill: &mut dyn FnMut(&mut [u8]) -> bool,
        ) {
            let mut bytes = vec![0; len];
            if fill(&mut bytes) {
                self.0.push((name, bytes));
            }
        }
    }

    #[cfg(target_os = "macos")]
    impl Parts {
        fn parts(&self) -> Vec<crate::snapshot::Part<'_>> {
            self.0
                .iter()
                .map(|(name, bytes)| crate::snapshot::Part { name: *name, bytes })
                .collect()
        }
    }

    /// A classic context comes back from its parts with its objects and what its resources held,
    /// and the caller never says which kind of context it is.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_context_comes_back_from_its_parts() {
        const PITCH: usize = 256;
        const H: u32 = 8;
        let _display = crate::vrend::one_display_at_a_time();
        let (ctx, window) = (Rebuild::ctx(), Rebuild::res(Rebuild::WINDOW));
        let mut live = Rebuild::new(&[Rebuild::WINDOW]);
        live.submit(&Rebuild::over_the_window());
        let pattern: Vec<u8> = (0..PITCH * H as usize).map(|i| (i % 251) as u8).collect();
        live.r.resource_write_surface(window, &pattern, PITCH, H).expect("the surface takes it");
        let mut parts = Parts::default();
        let took = live.r.context_snapshot(ctx, &mut parts).expect("a classic context");
        assert_eq!((took.parts, took.unread, took.poisoned), (2, 0, false));
        let row = &pattern[..PITCH];
        assert!(
            parts.0.iter().any(|(_, bytes)| bytes.windows(PITCH).any(|w| w == row)),
            "what the surface held is among them"
        );
        drop(live);

        let mut to = Rebuild::new(&[Rebuild::WINDOW]).r;
        to.context_restore_begin(ctx, &parts.parts()).expect("the parts are this context's");
        let end = to.context_restore_end(ctx, &parts.parts()).expect("rebuilt");
        assert_eq!((end.commands_lost, end.contents_lost), (0, 0));
        let held = to.context_restore_contents(ctx, &parts.parts()).expect("the contents read");
        assert_eq!((held.contents, held.contents_lost), (1, 0));
        let mut again = Parts::default();
        to.context_snapshot(ctx, &mut again).expect("a classic context");
        assert_eq!(again.0, parts.0, "the rebuilt context gives the same parts");

        let stranger = crate::snapshot::PartName { tag: 99, key: 0 };
        parts.0.push((stranger, Vec::new()));
        let mut to = Rebuild::new(&[Rebuild::WINDOW]).r;
        assert_eq!(
            to.context_restore_begin(ctx, &parts.parts()),
            Err(Error::UnknownPart(stranger)),
            "a part nobody reads is a loss, not a detail"
        );
    }

    /// A context the guest's stream poisoned is taken like any other, and said to be poisoned.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_poisoned_context_is_taken_and_named() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut live = Rebuild::new(&[]);
        let bad: Vec<u8> = [0xffff_ffffu32; 4].iter().flat_map(|d| d.to_le_bytes()).collect();
        assert!(!matches!(live.r.submit_cmd(Rebuild::ctx(), &bad), Ok(Submitted::Done)));
        let mut parts = Parts::default();
        let took = live.r.context_snapshot(Rebuild::ctx(), &mut parts).expect("still taken");
        assert!(took.poisoned);
        assert!(took.parts > 0);
    }

    /// "Nothing to save" and "cannot be saved" are different answers.
    #[test]
    fn a_context_with_nothing_is_not_one_that_cannot_be_taken() {
        use crate::snapshot::{Captured, NotSnapshottable};
        let mut r =
            Renderer::new(Embedder::new(Box::new(NoSink)), Config::default()).expect("bare");
        let id = |n| ContextId::new(n).unwrap();
        r.context_create(id(1), CapsetId::from_raw(9), "stranger".into()).expect("a context");
        r.context_create(id(2), CapsetId::Drm, "native".into()).expect("a context");
        let mut parts = Parts::default();
        assert_eq!(r.context_snapshot(id(1), &mut parts), Ok(Captured::default()));
        assert_eq!(r.context_snapshot(id(2), &mut parts), Err(NotSnapshottable::Native));
        assert_eq!(r.context_snapshot(id(3), &mut parts), Err(NotSnapshottable::NoContext));
        assert!(parts.0.is_empty());
    }

    /// Mesa drops its reference to an index buffer right after the draw, and sends the next
    /// `SET_INDEX_BUFFER` only with the next indexed draw, so a buffer the guest freed long ago
    /// stays named by the last one. The rebuild leaves the slot empty: the live context could not
    /// have drawn from it either.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_freed_index_buffer_is_not_bound_by_a_rebuild() {
        use crate::vrend::proto::{Command, IndexBuffer, IndexType};
        let _display = crate::vrend::one_display_at_a_time();
        let mut live = Rebuild::new(&[Rebuild::BUFFER, Rebuild::OTHER]);
        live.submit(&[Command::SetIndexBuffer(Some(IndexBuffer {
            resource: Rebuild::res(Rebuild::BUFFER),
            index_type: IndexType::U16,
            offset: 0,
        }))]);
        live.r.resource_unref(Rebuild::res(Rebuild::BUFFER));
        assert_eq!(live.dropped_on_resume(&[Rebuild::OTHER]), 0);
    }

    /// A uniform buffer the guest replaced with constants leaves through `SET_CONSTANT_BUFFER`,
    /// which is another slot, so the set that named the buffer is still the last of its kind when
    /// the buffer is freed. The slot beside it, over a buffer that lives, is rebuilt.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_freed_uniform_buffer_is_not_bound_by_a_rebuild() {
        use crate::vrend::pipe::ShaderStage;
        use crate::vrend::proto::Command;
        let _display = crate::vrend::one_display_at_a_time();
        let mut live = Rebuild::new(&[Rebuild::BUFFER, Rebuild::OTHER]);
        let ubo = |index, id| Command::SetUniformBuffer {
            stage: ShaderStage::Fragment,
            index,
            offset: 0,
            length: 16,
            resource: Some(Rebuild::res(id)),
        };
        live.submit(&[
            ubo(1, Rebuild::BUFFER),
            ubo(2, Rebuild::OTHER),
            Command::SetConstantBuffer { stage: ShaderStage::Fragment, index: 1, data: &[0; 4] },
        ]);
        live.r.resource_unref(Rebuild::res(Rebuild::BUFFER));
        assert_eq!(live.dropped_on_resume(&[Rebuild::OTHER]), 0);
    }

    /// What is bound is exported as it stands, whatever order it was set in: one set that covers
    /// part of another's slots, a slot emptied, a slot whose buffer is gone. A rebuild that holds
    /// the same exports the same.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_rebuild_holds_the_buffers_and_images_the_context_held() {
        use crate::vrend::journal;
        use crate::vrend::pipe::{ImageAccess, ShaderStage};
        use crate::vrend::proto::{
            Command, Format, IndexBuffer, IndexType, ShaderBuffer, ShaderImage, VertexBuffer,
        };
        let _display = crate::vrend::one_display_at_a_time();
        let everything = [Rebuild::BUFFER, Rebuild::OTHER, Rebuild::WINDOW];
        let mut live = Rebuild::new(&everything);
        live.submit(&Rebuild::over_the_window());
        let (kept, freed) = (Rebuild::res(Rebuild::OTHER), Rebuild::res(Rebuild::BUFFER));
        let stage = ShaderStage::Fragment;
        let vbo = |r, stride| VertexBuffer { stride, offset: 4, resource: Some(r) };
        let ssbo = |r: Option<_>, length| ShaderBuffer { offset: 0, length, resource: r };
        let ubo = |index, resource| Command::SetUniformBuffer {
            stage,
            index,
            offset: 0,
            length: 16,
            resource,
        };
        let image = ShaderImage {
            format: Format::from_wire(1).expect("B8G8R8A8_UNORM"),
            access: ImageAccess::from_wire(1).expect("read"),
            layer_offset: 0,
            level_size: 0,
            resource: Rebuild::res(Rebuild::WINDOW),
        };
        live.submit(&[
            Command::SetVertexBuffers(vec![vbo(kept, 8), vbo(freed, 12)]),
            Command::SetIndexBuffer(Some(IndexBuffer {
                resource: kept,
                index_type: IndexType::U16,
                offset: 2,
            })),
            ubo(1, Some(kept)),
            ubo(2, Some(kept)),
            ubo(1, None),
            ubo(3, Some(freed)),
            Command::SetShaderBuffers {
                stage,
                start_slot: 0,
                buffers: vec![ssbo(Some(kept), 16), ssbo(Some(kept), 16)],
            },
            Command::SetShaderBuffers {
                stage,
                start_slot: 1,
                buffers: vec![ssbo(Some(kept), 32), ssbo(None, 0)],
            },
            Command::SetShaderImages { stage, start_slot: 1, images: vec![Some(image)] },
        ]);
        live.r.resource_unref(freed);
        // The last entry, which is what is held: everything else is a create or a last command.
        let held = |r: &mut Renderer| {
            let blob = r.journal_export(Rebuild::ctx()).expect("a classic context journals");
            journal::parse(&blob).expect("it reads").pop().expect("something is held").chunks
        };
        let mut want = Vec::new();
        let mut say = |c: Command| crate::vrend::encode::encode(&c, &mut want);
        let gone = VertexBuffer { resource: None, ..vbo(freed, 12) };
        say(Command::SetVertexBuffers(vec![vbo(kept, 8), gone]));
        say(Command::SetIndexBuffer(Some(IndexBuffer {
            resource: kept,
            index_type: IndexType::U16,
            offset: 2,
        })));
        say(ubo(2, Some(kept)));
        let buffers = vec![ssbo(Some(kept), 16), ssbo(Some(kept), 32)];
        say(Command::SetShaderBuffers { stage, start_slot: 0, buffers });
        say(Command::SetShaderImages { stage, start_slot: 0, images: vec![None, Some(image)] });
        assert_eq!(held(&mut live.r), vec![want.clone()]);

        let journal = live.r.journal_export(Rebuild::ctx()).expect("a classic context journals");
        drop(live);
        let mut to = Rebuild::new(&[Rebuild::OTHER, Rebuild::WINDOW]).r;
        to.replay_begin(Rebuild::ctx()).expect("rebuilding");
        to.journal_restore(Rebuild::ctx(), &journal).expect("the journal reads");
        to.replay_upto(Rebuild::ctx(), u64::MAX).expect("nothing poisons");
        assert_eq!(to.replay_end(Rebuild::ctx()).expect("the context is here"), 0);
        assert_eq!(held(&mut to), vec![want]);
    }

    /// Views and surfaces over a freed resource are left out of the export, so the sampler units
    /// and the framebuffer that still hold them are rebuilt without them.
    #[cfg(target_os = "macos")]
    #[test]
    fn objects_over_a_freed_resource_are_not_bound_by_a_rebuild() {
        use crate::vrend::pipe::ShaderStage;
        use crate::vrend::proto::Command;
        let _display = crate::vrend::one_display_at_a_time();
        let mut live = Rebuild::new(&[Rebuild::WINDOW]);
        live.submit(&Rebuild::over_the_window());
        live.submit(&[
            Command::SetSamplerViews {
                stage: ShaderStage::Fragment,
                start_slot: 0,
                views: vec![Some(Rebuild::obj(5))],
            },
            Command::SetFramebufferState { zsurf: None, cbufs: vec![Some(Rebuild::obj(6))] },
        ]);
        live.r.resource_unref(Rebuild::res(Rebuild::WINDOW));
        assert_eq!(live.dropped_on_resume(&[]), 0);
    }

    /// A surface destroyed while the framebuffer holds it stays attached here, and its handle is
    /// free for the guest's next create. The rebuild must not name the handle: nothing is under
    /// it, or something made later is.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_surface_destroyed_while_bound_is_not_bound_by_a_rebuild() {
        use crate::vrend::proto::{Command, ObjectType};
        for reused in [false, true] {
            let _display = crate::vrend::one_display_at_a_time();
            let mut live = Rebuild::new(&[Rebuild::WINDOW]);
            live.submit(&Rebuild::over_the_window());
            live.submit(&[
                Command::SetFramebufferState { zsurf: None, cbufs: vec![Some(Rebuild::obj(6))] },
                Command::DestroyObject { kind: ObjectType::Surface, handle: Rebuild::obj(6) },
            ]);
            if reused {
                live.submit(&Rebuild::over_the_window()[2..]);
            }
            assert_eq!(live.dropped_on_resume(&[Rebuild::WINDOW]), 0, "handle reused: {reused}");
        }
    }

    /// A context may detach a resource that lives on elsewhere while a view over it is still
    /// here. The view is exported, so what typed the resource has to be exported with it: the
    /// VMM attaches the resource again for the rebuild, and nothing else types it.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_view_over_a_detached_resource_is_exported_with_its_type() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut live = Rebuild::new(&[Rebuild::WINDOW]);
        live.submit(&Rebuild::over_the_window());
        live.r.ctx_detach_resource(Rebuild::ctx(), Rebuild::res(Rebuild::WINDOW));
        assert_eq!(live.dropped_on_resume(&[Rebuild::WINDOW]), 0);
    }

    /// A surface minted for the embedder is a texture's storage to a classic context that attaches
    /// and types it, and a share to a venus one: the embedder's renderer and both of ours meet in
    /// the same pages, with no copy between them.
    #[cfg(target_os = "macos")]
    #[test]
    fn an_embedders_surface_is_adopted_by_vrend_and_lent_to_venus() {
        use crate::venus::ring::ShmResources;
        use crate::vrend::encode::encode;
        use crate::vrend::proto::Command;

        let _display = crate::vrend::one_display_at_a_time();
        let mut r = Renderer::new(
            Embedder::new(Box::new(NoSink)),
            Config { vrend: true, venus: true, ..Config::default() },
        )
        .expect("vrend comes up");
        let compositor = ContextId::new(1).unwrap();
        let client = ContextId::new(2).unwrap();
        r.context_create(compositor, CapsetId::Virgl, "compositor".into()).expect("a context");
        r.context_create(client, CapsetId::Venus, "client".into()).expect("a context");

        let window = ResourceHandle::new(1).unwrap();
        let port = r
            .resource_create_surface(
                window,
                SurfaceShape {
                    width: 64,
                    height: 8,
                    format: crate::surface::PixelFormat::Bgra,
                    bytes_per_row: 256,
                },
            )
            .expect("a surface at the pitch asked");
        assert_eq!(
            r.resource_create_surface(
                window,
                SurfaceShape {
                    width: 64,
                    height: 8,
                    format: crate::surface::PixelFormat::Bgra,
                    bytes_per_row: 256,
                }
            )
            .err(),
            Some(Error::ResourceExists),
            "the handle is taken"
        );
        r.ctx_attach_resource(compositor, window);
        r.ctx_attach_resource(client, window);

        let mut wire = Vec::new();
        encode(
            &Command::PipeResourceSetType {
                resource: window,
                format: crate::vrend::proto::Format::from_wire(1).expect("B8G8R8A8_UNORM"),
                bind: crate::vrend::resource::Bind::SAMPLER_VIEW.0,
                width: 64,
                height: 8,
                usage: 0,
                modifier: 0,
                planes: vec![crate::vrend::proto::Plane { stride: 256, offset: 0 }],
            },
            &mut wire,
        );
        let bytes: Vec<u8> = wire.iter().flat_map(|d| d.to_le_bytes()).collect();
        assert!(
            matches!(r.submit_cmd(compositor, &bytes), Ok(Submitted::Done)),
            "the typing is accepted"
        );
        let adopted = r
            .vrend
            .as_mut()
            .expect("vrend")
            .resource_surface_share(window)
            .expect("vrend adopted the surface as the texture's storage");
        assert!(port.resolves_to(adopted.surface().id().0), "the surface the port names");

        let Some(ResourceBytes::Shared(lent)) = r.resources.read().unwrap().bytes(client, window)
        else {
            panic!("a venus context imports the surface");
        };
        assert_eq!(lent.span().0, adopted.surface().host_addr(), "the same pages");

        let refused = ResourceHandle::new(2).unwrap();
        assert_eq!(
            r.resource_create_surface(
                refused,
                SurfaceShape {
                    width: 64,
                    height: 8,
                    format: crate::surface::PixelFormat::Bgra,
                    bytes_per_row: 0,
                }
            )
            .err(),
            Some(Error::SurfaceRefused),
            "a surface with no pitch is refused"
        );
        assert!(r.with_resource(refused, |_| ()).is_none(), "and leaves nothing behind");
    }

    /// The surfaces minted for the embedder are listed with the shapes they were made in, and
    /// nothing else is: a resource that goes takes its row with it, with no one told.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_embedder_surfaces_are_the_ones_minted_for_it_while_they_live() {
        let mut r = renderer(Config::default());
        let shape = |format, width: u32, bytes_per_row| SurfaceShape {
            width,
            height: 8,
            format,
            bytes_per_row,
        };
        let window = ResourceHandle::new(3).unwrap();
        let luma = ResourceHandle::new(1).unwrap();
        let unminted = ResourceHandle::new(2).unwrap();
        let window_shape = shape(crate::surface::PixelFormat::Bgra, 64, 256);
        let luma_shape = shape(crate::surface::PixelFormat::R8, 64, 64);
        r.resource_create_surface(window, window_shape).expect("a window surface");
        r.resource_create_surface(luma, luma_shape).expect("a plane surface");
        let guest = BlobDesc { blob_flags: 0, source: BlobSource::Guest, size: 4096 };
        r.resource_create_blob(unminted, guest, Vec::new()).expect("a guest blob");

        assert_eq!(r.embedder_surfaces(), vec![(luma, luma_shape), (window, window_shape)]);
        r.resource_unref(window);
        assert_eq!(r.embedder_surfaces(), vec![(luma, luma_shape)], "the window went with it");
    }

    #[cfg(target_os = "macos")]
    /// Storage a resource holds a *share* of resolves for every context the guest attached it to,
    /// and resolves to the same bytes for each.
    ///
    /// This is the whole point of holding a share rather than a name: a name is only meaningful
    /// in the context that chose it, so a compositor could never reach a client's buffer. The
    /// surface here is a real one, because a share whose storage is faked proves nothing about
    /// whether the pages are actually there.
    #[test]
    fn a_share_resolves_for_every_context_the_resource_is_attached_to() {
        use crate::venus::driver::Storage;
        use crate::venus::ring::ShmResources;

        let one = ContextId::new(1).unwrap();
        let two = ContextId::new(2).unwrap();
        let three = ContextId::new(3).unwrap();
        let blob = ResourceHandle::new(1).unwrap();

        let surface =
            crate::surface::Surface::scanout(64, 8, crate::surface::PixelFormat::Bgra, 256, None)
                .expect("the system minted a surface");
        let account = crate::budget::Account::for_test(None);
        let share = Storage::minted_for_test(surface, &account);

        let mut table = crate::Map::default();
        table.insert(
            blob,
            Resource {
                handle: blob,
                host: None,
                backing: Backing::Blob {
                    desc: BlobDesc {
                        blob_flags: 1,
                        source: BlobSource::InContext { ctx: one, id: BlobId(66) },
                        size: 2048,
                    },
                    storage: BlobStorage::Shared {
                        storage: share.clone(),
                        published: Published::Mapped { caching: Caching::Cached },
                        from: Exporter { ctx: ContextKey::for_test(one), key: any_key() },
                    },
                },
                iov: Vec::new(),
                priv_: VmmPtr(core::ptr::null_mut()),
                attached: vec![one, two],
                native_imports: Default::default(),
            },
        );

        let reached = |ctx| match table.bytes(ctx, blob) {
            Some(ResourceBytes::Shared(s)) => Some(s),
            _ => None,
        };
        assert_eq!(
            reached(one).as_ref(),
            Some(&share),
            "the context that exported it reaches the storage it published"
        );
        assert_eq!(
            reached(two).as_ref(),
            Some(&share),
            "and so does the other context the guest attached it to -- the same storage, not a \
             lookup of id 66 in ctx two's own table"
        );
        assert!(
            table.bytes(three, blob).is_none(),
            "a context the guest never attached it to still reaches nothing"
        );

        // The other shape of share -- pages minted for exportable memory -- resolves by the same
        // rule. The gate is about the share, not about what the share is of.
        let pages = Storage::pages_for_test(4096, &account);
        let linear = ResourceHandle::new(2).unwrap();
        table.insert(
            linear,
            Resource {
                handle: linear,
                host: None,
                backing: Backing::Blob {
                    desc: BlobDesc {
                        blob_flags: 1,
                        source: BlobSource::InContext { ctx: one, id: BlobId(67) },
                        size: 4096,
                    },
                    storage: BlobStorage::Shared {
                        storage: pages.clone(),
                        published: Published::Mapped { caching: Caching::Cached },
                        from: Exporter { ctx: ContextKey::for_test(one), key: any_key() },
                    },
                },
                iov: Vec::new(),
                priv_: VmmPtr(core::ptr::null_mut()),
                attached: vec![two],
                native_imports: Default::default(),
            },
        );
        assert_eq!(
            match table.bytes(two, linear) {
                Some(ResourceBytes::Shared(s)) => Some(s),
                _ => None,
            }
            .as_ref(),
            Some(&pages),
            "pages resolve for the context attached to them, exporter or not"
        );
        assert!(table.bytes(one, linear).is_none(), "and not for the exporter once detached");
    }

    /// Asking how a resource exports is a question about a resource, and a handle naming none is
    /// told so rather than told the resource cannot export: the header answers those two
    /// differently, and a shim that had to ask twice to tell them apart could be told both.
    #[test]
    fn an_export_of_nothing_is_not_an_export_refused() {
        let mut r = renderer(Config::default());
        let payer = ContextId::new(1).unwrap();
        r.context_create(payer, CapsetId::Virgl, "minting".into()).expect("a context");
        let minted =
            BlobDesc { blob_flags: 1, source: BlobSource::HostMinted { ctx: payer }, size: 4096 };
        let blob = ResourceHandle::new(1).unwrap();
        r.resource_create_blob(blob, minted, Vec::new()).expect("created");
        assert_eq!(
            r.resource_export(blob).err(),
            Some(Error::NotExportable),
            "pages the host minted have no descriptor to give"
        );
        assert_eq!(
            r.resource_export(ResourceHandle::new(2).unwrap()).err(),
            Some(Error::NoResource)
        );
        assert!(
            r.with_resource_dmabuf(blob, |_, _| ()).is_none(),
            "and none to lend: the VMM is told -1, never a number left on its stack"
        );
    }

    /// A venus blob whose storage is a descriptor nobody has described lends that descriptor and
    /// exports a second reference to it -- the two answers the C gives from `res->fd`.
    ///
    /// The lent one is what QEMU imports a venus scanout from, read once at blob create; with no
    /// answer there it imported whatever its stack held, and kmscube on zink over venus put
    /// nothing on the screen. The export is what `export_blob` hands on, with no layout because
    /// the guest has not given one, rather than refusing as if there were no buffer.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn an_undescribed_descriptor_is_lent_and_exported_without_a_layout() {
        use crate::budget::Account;
        use crate::venus::driver::Storage;
        use std::os::fd::AsRawFd;

        let mut r = renderer(Config::default());
        let account = Account::for_test(None);
        let storage = Storage::exported_for_test(4096, &account);
        let (held, _) = storage.descriptor().expect("a descriptor is a descriptor");
        let held = held.as_raw_fd();
        let blob = ResourceHandle::new(1).unwrap();
        let ctx = ContextId::new(1).unwrap();
        r.insert(
            blob,
            Backing::Blob {
                desc: BlobDesc {
                    blob_flags: 1,
                    source: BlobSource::InContext { ctx, id: BlobId(1) },
                    size: 4096,
                },
                storage: BlobStorage::Shared {
                    storage,
                    published: Published::Descriptor,
                    from: Exporter { ctx: ContextKey::for_test(ctx), key: any_key() },
                },
            },
            Vec::new(),
        );

        assert_eq!(
            r.with_resource_dmabuf(blob, |fd, layout| (fd.as_raw_fd(), layout.is_some())),
            Some((held, false)),
            "the storage's own descriptor, lent, and no layout claimed for it"
        );
        let (fd, kind, layout) = r.resource_export(blob).expect("a descriptor exports");
        assert_eq!(kind, FdType::DmaBuf);
        assert!(layout.is_none(), "the guest has said nothing about its shape");
        assert_ne!(fd.as_raw_fd(), held, "a second reference, so closing it closes nothing held");
        let inode = |fd| {
            let path = format!("/proc/self/fd/{fd}");
            std::fs::metadata(path).map(|m| std::os::unix::fs::MetadataExt::ino(&m)).unwrap()
        };
        assert_eq!(inode(fd.as_raw_fd()), inode(held), "to the same buffer");
    }

    /// The VMM publishes a blob by asking where it lives, and it asks *after* the create --
    /// three separate ABI calls, each of which has to be answered from the resource that is
    /// standing now rather than from anything remembered at the create.
    ///
    /// The export half of this cannot be reached without a venus renderer, so what is pinned here
    /// is the half that can: a minted blob answers from the mapping it owns, and everything that
    /// is not a blob refuses instead of inventing an address.
    #[test]
    fn a_blob_says_where_it_lives_and_everything_else_refuses_to() {
        let mut r = renderer(Config::default());
        let payer = ContextId::new(1).unwrap();
        r.context_create(payer, CapsetId::Virgl, "minting".into()).expect("a context");

        let minted = BlobDesc {
            blob_flags: 1,
            source: BlobSource::HostMinted { ctx: payer },
            size: 0x24000 - 1,
        };
        let blob = ResourceHandle::new(1).unwrap();
        r.resource_create_blob(blob, minted, Vec::new()).expect("created");

        let m = r.resource_host_mapping(blob).expect("a minted blob knows where it is");
        let map = r.with_resource(blob, |res| res.shm().cloned()).expect("there").expect("memory");
        assert_eq!(m.addr, map.host_addr(), "the address is the mapping's own");
        assert_eq!(m.size, map.len() as u64, "and so is the extent, not what was asked for");
        assert!(m.size > minted.size, "which here is the larger of the two");
        assert_eq!(m.caching, Caching::Cached);

        // Memory the host never mapped has no address to give, and saying so is the difference
        // between a VMM reporting a failed guest mmap and one publishing a wild pointer.
        let vram = BlobDesc { source: BlobSource::Guest, ..minted };
        let elsewhere = ResourceHandle::new(2).unwrap();
        r.resource_create_blob(elsewhere, vram, Vec::new()).expect("created");
        assert_eq!(r.resource_host_mapping(elsewhere), Err(Error::NotMappable));

        assert_eq!(
            r.resource_host_mapping(ResourceHandle::new(77).unwrap()),
            Err(Error::NoResource),
            "a handle that names nothing is not the same as a resource that maps nothing"
        );
    }

    /// Pages the host mints for a context are charged to it, and refused past the cap.
    ///
    /// They are host memory held on the guest's behalf like any allocation, and a guest that could
    /// mint them for nothing could create ring resources until the host ran out. The charge lives
    /// with the pages rather than the resource: a running ring holds its own share of them, so
    /// they stand past the resource's unref and are credited only when that share goes.
    #[test]
    fn host_minted_pages_are_charged_to_the_context_that_asked() {
        let page = crate::guest_mem::page_size() as u64;
        let budget = crate::budget::Budget::with_cap(Some(4 * page), false);
        let mut r = Renderer::with_budget(
            Box::new(NoSink),
            Config { venus: true, ..Config::default() },
            None,
            Arc::clone(&budget),
        )
        .expect("no vrend is asked for");
        let one = ContextId::new(1).unwrap();
        r.context_create(one, CapsetId::Venus, "ringer".into()).expect("a fresh id");

        // Not a whole number of pages, so what is charged is visibly the mapping and not the ask.
        let ring = BlobDesc {
            blob_flags: 1,
            source: BlobSource::HostMinted { ctx: one },
            size: 2 * page + 1,
        };
        let blob = ResourceHandle::new(1).unwrap();
        r.resource_create_blob(blob, ring, Vec::new()).expect("within the cap");
        let map = r.with_resource(blob, |res| res.shm().cloned()).expect("there").expect("pages");
        assert_eq!(map.len() as u64, 3 * page);
        assert_eq!(budget.live_for(one), 3 * page, "the context that asked holds the pages");

        let over = ResourceHandle::new(2).unwrap();
        assert!(
            matches!(
                r.resource_create_blob(over, ring, Vec::new()),
                Err(Error::OverBudget(crate::budget::Refused { what: "host shm", .. }))
            ),
            "a second ring past the cap is refused"
        );
        assert!(r.with_resource(over, |_| ()).is_none(), "and leaves no resource behind");
        assert_eq!(budget.live_for(one), 3 * page, "nor any charge");
        let venus = r.venus.as_ref().expect("venus was asked for");
        assert_eq!(
            venus.with_context(r.venus_ctx(one).expect("venus"), |c| c.fatal()),
            Some(false),
            "a refused mint leaves the context running: the guest is told at once, and can act"
        );

        // `map` is the share a ring thread holds: the pages outlive the resource, and so does
        // what they cost.
        r.resource_unref(blob);
        assert_eq!(budget.live_for(one), 3 * page, "the ring's share still holds the pages");
        drop(map);
        assert_eq!(budget.live_for(one), 0, "credited when the last share goes");
    }

    /// A real descriptor to hand over. Any would do; a pipe's read end is the cheapest.
    fn a_descriptor() -> OwnedFd {
        let mut fds = [0 as std::ffi::c_int; 2];
        // SAFETY: `pipe` fills two ints at the pointer it is given; `fds` is exactly that.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "the test needs a pipe");
        // SAFETY: `pipe` succeeded, so both are open descriptors this test owns.
        unsafe {
            libc::close(fds[1]);
            OwnedFd::from_raw_fd(fds[0])
        }
    }

    fn is_open(fd: std::os::fd::RawFd) -> bool {
        // SAFETY: `F_GETFD` only reads the flags of whatever is under `fd`, or fails if nothing is.
        unsafe { libc::fcntl(fd, libc::F_GETFD) != -1 }
    }

    /// A descriptor to hand away, and the far end of its pipe, which says when it was closed.
    ///
    /// Asking whether the *number* is still open races every other test in the process: tests
    /// run in parallel, and the moment the number is closed another open may reuse it. The far
    /// end watches the open file itself, which no other test can reopen.
    fn a_watched_descriptor() -> (OwnedFd, Watch) {
        let mut fds = [0 as std::ffi::c_int; 2];
        // SAFETY: `pipe` fills two ints at the pointer it is given; `fds` is exactly that.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "the test needs a pipe");
        // SAFETY: `pipe` succeeded, so both are open descriptors this test owns, each once.
        let (read, write) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
        // SAFETY: `read` is open; `F_SETFL` only sets its status flags.
        assert_eq!(unsafe { libc::fcntl(read.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) }, 0);
        (write, Watch(read))
    }

    /// The read end of an [`a_watched_descriptor`] pipe.
    struct Watch(OwnedFd);

    impl Watch {
        /// Whether every descriptor of the write end has been closed: an empty pipe then reads
        /// end-of-file, where one still open would block.
        fn closed(&self) -> bool {
            let mut byte = 0u8;
            // SAFETY: one byte into a one-byte buffer, from a descriptor this `Watch` owns.
            let n = unsafe { libc::read(self.0.as_raw_fd(), (&raw mut byte).cast(), 1) };
            match n {
                0 => true,
                -1 if std::io::Error::last_os_error().kind() == std::io::ErrorKind::WouldBlock => {
                    false
                }
                other => {
                    panic!("nothing writes to the pipe, so a read gets EOF or EAGAIN: {other}")
                }
            }
        }
    }

    fn import_desc(size: u64) -> ImportDesc {
        ImportDesc { blob_mem: BlobMem::Host3d, fd_type: FdType::DmaBuf, size }
    }

    /// An imported descriptor is closed when the resource holding it goes.
    ///
    /// The shim used to read `res_handle`, `blob_mem`, `fd_type` and `size` out of the import
    /// arguments and never touch `fd` at all, so every import leaked a descriptor for the life of
    /// the process -- a VMM importing per frame runs out of them.
    #[test]
    fn unref_closes_the_descriptor_the_import_took() {
        let (fd, watch) = a_watched_descriptor();
        let mut r = renderer(Config::default());
        let h = ResourceHandle::new(1).unwrap();
        r.resource_import(h, import_desc(4096), fd).expect("a fresh handle and a real size");
        assert!(!watch.closed(), "the resource holds the descriptor while it lives");
        r.resource_unref(h);
        assert!(watch.closed(), "dropping the resource closes it");
    }

    /// A refused import gives the descriptor back, still open.
    ///
    /// The C rejects a zero-size import before it takes the fd, so a caller whose import was
    /// refused still owns it and will close it itself. Closing it here as well would leave that
    /// caller closing a number something else has since been opened under.
    #[test]
    fn a_refused_import_hands_the_descriptor_back() {
        let fd = a_descriptor();
        let raw = fd.as_raw_fd();
        let mut r = renderer(Config::default());
        let rej = r
            .resource_import(ResourceHandle::new(1).unwrap(), import_desc(0), fd)
            .expect_err("zero bytes names no memory");
        assert_eq!(rej.error, Error::ZeroSize);
        assert_eq!(rej.fd.into_raw_fd(), raw, "the same descriptor, not another");
        assert!(is_open(raw), "and it was not closed on the way out");
        // SAFETY: `into_raw_fd` above gave up ownership without closing; this test is what owns it
        // now, and closes it here.
        unsafe { libc::close(raw) };
    }

    /// A capset is advertised and filled by the same predicate.
    ///
    /// They were two: the size a VMM sizes its buffer from asked whether the venus renderer
    /// existed, and the fill asked whether the config had venus set. They agree today only
    /// because one is built from the other at construction -- and the day they stopped agreeing,
    /// A blob's mapping outlives the `vkFreeMemory` that retires the allocation it was published
    /// from -- which is the fix, and the thing the guest can otherwise weaponise.
    ///
    /// The sequence is legal and unremarkable: allocate host-visible memory, `CREATE_BLOB` over
    /// it, `RESOURCE_MAP_BLOB` so the VMM `hv_vm_map`s that host address into guest physical
    /// memory, then `vkFreeMemory`. When the address was the driver's own `vkMapMemory` pointer,
    /// the free unmapped and released it and the hypervisor's mapping was left pointing at host
    /// memory this process had given back. The C has the same hole, guarded by a comment.
    ///
    /// It is a lifetime bug, so the fix is structural rather than another purge: the storage is
    /// pages this renderer minted, the resource holds a share of them, and the free retires the
    /// record while the pages stand. There is no destroy site left that could get this wrong,
    /// because there is no longer an address handed out that this renderer does not own.
    #[test]
    fn a_blobs_mapping_survives_the_guest_freeing_the_allocation() {
        use crate::budget::Account;

        const MEM: ObjectId = ObjectId(66);
        let mut r = renderer(Config { venus: true, ..Config::default() });
        let one = ContextId::new(1).unwrap();
        r.context_create(one, CapsetId::Venus, "exporter".into()).expect("a fresh id");

        let account = Account::for_test(None);
        let pages = Storage::pages_for_test(4096, &account);
        let addr = pages.span().0;

        let blob = ResourceHandle::new(5).unwrap();
        r.insert(
            blob,
            Backing::Blob {
                desc: BlobDesc {
                    blob_flags: 1,
                    source: BlobSource::InContext { ctx: one, id: BlobId(MEM.0) },
                    size: 4096,
                },
                storage: BlobStorage::Shared {
                    storage: pages,
                    published: Published::Mapped { caching: Caching::Cached },
                    from: Exporter { ctx: ContextKey::for_test(one), key: any_key() },
                },
            },
            Vec::new(),
        );
        let mapping = r.resource_host_mapping(blob).expect("the blob publishes its pages");
        assert_eq!(mapping.addr, addr);

        // The whole context goes -- more than a `vkFreeMemory`, and the strictest version of the
        // question: the arena, the driver and the device are all gone.
        r.context_destroy(one);
        assert_eq!(
            r.resource_host_mapping(blob),
            Ok(mapping),
            "the address the hypervisor is mapped over is still the resource's own"
        );
    }

    /// A context id the VMM reuses does not inherit the last occupant's blobs.
    ///
    /// The state is ordinary: a guest destroys a context and the VMM stands another up under the
    /// same id, while a blob exported from the first is still a live resource -- resources are
    /// device-wide and outlive the context that exported them, which is the whole reason the
    /// share exists. Held allocations decide what a snapshot's journal retains, so attributing
    /// the old context's allocations to the new one would export a journal keeping entries for
    /// objects in a dead guest's arena.
    ///
    /// The key is what makes it impossible, rather than a purge at `context_destroy` that a
    /// future path could skip: the record names the occupant, and the next occupant of that id is
    /// simply not it.
    #[test]
    fn a_reused_context_id_does_not_inherit_the_previous_contexts_blobs() {
        use crate::budget::Account;

        let mut r = renderer(Config { venus: true, ..Config::default() });
        let two = ContextId::new(2).unwrap();
        r.context_create(two, CapsetId::Venus, "first".into()).expect("a fresh id");
        let first = r
            .venus
            .as_ref()
            .and_then(|v| v.with_context(VenusCtx::for_test(two), |c| c.key()))
            .expect("the context was just created");

        let blob = ResourceHandle::new(5).unwrap();
        let pages = Storage::pages_for_test(4096, &Account::for_test(None));
        // The export as the context recorded it, which is where the answer now comes from: a
        // resource in the table is a share of that storage, not a second record of the export.
        let key = any_key();
        r.venus
            .as_ref()
            .expect("venus is configured")
            .with_context_mut(VenusCtx::for_test(two), |c| c.plant_export(key, &pages))
            .expect("the context was just created");
        r.insert(
            blob,
            Backing::Blob {
                desc: BlobDesc {
                    blob_flags: 1,
                    source: BlobSource::InContext { ctx: two, id: BlobId(66) },
                    size: 4096,
                },
                storage: BlobStorage::Shared {
                    storage: pages,
                    published: Published::Mapped { caching: Caching::Cached },
                    from: Exporter { ctx: first, key },
                },
            },
            Vec::new(),
        );
        assert_eq!(r.venus_held_allocations(two), 1, "its own context holds it");

        r.context_destroy(two);
        r.context_create(two, CapsetId::Venus, "second".into()).expect("the id is free again");
        assert_eq!(
            r.venus_held_allocations(two),
            0,
            "the new occupant of the id holds nothing the old one exported"
        );
        assert!(
            r.resource_host_mapping(blob).is_ok(),
            "and the blob still publishes its pages, which is what it holds the share for"
        );
    }

    /// A scanout of pages answers no surface, and says why -- once.
    ///
    /// The line itself goes to stderr, where a test cannot read it; what is pinned is that the
    /// share knows the reason and hands out the first refusal exactly once, so a compositor
    /// asking every frame gets one line and not a log of them.
    #[test]
    fn a_scanout_of_pages_has_no_surface_and_says_so_once() {
        use crate::budget::Account;
        use crate::venus::driver::NoSurface;

        let mut r = renderer(Config { venus: true, ..Config::default() });
        let one = ContextId::new(1).unwrap();
        let account = Account::for_test(None);
        let pages = Storage::pages_for_test(4096, &account);
        assert_eq!(pages.surface().err(), Some(NoSurface::NotDedicated), "the pages know why");

        let blob = ResourceHandle::new(5).unwrap();
        r.insert(
            blob,
            Backing::Blob {
                desc: BlobDesc {
                    blob_flags: 1,
                    source: BlobSource::InContext { ctx: one, id: BlobId(66) },
                    size: 4096,
                },
                storage: BlobStorage::Shared {
                    storage: pages.clone(),
                    published: Published::Mapped { caching: Caching::Cached },
                    from: Exporter { ctx: ContextKey::for_test(one), key: any_key() },
                },
            },
            Vec::new(),
        );
        assert_eq!(r.resource_surface_id(blob), None, "nothing to present from");
        assert!(!pages.first_refusal(), "the ask above was the first, and it has been said");
        assert_eq!(r.resource_surface_id(blob), None);
        assert!(!pages.first_refusal(), "and it is not said again");
    }

    /// A layout is a compile-time fact and being served is a runtime one, and the size a caller
    /// was given has to be the size the fill writes -- otherwise a VMM sizes a buffer from the
    /// first answer and takes a shorter one from the second.
    #[test]
    fn a_capset_fills_exactly_the_size_its_layout_promised() {
        let venus = Config { venus: true, ..Config::default() };
        let r = renderer(venus);
        let served = r.capset(CapsetId::Venus).expect("this build serves venus");
        assert_eq!(
            Capset::layout(CapsetId::Venus),
            Some((venus::capset::VERSION, venus::capset::size())),
            "the layout is the struct's, not the renderer's"
        );
        assert_eq!(
            served.as_bytes().len(),
            Capset::layout(served.id()).expect("a served capset has a layout").1 as usize,
            "the fill writes exactly what the layout promised"
        );

        // Being served is the runtime question, and this build answers no to the rest.
        for set in [CapsetId::Virgl, CapsetId::Virgl2, CapsetId::from_raw(9)] {
            assert!(r.capset(set).is_none(), "{set:?} has no renderer behind it");
        }

        // A build without venus serves no venus capset -- while the layout, being the struct's,
        // is the same either way. The shim is what keeps that from reaching a guest as noise.
        let bare = renderer(Config::default());
        assert!(bare.capset(CapsetId::Venus).is_none());
        assert!(Capset::layout(CapsetId::Venus).is_some());

        // An id we have no name for has no layout, so a caller is never told a size for it.
        assert_eq!(Capset::layout(CapsetId::from_raw(9)), None);
    }

    /// What the guest reads is the configuration it was given, through the struct the Rust API
    /// hands over -- no serialization in between, which is the point of handing over the struct.
    #[test]
    fn the_capset_a_caller_receives_carries_the_configuration() {
        let on = Config { venus: true, guest_vram: true, ..Config::default() };
        let Some(Capset::Venus(c)) = renderer(on).capset(CapsetId::Venus) else {
            panic!("venus is served");
        };
        assert_eq!(c.use_guest_vram, 1, "a field, read as a field");
        assert_eq!(c.as_bytes().len(), venus::capset::size() as usize);
    }

    /// A reset leaves nothing of what came before it.
    ///
    /// The shim used to print how many contexts and resources it was dropping and drop none of
    /// them, so a VMM resetting between guest boots carried the previous boot's contexts into the
    /// next one -- and the ids it had just been told were free came back `ContextExists`.
    /// The VMM hands the guest's context name over in a fixed-width buffer, so it arrives padded
    /// to that width -- `python3` and 54 spaces, as measured through rutabaga. Trimmed once here,
    /// where every caller enters, rather than by each reader that prints it.
    #[test]
    fn a_context_name_is_trimmed_of_the_buffer_it_travelled_in() {
        let mut r = renderer(Config::default());
        let padded = ContextId::new(1).unwrap();
        let empty = ContextId::new(2).unwrap();
        let mut buffer = String::from("python3");
        buffer.push_str(&" ".repeat(54));
        buffer.push('\0');

        r.context_create(padded, CapsetId::Virgl, buffer).expect("a fresh id");
        r.context_create(empty, CapsetId::Virgl, "  \0\0 ".into()).expect("a fresh id");
        assert_eq!(r.contexts[&padded].name, "python3", "a name, not a field");
        assert_eq!(r.contexts[&empty].name, "", "and padding alone is no name at all");
    }

    #[test]
    fn a_reset_frees_the_ids_and_the_memory_it_says_it_frees() {
        let (fd, watch) = a_watched_descriptor();
        let mut r = renderer(Config::default());
        let ctx = ContextId::new(1).unwrap();
        let res = ResourceHandle::new(1).unwrap();

        r.context_create(ctx, CapsetId::Virgl, "before".into()).expect("a fresh id");
        r.resource_import(res, import_desc(4096), fd).expect("a fresh handle and a real size");
        r.ctx_attach_resource(ctx, res);
        assert_eq!(r.counts(), (1, 1));

        r.reset();

        assert_eq!(r.counts(), (0, 0), "nothing survives a reset");
        assert!(watch.closed(), "and the memory a resource held goes with it");
        r.context_create(ctx, CapsetId::Virgl, "after".into())
            .expect("the id the reset freed is free");
    }
}
