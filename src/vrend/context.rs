// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! A classic context: its sub-contexts, what each has bound, and every command a guest can send
//! into one.
//!
//! The C keeps this as `vrend_context` and `vrend_sub_context`. Each sub-context owns a GL
//! context in ctx0's share group, an object table, and a copy of every piece of state the guest
//! last set; a command runs on the current sub-context and touches nothing else. What is
//! emitted to GL immediately and what is only recorded follows the C exactly, because pixels
//! come out of the order GL sees things in -- the notes behind each handler name the C function
//! it mirrors.
//!
//! Errors are one sticky fault. The C reports most of them without stopping the batch and
//! refuses the *next* submission; here the batch stops at the fault and this submission is the
//! one refused. Nothing a guest sends reaches an `assert`: a handle that is not in the table, a
//! resource the context does not have, a shape the host cannot serve -- each is a [`Fault`].

use super::blitter::Blitter;
use super::current::{Current, GlContext};
use super::decode::Batch;
use super::dirty::Dirty;
use super::egl::{self, EglError, Version, Winsys};
use super::features::{Api, Feature, Features};
use super::formats::{Description, Table};
use super::gl::gles::*;
use super::gl::{
    BindingPoint, BoundProgram, BufferName, FramebufferName, GLbitfield, GLenum, GLint, GLsizei,
    GLuint, Gl, ImageUnit, Immutable, PipelineName, ProgramName, QueryName, QueryWord, SamplerName,
    ShaderName, TextureName, TextureUnit, TransformFeedbackName, UniformLocation, VertexArrayName,
};
use super::journal::{self, Census, Entry, Leaves, Retained, Seq, StateKey, Step, leaves, order};
use super::pipe::slots::{
    MAX_COLOR_BUFS, MAX_CONSTANT_BUFFERS, MAX_SAMPLERS, MAX_SHADER_BUFFERS, MAX_SHADER_IMAGES,
    MAX_VIEWPORTS,
};
use super::pipe::*;
use super::proto::{self, *};
use super::resource::{self, Limits, Resource, SamplerKey, Storage, Texture, Unviewable, ViewKey};
use super::tally::TransferDoor;
use super::transfer::{self, Info};
use super::video::encoder;
use super::{debug, encode, shader, tgsi, video};
use crate::decode;
use crate::guest_mem::{HostSpan, Iov, PixelSource};
use crate::ids::BlobId;
use crate::ids::{ContextId, ResourceHandle};
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fmt;
use std::sync::Arc;

#[path = "context/blit.rs"]
mod blit;
#[path = "context/deindex.rs"]
pub(crate) mod deindex;
#[path = "context/draw.rs"]
mod draw;
#[path = "context/held.rs"]
mod held;
#[path = "context/select.rs"]
mod select;
#[path = "context/units.rs"]
mod units;

pub use draw::{HwBlend, Linkage, LinkedProgram, ProgramSerial, ProgramSlot, Sysval, Tracked, Xfb};
pub use select::{Bound, Program, Variant, VariantId};
use units::Units;

const PIPE_CLEAR_DEPTH: u32 = 1 << 0;
const PIPE_CLEAR_STENCIL: u32 = 1 << 1;
const PIPE_CLEAR_COLOR0: u32 = 1 << 2;
const PIPE_CLEAR_COLOR: u32 = 0xff << 2;
/// `PIPE_TEXTURE_BARRIER_FRAMEBUFFER`: draws read what earlier draws wrote to the framebuffer.
pub(crate) const PIPE_TEXTURE_BARRIER_FRAMEBUFFER: u32 = 1 << 1;

/// What the guest side of the renderer answers about a resource's pages.
pub trait Guest {
    /// Whether the context may reach the resource: the C's per-context `res_hash`.
    fn attached(&self, ctx: ContextId, handle: ResourceHandle) -> bool;
    /// The resource's attached pages, when the context may reach it and it has any.
    fn pages(&self, ctx: ContextId, handle: ResourceHandle) -> Option<Iov<'_>>;
    /// The pixels behind a blob, wherever they live, when the context may reach it.
    ///
    /// Asked by handle at the moment of the read and never kept. The bytes belong to the VMM or
    /// to whoever minted the mapping, so a source vrend held across commands would name storage
    /// a detach or an unref had already taken back -- which is the C's `gr->iov`, still pointing
    /// at a scatter list the VMM has reclaimed. Here a resource that is gone simply answers
    /// `None` and the read that needed it fails on its own.
    fn blob_pixels(&self, ctx: ContextId, handle: ResourceHandle) -> Option<PixelSource<'_>>;
}

/// Whether a bind may use what a handle names: attached to the asking context, and typed.
///
/// Free of [`Host`] so the rule can be tested without a GL context to build one against.
fn bindable(attached: bool, slot: Option<&resource::Slot>) -> Option<&Resource> {
    if !attached {
        return None;
    }
    slot?.resource()
}

/// Commands this build could not serve, counted by shape. Printed once each as they are first
/// met, so a run's log says what it asked for that is not here.
#[derive(Default)]
pub struct Todo(BTreeMap<&'static str, u64>);

impl Todo {
    pub fn note(&mut self, what: &'static str) {
        let n = self.0.entry(what).or_insert(0);
        if *n == 0 {
            eprintln!("[virglrs] vrend: not served: {what}");
        }
        *n += 1;
    }

    pub fn by_frequency(&self) -> Vec<(&'static str, u64)> {
        let mut v: Vec<_> = self.0.iter().map(|(k, n)| (*k, *n)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        v
    }
}

/// Everything a command needs that the context does not own: the driver, the host's tables, the
/// resources, the guest's pages, and the winsys for sub-context switches.
pub struct Host<'a> {
    pub gl: &'a Gl,
    /// limina's trace knobs, as the renderer read them when it was built.
    pub traces: &'a super::debug::Traces,
    /// `VIRGLRS_DEBUG`'s switches, as the renderer read them when it was built.
    pub debug: super::debug::Switches,
    /// Which batch is running, for the one thing that has to know: whether a copy of a guest's
    /// pages was already taken since the guest last had a chance to write them.
    pub batch: u64,
    pub winsys: &'a Winsys,
    /// The version and share context a new sub-context's GL context is made with.
    pub version: Version,
    pub share: &'a egl::Context,
    pub features: &'a Features,
    pub formats: &'a Table,
    pub limits: &'a Limits,
    pub shader_cfg: &'a shader::Config,
    pub resources: &'a mut crate::Map<ResourceHandle, resource::Slot>,
    /// Which of those copy guest pages this batch, worked out once and read by every sampler
    /// bind. See [`resource::Refresh`].
    pub pixels: &'a mut resource::Refresh,
    pub guest: &'a dyn Guest,
    pub ctx: ContextId,
    pub current: &'a mut Current,
    pub todo: &'a mut Todo,
    /// Per-command cost accounting, inert unless armed.
    pub tally: &'a mut super::tally::Tally,
    /// The renderer's transfer staging buffer, one for every context.
    pub staging: &'a mut transfer::Staging,
    /// The shader blitter, built on the first blit that needs it.
    pub blitter: &'a mut Option<Blitter>,
    /// What this host decodes in hardware, or `None` when the caller did not ask for video.
    pub video: Option<&'a decode::Support>,
    /// Classic's handle to the host-memory ledger, for the one path that mints host memory this
    /// process can count: an IOSurface. See [`crate::budget`].
    pub budget: &'a crate::budget::Classic,
    /// Whether any decode target has a picture in flight; see [`video::pending::Unsettled`].
    pub unsettled: &'a video::pending::Unsettled,
    /// The encode thread and what it was given to work with, or `None` where no guest is offered
    /// an encoder.
    pub encoder: Option<&'a mut encoder::Service>,
}

/// Every byte a blob's source offers, from its offset zero: what a recording of its pixels holds,
/// in the blob's own layout so a replay applies its own stride to them.
fn whole_source(src: &PixelSource<'_>) -> Option<Vec<u8>> {
    let mut bytes = vec![0u8; usize::try_from(src.len()).ok()?];
    src.copy_out(0, &mut bytes).then_some(bytes)
}

impl Host<'_> {
    /// The texture unit nothing samples through: the last one. A draw leaves it active once its
    /// units are bound, and whatever binds a texture for its own purposes does it here, so that
    /// a unit a draw bound is not disturbed.
    pub fn scratch_unit(&self) -> TextureUnit {
        TextureUnit::at(self.limits.max_texture_units.saturating_sub(1))
    }

    fn make_current(&mut self, sub: SubContextId, gl_ctx: &egl::Context) {
        self.current
            .switch_to(self.winsys, gl_ctx, GlContext::Sub(self.ctx, sub))
            .expect("a sub-context's GL context can be made current");
    }

    /// A resource the context may reach, with vrend's side of it.
    fn resource(&self, cmd: Cmd, handle: ResourceHandle) -> Result<&Resource, Fault> {
        let slot = self.slot(cmd, handle)?;
        let res = slot.resource().ok_or(Fault::UntypedResource { cmd, handle })?;
        self.settle(res);
        Ok(res)
    }

    /// Deliver the decoded picture in flight into a resource, before anything reads or writes it.
    ///
    /// Every lookup a command makes goes through here, which is what puts a barrier in front of
    /// every read of a decode target without each command having to know which of its resources
    /// might be one -- the decode used to finish before the next command ran, and nothing that
    /// reads a target was ever written to expect otherwise. A write needs it as much as a read:
    /// a clear or a copy into a target must land on top of the picture, not under it.
    ///
    /// One load when nothing is in flight anywhere, which is nearly always.
    fn settle(&self, res: &Resource) {
        if !self.unsettled.any() {
            return;
        }
        if let Some(texture) = res.texture() {
            texture.settle(self.gl, video::pending::Wait::Block);
        }
    }

    /// Re-read the pages behind a blob before something samples it, if it is a texture that
    /// copies them and the copy was not already taken in this batch.
    ///
    /// The source is looked up only once the resource says it wants one, and is borrowed from
    /// the table for the length of the fill: vrend keeps no pages of its own, so a resource the
    /// guest detached answers `None` here and the last good copy stands.
    fn refresh_guest_pixels(&mut self, handle: ResourceHandle) {
        let (batch, gl, formats, ctx, guest) =
            (self.batch, self.gl, self.formats, self.ctx, self.guest);
        // Two questions, cheapest first. The set answers "is this one of the blobs that copy" for
        // the whole batch off one walk of the table, so the common texture -- every classic
        // resource, every blob that adopted a surface -- costs a scan of a list that is usually
        // empty rather than a lookup in the resource table. Only a member goes on to ask the
        // resource whether this batch's copy was already taken.
        if !self.pixels.wants(batch, handle, self.resources) {
            return;
        }
        if !self
            .resources
            .get(&handle)
            .and_then(|s| s.resource())
            .is_some_and(|r| r.wants_guest_pixels(batch))
        {
            return;
        }
        let Some(src) = guest.blob_pixels(ctx, handle) else {
            return;
        };
        // Settled first, like every other write: nothing stops a guest naming a blob that copies
        // its pages as a decode target, and the re-read has to land on top of the picture, as it
        // did when the decode finished before the next command ran.
        if let Some(res) = self.resources.get(&handle).and_then(|s| s.resource()) {
            self.settle(res);
        }
        if let Some(res) = self.resources.get_mut(&handle).and_then(|s| s.resource_mut()) {
            self.traces.stream.blob_bytes(handle, || whole_source(&src));
            res.take_guest_pixels(gl, formats, batch, &src);
        }
    }

    /// A resource a bind may use, or `None` for one it must skip.
    ///
    /// The bind paths take what they can find and drop what they cannot, so they want the answer
    /// as an `Option` rather than a fault -- but they want the *same two questions* asked, which
    /// is what going through here rather than straight to the table buys. Reaching the table
    /// directly skips the attach check, and a resource this context never attached is another
    /// context's to read.
    fn bound_resource(&self, handle: ResourceHandle) -> Option<&Resource> {
        let res = bindable(self.guest.attached(self.ctx, handle), self.resources.get(&handle))?;
        self.settle(res);
        Some(res)
    }

    fn bound_resource_mut(&mut self, handle: ResourceHandle) -> Option<&mut Resource> {
        if !self.guest.attached(self.ctx, handle) {
            return None;
        }
        self.settle(self.resources.get(&handle)?.resource()?);
        self.resources.get_mut(&handle)?.resource_mut()
    }

    /// What the handle names, typed or not. Only the upgrade wants this; everything else wants
    /// [`Host::resource`], which is the same lookup with the untyped case turned into a fault.
    fn slot(&self, cmd: Cmd, handle: ResourceHandle) -> Result<&resource::Slot, Fault> {
        if !self.guest.attached(self.ctx, handle) {
            return Err(Fault::IllegalResource { cmd, handle });
        }
        self.resources.get(&handle).ok_or(Fault::IllegalResource { cmd, handle })
    }

    fn resource_mut(&mut self, cmd: Cmd, handle: ResourceHandle) -> Result<&mut Resource, Fault> {
        if !self.guest.attached(self.ctx, handle) {
            return Err(Fault::IllegalResource { cmd, handle });
        }
        if let Some(res) = self.resources.get(&handle).and_then(resource::Slot::resource) {
            self.settle(res);
        }
        self.resources
            .get_mut(&handle)
            .ok_or(Fault::IllegalResource { cmd, handle })?
            .resource_mut()
            .ok_or(Fault::UntypedResource { cmd, handle })
    }

    /// A resource to transfer, with the current context's program binding.
    ///
    /// A transfer unbinds the program (the C's `vrend_use_program(NULL)`), so it needs both -- and
    /// two separate borrows of the host cannot overlap. They are disjoint fields, so one borrow
    /// hands out both.
    fn resource_to_transfer(
        &mut self,
        cmd: Cmd,
        handle: ResourceHandle,
    ) -> Result<(&mut Resource, &mut BoundProgram, &mut transfer::Staging), Fault> {
        if !self.guest.attached(self.ctx, handle) {
            return Err(Fault::IllegalResource { cmd, handle });
        }
        if let Some(res) = self.resources.get(&handle).and_then(resource::Slot::resource) {
            self.settle(res);
        }
        let res = self
            .resources
            .get_mut(&handle)
            .ok_or(Fault::IllegalResource { cmd, handle })?
            .resource_mut()
            .ok_or(Fault::UntypedResource { cmd, handle })?;
        Ok((res, self.current.program(), self.staging))
    }

    fn has(&self, f: Feature) -> bool {
        self.features.has(f)
    }
}

/// Why a `PIPE_RESOURCE_CREATE` could not park a resource under the blob id it named.
///
/// Three refusals rather than one, because they send the reader somewhere different: a reserved
/// id and a taken one are the guest's bookkeeping, and a refusal is the resource the guest asked
/// for being one this host cannot make.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum NotDescribed {
    /// Zero is the wire's way of saying "no blob", so no `CREATE_BLOB` can ever come back for
    /// it: a resource parked under it is one nothing can reach.
    ReservedId,
    /// The context already holds a resource under that id. The C's list quietly keeps both and
    /// `vrend_get_blob_pipe` hands out whichever it finds first, which is a guest reading an
    /// allocation it believes it replaced. There is no second id to move one of them to.
    IdTaken,
    /// The host could not build the resource the command described.
    Refused(resource::Refusal),
}

impl fmt::Display for NotDescribed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NotDescribed::ReservedId => write!(f, "a blob id of zero names nothing"),
            NotDescribed::IdTaken => write!(f, "that blob id is already described"),
            NotDescribed::Refused(why) => write!(f, "{why}"),
        }
    }
}

/// Why a context stopped serving. Sticky: the first one is kept and every later submission is
/// refused with it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Fault {
    Wire(Refused),
    /// No object of the type the command wants under that handle.
    IllegalHandle {
        cmd: Cmd,
        handle: ObjectHandle,
    },
    /// No resource the context may reach under that handle.
    IllegalResource {
        cmd: Cmd,
        handle: ResourceHandle,
    },
    /// Arguments that describe no image the host can make. The guest's half of a failed
    /// upgrade, and the only half of one that is a fault: whether the host can *adopt* a
    /// resource's bytes is the host's own answer and degrades rather than faulting.
    RefusedResource {
        cmd: Cmd,
        handle: ResourceHandle,
        why: resource::Refusal,
    },
    /// A handle that is attached and carries storage, but that nothing has typed yet. Distinct
    /// from [`Fault::IllegalResource`] on purpose: the guest is owed the difference between a
    /// resource it never attached and one it attached and has not described.
    UntypedResource {
        cmd: Cmd,
        handle: ResourceHandle,
    },
    IllegalFormat {
        cmd: Cmd,
        format: Format,
    },
    /// A field outside what the state can hold: a box past a resource, a slot past a table.
    OutOfRange {
        cmd: Cmd,
        what: &'static str,
    },
    /// A shader the host cannot take: a stage without its feature, a continuation out of
    /// sequence, text without its terminator.
    Shader {
        cmd: Cmd,
        what: &'static str,
    },
    /// Shader text the TGSI layer refused.
    Tgsi {
        cmd: Cmd,
        error: tgsi::Refusal,
    },
    /// A program the translator refused under the key the state made for it.
    Glsl {
        cmd: Cmd,
        stage: ShaderStage,
        error: shader::Failure,
    },
    /// A vertex format with no GL type.
    IllegalVertexFormat(Format),
    UnsupportedTexWrap(TexWrap),
    Transfer {
        cmd: Cmd,
        error: transfer::Error,
    },
    /// The driver raised an error while the command ran.
    ///
    /// `object` is what the command was making, and is only ever set for `CreateObject` -- one
    /// command that is ten different operations, so naming it alone says almost nothing about
    /// what the host refused.
    Gl {
        cmd: Cmd,
        error: GLenum,
        object: Option<ObjectType>,
    },
    /// The command needs a feature this host lacks, which the capset told the guest.
    NoFeature {
        cmd: Cmd,
        feature: Feature,
    },
    /// A command this build does not serve yet.
    Unimplemented {
        cmd: Cmd,
        what: &'static str,
    },
    /// A `PIPE_RESOURCE_CREATE` the host could not build.
    ///
    /// Distinct from [`Fault::RefusedResource`] because there is no handle: a described resource
    /// is named by the blob id a later claim will look it up under, and by nothing else until
    /// that claim gives it one.
    DescribedResource {
        cmd: Cmd,
        blob: BlobId,
        why: NotDescribed,
    },
    /// A video command the guest had no business sending: an unserved profile, a handle it never
    /// created, a frame out of sequence. A host that merely fails to decode a frame is not here
    /// -- that is logged and the stream continues.
    Video {
        cmd: Cmd,
        why: video::Refusal,
    },
    /// [`Fault::IllegalHandle`] for a handle whose create a restore had to drop: the guest made
    /// the object, and the host lost it rebuilding the context. Still a fault -- the context
    /// cannot serve what it does not have, and a silent miss would render wrong -- but one that
    /// says the restore is where to look, not the guest.
    LostAtRestore {
        cmd: Cmd,
        handle: ObjectHandle,
        lost: Box<Lost>,
    },
    /// The host reset the context: work it submitted ran so long that the GPU had to be stopped,
    /// more often than the host allows (zink's `ZINK_HANG_LIMIT`, on a driver that survives a
    /// hang). Nothing it sends renders any more, and serving it would only hang the GPU again.
    Reset {
        status: GLenum,
    },
}

/// A `CreateObject` a restore dropped, kept under the handle it would have made until the guest
/// destroys or makes that handle again: where the journal had it, and why it could not be used.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Lost {
    pub seq: Option<Seq>,
    pub why: Fault,
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Fault::Wire(r) => write!(f, "{r}"),
            Fault::Reset { status } => {
                write!(f, "the host reset this context for hanging the GPU (status {status:#x})")
            }
            Fault::IllegalHandle { cmd, handle } => {
                write!(f, "{}: no such object {handle}", cmd.name())
            }
            Fault::LostAtRestore { cmd, handle, lost } => match lost.seq {
                Some(seq) => write!(
                    f,
                    "{}: object {handle} was lost at restore: its CreateObject at seq {} was \
                     dropped ({})",
                    cmd.name(),
                    seq.0,
                    lost.why
                ),
                None => write!(
                    f,
                    "{}: object {handle} was lost at restore: its CreateObject was dropped ({})",
                    cmd.name(),
                    lost.why
                ),
            },
            Fault::IllegalResource { cmd, handle } => {
                write!(f, "{}: no such resource {handle}", cmd.name())
            }
            Fault::DescribedResource { cmd, blob, why } => {
                write!(f, "{}: blob {blob}: {why}", cmd.name())
            }
            Fault::RefusedResource { cmd, handle, why } => {
                write!(f, "{}: resource {handle} cannot be made: {why:?}", cmd.name())
            }
            Fault::UntypedResource { cmd, handle } => {
                write!(f, "{}: resource {handle} is attached but nothing has typed it", cmd.name())
            }
            Fault::IllegalFormat { cmd, format } => {
                write!(f, "{}: format {} is not served", cmd.name(), format.name())
            }
            Fault::OutOfRange { cmd, what } => write!(f, "{}: {what} out of range", cmd.name()),
            Fault::Video { cmd, why } => write!(f, "{}: {why}", cmd.name()),
            Fault::Shader { cmd, what } => write!(f, "{}: {what}", cmd.name()),
            Fault::Tgsi { cmd, error } => write!(f, "{}: {error}", cmd.name()),
            Fault::Glsl { cmd, stage, error } => {
                write!(f, "{}: {} shader: {error}", cmd.name(), stage.name())
            }
            Fault::IllegalVertexFormat(fmt) => {
                write!(f, "vertex format {} has no GL type", fmt.name())
            }
            Fault::UnsupportedTexWrap(w) => write!(f, "texture wrap {} is unsupported", w.name()),
            Fault::Transfer { cmd, error } => write!(f, "{}: {error}", cmd.name()),
            Fault::Gl { cmd, error, object: Some(o) } => {
                write!(f, "{}({}): GL error {error:#x}", cmd.name(), o.name())
            }
            Fault::Gl { cmd, error, object: None } => {
                write!(f, "{}: GL error {error:#x}", cmd.name())
            }
            Fault::NoFeature { cmd, feature } => {
                write!(f, "{}: the host has no {}", cmd.name(), feature.name())
            }
            Fault::Unimplemented { cmd, what } => {
                write!(f, "{}: {what} is not served by this build", cmd.name())
            }
        }
    }
}

// ---- objects ----

/// A shader object: what the guest declared it, and its program once the text is all here.
pub struct Shader {
    pub stage: ShaderStage,
    pub kind: ShaderKind,
    pub text: ShaderText,
}

/// A shader's text arrives in one command or, past a command's size, in several; the object
/// exists from the first. Nothing reads a program until it is parsed, so the two are one state
/// each rather than a buffer and a flag.
#[allow(clippy::large_enum_variant)]
pub enum ShaderText {
    Arriving {
        /// The text so far, dword-padded as sent.
        text: Vec<u8>,
        /// How long the whole is, in bytes rounded up to a dword.
        total: usize,
    },
    /// Parsed, scanned and translated the moment the text completed, as the C does, and again
    /// under every key it is selected with.
    Whole(Program),
}

#[derive(Clone, Copy, Debug)]
pub struct Element {
    pub base: VertexElement,
    pub gl_type: GLenum,
    pub normalized: bool,
    pub nr_channels: GLint,
    /// What `glVertexAttribFormat` is given as the size: the channel count, or `GL_BGRA` for a
    /// blue-first element on desktop GL, which reorders it as it fetches.
    pub size: GLint,
    pub pure_integer: bool,
}

impl Element {
    /// Set attribute `i` of the bound vertex array up as this element.
    pub fn configure(&self, gl: &Gl, i: GLuint) {
        if self.pure_integer {
            gl.vertex_attrib_i_format(i, self.size, self.gl_type, self.base.src_offset);
        } else {
            gl.vertex_attrib_format(
                i,
                self.size,
                self.gl_type,
                self.normalized,
                self.base.src_offset,
            );
        }
        gl.vertex_attrib_binding(i, self.base.vertex_buffer_index);
        gl.vertex_binding_divisor(i, self.base.instance_divisor);
        gl.enable_vertex_attrib_array(i);
    }
}

pub struct VertexElements {
    pub elements: Vec<Element>,
    /// The elements whose format is stored blue first and that the vertex shader must read
    /// `.zyxw`: GLES has no `GL_BGRA` attribute size. Empty on desktop GL, where the attribute's
    /// `size` reorders them instead -- one swap, decided here for both places it could happen.
    pub zyxw_bitmask: u32,
    /// The vertex array object the elements are laid out in, made at the first bind.
    pub vao: Option<VertexArrayName>,
}

/// A sampler view as the C derives it at creation.
pub struct View {
    pub resource: ResourceHandle,
    pub format: Format,
    pub target: GLenum,
    /// A rectangle view served by a 2D texture, GLES having no rectangle target: the shader
    /// scales the coordinates.
    pub emulated_rect: bool,
    /// A linear view of an sRGB texture: sampled through the sampler that skips decoding.
    pub skip_srgb_decode: bool,
    /// What a texture view asks of the storage it samples, which answers it with the object to
    /// sample through ([`View::sampled`]). `None` for a buffer view.
    pub key: Option<SamplerKey>,
    pub span: Span,
    pub gl_swizzle: [GLint; 4],
}

/// What a view sees of its resource, which is a different thing for a buffer than for a
/// texture. The resource the view was made over decides which, and the view names that resource
/// only by handle: a bind that finds the handle naming the other kind refuses it rather than read
/// one span as the other.
pub enum Span {
    Elements(Elements),
    /// Mip levels, first to last inclusive, as the guest sent them.
    Levels {
        first: u32,
        last: u32,
    },
}

/// A buffer view's element range, shortened to the host's texel limit when the view was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Elements {
    first: u32,
    count: u32,
}

impl Elements {
    /// `first..=last` shortened to end at `limit` texels, as GL clamps a texture buffer's size
    /// to its maximum. `None` when the range is empty or starts at or past `limit`, which leaves
    /// nothing to shorten it to.
    fn clamped(first: u32, last: u32, limit: u32) -> Option<Elements> {
        let count = last.checked_sub(first)?.checked_add(1)?;
        let room = limit.checked_sub(first).filter(|&r| r > 0)?;
        Some(Elements { first, count: count.min(room) })
    }

    /// The range as a byte offset and a byte size, for texels `block` bytes wide.
    fn bytes(self, block: usize) -> (usize, usize) {
        (self.first as usize * block, self.count as usize * block)
    }
}

impl View {
    /// The object this view samples `res` through, `res` being whatever its handle names now:
    /// `Ok(None)` for the texture itself, or for storage that is not a texture. `identity` asks
    /// for the object without the view's swizzle, which is what a shadow sampler reads -- the
    /// swizzle becomes a mask and an add in the shader instead. An object minted here is minted on
    /// `scratch` (see `mint_sampler`), which is left the active unit.
    pub fn sampled(
        &self,
        gl: &Gl,
        features: &Features,
        formats: &Table,
        res: &Resource,
        identity: bool,
        scratch: TextureUnit,
    ) -> Result<Option<TextureName>, Unviewable> {
        let (Some(mut key), Storage::Texture(t)) = (self.key, &res.storage) else {
            return Ok(None);
        };
        if identity {
            key.swizzle = IDENTITY_SWIZZLE;
        }
        t.sampler(key, || {
            let minted =
                mint_sampler(gl, features, formats, res, self.resource, key, scratch, false);
            // The create minted this key over the storage the handle named then, so a key that
            // misfits now is one over storage made since under the same handle. Said once: the
            // answer is kept, as the object would have been.
            if let Err(why) = minted {
                eprintln!(
                    "[virglrs] vrend: sampler view of resource {:?} has no object over its \
                     storage now ({why:?}); its unit samples nothing",
                    self.resource
                );
            }
            minted
        })
    }

    /// Set what a view sharing its texture's object asks of it on that object: the level range,
    /// the swizzle and the depth/stencil read mode. GL keeps them on the texture, so the last
    /// view bound over it wins, which is why a view asking for anything but the identity
    /// swizzle gets an object of its own.
    pub fn share(&self, gl: &Gl, features: &Features, t: &Texture) {
        let Span::Levels { first, last } = self.span else {
            unreachable!("a view sharing a texture's object has levels");
        };
        gl.bind_texture(self.target, Some(t.name));
        let desc = self.format.describe();
        if desc.is_some_and(|d| d.is_depth_or_stencil()) && features.has(Feature::stencil_texturing)
        {
            let mode = if desc.is_some_and(|d| d.has_depth()) {
                GL_DEPTH_COMPONENT
            } else {
                GL_STENCIL_INDEX
            };
            gl.tex_parameter_i(t.target, GL_DEPTH_STENCIL_TEXTURE_MODE, mode as GLint);
        }
        gl.tex_parameter_i(t.target, GL_TEXTURE_BASE_LEVEL, first as GLint);
        gl.tex_parameter_i(t.target, GL_TEXTURE_MAX_LEVEL, last as GLint);
        for (c, s) in self.gl_swizzle.iter().enumerate() {
            gl.tex_parameter_i(t.target, GL_TEXTURE_SWIZZLE_R + c as GLenum, *s);
        }
    }

    /// What the shader key reads of a bound view: a rectangle served by a 2D texture, a 2D
    /// texture under a sampler that may be an array, and a buffer. Two views with the same
    /// bits select the same program, so a bind that keeps them marks nothing.
    fn key_bits(&self) -> u8 {
        u8::from(self.emulated_rect)
            | u8::from(self.target == GL_TEXTURE_2D) << 1
            | u8::from(self.target == GL_TEXTURE_BUFFER) << 2
    }
}

pub struct Sampler {
    pub state: SamplerState,
    /// Two sampler objects: one skipping sRGB decode, one decoding.
    pub ids: Option<[SamplerName; 2]>,
    /// A third, for a view of an emulated-alpha format (desktop GL only): its border colour's
    /// alpha is in red, where the view's alpha is stored. The C rewrites the shared object's
    /// border at the bind instead, which leaves it swizzled for whatever view binds it next.
    pub alpha_in_red: Option<SamplerName>,
}

pub struct Surface {
    pub resource: ResourceHandle,
    pub format: Format,
    pub level: u32,
    pub first_layer: u32,
    pub last_layer: u32,
    pub nr_samples: u32,
    /// Which of the resource's views this surface renders through, when it does not render
    /// through the resource's own texture. The name is the resource's; this is the key to it, so
    /// destroying the surface takes nothing the framebuffer is still using with it.
    pub view: Option<ViewKey>,
    /// The plane this surface renders into, of a resource that has planes.
    pub plane: Option<u32>,
}

impl Surface {
    /// The layer the surface attaches, or `None` for every layer (the C's -1).
    fn layer(&self) -> Option<GLint> {
        (self.first_layer == self.last_layer).then_some(self.first_layer as GLint)
    }
}

pub struct Query {
    pub kind: QueryType,
    pub gl_type: GLenum,
    pub id: QueryName,
    pub resource: ResourceHandle,
    /// The vertex stream the query counts on; 0 is the unindexed query.
    pub index: GLuint,
    /// The C's `fake_samples_passed`: an occlusion counter served as a boolean.
    pub fake_samples_passed: bool,
}

impl Query {
    /// Whether the result is nanoseconds, which need all 64 bits: the C's `vrend_is_timer_query`.
    fn is_timer(&self) -> bool {
        matches!(self.kind, QueryType::Timestamp | QueryType::TimeElapsed)
    }
}

pub struct Streamout {
    pub id: TransformFeedbackName,
    pub targets: Vec<Option<ObjectHandle>>,
    pub xfb: Xfb,
}

pub enum Object {
    Blend(BlendState),
    Rasterizer(RasterizerState),
    Dsa(DepthStencilAlpha),
    Shader(Shader),
    VertexElements(VertexElements),
    SamplerView(View),
    SamplerState(Sampler),
    Surface(Surface),
    Query(Query),
    StreamoutTarget(StreamoutTarget),
}

/// A context being rebuilt from its journal.
///
/// Holds the whole journal rather than consuming it as it goes, because the VMM feeds it in
/// stages: it replays its own control-queue work between calls, and `fed` is how far this side
/// has got.
#[derive(Default)]
struct Replay {
    entries: Vec<journal::Parsed>,
    fed: usize,
    /// What could not be used, by command name. See [`Context::replay_end`].
    dropped: BTreeMap<&'static str, u64>,
}

/// Slot and handle, in slot order: what a stage's units hold.
#[cfg(test)]
pub type Bindings = Vec<(u32, ObjectHandle)>;

/// A journal was handed to, or fed through, a context that is not being rebuilt. The VMM's
/// mistake, never a guest's: only the replay ABI reaches either.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NotReplaying;

/// [`NotReplaying`], in the words the journal's other refusals use.
pub const NOT_REPLAYING: &str = "the context is not replaying";

/// Why [`Context::replay_upto`] fed nothing more.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Unfed {
    /// See [`NotReplaying`].
    NotReplaying,
    /// A retained command could not be framed, which poisons the context even in a replay (see
    /// [`Context::submit`]). The feed stops there: what follows names a world this rebuild no
    /// longer built.
    Poisoned,
}

/// A sub-context's objects, each holding the commands that created it.
///
/// A plain map plus a second map of retained dwords would be two records of one fact, and the
/// destroy that updates only one of them is the bug this shape cannot have: there is one entry,
/// [`insert`](Objects::insert) is the only way to make one and takes both halves at once, and
/// [`remove`](Objects::remove) takes both away together -- to a bound shader's slot, which
/// rebuilds from them, or to be dropped. Lookups hand out only the object, so no caller can reach
/// the wire to let it drift -- the journal reads it through [`retained`](Objects::retained) and
/// the slots alone.
#[derive(Default)]
pub struct Objects {
    live: crate::Map<ObjectHandle, (Retained, Object)>,
}

impl Objects {
    /// Create an object and retain the command that asked for it, under a handle that is free.
    fn insert(&mut self, handle: ObjectHandle, at: Retained, obj: Object) {
        let old = self.live.insert(handle, (at, obj));
        assert!(old.is_none(), "an object is inserted only under a handle already vacated");
    }

    fn get(&self, handle: &ObjectHandle) -> Option<&Object> {
        self.live.get(handle).map(|(_, o)| o)
    }

    fn get_mut(&mut self, handle: &ObjectHandle) -> Option<&mut Object> {
        self.live.get_mut(handle).map(|(_, o)| o)
    }

    fn remove(&mut self, handle: &ObjectHandle) -> Option<(Retained, Object)> {
        self.live.remove(handle)
    }

    /// Retain another chunk of the create already under way for `handle` -- a shader's text
    /// arriving in pieces. Nothing happens for a handle that is not there; the caller has already
    /// refused that command.
    fn extend(&mut self, handle: &ObjectHandle, wire: &[u32]) {
        if let Some((at, _)) = self.live.get_mut(handle) {
            at.extend(wire);
        }
    }

    /// Every live object's create, for the census.
    pub fn retained(&self) -> impl Iterator<Item = &Retained> {
        self.live.values().map(|(at, _)| at)
    }

    /// The creates a rebuild needs, for the export to order against everything else, each with
    /// the resource it is over: every live object's but those over a resource the guest has freed.
    ///
    /// The guest may free a resource while an object over it lives on. Mesa queues a view's
    /// `DESTROY_OBJECT` in a command buffer it has not flushed and drops its last reference to
    /// the texture at once, so `RESOURCE_UNREF` arrives first. Such an object is already
    /// unusable (binding it faults), the VMM does not re-create the resource, and the guest's
    /// destroy, when it comes, is a no-op on a handle that is not there. `held` is the resource
    /// table's answer, the one owner of whether a resource is alive.
    pub fn rebuilt(
        &self,
        held: impl Fn(ResourceHandle) -> bool,
    ) -> impl Iterator<Item = (&Retained, Option<ResourceHandle>)> {
        self.live
            .values()
            .map(|(at, o)| (at, o.resource()))
            .filter(move |(_, over)| over.is_none_or(&held))
    }

    /// Whether a rebuild makes the object under `handle`, and before a command accepted at `seq`.
    ///
    /// The position matters because a handle outlives its object: destroyed while bound, it is
    /// free for the guest's next create, and what that made is not what the older command named.
    fn rebuilt_before(
        &self,
        handle: ObjectHandle,
        seq: Seq,
        held: impl Fn(ResourceHandle) -> bool,
    ) -> bool {
        self.live.get(&handle).is_some_and(|(at, o)| at.seq < seq && o.resource().is_none_or(held))
    }

    /// The objects, to release at teardown. Consumes the retained creates with them.
    fn drain(&mut self) -> impl Iterator<Item = Object> {
        std::mem::take(&mut self.live).into_values().map(|(_, o)| o)
    }
}

impl Object {
    /// The resource the object is over, for the kinds that are over one.
    fn resource(&self) -> Option<ResourceHandle> {
        match self {
            Object::SamplerView(v) => Some(v.resource),
            Object::Surface(s) => Some(s.resource),
            Object::Query(q) => Some(q.resource),
            Object::StreamoutTarget(t) => Some(t.resource),
            Object::Blend(_)
            | Object::Rasterizer(_)
            | Object::Dsa(_)
            | Object::Shader(_)
            | Object::VertexElements(_)
            | Object::SamplerState(_) => None,
        }
    }

    fn kind(&self) -> ObjectType {
        match self {
            Object::Blend(_) => ObjectType::Blend,
            Object::Rasterizer(_) => ObjectType::Rasterizer,
            Object::Dsa(_) => ObjectType::Dsa,
            Object::Shader(_) => ObjectType::Shader,
            Object::VertexElements(_) => ObjectType::VertexElements,
            Object::SamplerView(_) => ObjectType::SamplerView,
            Object::SamplerState(_) => ObjectType::SamplerState,
            Object::Surface(_) => ObjectType::Surface,
            Object::Query(_) => ObjectType::Query,
            Object::StreamoutTarget(_) => ObjectType::StreamoutTarget,
        }
    }
}

// ---- bound state ----

/// What a clear has to do to its colour before handing it to GL, because the destination is not
/// stored the way the guest named it.
///
/// The C works this out from the resource each time it clears. Here it is worked out once, by
/// whoever knows which destination is meant -- the framebuffer at its bind, a `CLEAR_SURFACE` at
/// its own surface -- because by the time the clear runs the guest may have freed the resource
/// the answer would have been read from.
#[derive(Clone, Copy, Default, Debug)]
pub struct ColorFixup {
    /// The destination cannot be viewed and its surface format is sRGB, so the encode the view
    /// would have done falls to the writes.
    pub srgb_encode: bool,
    /// The destination is stored in the opposite channel order to the format that names it.
    pub swap_red_blue: bool,
    /// The destination's alpha is stored in its red (`vrend_format_is_emulated_alpha`): the
    /// clear's alpha goes there, and nothing else.
    pub alpha_in_red: bool,
}

/// A surface as the framebuffer keeps it: everything attaching it needs, and nothing that has to
/// be looked up again.
///
///
/// It holds no object handle. The guest may destroy a bound surface, and a slot naming a freed
/// handle is both a dangling lookup and -- once the handle is reused -- a false "already bound".
/// A surface is immutable once created, so the description here cannot drift from the object it
/// was read off, and comparing descriptions is the identity a re-attach actually turns on: two
/// surfaces that describe the same thing attach the same texture the same way.
#[derive(Clone, Debug)]
pub struct BoundSurface {
    pub resource: ResourceHandle,
    pub format: Format,
    pub level: u32,
    /// The layer to attach, or `None` for every layer (the C's -1).
    pub layer: Option<GLint>,
    pub view: Option<ViewKey>,
    pub plane: Option<u32>,
    pub nr_samples: u32,
    pub tex_height: u32,
    pub y_0_top: bool,
    /// Where this hangs on the framebuffer: colour, depth, or both. Read off the resource at the
    /// bind, which is the last moment the resource is certainly there.
    pub attachment: GLenum,
    /// A share of the storage this attaches, which is what makes the description above enough
    /// to attach from: no lookup in a table the guest can empty between the bind and the attach.
    pub textures: Arc<resource::Texture>,
}

impl PartialEq for BoundSurface {
    /// What the framebuffer attaches, not which object described it. Two surfaces that describe
    /// the same view of the same storage attach the same texture the same way, so a re-attach
    /// between them would be a no-op; a surface the guest destroyed and recreated under the same
    /// handle is the same attachment only if it still describes the same thing.
    fn eq(&self, other: &Self) -> bool {
        self.resource == other.resource
            && self.format == other.format
            && self.level == other.level
            && self.layer == other.layer
            && self.view == other.view
            && self.plane == other.plane
            && self.nr_samples == other.nr_samples
            && self.tex_height == other.tex_height
            && self.y_0_top == other.y_0_top
            && self.attachment == other.attachment
            && Arc::ptr_eq(&self.textures, &other.textures)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct ViewportHw {
    x: GLint,
    y: GLint,
    width: GLsizei,
    height: GLsizei,
    near: f64,
    far: f64,
}

/// What `vrend_hw_emit_rs` last told GL, for the toggles it only emits on change.
#[derive(Clone, Copy, Default, Debug)]
struct HwRs {
    rasterizer_discard: bool,
    flatshade: bool,
    clip_halfz: bool,
    flatshade_first: bool,
    clip_plane_enable: u8,
    scissor: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Ubo {
    pub resource: ResourceHandle,
    pub offset: u32,
    pub length: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Ssbo {
    pub resource: ResourceHandle,
    pub offset: u32,
    pub length: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ImageView {
    pub resource: ResourceHandle,
    pub format: Format,
    pub access: ImageAccess,
    pub span: ImageSpan,
}

/// What a shader image sees of its resource. The wire's two dwords mean a byte range of a buffer
/// or a layer range of a texture by the resource's kind, which is read once, when the image is
/// set; the image names its resource by handle, so a draw that finds the handle naming the other
/// kind binds nothing rather than read one span as the other.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ImageSpan {
    /// Bytes of a buffer, within the host's texel limit.
    Bytes { offset: u32, size: u32 },
    /// One level of a texture, and its layers, first to last inclusive and in that order.
    Layers { level: u32, first: u32, last: u32 },
}

pub struct SubContext {
    gl_ctx: egl::Context,
    fb: FramebufferName,
    blit_fbs: [FramebufferName; 2],
    vao: VertexArrayName,
    objects: Objects,
    /// GLES will not link an evaluation stage without a control stage before it, so on a GLES
    /// host one is injected; desktop GL links the pair as the guest bound it.
    tcs_required: bool,
    /// Where this sub-context's own creation sits in the journal, so that a rebuild makes it
    /// before replaying anything into it.
    ///
    /// The command itself is not retained, unlike an object's: `CREATE_SUB_CTX` carries nothing
    /// but the id this is filed under, so keeping its dwords would be storing that number a
    /// second time. Zero means the context made this sub-context itself rather than the guest
    /// asking for it -- true only of sub-context 0, which a fresh context already has.
    created_at: Seq,
    /// The last command that set each slot of this sub-context's current state, for the state that
    /// is not written from what is held below (see [`journal::leaves`]).
    ///
    /// Latest-wins per slot, and it lives here rather than in a per-context log so that
    /// `DESTROY_SUB_CTX` takes it away with everything else the sub-context owned. Only what the
    /// current state *is* survives; how it got there is not worth keeping.
    state: crate::Map<StateKey, Retained>,
    long_shader: [Option<ObjectHandle>; ShaderStage::COUNT],
    /// The creates a restore dropped, by the handle each would have made. Only ever filled by a
    /// replay, and only to say what a later fault on the handle means (see [`Fault::LostAtRestore`]):
    /// nothing looks an object up here, and a destroy or a create of the handle takes its entry
    /// away, as it would have taken the object.
    lost: BTreeMap<ObjectHandle, Lost>,

    blend: Option<BlendState>,
    /// Blend state reaches GL only at draw; this is what it last told GL, and what a clear
    /// restores.
    hw_blend: HwBlend,
    blend_dirty: bool,
    dsa: Option<(ObjectHandle, DepthStencilAlpha)>,
    rs: Option<RasterizerState>,
    hw_rs: HwRs,
    depth_test_enabled: bool,
    stencil_test_enabled: bool,
    stencil_refs: [u8; 2],
    stencil_dirty: bool,

    viewports: [ViewportHw; MAX_VIEWPORTS],
    viewport_dirty: Dirty<MAX_VIEWPORTS>,
    viewport_is_negative: bool,
    scissors: [Scissor; MAX_VIEWPORTS],
    scissor_dirty: Dirty<MAX_VIEWPORTS>,

    zsurf: Option<BoundSurface>,
    cbufs: Vec<Option<BoundSurface>>,
    fb_height: u32,
    fbo_origin_upper_left: bool,
    framebuffer_srgb_enabled: bool,
    /// Colour buffers whose resource cannot be viewed (`Resource::supports_view`) and whose
    /// surface format swaps red and blue against it: the fragment shader swaps them on its final
    /// write, one bit per attachment. Read by the shader key.
    swizzle_output_rgb_to_bgr: u8,
    /// Colour buffers whose resource cannot be viewed and whose surface format is sRGB: the
    /// fragment shader encodes on its final write, one bit per attachment. Read by the shader
    /// key.
    needs_manual_srgb_encode: u8,

    blend_color: [f32; 4],
    ve: Option<ObjectHandle>,
    vbos: Vec<VertexBuffer>,
    /// How many vertex buffers the hardware holds, written by the bind that put them there --
    /// so a shorter set unbinds exactly the ones still bound, however many state-sets went by
    /// without a draw between them.
    hw_num_vbos: usize,
    vbo_dirty: bool,
    ib: Option<IndexBuffer>,
    consts: [Vec<u32>; ShaderStage::COUNT],
    const_dirty: [bool; ShaderStage::COUNT],
    ubos: [BTreeMap<u32, Ubo>; ShaderStage::COUNT],
    ubos_dirty: [Dirty<MAX_CONSTANT_BUFFERS>; ShaderStage::COUNT],
    /// Each stage's sampler units: the views, the sampler states, and which units the next draw
    /// binds again.
    units: [Units; ShaderStage::COUNT],
    /// The level count of each view the last draw bound, in sampler order, for the GLES
    /// `textureQueryLevels` emulation.
    texture_levels: [Vec<GLint>; ShaderStage::COUNT],
    shaders: [Option<Bound>; ShaderStage::COUNT],
    /// The control stage injected ahead of an evaluation shader bound without one.
    passthrough: Option<select::Passthrough>,
    /// `SET_TESS_STATE`'s default outer and inner levels, which an injected control stage
    /// writes: the C keeps them in one global for every context, and gallium's state is a
    /// pipe context's.
    tess_factors: [f32; 6],
    /// A stage was bound or its key's inputs changed: the draw re-selects the variants.
    shader_dirty: bool,
    /// The last draw's primitive mode, which the fragment shader's key reads; the C's is zero
    /// until a draw, and zero is points.
    prim_mode: PrimType,
    /// The last draw was served as arrays over gathered vertices (`deindex`), so its vertex
    /// stage is the variant reading `gl_VertexID` from an input.
    deindexing: bool,
    /// Every program linked for this sub-context, and the one the draws run.
    programs: Vec<LinkedProgram>,
    prog: Option<ProgramSlot>,
    next_program_serial: Cell<u64>,
    next_variant_id: u64,
    /// The `VirglBlock` contents. Each program remembers the block it last uploaded and
    /// compares by value, so there is no second record of whether this changed.
    sysval: Tracked<Sysval>,
    ssbos: [BTreeMap<u32, Ssbo>; ShaderStage::COUNT],
    images: [BTreeMap<u32, ImageView>; ShaderStage::COUNT],
    abos: BTreeMap<u32, Ssbo>,
    streamouts: Vec<Streamout>,
    current_so: Option<usize>,
    /// The render condition, as the query and mode GL was given: the C's `cond_render_q_id`
    /// and `cond_render_gl_mode`. Recorded where the host cannot apply it.
    render_condition: Option<(QueryName, GLenum)>,
    /// Queries the guest asked for whose result was not ready yet: `vrend_state.waiting_query_list`,
    /// per sub-context because a query object belongs to the GL context that made it. Names only,
    /// so a query destroyed while parked simply fails to resolve and drops out.
    unanswered: Vec<ObjectHandle>,
}

impl SubContext {
    /// `vrend_renderer_create_sub_ctx`'s GL side, on a context just made current.
    fn new(gl: &Gl, gl_ctx: egl::Context) -> SubContext {
        let vao = gl.gen_vertex_array();
        let fb = gl.gen_framebuffer();
        gl.bind_framebuffer(GL_FRAMEBUFFER, Some(fb));
        let blit_fbs = [gl.gen_framebuffer(), gl.gen_framebuffer()];
        let vp = ViewportHw { x: 0, y: 0, width: 0, height: 0, near: 0.0, far: 1.0 };
        SubContext {
            gl_ctx,
            fb,
            blit_fbs,
            vao,
            objects: Objects::default(),
            tcs_required: gl.api().is_gles(),
            created_at: Seq::default(),
            state: crate::Map::default(),
            long_shader: [None; ShaderStage::COUNT],
            lost: BTreeMap::new(),
            unanswered: Vec::new(),
            blend: None,
            hw_blend: HwBlend::default(),
            blend_dirty: false,
            dsa: None,
            rs: None,
            hw_rs: HwRs::default(),
            depth_test_enabled: false,
            stencil_test_enabled: false,
            stencil_refs: [0; 2],
            stencil_dirty: false,
            viewports: [vp; MAX_VIEWPORTS],
            viewport_dirty: Dirty::none(),
            viewport_is_negative: false,
            scissors: [Scissor { minx: 0, miny: 0, maxx: 0, maxy: 0 }; MAX_VIEWPORTS],
            scissor_dirty: Dirty::none(),
            zsurf: None,
            cbufs: Vec::new(),
            fb_height: 0,
            fbo_origin_upper_left: false,
            framebuffer_srgb_enabled: false,
            swizzle_output_rgb_to_bgr: 0,
            needs_manual_srgb_encode: 0,
            blend_color: [0.0; 4],
            ve: None,
            vbos: Vec::new(),
            hw_num_vbos: 0,
            vbo_dirty: false,
            ib: None,
            consts: Default::default(),
            const_dirty: [false; ShaderStage::COUNT],
            ubos: Default::default(),
            ubos_dirty: [Dirty::none(); ShaderStage::COUNT],
            units: Default::default(),
            texture_levels: Default::default(),
            shaders: Default::default(),
            passthrough: None,
            tess_factors: [0.0; 6],
            shader_dirty: false,
            prim_mode: PrimType::Points,
            deindexing: false,
            programs: Vec::new(),
            prog: None,
            next_program_serial: Cell::new(0),
            next_variant_id: 0,
            sysval: Tracked::new(Sysval::default()),
            ssbos: Default::default(),
            images: Default::default(),
            abos: BTreeMap::new(),
            streamouts: Vec::new(),
            current_so: None,
            render_condition: None,
        }
    }

    /// `vrend_destroy_sub_context`'s GL side: every object's GL side and the sub-context's own,
    /// on its context, which the caller made current.
    fn destroy(mut self, gl: &Gl, bound: &mut BoundProgram) -> egl::Context {
        gl.delete_framebuffer(self.fb);
        for fb in self.blit_fbs {
            gl.delete_framebuffer(fb);
        }
        gl.bind_buffer(GL_ELEMENT_ARRAY_BUFFER, None);
        gl.delete_vertex_array(self.vao);
        gl.bind_vertex_array(None);
        if self.current_so.is_some() {
            gl.bind_transform_feedback(None);
        }
        for so in self.streamouts.drain(..) {
            gl.delete_transform_feedback(so.id);
        }
        for p in self.programs.drain(..) {
            if let Some(b) = p.sysval_buffer {
                gl.delete_buffer(b);
            }
            p.object.delete(gl, bound);
        }
        let objects: Vec<Object> = self.objects.drain().collect();
        for obj in objects {
            match obj {
                Object::Shader(s) => draw::release_shader(&mut self, gl, bound, s),
                other => release(gl, other),
            }
        }
        for b in std::mem::take(&mut self.shaders) {
            if let Some(Bound::Owned(o)) = b {
                draw::release_shader(&mut self, gl, bound, o.shader);
            }
        }
        if let Some(p) = self.passthrough.take() {
            draw::release_variants(&mut self, gl, bound, p.translated.variants);
        }
        self.gl_ctx
    }

    fn dsa_state(&self) -> DepthStencilAlpha {
        self.dsa.map(|(_, s)| s).unwrap_or(ZERO_DSA)
    }

    fn rs_state(&self) -> RasterizerState {
        self.rs.unwrap_or(ZERO_RS)
    }

    /// `vrend_bind_object`'s rasterizer half, less the GL it emits. The rasterizer feeds the
    /// shader key -- flat shading, two-sided colour, polygon stipple and the clip planes are
    /// all shader work on this host -- so a bind marks the shader dirty, as the C does. An
    /// unbind marks it too: the key reads the zero state then, and the C, which does not mark
    /// there, leaves a program selected for a rasterizer that is gone.
    fn bind_rasterizer(&mut self, state: Option<RasterizerState>) {
        self.rs = state;
        self.shader_dirty = true;
    }

    fn object(&self, cmd: Cmd, handle: ObjectHandle, kind: ObjectType) -> Result<&Object, Fault> {
        match self.objects.get(&handle) {
            Some(o) if o.kind() == kind => Ok(o),
            _ => Err(Fault::IllegalHandle { cmd, handle }),
        }
    }

    fn surface(&self, cmd: Cmd, handle: ObjectHandle) -> Result<&Surface, Fault> {
        match self.object(cmd, handle, ObjectType::Surface)? {
            Object::Surface(s) => Ok(s),
            _ => unreachable!("looked up as a surface"),
        }
    }
}

/// Name a write whose destination is a scanout, under `LIMINA_READBACK_TRACE`.
///
/// The readback side can say a scanout IOSurface is empty; it cannot say whether anything ever
/// asked to put pixels in it. Draws are covered by the render-target line, and this covers the
/// other half -- the copies and clears, which bind their own framebuffers and so never reach
/// `attach_surface`. Silence from both, for a scanout that is being presented, means nothing on
/// the host was ever asked to write it.
///
/// Filtered on the destination's SCANOUT bind, which is a handful of resources per boot, so it
/// cannot flood a log the way a per-blit trace would.
pub(super) fn trace_scanout_write(
    host: &Host<'_>,
    cmd: Cmd,
    route: &str,
    dst: ResourceHandle,
    src: Option<ResourceHandle>,
) {
    if !host.traces.readback {
        return;
    }
    let Ok(res) = host.resource(cmd, dst) else { return };
    if !res.args.bind.has(resource::Bind::SCANOUT) {
        return;
    }
    let surface = match &res.storage {
        Storage::Texture(t) => t.minted().map(|i| i.surface().id().0),
        _ => None,
    };
    eprintln!(
        "[virglrs] scanout write: ctx {:?} {cmd:?} via {route} into resource {dst:?} \
         (IOSurface {surface:?}) from {src:?}",
        host.ctx,
    );
}

/// Release an object's GL side. The sub-context that made it is current.
fn release(gl: &Gl, obj: Object) {
    match obj {
        Object::VertexElements(v) => {
            if let Some(vao) = v.vao {
                gl.delete_vertex_array(vao);
            }
        }
        // A sampler view owns nothing either: the object it samples through belongs to the
        // texture, which is what keeps it from outliving the storage it was made over.
        Object::SamplerView(_) => {}
        Object::SamplerState(s) => {
            for id in s.ids.into_iter().flatten().chain(s.alpha_in_red) {
                gl.delete_sampler(id);
            }
        }
        // A surface owns nothing: its view belongs to the resource, which is what lets the
        // framebuffer keep drawing through one the guest has destroyed.
        Object::Surface(_) => {}
        Object::Query(q) => gl.delete_query(q.id),
        Object::Shader(_) => unreachable!("a shader leaves through draw::release_shader"),
        Object::Blend(_) | Object::Rasterizer(_) | Object::Dsa(_) | Object::StreamoutTarget(_) => {}
    }
}

const ZERO_FACE: StencilFace = StencilFace {
    enabled: false,
    func: CompareFunc::Never,
    fail_op: StencilOp::Keep,
    zpass_op: StencilOp::Keep,
    zfail_op: StencilOp::Keep,
    valuemask: 0,
    writemask: 0,
};

/// The C's zeroed `pipe_depth_stencil_alpha_state`.
const ZERO_DSA: DepthStencilAlpha = DepthStencilAlpha {
    depth: DepthState { enabled: false, writemask: false, func: CompareFunc::Never },
    alpha: AlphaState { enabled: false, func: CompareFunc::Never, ref_value: 0.0 },
    stencil: [ZERO_FACE; 2],
};

/// The C's zeroed `pipe_blend_state`.
const ZERO_BLEND: BlendState = BlendState {
    independent_blend_enable: false,
    logicop_enable: false,
    dither: false,
    alpha_to_coverage: false,
    alpha_to_one: false,
    logicop_func: LogicOp::Clear,
    rt: [RtBlend { equation: None, colormask: 0 }; 8],
    advanced: None,
};

/// The C's zeroed `pipe_rasterizer_state`.
pub(crate) const ZERO_RS: RasterizerState = RasterizerState {
    flatshade: false,
    depth_clip: false,
    clip_halfz: false,
    rasterizer_discard: false,
    flatshade_first: false,
    light_twoside: false,
    sprite_coord_mode: false,
    point_quad_rasterization: false,
    cull_face: CullFace::None,
    fill_front: FillMode::Fill,
    fill_back: FillMode::Fill,
    scissor: false,
    front_ccw: false,
    clamp_vertex_color: false,
    clamp_fragment_color: false,
    offset_line: false,
    offset_point: false,
    offset_tri: false,
    poly_smooth: false,
    poly_stipple_enable: false,
    point_smooth: false,
    point_size_per_vertex: false,
    multisample: false,
    line_smooth: false,
    line_stipple_enable: false,
    line_last_pixel: false,
    half_pixel_center: false,
    bottom_edge_rule: false,
    force_persample_interp: false,
    point_size: 0.0,
    sprite_coord_enable: 0,
    line_stipple_pattern: 0,
    line_stipple_factor: 0,
    clip_plane_enable: 0,
    line_width: 0.0,
    offset_units: 0.0,
    offset_scale: 0.0,
    offset_clamp: 0.0,
};

// ---- the context ----

/// The sub-contexts a context owns, with the current one held out of the map.
///
/// Every command reaches the current sub-context, most of them several times over, and reaching it
/// through the map means hashing its id each time to be handed the one answer that cannot have
/// changed since the command before asked. Held out, it is a field.
///
/// It is still one owner. A sub-context is either the current one or parked, never both and never
/// neither, so there is no second copy to keep in step and no id left naming storage the map no
/// longer holds -- which is what a cached index beside the map would have been.
#[derive(Default)]
struct Subs {
    /// `None` only before sub-context 0 is created, which [`Context::new`] does before it hands
    /// the context to anyone.
    current: Option<(SubContextId, SubContext)>,
    parked: crate::Map<SubContextId, SubContext>,
}

impl Subs {
    fn id(&self) -> SubContextId {
        self.entry().0
    }

    fn entry(&self) -> &(SubContextId, SubContext) {
        self.current.as_ref().expect("the current sub-context exists")
    }

    fn get(&self) -> &SubContext {
        &self.entry().1
    }

    fn get_mut(&mut self) -> &mut SubContext {
        &mut self.current.as_mut().expect("the current sub-context exists").1
    }

    fn contains(&self, id: SubContextId) -> bool {
        self.current.as_ref().is_some_and(|(c, _)| *c == id) || self.parked.contains_key(&id)
    }

    fn iter(&self) -> impl Iterator<Item = (SubContextId, &SubContext)> {
        self.current
            .iter()
            .map(|(id, sub)| (*id, sub))
            .chain(self.parked.iter().map(|(id, sub)| (*id, sub)))
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = (SubContextId, &mut SubContext)> {
        self.current
            .iter_mut()
            .map(|(id, sub)| (*id, sub))
            .chain(self.parked.iter_mut().map(|(id, sub)| (*id, sub)))
    }

    /// Take a newly created sub-context. It parks: creating one does not select it, which is what
    /// the C does -- except for the first, which is the one a fresh context is already on.
    fn add(&mut self, id: SubContextId, sub: SubContext) {
        match &self.current {
            None => self.current = Some((id, sub)),
            Some(_) => {
                self.parked.insert(id, sub);
            }
        }
    }

    /// Select `id`, parking the one that was current. False if this context does not hold it.
    fn switch_to(&mut self, id: SubContextId) -> bool {
        let Some(sub) = self.parked.remove(&id) else {
            return false;
        };
        if let Some((was, parked)) = self.current.replace((id, sub)) {
            self.parked.insert(was, parked);
        }
        true
    }

    /// Take a sub-context out. Removing the current one selects sub-context 0, which is never
    /// destroyed -- so there is always one current afterwards.
    fn remove(&mut self, id: SubContextId) -> Option<SubContext> {
        if !self.current.as_ref().is_some_and(|(c, _)| *c == id) {
            return self.parked.remove(&id);
        }
        let zero = SubContextId(0);
        let back = self.parked.remove(&zero).expect("sub-context 0 is never destroyed");
        self.current.replace((zero, back)).map(|(_, sub)| sub)
    }

    /// Every sub-context, highest id first so that sub-context 0 -- the one a fresh context
    /// already owns, and the one the others were created against -- goes last.
    fn drain(&mut self) -> Vec<(SubContextId, SubContext)> {
        let mut all: Vec<(SubContextId, SubContext)> = self.parked.drain().collect();
        all.extend(self.current.take());
        all.sort_unstable_by_key(|(id, _)| *id);
        all.reverse();
        all
    }
}

pub struct Context {
    subs: Subs,
    fault: Option<Fault>,
    /// The codecs and decode targets this context owns. Context-global: the video handles are
    /// not sub-scoped, so a sub-context switch does not change which codec a handle names.
    video: video::Video,
    /// Composite targets to look at when the current command finishes.
    ///
    /// A visit list, not a record: whether a target owes a conversion is on the target, and this
    /// only says where to go and ask. So an entry that turns out to owe nothing is dropped, and
    /// a stale one costs a question and not a wrong answer.
    ///
    /// It exists because the other trigger site outlives the video buffer. `Video::owed_fills`
    /// walks the live buffers, which is every target delivery can reach; a composite sampler
    /// view is made against the resource, and a guest that tears its decoder down with the last
    /// frame still on screen has no buffer left to be found through.
    owed: Vec<Arc<Texture>>,
    /// Set while this context is being rebuilt from a journal rather than driven by a guest.
    replay: Option<Replay>,
    /// How far this context's journal has got. One counter, because the order a rebuild replays
    /// in, the create-before-use guarantee and the VMM's fence watermark are one order.
    seq: Seq,
    /// Resources this context's command stream described and nothing has claimed yet.
    ///
    /// `PIPE_RESOURCE_CREATE` builds a resource and gives it a blob id instead of a handle; the
    /// `RESOURCE_CREATE_BLOB` that follows on the control queue names that id and gives it one.
    /// Between the two there is a real host allocation that no handle reaches, so it is held
    /// here -- keyed by the only name it has, and owned by the context the name means something
    /// in. A blob id is per-context on the wire, and two contexts using the same number are
    /// naming two different things.
    ///
    /// Owned rather than registered, so an id the guest describes and never claims dies with the
    /// context and no destroy path has to remember it exists.
    described: crate::Map<BlobId, Resource>,
    /// Fences of this context the waiter holds, for bounding how far it may run ahead of the GPU.
    /// See [`super::in_flight`].
    in_flight: super::in_flight::Gate,
    /// The frames this context has asked to have encoded and whose answers are not in the guest's
    /// memory yet, oldest first. They go with the context: nobody is left to read them.
    encodes: VecDeque<Encode>,
}

/// One encoded frame's answer, and where it goes.
struct Encode {
    landing: Arc<encoder::Landing>,
    /// Where the access unit is written, and then its feedback. The guest reads the feedback to
    /// learn how much of the other to read, so they are written in that order.
    coded: resource::Address,
    feedback: resource::Address,
}

impl Context {
    /// `vrend_create_context`: a context with sub-context 0, current on this thread.
    /// `in_flight` counts its fences; the renderer makes it, to ring what a held batch sleeps on.
    pub fn new(
        host: &mut Host<'_>,
        in_flight: super::in_flight::Gate,
    ) -> Result<Context, EglError> {
        let mut ctx = Context {
            subs: Subs::default(),
            fault: None,
            video: video::Video::default(),
            owed: Vec::new(),
            replay: None,
            seq: Seq::default(),
            described: crate::Map::default(),
            in_flight,
            encodes: VecDeque::new(),
        };
        ctx.create_sub(host, SubContextId(0))?;
        Ok(ctx)
    }

    /// Whether END_FRAME into this context's video target `handle` would wait for the picture;
    /// see [`video::Video::settles_at_end_frame`].
    #[cfg(test)]
    pub fn video_settles_at_end_frame(&self, handle: VideoBufferHandle) -> Option<bool> {
        self.video.settles_at_end_frame(handle)
    }

    /// This context's fences in flight. See [`super::in_flight`].
    pub fn in_flight(&self) -> &super::in_flight::Gate {
        &self.in_flight
    }

    pub fn fault(&self) -> Option<&Fault> {
        self.fault.as_ref()
    }

    /// Which sub-context this context's commands are running against.
    pub fn current_sub(&self) -> SubContextId {
        self.subs.id()
    }

    /// Whether the next draw will reselect its program. For tests of what marks it.
    #[cfg(test)]
    pub(super) fn shader_dirty(&self) -> bool {
        self.sub().shader_dirty
    }

    fn sub(&self) -> &SubContext {
        self.subs.get()
    }

    fn sub_mut(&mut self) -> &mut SubContext {
        self.subs.get_mut()
    }

    /// Make the current sub-context's GL context current.
    pub fn make_current(&self, host: &mut Host<'_>) {
        host.make_current(self.subs.id(), &self.sub().gl_ctx);
    }

    /// The hardware decodes this context has in flight, one per codec. See
    /// [`video::Video::in_flight`].
    pub fn decodes_in_flight(&self) -> impl Iterator<Item = Arc<video::pending::Landing>> + '_ {
        self.video.in_flight()
    }

    /// The encodes this context waits for, and whose answers the render thread owes the guest
    /// before a fence that covers them retires.
    pub fn encodes_in_flight(&self) -> impl Iterator<Item = Arc<encoder::Landing>> + '_ {
        self.encodes.iter().map(|encode| Arc::clone(&encode.landing))
    }

    /// Write into the guest's memory every encoded frame that has landed, in the order they were
    /// asked for, and stop at the first that has not.
    ///
    /// Any context of the share group may be current: nothing it has bound is disturbed.
    pub fn deliver_encodes(&mut self, host: &mut Host<'_>) {
        while self.encodes.front().is_some_and(|encode| encode.landing.is_landed()) {
            let encode = self.encodes.pop_front().expect("just looked at");
            let coded = encode.landing.take();
            // Success is said only of bytes the guest has. A buffer that went while the frame was
            // being encoded takes the frame with it.
            let written = coded
                .filter(|coded| write_later(host, &encode.coded, coded))
                .map(|coded| u32::try_from(coded.len()).expect("no larger than its buffer"));
            write_later(host, &encode.feedback, &encoder::feedback(written));
        }
    }

    /// Every sub-context's GL context, for the renderer to wait on. Each has its own command
    /// queue, so work one of them rendered is not covered by a finish on any other.
    pub fn gl_contexts(&self) -> impl Iterator<Item = (SubContextId, &egl::Context)> {
        self.subs.iter().map(|(id, sub)| (id, &sub.gl_ctx))
    }

    /// `vrend_destroy_context`: unbind what the C unbinds, then every sub-context.
    pub fn destroy(mut self, host: &mut Host<'_>) {
        // The described-but-unclaimed first, while a GL context of this share group is still
        // current: their storage is real allocations that no handle reaches, so nothing else
        // will ever come back for them.
        self.make_current(host);
        for (_, res) in std::mem::take(&mut self.described) {
            // Attached to nothing, and asserted rather than parked: a described resource has no
            // handle, so no view or framebuffer of this context has ever been able to name it.
            assert!(
                res.destroy(host.gl).is_none(),
                "a resource with no handle is attached to nothing"
            );
        }
        // Highest id first, and ordered by `Subs::drain` rather than inherited from a hashed
        // table's iteration order, which would be an arbitrary order that happened to pass.
        for (id, sub) in self.subs.drain() {
            host.make_current(id, &sub.gl_ctx);
            let gl_ctx = sub.destroy(host.gl, host.current.program());
            drop(gl_ctx);
        }
        // `vrend_renderer_force_ctx_0`: the thread is left on ctx0, not on a context that was
        // just destroyed.
        host.current
            .switch_to(host.winsys, host.share, GlContext::Ctx0)
            .expect("ctx0 was current once and still exists");
    }

    fn create_sub(&mut self, host: &mut Host<'_>, id: SubContextId) -> Result<(), EglError> {
        if self.subs.contains(id) {
            return Ok(());
        }
        let gl_ctx = host.winsys.create_context(host.version, Some(host.share))?;
        host.make_current(id, &gl_ctx);
        let mut sub = SubContext::new(host.gl, gl_ctx);
        sub.created_at = self.seq.advance();
        self.subs.add(id, sub);
        Ok(())
    }

    /// Run one batch. A fault stops it and sticks -- unless this context is being rebuilt from a
    /// journal, where a fault drops one command and the rest still runs. See [`Replay`].
    pub fn submit(&mut self, host: &mut Host<'_>, words: &[u32]) -> Result<(), Fault> {
        if let Some(f) = &self.fault {
            return Err(f.clone());
        }
        self.make_current(host);
        let batch = Batch::new(words);
        for item in batch {
            let framed = match item {
                Ok(c) => c,
                // A journal this renderer wrote and cannot frame back is our own bug, not a
                // stale reference, so it poisons even during a replay.
                Err(r) => return self.poison(host.ctx, Fault::Wire(r)),
            };
            host.tally.command();
            let kind = framed.cmd.kind();
            // Read before the command is consumed. `CreateObject` is ten operations behind one
            // name, so a GL error attributed to the command alone does not say what failed.
            let (object, creates) = match &framed.cmd {
                Command::CreateObject { object, handle } => (Some(object.kind()), Some(*handle)),
                _ => (None, None),
            };
            // Read before the command is consumed, recorded only if it ran: the journal holds
            // what this context accepted, never what it refused.
            let leaves = leaves(&framed.cmd);
            // The sampler units name objects, so what they rebuild to has its own place among the
            // creates: when they last changed.
            let units = match &framed.cmd {
                Command::SetSamplerViews { stage, .. }
                | Command::BindSamplerStates { stage, .. } => Some(*stage),
                _ => None,
            };
            let wire = framed.wire;
            if host.unsettled.any()
                && matches!(
                    framed.cmd,
                    Command::DrawVbo(_) | Command::LaunchGrid { .. } | Command::Clear { .. }
                )
            {
                self.settle_bound(host);
            }
            if let Err(f) = self.run(host, framed.cmd, wire) {
                let Some(seq) = self.dropped_in_replay(host.ctx, kind, &f) else {
                    return self.poison(host.ctx, f);
                };
                // The guest made this object and will name it again; what it names then is the
                // restore's loss, and the fault has to say so.
                if let Some(handle) = creates
                    && self.sub().objects.get(&handle).is_none()
                {
                    self.sub_mut().lost.insert(handle, Lost { seq, why: f });
                }
                // Any GL error a dropped command left is still its own. Left in the queue, the
                // next command would answer for it -- and after the last retained command, that
                // is the guest's first batch after the restore, which it would refuse.
                host.gl.drain_errors();
                continue;
            }
            match leaves {
                Leaves::Command(slot) => {
                    let seq = self.seq.advance();
                    // One lookup, and the slot's existing buffer is refilled rather than replaced:
                    // see `Retained::reuse`. This runs on most draws.
                    self.sub_mut()
                        .state
                        .entry(slot)
                        .and_modify(|at| at.reuse(seq, wire))
                        .or_insert_with(|| Retained::new(seq, wire));
                }
                Leaves::Held => {
                    let seq = self.seq.advance();
                    if let Some(stage) = units {
                        self.sub_mut().units[stage.index()].stamp(seq);
                    }
                }
                Leaves::Nothing => {}
            }
            self.fill_composites(host);
            // `vrend_check_no_error`: any GL error a command left is the context's error.
            let err = host.gl.drain_errors();
            if err != GL_NO_ERROR {
                let f = Fault::Gl { cmd: kind, error: err, object };
                if self.dropped_in_replay(host.ctx, kind, &f).is_none() {
                    return self.poison(host.ctx, f);
                }
            }
            // What the guest sent and this context accepted, recorded once it ran: a command's
            // transfer bytes are recorded while it runs, and the replayer reads them as the
            // command after them. A rebuild's replay of the journal is not the guest's stream.
            if self.replay.is_none() {
                host.traces.stream.command(host.ctx, wire);
            }
        }
        // A context the host reset for hanging the GPU renders nothing more. Refusing it from here
        // on is what keeps one guest application from restarting the host's GPU over and over.
        let status = host.gl.reset_status();
        if status != GL_NO_ERROR {
            return self.poison(host.ctx, Fault::Reset { status });
        }
        Ok(())
    }

    /// Deliver the decoded pictures a draw, a dispatch or a clear reaches through state bound
    /// before it, ahead of the command.
    ///
    /// Two things a lookup cannot catch. The framebuffer's attachments hold their textures
    /// directly, so drawing or clearing into one looks nothing up. And a composite target sampled
    /// whole has to be converted into its base texture *before* the draw samples it: the lookup
    /// in the sampler bind would deliver the picture in time, but the conversion runs in the
    /// blitter's context and never inside a bind, so from there it would land one draw late.
    fn settle_bound(&mut self, host: &mut Host<'_>) {
        let gl = host.gl;
        let sub = self.sub();
        for surface in sub.cbufs.iter().flatten().chain(&sub.zsurf) {
            surface.textures.settle(gl, video::pending::Wait::Block);
            if let (Some(_), Some(planes)) = (surface.plane, &surface.textures.planes) {
                // What is drawn into a plane is a new picture, as a decoded one is.
                planes.delivered();
            }
        }
        let mut owed = Vec::new();
        for units in &sub.units {
            for (_, handle) in units.views() {
                let Some(Object::SamplerView(view)) = sub.objects.get(&handle) else {
                    continue;
                };
                let texture = host
                    .resources
                    .get(&view.resource)
                    .and_then(resource::Slot::resource)
                    .and_then(Resource::texture);
                let Some(texture) = texture else {
                    continue;
                };
                texture.settle(gl, video::pending::Wait::Block);
                // Asked of the target rather than of this settle: a picture a lookup delivered
                // earlier owes its conversion just the same, and the target is where that is kept.
                if texture.planes.as_ref().is_some_and(resource::Planes::needs_fill) {
                    owed.push(Arc::clone(texture));
                }
            }
        }
        if owed.is_empty() {
            return;
        }
        for texture in owed {
            if !self.owed.iter().any(|t| t.name == texture.name) {
                self.owed.push(texture);
            }
        }
        self.fill_composites(host);
    }

    /// Begin rebuilding this context from a journal.
    ///
    /// What this changes is the response to a fault: a guest's bad command poisons the context,
    /// because a guest must not be able to leave us in a state we cannot reason about, but during
    /// a rebuild the same fault means one retained command could not be used. Poisoning there
    /// would throw away every command after it and land exactly where doing nothing lands -- a
    /// black screen -- so a replay drops the command, names it, and goes on.
    ///
    /// A span already open stays open, with the journal it was handed: a second `replay_begin`
    /// is the VMM repeating itself, not asking for the restore to be thrown away.
    pub fn replay_begin(&mut self) {
        self.replay.get_or_insert_with(Replay::default);
    }

    /// Take the journal a rebuild will be fed from.
    ///
    /// Refused outside a [`replay_begin`](Context::replay_begin) span: a context that is not
    /// being rebuilt is live, and a journal fed to it would be replayed over what the guest has
    /// built since.
    pub fn replay_restore(&mut self, bytes: &[u8]) -> Result<usize, &'static str> {
        let Some(r) = self.replay.as_mut() else { return Err(NOT_REPLAYING) };
        let entries = journal::parse(bytes)?;
        let n = entries.len();
        r.entries = entries;
        r.fed = 0;
        Ok(n)
    }

    /// Feed every retained command up to `upto`, in journal order.
    ///
    /// Called more than once, with a rising watermark, because the VMM interleaves its own
    /// rebuilding with this one: some of what these commands name is created on its side, and it
    /// knows where in this order that happens.
    pub fn replay_upto(&mut self, host: &mut Host<'_>, upto: Seq) -> Result<(), Unfed> {
        if self.replay.is_none() {
            return Err(Unfed::NotReplaying);
        }
        loop {
            let r = self.replay.as_ref().expect("no command ends the replay it is fed in");
            let Some(e) = r.entries.get(r.fed) else { return Ok(()) };
            if e.seq > upto {
                return Ok(());
            }
            // Cloned out of the journal rather than borrowed: running the command needs `self`
            // mutably, and an entry is one command, not a frame's worth of data.
            let (seq, sub, chunks) = (e.seq, e.sub, e.chunks.clone());
            let r = self.replay.as_mut().expect("no command ends the replay it is fed in");
            r.fed += 1;
            let left = r.entries.len() - r.fed;
            if self.replay_one(host, sub, &chunks).is_err() {
                eprintln!(
                    "[virglrs] vrend: ctx {} replay stopped at seq {seq}; {left} entries abandoned",
                    host.ctx.get(),
                );
                return Err(Unfed::Poisoned);
            }
        }
    }

    /// Feed one journal entry. `Err` only when it poisoned the context: every other fault is
    /// dropped and counted inside [`Context::submit`].
    fn replay_one(
        &mut self,
        host: &mut Host<'_>,
        sub: u32,
        chunks: &[Vec<u32>],
    ) -> Result<(), Fault> {
        let id = SubContextId(sub);
        if chunks.is_empty() {
            // The one step that is not a command: the journal names the sub-context to make, and
            // making it is all there is to do.
            if let Err(e) = self.create_sub(host, id) {
                eprintln!("[virglrs] vrend: replay: sub-context {sub}: no GL context: {e}");
                self.note_drop("CreateSubCtx");
            }
            return Ok(());
        }
        self.set_sub_ctx(host, id);
        for c in chunks {
            self.submit(host, c)?;
        }
        Ok(())
    }

    /// End the rebuild, and say what could not be used.
    ///
    /// The report is a worklist, not a footnote. Every dropped command is either something that
    /// genuinely cannot be rebuilt, or a gap in what the recorder kept -- and the two look
    /// identical from here, so the only way to tell them apart is to name them and go and look.
    ///
    /// Returns what the rebuild lost: the commands it dropped, plus the entries it was handed and
    /// never fed.
    pub fn replay_end(&mut self) -> u64 {
        let Some(r) = self.replay.take() else { return 0 };
        let left = r.entries.len().saturating_sub(r.fed) as u64;
        if left > 0 {
            eprintln!("[virglrs] vrend: replay ended with {left} entries never fed");
        }
        let total: u64 = r.dropped.values().sum();
        if total == 0 {
            return left;
        }
        eprintln!(
            "[virglrs] vrend: replay could not use {total} of {} retained commands:",
            r.entries.len()
        );
        for (cmd, n) in &r.dropped {
            eprintln!("[virglrs]   {n:>6}  {cmd}");
        }
        total + left
    }

    /// What the current sub-context has bound at `stage`: the handle of a shader bound from the
    /// table, `None` inside for one the guest destroyed while bound.
    #[cfg(test)]
    pub fn bound_shader(&self, stage: ShaderStage) -> Option<Option<ObjectHandle>> {
        self.sub().shaders[stage.index()].as_ref().map(|b| match b {
            Bound::Object { handle, .. } => Some(*handle),
            Bound::Owned(_) => None,
        })
    }

    /// The stage of the shader the current sub-context's table holds under `handle`.
    #[cfg(test)]
    pub fn shader_in_table(&self, handle: ObjectHandle) -> Option<ShaderStage> {
        match self.sub().objects.get(&handle) {
            Some(Object::Shader(s)) => Some(s.stage),
            _ => None,
        }
    }

    /// The current sub-context's view and sampler-state bindings for `stage`, in slot order.
    #[cfg(test)]
    pub fn bound_units(&self, stage: ShaderStage) -> (Bindings, Bindings) {
        let u = &self.sub().units[stage.index()];
        (u.views().collect(), u.samplers().collect())
    }

    /// Count a drop that has already been reported by name.
    fn note_drop(&mut self, cmd: &'static str) {
        if let Some(r) = self.replay.as_mut() {
            *r.dropped.entry(cmd).or_insert(0) += 1;
        }
    }

    /// Whether a fault is being dropped rather than poisoning, and count it if so: `Some` with the
    /// journal position of the entry that carried it, `None` for a fault that poisons.
    fn dropped_in_replay(&mut self, ctx: ContextId, cmd: Cmd, f: &Fault) -> Option<Option<Seq>> {
        let r = self.replay.as_mut()?;
        let at = r.fed.checked_sub(1).and_then(|i| r.entries.get(i)).map(|e| e.seq);
        // Said once per command kind, not once per drop: a rebuild that loses a thousand binds
        // to one missing object should not bury the other kinds it lost. The context and the
        // journal position are what lets the drop be matched against the live log.
        if !r.dropped.contains_key(cmd.name()) {
            match at {
                Some(seq) => eprintln!(
                    "[virglrs] vrend: ctx {} replay dropped {} at seq {seq}: {f}",
                    ctx.get(),
                    cmd.name()
                ),
                None => {
                    eprintln!(
                        "[virglrs] vrend: ctx {} replay dropped {}: {f}",
                        ctx.get(),
                        cmd.name()
                    )
                }
            }
        }
        *r.dropped.entry(cmd.name()).or_insert(0) += 1;
        Some(at)
    }

    /// What this context has retained, over every sub-context it owns.
    pub fn journal_census(&self) -> Census {
        let mut c = Census::default();
        for (_, sub) in self.subs.iter() {
            for at in sub.objects.retained() {
                c.add(at, true);
            }
            for at in sub.state.values() {
                c.add(at, false);
            }
            let held = sub.held(|_| true);
            if !held.is_empty() {
                c.add_wire(held.len(), false);
            }
            for (i, u) in sub.units.iter().enumerate() {
                if let Some(wire) =
                    ShaderStage::from_wire(i as u32).and_then(|s| u.rebuild(s, |_| true))
                {
                    c.add_wire(wire.len(), false);
                }
            }
            for (i, b) in sub.shaders.iter().enumerate() {
                let Some((b, stage)) = b.as_ref().zip(ShaderStage::from_wire(i as u32)) else {
                    continue;
                };
                // An orphan's create is a create, as it was in the table; its bind and its
                // destroy are the slot's.
                for (n, (_, chunks)) in b.rebuild(stage).iter().enumerate() {
                    let dwords = chunks.iter().map(Vec::len).sum();
                    c.add_wire(dwords, matches!(b, Bound::Owned(_)) && n == 0);
                }
            }
        }
        for at in self.video.retained() {
            c.add(at, true);
        }
        c
    }

    /// Everything this context retained, in the order a rebuild must replay it.
    ///
    /// `held` is the resource table's answer to whether a resource is alive, and `typed` supplies
    /// the `PIPE_RESOURCE_SET_TYPE` of each live blob, for the resources the context has attached
    /// and those the entries here name: one table serves every context, so a context cannot walk
    /// it alone.
    ///
    /// Nothing exported names a resource that is not `held`, or an object that is not exported
    /// ahead of it. The guest may free either while something here still names it, and the rebuild
    /// has nothing to put under the handle: see [`journal::Named`].
    pub fn journal<'a, T: Iterator<Item = &'a Vec<u32>>>(
        &'a self,
        held: impl Fn(ResourceHandle) -> bool,
        typed: impl FnOnce(HashSet<ResourceHandle>) -> T,
    ) -> Vec<Entry<'a>> {
        let mut entries = Vec::new();
        // Every resource an entry names. A context may have detached one that a view of its own
        // is still over, and what typed it is owed all the same.
        let mut named = HashSet::new();
        let mut name = |h: ResourceHandle| {
            let there = held(h);
            if there {
                named.insert(h);
            }
            there
        };
        for (id, sub) in self.subs.iter() {
            let mut feed = |seq: Seq, chunks: Cow<'a, [Vec<u32>]>| {
                entries.push(Entry { seq, step: Step::Feed { sub: id.0, chunks } });
            };
            for (at, over) in sub.objects.rebuilt(&held) {
                over.map(&mut name);
                feed(at.seq, Cow::Borrowed(&at.chunks));
            }
            for at in sub.state.values() {
                let mut names = journal::Named {
                    resource: &mut name,
                    object: &|h| sub.objects.rebuilt_before(h, at.seq, &held),
                };
                if let Some(wire) = names.state(at) {
                    feed(at.seq, Cow::Owned(vec![wire]));
                }
            }
            // At the end, after the creation of the sub-context it goes into: a set takes a
            // position, so there is one past that creation as soon as anything is held.
            let wire = sub.held(&mut name);
            if !wire.is_empty() {
                feed(self.seq, Cow::Owned(vec![wire]));
            }
            for (i, u) in sub.units.iter().enumerate() {
                let there = |h| sub.objects.rebuilt_before(h, u.touched(), &held);
                let wire = ShaderStage::from_wire(i as u32).and_then(|s| u.rebuild(s, there));
                if let Some(wire) = wire {
                    feed(u.touched(), Cow::Owned(vec![wire]));
                }
            }
            for (i, b) in sub.shaders.iter().enumerate() {
                if let Some((b, stage)) = b.as_ref().zip(ShaderStage::from_wire(i as u32)) {
                    b.rebuild(stage).into_iter().for_each(|(seq, chunks)| feed(seq, chunks));
                }
            }
            // Sub-context 0 is never created: a fresh context already has it, and asking for it
            // again would be asking the rebuild to do what it has already done.
            if sub.created_at != Seq::default() {
                entries.push(Entry { seq: sub.created_at, step: Step::CreateSub(id.0) });
            }
        }
        // Codecs and decode targets belong to the context, not to a sub-context, so they are fed
        // on whichever one is current -- any of them will do. Without them a restored context is
        // asked to begin a frame on a decode target it does not have, and poisons itself for a
        // command the guest was never told to stop sending.
        for at in self.video.retained() {
            let mut names = journal::Named { resource: &mut name, object: &|_| false };
            if names.video(at) {
                let chunks = Cow::Borrowed(at.chunks.as_slice());
                entries.push(Entry {
                    seq: at.seq,
                    step: Step::Feed { sub: self.subs.id().0, chunks },
                });
            }
        }
        // A resource's type is not a sub-context's business -- it is filed under the one the
        // command arrived on, which is the current one at that point in the order anyway.
        // Ahead of everything: a blob's type has to be set before any view or surface over it is
        // made, and one blob's type has no order against another's. Seq zero is before every
        // recorded command, which start at one.
        entries.extend(typed(named).map(|wire| Entry {
            seq: Seq::default(),
            step: Step::Feed {
                sub: self.subs.id().0,
                chunks: Cow::Borrowed(std::slice::from_ref(wire)),
            },
        }));
        order(entries.into_iter())
    }

    /// `vrend_renderer_pipe_resource_create`: build a resource the command stream describes and
    /// park it under the blob id it named, for a `RESOURCE_CREATE_BLOB` to claim.
    ///
    /// This is the classic half of what a nonzero `blob_id` means at `RESOURCE_CREATE_BLOB`. A
    /// venus context's id names device memory it allocated; a classic context's names a resource
    /// it described here, and there is nothing in the number itself to tell the two apart -- the
    /// context is what says which. See [`Renderer::resource_create_blob`].
    ///
    /// Zero is not an id: it is the wire's way of saying "no blob", so `CREATE_BLOB` can never
    /// come back for it. Nor is one the context is already holding: the C's list quietly keeps
    /// both and hands out the older, which is a guest reading an allocation it thought it had
    /// replaced. Both are the guest's error and neither can be repaired here.
    fn describe_resource(
        &mut self,
        host: &mut Host<'_>,
        blob_id: BlobId,
        args: resource::Args,
        wire: &[u32],
    ) -> Result<(), Fault> {
        self.describable(blob_id)?;
        self.make_current(host);
        let mut res = Resource::create(
            host.gl,
            host.winsys,
            host.features,
            host.formats,
            host.limits,
            host.budget,
            args,
        )
        .map_err(|why| Fault::DescribedResource {
            cmd: Cmd::PipeResourceCreate,
            blob: blob_id,
            why: NotDescribed::Refused(why),
        })?;
        // The command travels on the resource and not beside it: a rebuild needs exactly the
        // command that made this resource, and two containers holding the halves of that is one
        // more pair that can come apart.
        res.described_by = Some(wire.to_vec());
        self.described.insert(blob_id, res);
        Ok(())
    }

    /// Whether this context may describe a resource under `blob_id`.
    ///
    /// Zero is not an id: it is the wire's way of saying "no blob", so a `CREATE_BLOB` can never
    /// come back for it and the allocation would be one nothing can reach. Nor is an id this
    /// context is already holding: the C's list quietly keeps both and `vrend_get_blob_pipe`
    /// hands out whichever it finds first, which is a guest reading an allocation it believes it
    /// replaced. Both are the guest's error, and neither can be repaired here -- there is no
    /// second id to move one of them to.
    fn describable(&self, blob_id: BlobId) -> Result<(), Fault> {
        let why = if blob_id.0 == 0 {
            NotDescribed::ReservedId
        } else if self.described.contains_key(&blob_id) {
            NotDescribed::IdTaken
        } else {
            return Ok(());
        };
        Err(Fault::DescribedResource { cmd: Cmd::PipeResourceCreate, blob: blob_id, why })
    }

    /// Hand over the resource described under `blob_id`, and the command that described it.
    ///
    /// Taking, not lending: the claim gives the resource a handle and the resource table takes
    /// it over from here, so the id stops naming anything the moment it is answered. That is the
    /// C's `vrend_get_blob_pipe` zeroing `res->blob_id`, except that here there is no field left
    /// to go stale.
    pub fn claim_described(&mut self, blob_id: BlobId) -> Option<Resource> {
        self.described.remove(&blob_id)
    }

    /// Whether a fault has ended this context.
    pub fn poisoned(&self) -> bool {
        self.fault.is_some()
    }

    /// Refuse everything from here on, and say so under the marker every refusal shares.
    ///
    /// The prefix is load-bearing: vrend and venus each poison in their own words, and a harness
    /// grepping for one of those two spellings reads the other renderer's fatal as silence. One
    /// marker is the difference between an oracle and a needle that is half right.
    fn poison(&mut self, ctx: ContextId, f: Fault) -> Result<(), Fault> {
        // Every fault comes through here, so this is the one place a handle the restore lost is
        // told apart from one the guest never made.
        let f = match f {
            Fault::IllegalHandle { cmd, handle } => match self.sub().lost.get(&handle) {
                Some(lost) => Fault::LostAtRestore { cmd, handle, lost: Box::new(lost.clone()) },
                None => Fault::IllegalHandle { cmd, handle },
            },
            f => f,
        };
        eprintln!("{} vrend ctx {ctx}: {f}", crate::REFUSED);
        self.fault = Some(f.clone());
        Err(f)
    }

    fn run(&mut self, host: &mut Host<'_>, cmd: Command<'_>, wire: &[u32]) -> Result<(), Fault> {
        let kind = cmd.kind();
        match cmd {
            Command::Nop => Ok(()),
            Command::CreateObject { handle, object } => {
                self.create_object(host, handle, object, wire)
            }
            Command::BindObject { kind: ty, handle } => self.bind_object(host, ty, handle),
            Command::DestroyObject { handle, .. } => {
                self.destroy_object(host, handle);
                Ok(())
            }
            Command::SetViewportState { start_slot, viewports } => {
                self.set_viewports(start_slot, &viewports);
                Ok(())
            }
            Command::SetFramebufferState { zsurf, cbufs } => {
                self.set_framebuffer_state(host, zsurf, &cbufs)
            }
            Command::SetVertexBuffers(vbos) => self.set_vertex_buffers(host, vbos),
            Command::Clear { buffers, color, depth, stencil } => {
                self.clear(host, buffers, color, depth, stencil);
                Ok(())
            }
            Command::DrawVbo(draw) => self.draw_vbo(host, draw),
            Command::ResourceInlineWrite { transfer, data } => {
                self.inline_write(host, transfer, data)
            }
            Command::SetSamplerViews { stage, start_slot, views } => {
                self.set_sampler_views(host, stage, start_slot, &views)
            }
            Command::SetIndexBuffer(ib) => self.set_index_buffer(host, ib),
            Command::SetConstantBuffer { stage, data, .. } => {
                let sub = self.sub_mut();
                sub.consts[stage.index()] = data.to_vec();
                sub.const_dirty[stage.index()] = true;
                Ok(())
            }
            Command::SetStencilRef { front, back } => {
                let sub = self.sub_mut();
                if sub.stencil_refs != [front, back] {
                    sub.stencil_refs = [front, back];
                    sub.stencil_dirty = true;
                }
                Ok(())
            }
            Command::SetBlendColor(c) => {
                self.sub_mut().blend_color = c;
                host.gl.blend_color(c);
                Ok(())
            }
            Command::SetScissorState { start_slot, scissors } => {
                let sub = self.sub_mut();
                for (i, s) in scissors.iter().enumerate() {
                    let idx = start_slot as usize + i;
                    sub.scissors[idx] = *s;
                    sub.scissor_dirty.mark(idx as u32);
                }
                Ok(())
            }
            Command::Blit(b) => {
                let paused = self.pause_render_condition(host, !b.render_condition_enable);
                let ran = self.blit(host, &b);
                self.resume_render_condition(host, paused);
                ran
            }
            Command::ResourceCopyRegion {
                dst,
                dst_level,
                dst_x,
                dst_y,
                dst_z,
                src,
                src_level,
                src_region,
            } => self.copy_region(
                host,
                dst,
                dst_level,
                [dst_x, dst_y, dst_z],
                src,
                src_level,
                src_region,
            ),
            Command::BindSamplerStates { stage, start_slot, states } => {
                self.bind_sampler_states(stage, start_slot, &states);
                Ok(())
            }
            Command::BeginQuery(h) => self.begin_query(host, h),
            Command::EndQuery(h) => self.end_query(host, h),
            Command::GetQueryResult { query, wait } => self.get_query_result(host, query, wait),
            Command::SetPolygonStipple(rows) => {
                self.sub_mut().sysval.stipple = rows;
                Ok(())
            }
            Command::SetClipState(planes) => {
                self.sub_mut().sysval.clip_planes = planes;
                Ok(())
            }
            Command::SetSampleMask(mask) => {
                if host.has(Feature::sample_mask) {
                    host.gl.sample_mask_i(0, mask);
                }
                Ok(())
            }
            Command::SetStreamoutTargets { targets, .. } => {
                self.set_streamout_targets(host, &targets)
            }
            Command::SetRenderCondition { query, condition, mode } => {
                self.set_render_condition(host, query, condition, mode);
                Ok(())
            }
            Command::SetUniformBuffer { stage, index, offset, length, resource } => {
                self.set_uniform_buffer(host, stage, index, offset, length, resource)
            }
            Command::SetSubCtx(id) => {
                self.set_sub_ctx(host, id);
                Ok(())
            }
            Command::CreateSubCtx(id) => self.create_sub(host, id).map_err(|e| {
                eprintln!("[virglrs] vrend: sub-context {}: no GL context: {e}", id.0);
                Fault::Unimplemented { cmd: kind, what: "a GL context for the sub-context" }
            }),
            Command::DestroySubCtx(id) => {
                self.destroy_sub_ctx(host, id);
                Ok(())
            }
            Command::BindShader { handle, stage } => {
                self.bind_shader(host, handle, stage);
                Ok(())
            }
            Command::SetTessState(factors) => {
                // Desktop GL takes the defaults a missing control stage leaves; GLES has no such
                // state, and an injected control stage writes them as constants instead.
                if !host.features.api().is_gles() && host.has(Feature::tessellation) {
                    let outer = [factors[0], factors[1], factors[2], factors[3]];
                    host.gl.patch_parameter_fv(GL_PATCH_DEFAULT_OUTER_LEVEL, &outer);
                    host.gl.patch_parameter_fv(
                        GL_PATCH_DEFAULT_INNER_LEVEL,
                        &[factors[4], factors[5]],
                    );
                }
                let sub = self.sub_mut();
                if sub.tess_factors.map(f32::to_bits) != factors.map(f32::to_bits) {
                    sub.tess_factors = factors;
                    // An injected control stage writes them as constants.
                    sub.shader_dirty |= sub.injects_tcs();
                }
                Ok(())
            }
            Command::SetMinSamples(n) => {
                self.set_min_samples(host, n);
                Ok(())
            }
            Command::SetShaderBuffers { stage, start_slot, buffers } => {
                self.set_shader_buffers(host, stage, start_slot, &buffers)
            }
            Command::SetShaderImages { stage, start_slot, images } => {
                self.set_shader_images(host, stage, start_slot, &images)
            }
            Command::MemoryBarrier(flags) => {
                self.memory_barrier(host, flags);
                Ok(())
            }
            Command::LaunchGrid { block: _, grid, indirect, indirect_offset } => {
                // The block size is the shader's own: TGSI fixes it in the program's properties,
                // and GLSL in its layout, so the wire's copy is read by neither leg.
                self.launch_grid(host, grid, indirect, indirect_offset)
            }
            Command::SetFramebufferStateNoAttach { width, height, layers, samples } => {
                if host.has(Feature::fb_no_attach) {
                    let gl = host.gl;
                    gl.framebuffer_parameter_i(GL_FRAMEBUFFER_DEFAULT_WIDTH, width as GLint);
                    gl.framebuffer_parameter_i(GL_FRAMEBUFFER_DEFAULT_HEIGHT, height as GLint);
                    // GLES 3.1 has no default layer count; every desktop core version does.
                    if !matches!(host.features.api(), Api::Gles(v) if v <= 31) {
                        gl.framebuffer_parameter_i(GL_FRAMEBUFFER_DEFAULT_LAYERS, layers as GLint);
                    }
                    gl.framebuffer_parameter_i(GL_FRAMEBUFFER_DEFAULT_SAMPLES, samples as GLint);
                }
                Ok(())
            }
            Command::TextureBarrier(flags) => {
                // `vrend_texture_barrier`. Each barrier is emitted only where its feature is.
                if flags & PIPE_TEXTURE_BARRIER_FRAMEBUFFER != 0
                    && host.has(Feature::blend_equation_advanced)
                {
                    host.gl.blend_barrier();
                }
                Ok(())
            }
            Command::SetAtomicBuffers { start_slot, buffers } => {
                self.set_atomic_buffers(host, start_slot, &buffers)
            }
            Command::SetDebugFlags(_) => Ok(()),
            Command::GetQueryResultQbo { query, buffer, wait, result_type, offset, index } => {
                self.get_query_result_qbo(host, query, buffer, wait, result_type, offset, index)
            }
            Command::Transfer3d { transfer, offset, direction } => {
                self.transfer3d(host, transfer, offset, direction)
            }
            Command::EndTransfers(_) => Ok(()),
            Command::CopyTransfer3d {
                direction,
                transfer,
                staging,
                staging_offset,
                synchronized,
            } => self.copy_transfer3d(
                host,
                direction,
                transfer,
                staging,
                staging_offset,
                synchronized,
            ),
            Command::SetTweaks { .. } => Ok(()),
            Command::ClearTexture { resource, level, region, data } => {
                self.clear_texture(host, resource, level, region, data)
            }
            Command::PipeResourceSetType {
                resource,
                format,
                bind,
                width,
                height,
                ref planes,
                modifier,
                usage: _,
            } => self.set_resource_type(
                host, resource, format, bind, width, height, planes, modifier, wire,
            ),
            Command::PipeResourceCreate {
                target,
                format,
                bind,
                width,
                height,
                depth,
                array_size,
                last_level,
                nr_samples,
                flags,
                blob_id,
            } => self.describe_resource(
                host,
                blob_id,
                resource::Args {
                    target,
                    format,
                    bind: resource::Bind(bind),
                    width,
                    height,
                    depth,
                    array_size,
                    last_level,
                    nr_samples,
                    flags: resource::ResourceFlags(flags),
                },
                wire,
            ),
            Command::GetPipeResourceLayout { out, target } => {
                self.get_pipe_resource_layout(host, out, target)
            }
            Command::GetMemoryInfo(out) => self.get_memory_info(host, out),
            Command::SendStringMarker { .. } => Ok(()),
            Command::LinkShader(handles) => self.link_shader(host, handles),
            Command::CreateVideoCodec(codec) => self.create_video_codec(host, codec, wire),
            Command::DestroyVideoCodec(handle) => {
                self.video.destroy_codec(handle);
                Ok(())
            }
            Command::CreateVideoBuffer(target) => self.create_video_buffer(host, &target, wire),
            Command::DestroyVideoBuffer(handle) => {
                self.video.destroy_buffer(handle);
                Ok(())
            }
            Command::BeginFrame { codec, target } => {
                video_result(kind, self.video.begin_frame(codec, target))
            }
            Command::DecodeBitstream { codec, target, descriptor, buffer, buffer_size } => {
                let began = host.tally.mark();
                let ran =
                    self.decode_bitstream(host, codec, target, descriptor, buffer, buffer_size);
                host.tally.video(began, false);
                ran
            }
            Command::EndFrame { codec, target } => {
                self.make_current(host);
                let began = host.tally.mark();
                let importer = video::gpu_importer(host.winsys, host.features);
                let ended = self.video.end_frame(
                    host.gl,
                    host.features,
                    host.unsettled,
                    importer.as_ref(),
                    host.budget,
                    codec,
                    target,
                );
                host.tally.video(began, true);
                video_result(kind, ended)
            }
            // The C decodes none of its payload and does nothing with it, and reports success.
            // A guest sending one is asking for an entrypoint no capset advertises.
            Command::DecodeMacroblock(_) => Ok(()),
            // Never offered, so nothing this context made can serve it.
            Command::EncodeBitstream { codec, .. }
                if host.encoder.is_none() && !self.video.encodes(codec) =>
            {
                host.todo.note(kind.name());
                Err(Fault::Unimplemented { cmd: kind, what: "video encode" })
            }
            Command::EncodeBitstream { codec, source, destination, descriptor, feedback } => {
                self.encode_bitstream(host, codec, source, destination, descriptor, feedback)
            }
            Command::ClearSurface {
                render_condition_enable,
                buffers,
                surface,
                color,
                dst_x,
                dst_y,
                width,
                height,
            } => {
                let paused = self.pause_render_condition(host, !render_condition_enable);
                let ran = self.clear_surface(
                    host,
                    surface,
                    buffers as u32,
                    color,
                    [dst_x, dst_y, width, height],
                );
                self.resume_render_condition(host, paused);
                ran
            }
        }
    }
}

// ---- sub-contexts ----

impl Context {
    /// `vrend_renderer_set_sub_ctx`: an unknown id is ignored.
    fn set_sub_ctx(&mut self, host: &mut Host<'_>, id: SubContextId) {
        if id == self.subs.id() {
            return;
        }
        if self.subs.switch_to(id) {
            host.make_current(id, &self.sub().gl_ctx);
        }
    }

    /// `vrend_renderer_destroy_sub_ctx`: sub-context 0 is never destroyed.
    fn destroy_sub_ctx(&mut self, host: &mut Host<'_>, id: SubContextId) {
        if id.0 == 0 {
            return;
        }
        let Some(sub) = self.subs.remove(id) else {
            return;
        };
        host.make_current(id, &sub.gl_ctx);
        drop(sub.destroy(host.gl, host.current.program()));
        self.make_current(host);
    }
}

// ---- objects ----

impl Context {
    fn create_object(
        &mut self,
        host: &mut Host<'_>,
        handle: ObjectHandle,
        object: proto::Object<'_>,
        wire: &[u32],
    ) -> Result<(), Fault> {
        let cmd = Cmd::CreateObject;
        let obj = match object {
            proto::Object::Blend(s) => Object::Blend(s),
            proto::Object::Rasterizer(s) => Object::Rasterizer(s),
            proto::Object::Dsa(s) => Object::Dsa(s),
            proto::Object::Shader(s) => return self.create_shader(host, handle, s, wire),
            proto::Object::VertexElements(elements) => {
                Object::VertexElements(vertex_elements(host.features.api(), &elements)?)
            }
            proto::Object::SamplerView(v) => {
                Object::SamplerView(self.create_sampler_view(host, v)?)
            }
            proto::Object::SamplerState(s) => Object::SamplerState(create_sampler_state(host, s)?),
            proto::Object::Surface(s) => Object::Surface(self.create_surface(host, s)?),
            proto::Object::Query(q) => Object::Query(create_query(host, q)?),
            proto::Object::StreamoutTarget(t) => {
                host.resource(cmd, t.resource)?;
                Object::StreamoutTarget(t)
            }
        };
        self.insert_object(host, handle, obj, wire);
        Ok(())
    }

    /// Insert, replacing -- and releasing -- whatever the handle named before, as the C's hash
    /// table does.
    fn insert_object(
        &mut self,
        host: &mut Host<'_>,
        handle: ObjectHandle,
        obj: Object,
        wire: &[u32],
    ) {
        // The old object goes first, so that anything its going is retained at sorts before this
        // create: replayed the other way round, it would free the object this command made.
        self.destroy_object(host, handle);
        let at = Retained::new(self.seq.advance(), wire);
        self.sub_mut().objects.insert(handle, at, obj);
    }

    /// `vrend_renderer_object_destroy`: the type byte is ignored, a missing handle is nothing.
    fn destroy_object(&mut self, host: &mut Host<'_>, handle: ObjectHandle) {
        // A create the restore lost goes the way the object would have: the handle is the
        // guest's to make again, and a fault on it from here on is the guest's own.
        self.sub_mut().lost.remove(&handle);
        if let Some((created, old)) = self.sub_mut().objects.remove(&handle) {
            self.on_object_gone(host, handle, created, old);
        }
    }

    /// The per-type destroy callbacks: unbind what was bound, then release the GL side.
    fn on_object_gone(
        &mut self,
        host: &mut Host<'_>,
        handle: ObjectHandle,
        created: Retained,
        old: Object,
    ) {
        let gl = host.gl;
        match &old {
            Object::Dsa(_) => {
                if self.sub().dsa.is_some_and(|(h, _)| h == handle) {
                    self.bind_dsa(host, None);
                }
            }
            Object::VertexElements(_) => {
                let sub = self.sub_mut();
                if sub.ve == Some(handle) {
                    sub.ve = None;
                }
            }
            Object::SamplerView(_) => {
                // The C's slot holds a reference, so a view destroyed while bound keeps
                // sampling until the slot is rebound. A slot here names the view by handle,
                // and a handle the guest has freed is reused by its next create: left in
                // place, the slot would answer "already bound" to the new view and keep the
                // old texture on the unit. Every slot holding it is emptied and marked, so
                // the next draw rebinds the unit and reselects the key the view fed.
                let sub = self.sub_mut();
                let mut held = false;
                for units in &mut sub.units {
                    held |= units.evict_view(handle);
                }
                if held {
                    sub.shader_dirty = true;
                }
            }
            Object::SamplerState(_) => {
                // The C nulls every slot holding it and compacts the slots after each down.
                for units in &mut self.sub_mut().units {
                    units.forget_sampler(handle);
                }
            }
            // The framebuffer holds its own copy of every surface it attached, so a destroy
            // is invisible to it: it goes on taking pixels until the next
            // SET_FRAMEBUFFER_STATE, as the C's reference from the framebuffer makes it.
            Object::Surface(_) => {}
            Object::StreamoutTarget(_) => {
                let sub = self.sub_mut();
                let mut i = 0;
                while i < sub.streamouts.len() {
                    if sub.streamouts[i].targets.contains(&Some(handle)) {
                        let so = sub.streamouts.remove(i);
                        if sub.current_so == Some(i) {
                            sub.current_so = None;
                        } else if let Some(c) = sub.current_so
                            && c > i
                        {
                            sub.current_so = Some(c - 1);
                        }
                        if so.xfb == Xfb::Paused {
                            gl.bind_transform_feedback(Some(so.id));
                            gl.end_transform_feedback();
                        }
                        gl.delete_transform_feedback(so.id);
                    } else {
                        i += 1;
                    }
                }
                if let Some(c) = sub.current_so {
                    gl.bind_transform_feedback(Some(sub.streamouts[c].id));
                }
            }
            Object::Shader(shader) => {
                let stage = shader.stage.index();
                let bound = self.sub().shaders[stage].as_ref().is_some_and(|b| b.is(handle));
                // A position of its own, which a rebuild destroys the shader at.
                let destroyed_at = bound.then(|| self.seq.advance());
                let sub = self.sub_mut();
                for s in sub.long_shader.iter_mut() {
                    if *s == Some(handle) {
                        *s = None;
                    }
                }
                let Object::Shader(shader) = old else { unreachable!() };
                // The C holds a reference from the bound slot, so the shader outlives its
                // handle there: the slot takes it over.
                match (&mut sub.shaders[stage], destroyed_at) {
                    (Some(slot), Some(at)) => slot.orphan(shader, created, at),
                    _ => draw::release_shader(sub, gl, host.current.program(), shader),
                }
                return;
            }
            _ => {}
        }
        release(gl, old);
    }

    fn bind_object(
        &mut self,
        host: &mut Host<'_>,
        kind: ObjectType,
        handle: Option<ObjectHandle>,
    ) -> Result<(), Fault> {
        let cmd = Cmd::BindObject;
        match kind {
            ObjectType::Blend => {
                let Some(h) = handle else {
                    self.sub_mut().blend = None;
                    host.gl.disable(GL_BLEND);
                    return Ok(());
                };
                let Object::Blend(s) = self.sub().object(cmd, h, ObjectType::Blend)? else {
                    unreachable!()
                };
                let s = *s;
                let sub = self.sub_mut();
                sub.blend = Some(s);
                sub.shader_dirty = true;
                sub.blend_dirty = true;
                Ok(())
            }
            ObjectType::Dsa => {
                let state = match handle {
                    None => None,
                    Some(h) => {
                        let Object::Dsa(s) = self.sub().object(cmd, h, ObjectType::Dsa)? else {
                            unreachable!()
                        };
                        Some((h, *s))
                    }
                };
                self.bind_dsa(host, state);
                Ok(())
            }
            ObjectType::Rasterizer => {
                let Some(h) = handle else {
                    self.sub_mut().bind_rasterizer(None);
                    return Ok(());
                };
                let Object::Rasterizer(s) = self.sub().object(cmd, h, ObjectType::Rasterizer)?
                else {
                    unreachable!()
                };
                let s = *s;
                self.sub_mut().bind_rasterizer(Some(s));
                self.emit_rs(host);
                Ok(())
            }
            ObjectType::VertexElements => self.bind_vertex_elements(host, handle),
            _ => Err(Fault::OutOfRange { cmd, what: "object type" }),
        }
    }

    /// `vrend_object_bind_dsa_to_sub_context` and `vrend_hw_emit_dsa`.
    fn bind_dsa(&mut self, host: &mut Host<'_>, state: Option<(ObjectHandle, DepthStencilAlpha)>) {
        let gl = host.gl;
        let sub = self.sub_mut();
        if state.is_none() && sub.dsa.is_none() {
            return;
        }
        if sub.dsa.map(|(h, _)| h) != state.map(|(h, _)| h) {
            sub.stencil_dirty = true;
            sub.shader_dirty = true;
        }
        sub.dsa = state;
        let s = sub.dsa_state();
        if state.is_some() {
            sub.sysval.alpha_ref_val = s.alpha.ref_value;
        }
        if s.depth.enabled {
            if !sub.depth_test_enabled {
                gl.enable(GL_DEPTH_TEST);
                sub.depth_test_enabled = true;
            }
            gl.depth_func(GL_NEVER + s.depth.func.wire());
            gl.depth_mask(s.depth.writemask);
        } else if sub.depth_test_enabled {
            gl.disable(GL_DEPTH_TEST);
            sub.depth_test_enabled = false;
        }
        // Alpha test is the shader's on GLES.
    }

    /// `vrend_hw_emit_rs` on a core profile: what the C emits on every rasterizer bind. GLES
    /// lacks what the desktop arms set -- program point size, polygon modes, line and point
    /// offsets, the provoking vertex, smoothing, `GL_MULTISAMPLE` -- and leaves them to the shader
    /// or to nothing.
    fn emit_rs(&mut self, host: &mut Host<'_>) {
        let gl = host.gl;
        let features = host.features;
        let desktop = !features.api().is_gles();
        let sub = self.sub_mut();
        let s = sub.rs_state();
        if features.has(Feature::depth_clamp) {
            gl.set_enabled(GL_DEPTH_CLAMP_EXT, !s.depth_clip);
        }
        if desktop {
            gl.set_enabled(GL_PROGRAM_POINT_SIZE, s.point_size_per_vertex);
            if !s.point_size_per_vertex && s.point_size != 0.0 {
                gl.point_size(s.point_size);
            }
        } else if sub.sysval.point_size != s.point_size {
            sub.sysval.point_size = s.point_size;
        }
        gl.line_width(if s.line_width <= 0.0 { 1.0 } else { s.line_width });
        if s.rasterizer_discard != sub.hw_rs.rasterizer_discard {
            sub.hw_rs.rasterizer_discard = s.rasterizer_discard;
            gl.set_enabled(GL_RASTERIZER_DISCARD, s.rasterizer_discard);
        }
        // A core profile has one mode for both faces; differing ones are the C's warning only.
        if desktop && s.fill_front == s.fill_back {
            gl.polygon_mode(GL_FRONT_AND_BACK, fill_mode(s.fill_front));
        }
        gl.set_enabled(GL_POLYGON_OFFSET_FILL, s.offset_tri);
        if desktop {
            gl.set_enabled(GL_POLYGON_OFFSET_LINE, s.offset_line);
            gl.set_enabled(GL_POLYGON_OFFSET_POINT, s.offset_point);
        }
        sub.hw_rs.flatshade = s.flatshade;
        if s.clip_halfz != sub.hw_rs.clip_halfz && features.has(Feature::clip_control) {
            let rule = if s.clip_halfz { GL_ZERO_TO_ONE_EXT } else { GL_NEGATIVE_ONE_TO_ONE_EXT };
            gl.clip_control(GL_LOWER_LEFT_EXT, rule);
            sub.hw_rs.clip_halfz = s.clip_halfz;
        }
        if s.flatshade_first != sub.hw_rs.flatshade_first {
            sub.hw_rs.flatshade_first = s.flatshade_first;
            if desktop {
                gl.provoking_vertex(if s.flatshade_first {
                    GL_FIRST_VERTEX_CONVENTION
                } else {
                    GL_LAST_VERTEX_CONVENTION
                });
            }
        }
        if desktop && features.has(Feature::polygon_offset_clamp) {
            gl.polygon_offset_clamp(s.offset_scale, s.offset_units, s.offset_clamp);
        } else {
            gl.polygon_offset(s.offset_scale, s.offset_units);
        }
        if desktop && s.point_quad_rasterization {
            let origin = if s.sprite_coord_mode { GL_UPPER_LEFT } else { GL_LOWER_LEFT };
            gl.point_parameter_i(GL_POINT_SPRITE_COORD_ORIGIN, origin as GLint);
        }
        match s.cull_face {
            CullFace::None => gl.disable(GL_CULL_FACE),
            face => {
                gl.cull_face(match face {
                    CullFace::Front => GL_FRONT,
                    CullFace::Back => GL_BACK,
                    _ => GL_FRONT_AND_BACK,
                });
                gl.enable(GL_CULL_FACE);
            }
        }
        // The C toggles GL_CLIP_PLANE0+i here even on GLES, where the enum does not exist and
        // the call is an error that poisons the context. Clip planes are the shader's on GLES;
        // the toggle is dropped there, and the C's error with it. A core profile names the same
        // enums `GL_CLIP_DISTANCEi`, and takes them.
        if s.clip_plane_enable != sub.hw_rs.clip_plane_enable {
            sub.hw_rs.clip_plane_enable = s.clip_plane_enable;
            if desktop {
                for i in 0..8 {
                    gl.set_enabled(GL_CLIP_DISTANCE0 + i, s.clip_plane_enable & (1 << i) != 0);
                }
            }
            sub.sysval.clip_plane_enabled = if s.clip_plane_enable != 0 { 1.0 } else { 0.0 };
        }
        if desktop {
            gl.set_enabled(GL_LINE_SMOOTH, s.line_smooth);
            gl.set_enabled(GL_POLYGON_SMOOTH, s.poly_smooth);
        }
        if features.has(Feature::multisample) {
            if features.has(Feature::sample_mask) {
                gl.set_enabled(GL_SAMPLE_MASK, s.multisample);
            }
            // GLES has no GL_MULTISAMPLE.
            if desktop {
                gl.set_enabled(GL_MULTISAMPLE, s.multisample);
            }
            if features.has(Feature::sample_shading) {
                gl.set_enabled(GL_SAMPLE_SHADING, s.force_persample_interp);
            }
        }
        gl.set_enabled(GL_SCISSOR_TEST, s.scissor);
        sub.hw_rs.scissor = s.scissor;
    }

    /// `vrend_bind_vertex_elements_state`: the first bind lays the elements out in a VAO.
    fn bind_vertex_elements(
        &mut self,
        host: &mut Host<'_>,
        handle: Option<ObjectHandle>,
    ) -> Result<(), Fault> {
        let cmd = Cmd::BindObject;
        let Some(h) = handle else {
            self.sub_mut().ve = None;
            return Ok(());
        };
        let gl = host.gl;
        let max_attribs = host.limits.max_vertex_attributes;
        let sub = self.sub_mut();
        let Some(Object::VertexElements(v)) = sub.objects.get_mut(&h) else {
            return Err(Fault::IllegalHandle { cmd, handle: h });
        };
        if sub.ve != Some(h) {
            sub.vbo_dirty = true;
        }
        sub.ve = Some(h);
        if v.elements.len() as u32 > max_attribs {
            return Err(Fault::OutOfRange { cmd, what: "vertex attribute count" });
        }
        if v.vao.is_none() {
            let vao = gl.gen_vertex_array();
            gl.bind_vertex_array(Some(vao));
            for (i, e) in v.elements.iter().enumerate() {
                e.configure(gl, i as GLuint);
            }
            v.vao = Some(vao);
        }
        Ok(())
    }

    /// `vrend_bind_shader`: a handle that is not a shader of the stage is ignored, as the C
    /// ignores it. A shader the slot owned is released with the bind that replaces it.
    fn bind_shader(
        &mut self,
        host: &mut Host<'_>,
        handle: Option<ObjectHandle>,
        stage: ShaderStage,
    ) {
        let handle = match handle {
            None => None,
            Some(h) => match self.sub().objects.get(&h) {
                Some(Object::Shader(s)) if s.stage == stage => Some(h),
                _ => return,
            },
        };
        // Only a bind that binds takes a position: the slot is what a rebuild binds from.
        let at = self.seq.advance();
        let sub = self.sub_mut();
        let same = match (handle, &sub.shaders[stage.index()]) {
            (None, None) => true,
            (Some(a), Some(b)) => b.is(a),
            _ => false,
        };
        if !same {
            sub.shader_dirty = true;
        }
        let bound = handle.map(|handle| Bound::Object { handle, at });
        if let Some(Bound::Owned(o)) = std::mem::replace(&mut sub.shaders[stage.index()], bound) {
            draw::release_shader(sub, host.gl, host.current.program(), o.shader);
        }
    }

    /// `vrend_create_shader`: the long-shader protocol, and the parse once the text is whole.
    fn create_shader(
        &mut self,
        host: &mut Host<'_>,
        handle: ObjectHandle,
        s: ShaderCreate<'_>,
        wire: &[u32],
    ) -> Result<(), Fault> {
        let cmd = Cmd::CreateObject;
        let missing = match s.stage {
            ShaderStage::Geometry => !host.has(Feature::geometry_shader),
            ShaderStage::TessCtrl | ShaderStage::TessEval => !host.has(Feature::tessellation),
            ShaderStage::Compute => !host.has(Feature::compute_shader),
            _ => false,
        };
        if missing {
            return Err(Fault::Shader { cmd, what: "the stage's feature is absent" });
        }
        let bytes: Vec<u8> = s.text.iter().flat_map(|w| w.to_le_bytes()).collect();
        let in_progress = self.sub().long_shader[s.stage.index()];
        match s.chunk {
            ShaderChunk::New { total_bytes } => {
                if in_progress.is_some() {
                    return Err(Fault::Shader {
                        cmd,
                        what: "a new shader while one is in progress",
                    });
                }
                let total = (total_bytes as usize).div_ceil(4) * 4;
                if total < bytes.len() {
                    return Err(Fault::Shader { cmd, what: "more text than the declared length" });
                }
                let whole = total == bytes.len();
                let text = if whole {
                    ShaderText::Whole(read_shader(&bytes, s.num_tokens)?)
                } else {
                    self.sub_mut().long_shader[s.stage.index()] = Some(handle);
                    ShaderText::Arriving { text: bytes, total }
                };
                let shader = Shader { stage: s.stage, kind: s.kind, text };
                self.insert_object(host, handle, Object::Shader(shader), wire);
                if whole {
                    self.select_new(host, handle)?;
                }
            }
            ShaderChunk::Continuation { offset } => {
                if in_progress != Some(handle) {
                    self.destroy_object(host, handle);
                    return Err(Fault::Shader { cmd, what: "a continuation of no shader" });
                }
                // Retained before the chunk is checked: every way this command can fail from here
                // destroys the object, which takes the record with it, so there is no path that
                // leaves a chunk retained for a shader that is gone.
                self.sub_mut().objects.extend(&handle, wire);
                let sub = self.sub_mut();
                let Some(Object::Shader(shader)) = sub.objects.get_mut(&handle) else {
                    return Err(Fault::IllegalHandle { cmd, handle });
                };
                let ShaderText::Arriving { text, total } = &mut shader.text else {
                    return Err(Fault::Shader { cmd, what: "a continuation of a whole shader" });
                };
                let fits = offset as usize == text.len() && *total - text.len() >= bytes.len();
                if !fits {
                    sub.long_shader[s.stage.index()] = None;
                    self.destroy_object(host, handle);
                    return Err(Fault::Shader { cmd, what: "a continuation out of sequence" });
                }
                text.extend_from_slice(&bytes);
                if text.len() == *total {
                    // The C measures the whole against the completing command's token count.
                    let parsed = read_shader(text, s.num_tokens);
                    sub.long_shader[s.stage.index()] = None;
                    match parsed {
                        Ok(program) => shader.text = ShaderText::Whole(program),
                        Err(e) => {
                            self.destroy_object(host, handle);
                            return Err(e);
                        }
                    }
                    self.select_new(host, handle)?;
                }
            }
        }
        Ok(())
    }

    /// `vrend_finish_shader`'s selection: the first translation, under whatever is bound when
    /// the text completes. A program the translator refuses is destroyed with its handle, as
    /// the C destroys it.
    fn select_new(&mut self, host: &mut Host<'_>, handle: ObjectHandle) -> Result<(), Fault> {
        // `vrend_finish_shader`: what the selector says of its separability until its first
        // translation says it instead.
        let cfg = host.shader_cfg;
        if cfg.serves_separable()
            && let Some(Object::Shader(shader)) = self.sub_mut().objects.get_mut(&handle)
            && shader.stage != ShaderStage::Compute
            && let ShaderText::Whole(program) = &mut shader.text
        {
            program.translated.info.separable_program =
                shader::query_separable_program(&program.tgsi.shader, cfg);
        }
        if let Err(e) = self.select_object(host, Cmd::CreateObject, handle) {
            self.destroy_object(host, handle);
            return Err(e);
        }
        Ok(())
    }

    /// `vrend_create_sampler_view`, and the texture view it makes when the host has them.
    fn create_sampler_view(&mut self, host: &mut Host<'_>, v: SamplerView) -> Result<View, Fault> {
        let cmd = Cmd::CreateObject;
        let gl = host.gl;
        // `LIMINA_GL_TRACE`: see `mint_sampler`.
        let gl_trace = host.traces.gl;
        let scratch = host.scratch_unit();
        let features = host.features;
        let formats = host.formats;
        let res = host.resource(cmd, v.resource)?;
        let (is_buffer, tex_target) = match &res.storage {
            Storage::Buffer { .. } => (true, GL_TEXTURE_BUFFER),
            Storage::Texture(t) => (false, t.target),
            Storage::Guest | Storage::Host(_) => {
                return Err(Fault::IllegalResource { cmd, handle: v.resource });
            }
        };
        // A buffer view needs no entry: binding it samples an A/L/I format the host has no
        // texture for as its R/RG twin (`arb_format`), and the shader key carries the swizzle.
        let entry = formats.get(v.format);
        if entry.is_none() && !is_buffer {
            return Err(Fault::IllegalFormat { cmd, format: v.format });
        }
        // The view's format decides whether a rectangle view is one: `vrend_create_sampler_view`
        // asks it, not the resource's.
        let rect_ok = host.formats.get(v.format).is_some_and(|e| e.can_target_rectangle);
        // A buffer is sampled as the texture buffer it is, whatever target the view names; a
        // texture viewed as a buffer is a view of something it is not.
        let target = if is_buffer {
            tex_target
        } else {
            resource::gl_target(host.features.api(), v.target, res.args.nr_samples, rect_ok)
                .ok_or(Fault::IllegalResource { cmd, handle: v.resource })?
        };
        let elements = if is_buffer {
            // A buffer view is an element range, first to last inclusive. A texture buffer
            // larger than the host's texel limit is legal GL and is sampled as that many
            // texels, so a range past the limit is shortened to it, as the C does.
            let (first, last) = (v.first_element_or_layers, v.last_element_or_levels);
            Some(
                Elements::clamped(first, last, host.limits.max_texture_buffer_size)
                    .ok_or(Fault::OutOfRange { cmd, what: "buffer view range" })?,
            )
        } else {
            None
        };
        let (first_layer, last_layer, first_level, last_level) = (
            v.first_element_or_layers & 0xffff,
            (v.first_element_or_layers >> 16) & 0xffff,
            v.last_element_or_levels & 0xff,
            (v.last_element_or_levels >> 8) & 0xff,
        );
        let span = match elements {
            Some(e) => Span::Elements(e),
            None => Span::Levels { first: first_level, last: last_level },
        };
        let desc = v.format.describe();
        let mut swizzle = v.swizzle;
        if !desc.is_some_and(|d| d.has_alpha() || d.is_depth_or_stencil()) {
            for s in swizzle.iter_mut() {
                if *s == Swizzle::W {
                    *s = Swizzle::One;
                }
            }
        }
        if let Some(table) = entry.and_then(|e| e.gl.swizzle) {
            for s in swizzle.iter_mut() {
                if (*s as u32) <= Swizzle::W as u32 {
                    *s = table[*s as usize];
                }
            }
        }
        let gl_swizzle = swizzle.map(|s| to_gl_swizzle(s) as GLint);
        let mut key = None;
        if !is_buffer {
            let res_format = res.args.format;
            // A plane index, not a layer range: see `mint_sampler`, which reads it the same way.
            let indexed = (last_layer < first_layer).then_some(first_layer);
            let request = res.planes().map_or(resource::PlaneRequest::Ordinary, |p| {
                p.request(res_format, v.format, indexed)
            });
            if matches!(request, resource::PlaneRequest::Composite) {
                // The guest is sampling the planar format itself, which lands on the base
                // texture -- and on a plane-backed target nothing on the decode path fills
                // that, because delivery puts pixels in the surface planes. So from here on
                // this target's planes are converted into it. The pass itself runs at the
                // end of this command, with the rest of what the batch has left owing.
                let planes = res.planes().expect("a plane request comes from the planes");
                let owed = planes.sampled();
                if let Some(texture) = res.texture()
                    && !self.owed.iter().any(|t| t.name == texture.name)
                {
                    self.owed.push(texture.clone());
                }
                if owed {
                    eprintln!(
                        "[virglrs] vrend: a {}x{} {} target is sampled whole; its planes \
                         will be converted into the base texture",
                        res.args.width,
                        res.args.height,
                        res_format.name()
                    );
                }
            }
            let k = SamplerKey {
                target,
                format: v.format,
                first_level,
                last_level,
                first_layer,
                last_layer,
                swizzle: gl_swizzle,
            };
            // Minted now rather than at the first bind, so a driver that refuses the object is a
            // fault on the command that asked for it.
            let texture = res.texture().expect("a view of a texture is a view of its storage");
            texture
                .sampler(k, || {
                    mint_sampler(gl, features, formats, res, v.resource, k, scratch, gl_trace)
                })
                .map_err(|why| match why {
                    Unviewable::Range => {
                        Fault::OutOfRange { cmd, what: "sampler view layers or levels" }
                    }
                    Unviewable::Format(format) => Fault::IllegalFormat { cmd, format },
                })?;
            key = Some(k);
        }
        // Catch-all: an error the minting did not claim came from one of the other calls on this
        // path, and the description is what says which resource provoked it.
        if gl_trace {
            let e = gl.drain_errors();
            if e != GL_NO_ERROR {
                let res = host.resource(cmd, v.resource)?;
                eprintln!(
                    "[virglrs] vrend: sampler view: GL error {e:#x} left elsewhere on resource \
                     {:?} ({}x{} {} as {}, bind {:#x}, target {target:#x}, buffer {is_buffer})",
                    v.resource,
                    res.args.width,
                    res.args.height,
                    res.args.format.name(),
                    v.format.name(),
                    res.args.bind.0,
                );
            }
        }
        Ok(View {
            resource: v.resource,
            format: v.format,
            target,
            // A rectangle in a format that cannot be one is served by a 2D texture -- every
            // rectangle on GLES, where `vrend_formats.c` never probes for it.
            emulated_rect: !is_buffer && v.target == TextureTarget::Rect && target == GL_TEXTURE_2D,
            skip_srgb_decode: v.format != res.args.format
                && res.args.format.describe().is_some_and(|d| d.is_srgb())
                && !desc.is_some_and(|d| d.is_srgb()),
            key,
            span,
            gl_swizzle,
        })
    }

    /// `vrend_create_surface`, and the texture view it makes when the host has them.
    fn create_surface(&mut self, host: &mut Host<'_>, s: proto::Surface) -> Result<Surface, Fault> {
        let cmd = Cmd::CreateObject;
        let gl = host.gl;
        let scratch = host.scratch_unit();
        let res = host.resource(cmd, s.resource)?;
        let (level, first_layer, last_layer) = match res.storage {
            Storage::Buffer { .. } => (0, s.first_element_or_level, s.last_element_or_layers),
            _ => (
                s.first_element_or_level,
                s.last_element_or_layers & 0xffff,
                (s.last_element_or_layers >> 16) & 0xffff,
            ),
        };
        let mut view = None;
        let plane = res.planes().and_then(|p| p.target(res.args.format, s.format));
        if let (Some(planes), Some(_)) = (res.planes(), plane) {
            // Minted now, as the views below are. Not a view: the planes are storage of their own
            // beside the resource's texture, and a driver refuses a view of one format of the other.
            gl.active_texture(scratch);
            planes.textures(gl);
        } else if let Storage::Texture(t) = &res.storage
            && let Some(src) = t.immutable
            && host.features.has(Feature::texture_view)
        {
            let max_layer = res.depth_at(level).saturating_sub(1);
            let mut needs_view =
                first_layer != last_layer && (first_layer != 0 || last_layer != max_layer);
            if !needs_view && s.format != res.args.format {
                needs_view = true;
            }
            // A resource that cannot be viewed is rendered to as itself, with the conversion the
            // view would have done moved into the writes (`set_framebuffer_state`, the clears).
            if needs_view && res.supports_view() {
                let internalformat = host
                    .formats
                    .get(s.format)
                    .ok_or(Fault::IllegalFormat { cmd, format: s.format })?
                    .gl
                    .internalformat;
                let (mut fl, mut ll) = (first_layer, last_layer);
                if t.target == GL_TEXTURE_CUBE_MAP && fl == ll {
                    fl = 0;
                    ll = 5;
                }
                let layers = ll as i64 - fl as i64 + 1;
                if layers <= 0 {
                    return Err(Fault::OutOfRange { cmd, what: "surface layers" });
                }
                let key = ViewKey { format: s.format, first_layer: fl, layers: layers as u32 };
                // Minted now rather than at the first attach, so a driver that refuses the view
                // is a fault on the command that asked for it.
                t.view(gl, src, key, internalformat, res.args.last_level + 1);
                view = Some(key);
            }
        }
        Ok(Surface {
            resource: s.resource,
            format: s.format,
            level,
            first_layer,
            last_layer,
            nr_samples: s.samples,
            view,
            plane,
        })
    }
}

/// `vrend_shader_assign_tgsi` up to the translation: a complete text -- which ends in a NUL
/// somewhere in its last dword, as the C requires -- parsed and scanned.
fn read_shader(text: &[u8], num_tokens: u32) -> Result<Program, Fault> {
    let cmd = Cmd::CreateObject;
    if text.len() < 4 || !text[text.len() - 4..].contains(&0) {
        return Err(Fault::Shader { cmd, what: "text without a terminator" });
    }
    let shader =
        tgsi::Program::parse(text, num_tokens).map_err(|error| Fault::Tgsi { cmd, error })?;
    let tgsi = tgsi::Program::scan(shader).map_err(|error| Fault::Tgsi { cmd, error })?;
    Ok(Program { tgsi, translated: select::Translated::default() })
}

/// The swizzle that changes nothing, and so has nothing to clash over.
const IDENTITY_SWIZZLE: [GLint; 4] =
    [GL_RED as GLint, GL_GREEN as GLint, GL_BLUE as GLint, GL_ALPHA as GLint];

/// `translate_fill`.
fn fill_mode(mode: FillMode) -> GLenum {
    match mode {
        FillMode::Fill => GL_FILL,
        FillMode::Line => GL_LINE,
        FillMode::Point => GL_POINT,
    }
}

fn to_gl_swizzle(s: Swizzle) -> GLenum {
    match s {
        Swizzle::X => GL_RED,
        Swizzle::Y => GL_GREEN,
        Swizzle::Z => GL_BLUE,
        Swizzle::W => GL_ALPHA,
        Swizzle::Zero => GL_ZERO,
        Swizzle::One => GL_ONE,
    }
}

/// What is known about a sampler view and its texture when deciding how the view gets a GL
/// texture object of its own.
#[derive(Clone, Copy, Debug)]
struct ViewNeed {
    /// The view reads the texture as something it is not: another target, another format, or a
    /// slice of its levels or layers. Only a real texture view can do that.
    reinterprets: bool,
    /// The view carries state GL keeps on the *texture* object rather than on the view -- a
    /// swizzle, a mip range, a depth-stencil read mode -- so it must not share one.
    private: bool,
    /// A `glTextureView` of this texture would mean what it says. See `Resource::supports_view`.
    supports_view: bool,
    /// The texture's storage is an EGL image, so the same image can be imported a second time.
    has_image: bool,
    /// `glTextureView` can be called at all: the texture's immutability witness, when the host
    /// has the entry.
    can_view: Option<Immutable>,
}

/// How a sampler view gets its own object, or whether it needs one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Route {
    /// Share the resource's texture. The view asks for nothing another view could overwrite, or
    /// there is no way to give it an object and the shared one is better than none.
    Shared,
    /// `glTextureView` of the witnessed texture. The general route, and the only one that can
    /// reinterpret.
    View(Immutable),
    /// Import the texture's EGL image a second time, into a fresh name.
    Reimport,
}

/// Choose the route.
///
/// The two needs are met differently, and separating them is the whole point. `reinterprets` can
/// only ever be served by a view. `private` wants an object nobody else writes to, and any object
/// will do -- which matters because there is a texture no view can be taken of at all.
///
/// A view can only be taken of ordinary GL storage. Two textures are not that, and both must be
/// kept away from `glTextureView`, because a refused `CREATE_OBJECT` poisons the context and every
/// later submission on it fails -- a desktop that cannot be repainted for the rest of the boot,
/// paid for one sampler view.
///
/// The first is any texture whose storage is an imported EGL image. `glTextureView` over one is
/// `GL_INVALID_OPERATION` however the image was imported and whatever the texture reports about
/// itself. Measured on KosmicKrisp 2026-09-08, `EXT_EGL_image_storage` in use and
/// `GL_TEXTURE_IMMUTABLE_FORMAT` read back from the driver as true: four 1280x720
/// `R8G8B8X8_UNORM` swapchain images, viewed at their own format, own target and full range, all
/// four refused; the 658 views of ordinary textures in the same session all succeeded. Neither
/// immutability nor the format is what decides it -- the storage is.
///
/// The second is an IOSurface-backed BGR* one, which is a special case of the first and named
/// separately by `Resource::supports_view` because the conversion helpers beside it need the
/// distinction.
///
/// Importing the same EGL image into a second texture name gives an equally private object with
/// no view class to satisfy, aliasing the same storage rather than copying it. It needs no
/// red/blue compensation: the swap is an artifact of the view, not of the storage, so a second
/// import reads the same channels as the first. Measured on KosmicKrisp 2026-09-07, the swizzled
/// path live -- a Vulkan client's triangle drew red at the apex and blue at the bottom left,
/// which is what its vertices say and what an exchange of those two channels would have made
/// unmistakable.
///
/// What a second import cannot do is reinterpret: it hands back the whole surface in its own
/// format. So a view that reinterprets storage no view can be taken of is served unreinterpreted,
/// on the same terms as a host with no `glTextureView` at all. A wrong sample costs one draw and
/// a refused view costs the context its life.
///
/// The C reaches the private object by a shorter road: its `needs_view` has no swizzle term at
/// all, so it never asks for the view and lives with the shared texture. That leaves
/// `vl_compositor` reading one texture through three broadcast swizzles and seeing whichever was
/// bound last -- a structurally perfect picture in one colour. This keeps the private object and
/// drops only the view.
fn view_route(n: ViewNeed) -> Route {
    if !n.reinterprets && !n.private {
        return Route::Shared;
    }
    if n.has_image || !n.supports_view {
        // The private object is still available, as a second import. The reinterpretation is not
        // available at all, and goes unserved rather than refused.
        return if n.private && n.has_image { Route::Reimport } else { Route::Shared };
    }
    match n.can_view {
        Some(src) => Route::View(src),
        None => Route::Shared,
    }
}

/// The object a sampler view with `key` samples `res` through, which is its texture's storage:
/// `Ok(None)` for the texture itself. Run once per key and texture, by [`resource::Texture::sampler`].
///
/// Minting binds the new object to make it, so it is done on `scratch`, the unit nothing samples
/// through ([`Host::scratch_unit`]), which is left active: a draw mints while it binds its units,
/// and minting on the unit it bound last would leave that unit sampling nothing.
///
/// `trace` is `LIMINA_GL_TRACE`, and names which call in here left a GL error, which the fault
/// cannot: the check that poisons runs once the whole command is done, so it knows the command and
/// not the call. NOTE that draining here CONSUMES the error, so a traced run does not poison on it
/// -- the trace is for finding the call, never for deciding whether there was one.
#[allow(clippy::too_many_arguments)]
fn mint_sampler(
    gl: &Gl,
    features: &Features,
    formats: &Table,
    res: &Resource,
    handle: ResourceHandle,
    key: SamplerKey,
    scratch: TextureUnit,
    trace: bool,
) -> Result<Option<TextureName>, Unviewable> {
    gl.active_texture(scratch);
    let probe = |what: &str| {
        if trace {
            let e = gl.drain_errors();
            if e != GL_NO_ERROR {
                eprintln!("[virglrs] vrend: sampler view: {what} left GL error {e:#x}");
            }
        }
    };
    let Storage::Texture(t) = &res.storage else {
        unreachable!("a sampler key is only asked of a texture");
    };
    let (target, tex_target, immutable) = (key.target, t.target, t.immutable);
    let desc = key.format.describe();
    let mut gl_swizzle = key.swizzle;
    let res_format = res.args.format;
    let supports_view = res.supports_view();
    let res_is_ds = res_format.describe().is_some_and(|d| d.is_depth_or_stencil());
    // Two separate needs, and only one of them is a need for a *view*.
    //
    // `reinterprets` is the view reading the texture as something it is not: another target,
    // another format, a slice of its levels or layers. Nothing but a real texture view does that.
    //
    // `private` is the view needing only an object of its own. Swizzle, mip range and
    // depth-stencil mode belong to the view, but GL keeps them on the texture object, so a view
    // sharing its texture writes its answer onto an object every other view of that texture
    // reads, and the last writer wins. mesa's `vl_compositor` is the case that matters: it
    // addresses the three colour planes of a packed surface as three sampler views over one
    // texture, swizzled `RRR1`, `GGG1` and `BBB1`, and every sampler then read whichever channel
    // was bound last -- a structurally perfect picture in one colour. Any private object settles
    // that; it does not have to be a view.
    //
    // Keeping them apart is what lets the second be served where the first cannot be.
    let mut reinterprets = target != tex_target;
    let view_format = if res_is_ds { res_format } else { key.format };
    if !res_is_ds && key.format != res_format {
        reinterprets = true;
    }
    let private = gl_swizzle != IDENTITY_SWIZZLE;
    let (mut first_layer, mut last_layer) = (key.first_layer, key.last_layer);
    let (first_level, last_level) = (key.first_level, key.last_level);
    // A plane index, not a layer range. Sampling plane N of a planar surface, the guest writes the
    // index into the same dword the layer range is packed in (`virgl_encode_sampler_view`), so it
    // arrives as first_layer = N, last_layer = 0. A genuine range never has last_layer below
    // first_layer, which is what makes this unambiguous rather than a guess.
    let indexed = (last_layer < first_layer).then_some(first_layer);
    let request = res
        .planes()
        .map_or(resource::PlaneRequest::Ordinary, |p| p.request(res_format, key.format, indexed));
    if let resource::PlaneRequest::Plane(index) = request {
        // Ahead of the texture-view branch, not below it: the index that names a plane is exactly
        // what would set `needs_view`, and `glTextureView` would then be asked for a zero-layer
        // view and refuse -- which puts the whole context in error for its lifetime. One chroma
        // plane is enough to take a browser down.
        let planes = res.planes().expect("a plane request comes from the planes");
        let image = planes.image(index).expect("the request named a plane it has");
        let name = gl.gen_texture();
        gl.bind_texture(target, Some(name));
        gl.egl_image_target_texture_2d(target, image);
        probe("egl_image_target_texture_2d");
        // The plane is a one- or two-component texture and the guest's view says which of its
        // channels land where. Dropping the swizzle would silently zero whatever the shader reads
        // past the components the plane has.
        for (i, sw) in gl_swizzle.iter().enumerate() {
            gl.tex_parameter_i(target, GL_TEXTURE_SWIZZLE_R + i as GLenum, *sw);
        }
        gl.bind_texture(target, None);
        return Ok(Some(name));
    }
    // An index with no plane behind it is spent rather than refused: the C does the same, and a
    // refused view costs the guest its context for the rest of its life, which is far past what a
    // bad index is worth.
    if last_layer < first_layer {
        first_layer = 0;
        last_layer = 0;
    }
    if first_layer > 0 || first_level > 0 {
        reinterprets = true;
    }
    let image = t.minted();
    let name = match view_route(ViewNeed {
        reinterprets,
        private,
        supports_view,
        has_image: image.is_some(),
        can_view: immutable.filter(|_| features.has(Feature::texture_view)),
    }) {
        Route::Shared => return Ok(None),
        Route::Reimport => {
            let image = image.expect("a reimport is only routed to for a texture with an image");
            let name = gl.gen_texture();
            gl.bind_texture(target, Some(name));
            gl.egl_image_target_texture_2d(target, image);
            probe("egl_image_target_texture_2d for a private sampler view");
            name
        }
        Route::View(src) => {
            let levels = last_level.wrapping_sub(first_level).wrapping_add(1);
            let layers = last_layer as i64 - first_layer as i64 + 1;
            // The guest chose these. `glTextureView` refuses a range past the texture's own and
            // leaves the context in GL error for the rest of its life, so a range that overruns is
            // rejected here rather than handed to the driver. Levels are exact for every target.
            // Layers are only checked where the texture's own count says what they mean -- a
            // genuine array -- because a cube's faces and a 3D texture's slices are counted
            // elsewhere, and refusing a view the guest was entitled to costs it its context just
            // as dearly as a driver error would.
            let has_levels = res.args.last_level + 1;
            let array = i64::from(res.args.array_size);
            if levels == 0
                || layers <= 0
                || first_level + levels > has_levels
                || (array > 1 && i64::from(first_layer) + layers > array)
            {
                return Err(Unviewable::Range);
            }
            let ifmt =
                formats.get(view_format).ok_or(Unviewable::Format(view_format))?.gl.internalformat;
            let name = gl.gen_texture();
            // A view of an IOSurface-backed BGR* texture reads its red and blue swapped
            // (`Resource::supports_view`); the sampler's swizzle is ours to set, so the swap is
            // undone there. A BGR*-to-RGB* swap the guest asked for is left alone.
            //
            // Substituting the two sources, not exchanging two destinations: the texels are what
            // moved, so every channel that asks for red must be given blue and the reverse,
            // however many of them there are. The two agree whenever the guest's swizzle is a
            // permutation, and part ways on the swizzles that broadcast one channel -- `RRR1` has
            // to become `BBB1`, while exchanging slots 0 and 2 leaves it reading red.
            if !supports_view && resource::is_bgra(key.format) {
                undo_bgra_swap(&mut gl_swizzle);
            }
            gl.texture_view(
                name,
                target,
                src,
                ifmt,
                first_level,
                levels,
                first_layer,
                layers as GLuint,
            );
            if trace {
                eprintln!(
                    "[virglrs] vrend: sampler view: texture_view of resource {handle:?} ({}x{} {}, \
                     immutable {}, surface {}, supports_view {supports_view}) as {} target \
                     {target:#x} internalformat {ifmt:#x} levels {first_level}+{levels} layers \
                     {first_layer}+{layers}",
                    res.args.width,
                    res.args.height,
                    res.args.format.name(),
                    immutable.is_some(),
                    res.surface().is_some(),
                    view_format.name(),
                );
            }
            probe("texture_view");
            gl.bind_texture(target, Some(name));
            name
        }
    };
    // The per-view state, on whichever private object was minted. This is the state that made the
    // object worth minting, so it is set the same way by both routes.
    if desc.is_some_and(|d| d.is_depth_or_stencil()) && features.has(Feature::stencil_texturing) {
        let mode =
            if desc.is_some_and(|d| d.has_depth()) { GL_DEPTH_COMPONENT } else { GL_STENCIL_INDEX };
        gl.tex_parameter_i(target, GL_DEPTH_STENCIL_TEXTURE_MODE, mode as GLint);
    }
    for (i, s) in gl_swizzle.iter().enumerate() {
        gl.tex_parameter_i(target, GL_TEXTURE_SWIZZLE_R + i as GLenum, *s);
    }
    if desc.is_some_and(|d| d.is_srgb()) && features.has(Feature::texture_srgb_decode) {
        gl.tex_parameter_i(target, GL_TEXTURE_SRGB_DECODE_EXT, GL_DECODE_EXT as GLint);
    }
    gl.bind_texture(target, None);
    Ok(Some(name))
}

/// Undo the red/blue exchange an IOSurface-backed BGR* texture reads with.
///
/// The texels moved, so the fix substitutes the two *sources*: a channel asking for red is
/// given blue and the reverse, however many channels ask. Exchanging the red and blue
/// destinations instead agrees with this on any permutation and disagrees on the swizzles that
/// broadcast one channel, which are the ones a planar sampler is built from.
fn undo_bgra_swap(swizzle: &mut [GLint; 4]) {
    for s in swizzle {
        *s = match *s as GLenum {
            GL_RED => GL_BLUE as GLint,
            GL_BLUE => GL_RED as GLint,
            _ => *s,
        };
    }
}

/// `vrend_create_vertex_elements_state`: the GL type of each element from its format.
fn vertex_elements(api: Api, elements: &[VertexElement]) -> Result<VertexElements, Fault> {
    let mut out = Vec::with_capacity(elements.len());
    let mut zyxw_bitmask = 0;
    for (i, e) in elements.iter().enumerate() {
        let desc = e.src_format.describe().ok_or(Fault::IllegalVertexFormat(e.src_format))?;
        let c0 = desc.channels[0];
        let by_channel = match (c0.ty, c0.bits) {
            (super::formats::ChannelType::Float, 16) => Some(GL_HALF_FLOAT),
            (super::formats::ChannelType::Float, 32) => Some(GL_FLOAT),
            (super::formats::ChannelType::Float, 64) => Some(GL_DOUBLE),
            (super::formats::ChannelType::Unsigned, 8) => Some(GL_UNSIGNED_BYTE),
            (super::formats::ChannelType::Unsigned, 16) => Some(GL_UNSIGNED_SHORT),
            (super::formats::ChannelType::Unsigned, 32) => Some(GL_UNSIGNED_INT),
            (super::formats::ChannelType::Signed, 8) => Some(GL_BYTE),
            (super::formats::ChannelType::Signed, 16) => Some(GL_SHORT),
            (super::formats::ChannelType::Signed, 32) => Some(GL_INT),
            _ => None,
        };
        let by_name = match desc.name {
            "R10G10B10A2_SSCALED" | "R10G10B10A2_SNORM" | "B10G10R10A2_SNORM" => {
                Some(GL_INT_2_10_10_10_REV)
            }
            "R10G10B10A2_USCALED" | "R10G10B10A2_UNORM" | "B10G10R10A2_UNORM" => {
                Some(GL_UNSIGNED_INT_2_10_10_10_REV)
            }
            "R11G11B10_FLOAT" => Some(GL_UNSIGNED_INT_10F_11F_11F_REV),
            _ => None,
        };
        let gl_type = by_channel.or(by_name).ok_or(Fault::IllegalVertexFormat(e.src_format))?;
        let blue_first = desc.nr_channels == 4 && desc.swizzle[0] == Some(Swizzle::Z);
        let size =
            if blue_first && !api.is_gles() { GL_BGRA as GLint } else { desc.nr_channels as GLint };
        if blue_first && api.is_gles() {
            zyxw_bitmask |= 1 << i;
        }
        out.push(Element {
            base: *e,
            gl_type,
            normalized: c0.normalized,
            nr_channels: desc.nr_channels as GLint,
            size,
            pure_integer: desc.is_pure_integer(),
        });
    }
    Ok(VertexElements { elements: out, zyxw_bitmask, vao: None })
}

/// `vrend_create_sampler_state`: two sampler objects with the state applied.
fn create_sampler_state(host: &mut Host<'_>, s: SamplerState) -> Result<Sampler, Fault> {
    if !host.has(Feature::samplers) {
        return Ok(Sampler { state: s, ids: None, alpha_in_red: None });
    }
    let gl = host.gl;
    let features = host.features;
    let wrap = |w: TexWrap| -> Result<GLenum, Fault> {
        Ok(match w {
            TexWrap::Repeat => GL_REPEAT,
            TexWrap::Clamp | TexWrap::ClampToEdge => GL_CLAMP_TO_EDGE,
            TexWrap::ClampToBorder => GL_CLAMP_TO_BORDER,
            TexWrap::MirrorRepeat => GL_MIRRORED_REPEAT,
            TexWrap::MirrorClamp => {
                if features.has(Feature::texture_mirror_clamp) {
                    GL_MIRROR_CLAMP_EXT
                } else {
                    return Err(Fault::UnsupportedTexWrap(w));
                }
            }
            TexWrap::MirrorClampToEdge => {
                if features.has(Feature::texture_mirror_clamp_to_edge) {
                    GL_MIRROR_CLAMP_TO_EDGE_EXT
                } else {
                    return Err(Fault::UnsupportedTexWrap(w));
                }
            }
            TexWrap::MirrorClampToBorder => {
                if features.has(Feature::texture_mirror_clamp_to_border) {
                    GL_MIRROR_CLAMP_TO_BORDER_EXT
                } else {
                    return Err(Fault::UnsupportedTexWrap(w));
                }
            }
        })
    };
    let (ws, wt, wr) = (wrap(s.wrap_s)?, wrap(s.wrap_t)?, wrap(s.wrap_r)?);
    let mag = |f: TexFilter| if f == TexFilter::Nearest { GL_NEAREST } else { GL_LINEAR };
    let min = match (s.min_img_filter, s.min_mip_filter) {
        (f, MipFilter::None) => mag(f),
        (TexFilter::Nearest, MipFilter::Linear) => GL_NEAREST_MIPMAP_LINEAR,
        (TexFilter::Linear, MipFilter::Linear) => GL_LINEAR_MIPMAP_LINEAR,
        (TexFilter::Nearest, MipFilter::Nearest) => GL_NEAREST_MIPMAP_NEAREST,
        (TexFilter::Linear, MipFilter::Nearest) => GL_LINEAR_MIPMAP_NEAREST,
    };
    let ids = [gl.gen_sampler(), gl.gen_sampler()];
    let alpha_in_red = (!features.api().is_gles()).then(|| gl.gen_sampler());
    let all = ids.iter().map(|id| (*id, false)).chain(alpha_in_red.map(|id| (id, true)));
    for (i, (id, swizzle_border)) in all.enumerate() {
        gl.sampler_parameter_i(id, GL_TEXTURE_WRAP_S, ws as GLint);
        gl.sampler_parameter_i(id, GL_TEXTURE_WRAP_T, wt as GLint);
        gl.sampler_parameter_i(id, GL_TEXTURE_WRAP_R, wr as GLint);
        gl.sampler_parameter_f(id, GL_TEXTURE_MIN_FILTER, min as f32);
        gl.sampler_parameter_f(id, GL_TEXTURE_MAG_FILTER, mag(s.mag_img_filter) as f32);
        gl.sampler_parameter_f(id, GL_TEXTURE_MIN_LOD, s.min_lod);
        gl.sampler_parameter_f(id, GL_TEXTURE_MAX_LOD, s.max_lod);
        let mode = if s.compare_mode { GL_COMPARE_REF_TO_TEXTURE } else { GL_NONE };
        gl.sampler_parameter_i(id, GL_TEXTURE_COMPARE_MODE, mode as GLint);
        gl.sampler_parameter_i(
            id,
            GL_TEXTURE_COMPARE_FUNC,
            (GL_NEVER + s.compare_func.wire()) as GLint,
        );
        // GLES has neither a sampler LOD bias nor a per-sampler seamless cube switch.
        if !features.api().is_gles() {
            gl.sampler_parameter_f(id, GL_TEXTURE_LOD_BIAS, s.lod_bias);
            if features.has(Feature::seamless_cubemap_per_texture) {
                let seamless = GLint::from(s.seamless_cube_map);
                gl.sampler_parameter_i(id, GL_TEXTURE_CUBE_MAP_SEAMLESS, seamless);
            }
        }
        if features.has(Feature::sampler_border_colors) {
            let c = s.border_color;
            gl.sampler_border_color(id, &if swizzle_border { [c[3], c[1], c[2], 0] } else { c });
        }
        if features.has(Feature::texture_srgb_decode) {
            let decode = if i == 0 { GL_SKIP_DECODE_EXT } else { GL_DECODE_EXT };
            gl.sampler_parameter_i(id, GL_TEXTURE_SRGB_DECODE_EXT, decode as GLint);
        }
    }
    Ok(Sampler { state: s, ids: Some(ids), alpha_in_red })
}

/// Write query `h`'s result into its buffer if it is ready. `Ok(false)` is a result not ready
/// yet; nothing is written then.
///
/// `sub` must own the query and its GL context must be current.
fn answer_query(host: &mut Host<'_>, sub: &SubContext, h: ObjectHandle) -> Result<bool, Fault> {
    let cmd = Cmd::GetQueryResult;
    let (id, resource, fake, timer) = match sub.objects.get(&h) {
        Some(Object::Query(q)) => (q.id, q.resource, q.fake_samples_passed, q.is_timer()),
        _ => return Err(Fault::IllegalHandle { cmd, handle: h }),
    };
    let gl = host.gl;
    if gl.get_query_object_uiv(id, GL_QUERY_RESULT_AVAILABLE) == 0 {
        return Ok(false);
    }
    // A timer's nanoseconds pass 2^32 in about four seconds, so it is read and reported in all 64
    // bits; every other result is a count the 32-bit read holds.
    let (mut result, size) = if timer {
        (gl.get_query_object_ui64v(id, GL_QUERY_RESULT), 8u32)
    } else {
        (u64::from(gl.get_query_object_uiv(id, GL_QUERY_RESULT)), 4)
    };
    if fake {
        result *= 1024;
    }
    let mut state = [0u8; 16];
    state[0..4].copy_from_slice(&1u32.to_le_bytes()); // VIRGL_QUERY_STATE_DONE
    state[4..8].copy_from_slice(&size.to_le_bytes());
    state[8..16].copy_from_slice(&result.to_le_bytes());
    let ctx = host.ctx;
    let guest = host.guest;
    let res = host.resource_mut(cmd, resource)?;
    let mut wrote_shadow = false;
    if let Storage::Host(shadow) = &mut res.storage
        && shadow.bytes().len() >= 16
    {
        shadow.bytes_mut()[..16].copy_from_slice(&state);
        wrote_shadow = true;
    }
    // The result goes to both sides, so they agree afterwards -- unless the pages did not take it,
    // being absent or too short, in which case the shadow is ahead and says so.
    let delivered = guest.pages(ctx, resource).is_some_and(|pages| pages.copy_in(0, &state));
    if let Storage::Host(shadow) = &mut res.storage {
        if delivered {
            shadow.mirrored();
        } else if wrote_shadow {
            shadow.unmirrored();
        }
    }
    Ok(true)
}

/// `query_stats_index_to_gl_map`: the statistic a pipeline-statistics query counts, by the
/// `VIRGL_STAT_QUERY_*` index the guest sends in the query's index.
const PIPELINE_STATISTICS: [GLenum; 11] = [
    GL_VERTICES_SUBMITTED,
    GL_PRIMITIVES_SUBMITTED,
    GL_VERTEX_SHADER_INVOCATIONS,
    GL_GEOMETRY_SHADER_INVOCATIONS,
    GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED,
    GL_CLIPPING_INPUT_PRIMITIVES,
    GL_CLIPPING_OUTPUT_PRIMITIVES,
    GL_FRAGMENT_SHADER_INVOCATIONS,
    GL_TESS_CONTROL_SHADER_PATCHES,
    GL_TESS_EVALUATION_SHADER_INVOCATIONS,
    GL_COMPUTE_SHADER_INVOCATIONS,
];

/// `vrend_create_query`.
fn create_query(host: &mut Host<'_>, q: QueryCreate) -> Result<Query, Fault> {
    let cmd = Cmd::CreateObject;
    let res = host.resource(cmd, q.resource)?;
    if !matches!(res.storage, Storage::Host(_)) {
        return Err(Fault::IllegalResource { cmd, handle: q.resource });
    }
    let mut kind = q.kind;
    let mut index = GLuint::from(q.index);
    let mut fake = false;
    let need = |feature| {
        if host.has(feature) { Ok(()) } else { Err(Fault::NoFeature { cmd, feature }) }
    };
    if kind == QueryType::OcclusionCounter && !host.has(Feature::occlusion_query) {
        kind = QueryType::OcclusionPredicate;
        fake = true;
    }
    let gl_type = match kind {
        QueryType::OcclusionCounter => GL_SAMPLES_PASSED,
        QueryType::OcclusionPredicate => GL_ANY_SAMPLES_PASSED,
        QueryType::OcclusionPredicateConservative => GL_ANY_SAMPLES_PASSED_CONSERVATIVE,
        QueryType::Timestamp | QueryType::TimeElapsed => {
            if !host.has(Feature::timer_query) {
                return Err(Fault::Unimplemented { cmd, what: "timer queries" });
            }
            if kind == QueryType::Timestamp { GL_TIMESTAMP_EXT } else { GL_TIME_ELAPSED_EXT }
        }
        QueryType::PrimitivesGenerated => GL_PRIMITIVES_GENERATED,
        QueryType::PrimitivesEmitted => GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN,
        QueryType::SoOverflowPredicate => {
            need(Feature::transform_feedback_overflow_query)?;
            GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW
        }
        QueryType::SoOverflowAnyPredicate => {
            need(Feature::transform_feedback_overflow_query)?;
            GL_TRANSFORM_FEEDBACK_OVERFLOW
        }
        QueryType::PipelineStatistics => {
            need(Feature::pipeline_statistics_query)?;
            // The index names the statistic, not a stream, so the query is begun unindexed.
            let stat = PIPELINE_STATISTICS
                .get(index as usize)
                .copied()
                .ok_or(Fault::OutOfRange { cmd, what: "a pipeline statistic" })?;
            index = 0;
            stat
        }
        QueryType::TimestampDisjoint | QueryType::SoStatistics | QueryType::GpuFinished => 0,
    };
    let id = host.gl.gen_query();
    Ok(Query { kind, gl_type, id, resource: q.resource, index, fake_samples_passed: fake })
}

// ---- state ----

impl Context {
    /// `vrend_set_viewport_states`. Every call marks the viewport dirty: the C's
    /// `viewport_state_initialized &= bit` never sets the bit, so its compare always fires.
    fn set_viewports(&mut self, start_slot: u32, viewports: &[Viewport]) {
        let sub = self.sub_mut();
        let clip_halfz = sub.rs_state().clip_halfz;
        let negative = viewports.first().is_some_and(|v| v.scale[1] < 0.0);
        for (i, v) in viewports.iter().enumerate() {
            let idx = start_slot as usize + i;
            let (near, far) = if !clip_halfz {
                let near = (v.translate[2] - v.scale[2]) as f64;
                (near, near + v.scale[2] as f64 * 2.0)
            } else {
                (v.translate[2] as f64, (v.scale[2] + v.translate[2]) as f64)
            };
            sub.viewports[idx] = ViewportHw {
                x: (v.translate[0] - v.scale[0]) as GLint,
                y: (v.translate[1] - v.scale[1]) as GLint,
                width: (v.scale[0] * 2.0) as GLsizei,
                height: (v.scale[1].abs() * 2.0) as GLsizei,
                near,
                far,
            };
            sub.viewport_dirty.mark(idx as u32);
            if idx == 0 && sub.viewport_is_negative != negative {
                sub.viewport_is_negative = negative;
                sub.sysval.winsys_adjust_y = if negative { -1.0 } else { 1.0 };
            }
        }
    }

    /// The lazy state a clear or draw flushes first: front face, stencil, scissor, viewport.
    fn flush_lazy_state(&mut self, host: &mut Host<'_>) {
        let gl = host.gl;
        let viewport_array = host.has(Feature::viewport_array);
        let sub = self.sub_mut();
        let rs = sub.rs_state();
        let front_ccw = rs.front_ccw ^ !sub.fbo_origin_upper_left;
        gl.front_face(if front_ccw { GL_CCW } else { GL_CW });
        if sub.stencil_dirty {
            sub.stencil_dirty = false;
            if let Some((_, dsa)) = sub.dsa {
                let op = |o: StencilOp| match o {
                    StencilOp::Keep => GL_KEEP,
                    StencilOp::Zero => GL_ZERO,
                    StencilOp::Replace => GL_REPLACE,
                    StencilOp::Incr => GL_INCR,
                    StencilOp::Decr => GL_DECR,
                    StencilOp::IncrWrap => GL_INCR_WRAP,
                    StencilOp::DecrWrap => GL_DECR_WRAP,
                    StencilOp::Invert => GL_INVERT,
                };
                let [front, back] = dsa.stencil;
                if !back.enabled {
                    if front.enabled {
                        if !sub.stencil_test_enabled {
                            gl.enable(GL_STENCIL_TEST);
                            sub.stencil_test_enabled = true;
                        }
                        gl.stencil_op(op(front.fail_op), op(front.zfail_op), op(front.zpass_op));
                        gl.stencil_func(
                            GL_NEVER + front.func.wire(),
                            sub.stencil_refs[0] as GLint,
                            front.valuemask as GLuint,
                        );
                        gl.stencil_mask(front.writemask as GLuint);
                    } else if sub.stencil_test_enabled {
                        gl.disable(GL_STENCIL_TEST);
                        sub.stencil_test_enabled = false;
                    }
                } else {
                    if !sub.stencil_test_enabled {
                        gl.enable(GL_STENCIL_TEST);
                        sub.stencil_test_enabled = true;
                    }
                    for (i, face) in [(0, front), (1, back)] {
                        let gl_face = if i == 1 { GL_BACK } else { GL_FRONT };
                        gl.stencil_op_separate(
                            gl_face,
                            op(face.fail_op),
                            op(face.zfail_op),
                            op(face.zpass_op),
                        );
                        gl.stencil_func_separate(
                            gl_face,
                            GL_NEVER + face.func.wire(),
                            sub.stencil_refs[i] as GLint,
                            face.valuemask as GLuint,
                        );
                        gl.stencil_mask_separate(gl_face, face.writemask as GLuint);
                    }
                }
            }
        }
        if !sub.scissor_dirty.is_empty() {
            for idx in 0..MAX_VIEWPORTS {
                if !sub.scissor_dirty.contains(idx as u32) {
                    continue;
                }
                let s = sub.scissors[idx];
                let (x, y) = (s.minx as GLint, s.miny as GLint);
                let w = s.maxx as GLsizei - s.minx as GLsizei;
                let h = s.maxy as GLsizei - s.miny as GLsizei;
                // Past viewport 0 a scissor needs viewport arrays.
                if idx == 0 {
                    gl.scissor(x, y, w, h);
                } else if viewport_array {
                    gl.scissor_indexed(idx as GLuint, x, y, w, h);
                }
            }
            sub.scissor_dirty.clear();
        }
        if !sub.viewport_dirty.is_empty() {
            for idx in 0..MAX_VIEWPORTS {
                if !sub.viewport_dirty.contains(idx as u32) {
                    continue;
                }
                let v = sub.viewports[idx];
                let cy = if sub.viewport_is_negative { v.y - v.height } else { v.y };
                if idx == 0 {
                    gl.viewport(v.x, cy, v.width, v.height);
                    gl.depth_range(v.near, v.far);
                } else if viewport_array {
                    let i = idx as GLuint;
                    gl.viewport_indexed(i, v.x as f32, cy as f32, v.width as f32, v.height as f32);
                    gl.depth_range_indexed(i, v.near, v.far);
                }
            }
            sub.viewport_dirty.clear();
        }
    }

    /// `vrend_set_framebuffer_state`.
    fn set_framebuffer_state(
        &mut self,
        host: &mut Host<'_>,
        zsurf: Option<ObjectHandle>,
        cbufs: &[Option<ObjectHandle>],
    ) -> Result<(), Fault> {
        let cmd = Cmd::SetFramebufferState;
        let gl = host.gl;
        gl.bind_framebuffer(GL_FRAMEBUFFER, Some(self.sub().fb));
        let new_z = match zsurf {
            None => None,
            Some(h) => Some(self.bound_surface(host, cmd, h)?),
        };
        if self.sub().zsurf != new_z {
            match &new_z {
                None => {
                    gl.framebuffer_texture_2d(GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, None, 0)
                }
                Some(z) => self.attach_surface(host, cmd, z, 0)?,
            }
            self.sub_mut().zsurf = new_z;
        }
        let old_num = self.sub().cbufs.len();
        let mut new_cbufs = Vec::with_capacity(cbufs.len());
        for (i, h) in cbufs.iter().enumerate() {
            let want = match h {
                None => None,
                Some(h) => Some(self.bound_surface(host, cmd, *h)?),
            };
            let had = self.sub().cbufs.get(i).and_then(Option::as_ref);
            if had != want.as_ref() {
                match &want {
                    None => gl.framebuffer_texture_2d(
                        GL_COLOR_ATTACHMENT0 + i as GLenum,
                        GL_TEXTURE_2D,
                        None,
                        0,
                    ),
                    Some(s) => self.attach_surface(host, cmd, s, i as u32)?,
                }
            }
            new_cbufs.push(want);
        }
        for i in cbufs.len()..old_num {
            if self.sub().cbufs[i].is_some() {
                gl.framebuffer_texture_2d(
                    GL_COLOR_ATTACHMENT0 + i as GLenum,
                    GL_TEXTURE_2D,
                    None,
                    0,
                );
            }
        }
        // `vrend_hw_emit_framebuffer_state`'s per-attachment half: what a view would have
        // converted, for the resources that cannot be viewed, becomes work for the writes.
        let (mut to_bgr, mut encode) = (0u8, 0u8);
        for (i, s) in new_cbufs.iter().enumerate() {
            let Some(s) = s else { continue };
            let res = host.resource(cmd, s.resource)?;
            if res.needs_redblue_swizzle(s.format) {
                to_bgr |= 1 << i;
            }
            if !res.supports_view() && s.format.describe().is_some_and(|d| d.is_srgb()) {
                encode |= 1 << i;
            }
        }
        let sub = self.sub_mut();
        sub.cbufs = new_cbufs;
        sub.swizzle_output_rgb_to_bgr = to_bgr;
        sub.needs_manual_srgb_encode = encode;
        let (height, upper_left) = if sub.cbufs.is_empty() && sub.zsurf.is_none() {
            (0, false)
        } else if sub.cbufs.is_empty() {
            let z = sub.zsurf.as_ref().expect("checked");
            (resource::minify(z.tex_height, z.level), z.y_0_top)
        } else {
            let Some(s) = sub.cbufs.iter().flatten().next() else {
                return Err(Fault::OutOfRange { cmd, what: "a framebuffer with no surface" });
            };
            (resource::minify(s.tex_height, s.level), s.y_0_top)
        };
        if sub.fb_height != height || sub.fbo_origin_upper_left != upper_left {
            sub.fb_height = height;
            sub.fbo_origin_upper_left = upper_left;
            sub.viewport_dirty.mark(0);
        }
        // `vrend_hw_emit_framebuffer_state`.
        let srgb_control = host.features.has(Feature::srgb_write_control);
        if sub.cbufs.is_empty() {
            gl.read_buffer(GL_NONE);
            if srgb_control {
                gl.disable(GL_FRAMEBUFFER_SRGB_EXT);
                sub.framebuffer_srgb_enabled = false;
            }
        } else if srgb_control {
            let use_srgb = sub
                .cbufs
                .iter()
                .flatten()
                .any(|s| s.format.describe().is_some_and(|d| d.is_srgb()));
            gl.set_enabled(GL_FRAMEBUFFER_SRGB_EXT, use_srgb);
            sub.framebuffer_srgb_enabled = use_srgb;
        }
        let bufs: Vec<GLenum> =
            (0..sub.cbufs.len()).map(|i| GL_COLOR_ATTACHMENT0 + i as GLenum).collect();
        gl.draw_buffers(&bufs);
        if !sub.cbufs.is_empty() || sub.zsurf.is_some() {
            let status = gl.check_framebuffer_status();
            if status != GL_FRAMEBUFFER_COMPLETE {
                eprintln!("[virglrs] vrend: framebuffer incomplete: {status:#x}");
            }
        }
        sub.shader_dirty = true;
        sub.blend_dirty = true;
        Ok(())
    }

    /// A surface resolved against its resource, as the framebuffer keeps it.
    fn bound_surface(
        &self,
        host: &Host<'_>,
        cmd: Cmd,
        h: ObjectHandle,
    ) -> Result<BoundSurface, Fault> {
        let s = self.sub().surface(cmd, h)?;
        let res = host.resource(cmd, s.resource)?;
        let textures =
            res.texture().ok_or(Fault::IllegalResource { cmd, handle: s.resource })?.clone();
        Ok(BoundSurface {
            resource: s.resource,
            format: s.format,
            level: s.level,
            layer: s.layer(),
            view: s.view,
            plane: s.plane,
            nr_samples: s.nr_samples,
            tex_height: s
                .plane
                .and_then(|plane| res.planes()?.geometry(plane))
                .map_or(res.args.height, |plane| plane.height),
            y_0_top: res.y_0_top(),
            attachment: transfer::attachment_for(res, host.formats),
            textures,
        })
    }

    /// `vrend_fb_bind_texture_id`, on the bound framebuffer.
    fn attach_surface(
        &self,
        host: &mut Host<'_>,
        cmd: Cmd,
        s: &BoundSurface,
        idx: u32,
    ) -> Result<(), Fault> {
        let mut attachment = s.attachment;
        if attachment == GL_COLOR_ATTACHMENT0 {
            attachment += idx;
        }
        // Everything this needs is in the slot, including a share of the storage -- so a guest
        // that freed the resource between the bind and here cannot leave the framebuffer naming
        // a texture that is gone. The view was minted when the surface was created, so this only
        // reads it back.
        let name = match (s.plane, &s.textures.planes, s.view) {
            (Some(plane), Some(planes), _) => {
                host.gl.active_texture(host.scratch_unit());
                planes.textures(host.gl)[plane as usize]
            }
            (_, _, None) => s.textures.name,
            (_, _, Some(key)) => s
                .textures
                .view_texture(key)
                .ok_or(Fault::IllegalResource { cmd, handle: s.resource })?,
        };
        // Which IOSurface the guest is about to render into, under LIMINA_READBACK_TRACE. Only
        // for a surface-backed texture, so this names the compositor's framebuffers and nothing
        // else, and only from here -- an attachment that did not change never reaches this call.
        //
        // It exists to separate two readings of a blank scanout that look identical from the
        // readback side: renders still landing in the surfaces from before a display
        // reconfiguration (two owners of "the current scanout", only one updated) versus nothing
        // rendering at all. "The new surfaces are empty" is consistent with both.
        // The context and the geometry are the load-bearing half: an id alone cannot say whether
        // a rotation of surfaces is the compositor's framebuffers or a client's swapchain, and
        // reading a compositor into one was how this trace was misread once already.
        if host.traces.readback
            && let Some(image) = s.textures.minted()
        {
            let id = image.surface().id().0;
            let (w, h, bind) = host
                .resource(cmd, s.resource)
                .map_or((0, 0, 0), |r| (r.args.width, r.args.height, r.args.bind.0));
            eprintln!(
                "[virglrs] render target: ctx {:?} resource {:?} attachment {attachment} is \
                 IOSurface id {id} ({w}x{h}, bind {bind:#x})",
                host.ctx, s.resource,
            );
        }
        if s.nr_samples > 0 {
            return transfer::attach_texture_multisample(
                host.gl,
                host.features,
                s.textures.target,
                name,
                attachment,
                s.level as GLint,
                s.layer,
                s.nr_samples,
            )
            .map_err(|why| match why {
                transfer::NotMultisampled::Feature(feature) => Fault::NoFeature { cmd, feature },
                transfer::NotMultisampled::Target => {
                    Fault::OutOfRange { cmd, what: "a multisampled surface's texture target" }
                }
            });
        }
        transfer::attach_texture(
            host.gl,
            host.features,
            s.textures.target,
            name,
            attachment,
            s.level as GLint,
            s.layer,
        )
        .map_err(|feature| Fault::NoFeature { cmd, feature })
    }

    fn set_vertex_buffers(
        &mut self,
        host: &mut Host<'_>,
        vbos: Vec<VertexBuffer>,
    ) -> Result<(), Fault> {
        let cmd = Cmd::SetVertexBuffers;
        for v in &vbos {
            if let Some(r) = v.resource {
                host.resource(cmd, r)?;
            }
        }
        let sub = self.sub_mut();
        if sub.vbos != vbos {
            sub.vbo_dirty = true;
        }
        sub.vbos = vbos;
        Ok(())
    }

    fn set_index_buffer(
        &mut self,
        host: &mut Host<'_>,
        ib: Option<IndexBuffer>,
    ) -> Result<(), Fault> {
        let cmd = Cmd::SetIndexBuffer;
        if let Some(ib) = ib {
            let res = host.resource(cmd, ib.resource)?;
            if !matches!(res.storage, Storage::Buffer { .. } | Storage::Texture { .. }) {
                return Err(Fault::IllegalResource { cmd, handle: ib.resource });
            }
        }
        self.sub_mut().ib = ib;
        Ok(())
    }

    fn set_uniform_buffer(
        &mut self,
        host: &mut Host<'_>,
        stage: ShaderStage,
        index: u32,
        offset: u32,
        length: u32,
        resource: Option<ResourceHandle>,
    ) -> Result<(), Fault> {
        let cmd = Cmd::SetUniformBuffer;
        let sub = self.sub_mut();
        let ubos = &mut sub.ubos[stage.index()];
        match resource {
            None => {
                ubos.remove(&index);
            }
            Some(r) => {
                let res = host.resource(cmd, r)?;
                if !matches!(res.storage, Storage::Buffer { .. } | Storage::Texture { .. }) {
                    return Err(Fault::IllegalResource { cmd, handle: r });
                }
                ubos.insert(index, Ubo { resource: r, offset, length });
            }
        }
        // The decoder refuses a constant-buffer index past MAX_CONSTANT_BUFFERS.
        sub.ubos_dirty[stage.index()].mark(index);
        Ok(())
    }

    /// `vrend_set_single_sampler_view` per slot, then `vrend_set_num_sampler_views`.
    fn set_sampler_views(
        &mut self,
        host: &mut Host<'_>,
        stage: ShaderStage,
        start_slot: u32,
        views: &[Option<ObjectHandle>],
    ) -> Result<(), Fault> {
        let cmd = Cmd::SetSamplerViews;
        let end = start_slot + views.len() as u32;
        // The shader key reads a few bits of every bound view (`View::key_bits`), so a slot
        // whose bits change needs the next draw to reselect. Compared as bits rather than
        // handles: a desktop rebinds a texture on nearly every draw, and marking on the handle
        // would reselect the program for every one of them. The C marks only for a buffer view
        // and would draw a texture-target change through the old program; nothing recorded
        // reaches that, and this is the structural answer rather than the accidental one the
        // per-draw reselect on a BGRA target used to give.
        let bits_at = |sub: &SubContext, slot: u32| -> u8 {
            sub.units[stage.index()]
                .view(slot)
                .and_then(|h| match sub.objects.get(&h) {
                    Some(Object::SamplerView(v)) => Some(v.key_bits()),
                    _ => None,
                })
                .unwrap_or(0)
        };
        {
            let sub = self.sub_mut();
            let dropped: Vec<u32> = sub.units[stage.index()]
                .views()
                .filter(|(slot, _)| *slot >= end)
                .map(|(slot, _)| slot)
                .collect();
            if dropped.iter().any(|slot| bits_at(sub, *slot) != 0) {
                sub.shader_dirty = true;
            }
        }
        for (i, h) in views.iter().enumerate() {
            let slot = start_slot + i as u32;
            let Some(h) = h else {
                let sub = self.sub_mut();
                if bits_at(sub, slot) != 0 {
                    sub.shader_dirty = true;
                }
                sub.units[stage.index()].set_view(slot, None);
                continue;
            };
            let sub = self.sub_mut();
            let Some(Object::SamplerView(view)) = sub.objects.get(h) else {
                if bits_at(sub, slot) != 0 {
                    sub.shader_dirty = true;
                }
                sub.units[stage.index()].set_view(slot, None);
                return Err(Fault::IllegalHandle { cmd, handle: *h });
            };
            if sub.units[stage.index()].holds_view(slot, *h) {
                continue;
            }
            let key_changed = bits_at(sub, slot) != view.key_bits();
            let (gl, features, formats) = (host.gl, host.features, host.formats);
            let scratch = host.scratch_unit();
            let mut buffer_view = false;
            let res = host.resource_mut(cmd, view.resource)?;
            // A view sharing the texture's object is answered the texture itself.
            let shares =
                matches!(view.sampled(gl, features, formats, res, false, scratch), Ok(None));
            match (&mut res.storage, &view.span) {
                (Storage::Texture(t), Span::Levels { .. }) if shares => view.share(gl, features, t),
                (Storage::Texture(_), Span::Levels { .. }) => {}
                (Storage::Buffer { name, tbo, .. }, Span::Elements(elements)) => {
                    // `create_sampler_view` refused every range on a host without buffer
                    // textures, whose limit is zero; this is the same fact, said once more.
                    if !features.has(Feature::arb_or_gles_ext_texture_buffer) {
                        return Err(Fault::NoFeature {
                            cmd,
                            feature: Feature::arb_or_gles_ext_texture_buffer,
                        });
                    }
                    let tbo_tex = *tbo.get_or_insert_with(|| gl.gen_texture());
                    gl.bind_texture(GL_TEXTURE_BUFFER, Some(tbo_tex));
                    buffer_view = true;
                    let entry = formats.get(view.format);
                    let mut ifmt = entry.map_or(GL_NONE, |e| e.gl.internalformat);
                    if ifmt == GL_NONE || ifmt == GL_ALPHA8_EXT {
                        ifmt = arb_format(view.format);
                    }
                    let range = if features.has(Feature::texture_buffer_range) {
                        // Within the host's limit: `create_sampler_view` refused any other.
                        let bs = view.format.describe().map_or(1, |d| d.block_bytes()) as usize;
                        Some(elements.bytes(bs))
                    } else {
                        None
                    };
                    gl.tex_buffer(ifmt, *name, range);
                }
                // The handle names a resource of another kind than the one the view was made over.
                _ => return Err(Fault::IllegalResource { cmd, handle: view.resource }),
            }
            let sub = self.sub_mut();
            sub.units[stage.index()].set_view(slot, Some(*h));
            // A buffer view marks on its own even when the bits agree: the key also carries
            // the swizzle of a buffer view's format.
            if buffer_view || key_changed {
                sub.shader_dirty = true;
            }
        }
        self.sub_mut().units[stage.index()].drop_views_from(end);
        Ok(())
    }

    /// `vrend_bind_sampler_states`: a handle that is not a sampler state binds nothing, with a
    /// warning, as in the C. The slots are within [`MAX_SAMPLERS`] by the decoder's check.
    fn bind_sampler_states(
        &mut self,
        stage: ShaderStage,
        start_slot: u32,
        states: &[Option<ObjectHandle>],
    ) {
        let sub = self.sub_mut();
        for (i, h) in states.iter().enumerate() {
            let slot = start_slot + i as u32;
            let state = match h {
                Some(h) if matches!(sub.objects.get(h), Some(Object::SamplerState(_))) => Some(*h),
                Some(h) => {
                    eprintln!("[virglrs] vrend: no sampler state under handle {h}");
                    None
                }
                None => None,
            };
            sub.units[stage.index()].bind_sampler(slot, state);
        }
    }

    fn set_shader_buffers(
        &mut self,
        host: &mut Host<'_>,
        stage: ShaderStage,
        start_slot: u32,
        buffers: &[ShaderBuffer],
    ) -> Result<(), Fault> {
        let cmd = Cmd::SetShaderBuffers;
        if !host.has(Feature::ssbo) {
            return Ok(());
        }
        for (i, b) in buffers.iter().enumerate() {
            let slot = start_slot + i as u32;
            match b.resource {
                None => {
                    self.sub_mut().ssbos[stage.index()].remove(&slot);
                }
                Some(r) => {
                    let res = host.resource(cmd, r)?;
                    if b.offset > res.args.width || b.length > res.args.width - b.offset {
                        return Err(Fault::OutOfRange { cmd, what: "shader buffer range" });
                    }
                    self.sub_mut().ssbos[stage.index()]
                        .insert(slot, Ssbo { resource: r, offset: b.offset, length: b.length });
                }
            }
        }
        Ok(())
    }

    fn set_atomic_buffers(
        &mut self,
        host: &mut Host<'_>,
        start_slot: u32,
        buffers: &[ShaderBuffer],
    ) -> Result<(), Fault> {
        let cmd = Cmd::SetAtomicBuffers;
        if !host.has(Feature::atomic_counters) {
            return Ok(());
        }
        for (i, b) in buffers.iter().enumerate() {
            let slot = start_slot + i as u32;
            match b.resource {
                None => {
                    self.sub_mut().abos.remove(&slot);
                }
                Some(r) => {
                    host.resource(cmd, r)?;
                    self.sub_mut()
                        .abos
                        .insert(slot, Ssbo { resource: r, offset: b.offset, length: b.length });
                }
            }
        }
        Ok(())
    }

    fn set_shader_images(
        &mut self,
        host: &mut Host<'_>,
        stage: ShaderStage,
        start_slot: u32,
        images: &[Option<ShaderImage>],
    ) -> Result<(), Fault> {
        let cmd = Cmd::SetShaderImages;
        for (i, im) in images.iter().enumerate() {
            let slot = start_slot + i as u32;
            match im {
                None => {
                    self.sub_mut().images[stage.index()].remove(&slot);
                }
                Some(im) => {
                    let r = im.resource;
                    if !host.has(Feature::images) {
                        return Err(Fault::Unimplemented { cmd, what: "shader images" });
                    }
                    let res = host.resource(cmd, r)?;
                    let span = match res.storage {
                        Storage::Texture { .. } => {
                            let (first, last) =
                                (im.layer_offset & 0xffff, (im.layer_offset >> 16) & 0xffff);
                            if last < first {
                                return Err(Fault::OutOfRange { cmd, what: "image layers" });
                            }
                            // The level is `pipe_image_view`'s 8-bit field; Mesa sends the union
                            // as it lies, so the rest of the word is whatever the guest left there.
                            ImageSpan::Layers { level: im.level_size & 0xff, first, last }
                        }
                        Storage::Buffer { .. } => {
                            // A buffer image is a texel range: `layer_offset` and `level_size`
                            // are its byte offset and length. A range past the host's texel
                            // limit is shortened to it, as GL clamps a texture buffer's size.
                            let Some(bs) = im
                                .format
                                .describe()
                                .map(|d| d.block_bytes())
                                .filter(|bs| matches!(bs, 1 | 2 | 4 | 8 | 16))
                            else {
                                return Err(Fault::IllegalFormat { cmd, format: im.format });
                            };
                            let (first, texels) = (im.layer_offset / bs, im.level_size / bs);
                            let limit = host.limits.max_texture_buffer_size;
                            if first > limit {
                                return Err(Fault::OutOfRange { cmd, what: "image buffer range" });
                            }
                            let size = texels.min(limit - first) * bs;
                            ImageSpan::Bytes { offset: im.layer_offset, size }
                        }
                        // Staging and host memory have no GL object to bind.
                        Storage::Guest | Storage::Host(_) => {
                            return Err(Fault::IllegalResource { cmd, handle: r });
                        }
                    };
                    self.sub_mut().images[stage.index()].insert(
                        slot,
                        ImageView { resource: r, format: im.format, access: im.access, span },
                    );
                }
            }
        }
        Ok(())
    }

    /// `vrend_set_streamout_targets`.
    fn set_streamout_targets(
        &mut self,
        host: &mut Host<'_>,
        targets: &[Option<ObjectHandle>],
    ) -> Result<(), Fault> {
        let cmd = Cmd::SetStreamoutTargets;
        if !host.has(Feature::transform_feedback) {
            return Ok(());
        }
        let gl = host.gl;
        if targets.is_empty() {
            gl.bind_transform_feedback(None);
            self.sub_mut().current_so = None;
            return Ok(());
        }
        // The list runs from least to most recently bound, which is the order a draw counted
        // from a target searches it in (`counted_capture`).
        if let Some(i) = self.sub().streamouts.iter().position(|so| so.targets == targets) {
            let sub = self.sub_mut();
            let so = sub.streamouts.remove(i);
            sub.streamouts.push(so);
            let last = sub.streamouts.len() - 1;
            sub.current_so = Some(last);
            gl.bind_transform_feedback(Some(sub.streamouts[last].id));
            return Ok(());
        }
        let id = gl.gen_transform_feedback();
        gl.bind_transform_feedback(Some(id));
        for (i, t) in targets.iter().enumerate() {
            let Some(h) = t else {
                gl.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, BindingPoint::at(i as u32), None);
                continue;
            };
            let target = match self.sub().objects.get(h) {
                Some(Object::StreamoutTarget(t)) => *t,
                _ => {
                    gl.delete_transform_feedback(id);
                    return Err(Fault::IllegalHandle { cmd, handle: *h });
                }
            };
            let res = host.resource(cmd, target.resource)?;
            let Storage::Buffer { name, .. } = res.storage else {
                gl.delete_transform_feedback(id);
                return Err(Fault::IllegalResource { cmd, handle: target.resource });
            };
            if target.buffer_offset == 0 && target.buffer_size == res.args.width {
                gl.bind_buffer_base(
                    GL_TRANSFORM_FEEDBACK_BUFFER,
                    BindingPoint::at(i as u32),
                    Some(name),
                );
            } else {
                gl.bind_buffer_range(
                    GL_TRANSFORM_FEEDBACK_BUFFER,
                    BindingPoint::at(i as u32),
                    name,
                    target.buffer_offset as usize,
                    target.buffer_size as usize,
                );
            }
        }
        let sub = self.sub_mut();
        sub.streamouts.push(Streamout { id, targets: targets.to_vec(), xfb: Xfb::NeedBegin });
        sub.current_so = Some(sub.streamouts.len() - 1);
        Ok(())
    }

    /// `vrend_render_condition`: draws, clears and conditional blits are dropped while the
    /// query's answer says so, `condition` inverting it. A host with conditional rendering
    /// applies it in GL; one without -- GLES -- only records it, and its caps never offered it.
    /// An unknown query is ignored as the C ignores it, and so is an inverted condition on a
    /// host that cannot invert, whose caps did not offer one either.
    fn set_render_condition(
        &mut self,
        host: &mut Host<'_>,
        query: Option<ObjectHandle>,
        condition: bool,
        mode: RenderCondMode,
    ) {
        let gl = host.gl;
        // The previous condition ends first: GL refuses a begin while one is active.
        if self.applied_render_condition(host).is_some() {
            gl.end_conditional_render();
        }
        let sub = self.sub_mut();
        sub.render_condition = None;
        let Some(h) = query else { return };
        let Some(Object::Query(q)) = sub.objects.get(&h) else { return };
        if condition && !host.has(Feature::conditional_render_inverted) {
            return;
        }
        // GL conditions only on whether samples passed or a stream overflowed; begun on any
        // other query it is an error that would cost the guest its context.
        if host.has(Feature::gl_conditional_render)
            && !matches!(
                q.gl_type,
                GL_SAMPLES_PASSED
                    | GL_ANY_SAMPLES_PASSED
                    | GL_ANY_SAMPLES_PASSED_CONSERVATIVE
                    | GL_TRANSFORM_FEEDBACK_OVERFLOW
                    | GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW
            )
        {
            host.todo.note("a render condition on a query GL cannot condition on");
            return;
        }
        let glmode = match (mode, condition) {
            (RenderCondMode::Wait, false) => GL_QUERY_WAIT,
            (RenderCondMode::NoWait, false) => GL_QUERY_NO_WAIT,
            (RenderCondMode::ByRegionWait, false) => GL_QUERY_BY_REGION_WAIT,
            (RenderCondMode::ByRegionNoWait, false) => GL_QUERY_BY_REGION_NO_WAIT,
            (RenderCondMode::Wait, true) => GL_QUERY_WAIT_INVERTED,
            (RenderCondMode::NoWait, true) => GL_QUERY_NO_WAIT_INVERTED,
            (RenderCondMode::ByRegionWait, true) => GL_QUERY_BY_REGION_WAIT_INVERTED,
            (RenderCondMode::ByRegionNoWait, true) => GL_QUERY_BY_REGION_NO_WAIT_INVERTED,
        };
        sub.render_condition = Some((q.id, glmode));
        if let Some((id, glmode)) = self.applied_render_condition(host) {
            gl.begin_conditional_render(id, glmode);
        }
    }

    /// The render condition where the host applies it in GL.
    fn applied_render_condition(&self, host: &Host<'_>) -> Option<(QueryName, GLenum)> {
        self.sub().render_condition.filter(|_| host.has(Feature::gl_conditional_render))
    }

    /// `vrend_pause_render_condition`: a blit or clear the guest sent unconditional runs with
    /// the condition ended, and [`Self::resume_render_condition`] begins it again after. The
    /// sub-context's own GL context is the one the condition lives in, whatever the command
    /// made current in between.
    #[must_use]
    fn pause_render_condition(
        &self,
        host: &mut Host<'_>,
        unconditional: bool,
    ) -> Option<(QueryName, GLenum)> {
        let applied = self.applied_render_condition(host).filter(|_| unconditional)?;
        self.make_current(host);
        host.gl.end_conditional_render();
        Some(applied)
    }

    fn resume_render_condition(&self, host: &mut Host<'_>, paused: Option<(QueryName, GLenum)>) {
        if let Some((id, glmode)) = paused {
            self.make_current(host);
            host.gl.begin_conditional_render(id, glmode);
        }
    }

    fn set_min_samples(&mut self, host: &mut Host<'_>, min_samples: u32) {
        if !host.has(Feature::sample_shading) {
            return;
        }
        let samples =
            self.sub().cbufs.first().and_then(Option::as_ref).map_or(0, |s| s.nr_samples).max(1);
        host.gl.min_sample_shading(min_samples as f32 / samples as f32);
    }

    /// `vrend_memory_barrier`.
    fn memory_barrier(&mut self, host: &mut Host<'_>, flags: u32) {
        if !host.has(Feature::barrier) {
            return;
        }
        host.gl.memory_barrier(barrier_bits(flags, host.features));
    }
}

/// `vrend_memory_barrier`'s reading of the guest's flags, which are gallium's `PIPE_BARRIER_*`
/// bits as its own Mesa numbers them -- sent raw, so this is the C's table, bit for bit.
/// `GLOBAL_BUFFER` (bit 11) has no GL barrier and asks for nothing.
fn barrier_bits(flags: u32, features: &Features) -> GLbitfield {
    const ALL: u32 = (1 << 14) - 1;
    if flags & ALL == ALL {
        return GL_ALL_BARRIER_BITS;
    }
    let shader_buffer = GL_ATOMIC_COUNTER_BARRIER_BIT
        | if features.has(Feature::ssbo_barrier) { GL_SHADER_STORAGE_BARRIER_BIT } else { 0 };
    let query_buffer = if features.has(Feature::qbo) { GL_QUERY_BUFFER_BARRIER_BIT } else { 0 };
    let pairs: [(u32, GLbitfield); 13] = [
        (1 << 0, GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT_EXT),
        (1 << 1, shader_buffer),
        (1 << 2, query_buffer),
        (1 << 3, GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT),
        (1 << 4, GL_ELEMENT_ARRAY_BARRIER_BIT),
        (1 << 5, GL_UNIFORM_BARRIER_BIT),
        (1 << 6, GL_COMMAND_BARRIER_BIT),
        (1 << 7, GL_TEXTURE_FETCH_BARRIER_BIT | GL_PIXEL_BUFFER_BARRIER_BIT),
        (1 << 8, GL_SHADER_IMAGE_ACCESS_BARRIER_BIT),
        (1 << 9, GL_FRAMEBUFFER_BARRIER_BIT),
        (1 << 10, GL_TRANSFORM_FEEDBACK_BARRIER_BIT),
        (1 << 12, GL_BUFFER_UPDATE_BARRIER_BIT),
        (1 << 13, GL_TEXTURE_UPDATE_BARRIER_BIT),
    ];
    pairs.iter().filter(|(f, _)| flags & f != 0).fold(0, |acc, (_, b)| acc | b)
}

/// `vrend_get_arb_format`: the R/RG internal format an A/L/I format samples as on a buffer.
fn arb_format(format: Format) -> GLenum {
    match format.name() {
        "A8_UNORM" | "L8_UNORM" | "I8_UNORM" => GL_R8,
        "A8_SINT" | "L8_SINT" | "I8_SINT" => GL_R8I,
        "A8_UINT" | "L8_UINT" | "I8_UINT" => GL_R8UI,
        "A16_FLOAT" | "L16_UNORM" | "L16_FLOAT" | "I16_FLOAT" => GL_R16F,
        "A32_FLOAT" | "L32_SINT" | "L32_FLOAT" | "I32_FLOAT" => GL_R32F,
        "L16_SINT" | "I16_SINT" => GL_R16I,
        "L16_UINT" | "I16_UINT" => GL_R16UI,
        "L32_UINT" => GL_R32I,
        "I32_SINT" => GL_R32I,
        "I32_UINT" => GL_R32UI,
        "L8A8_UNORM" => GL_RG8,
        "L8A8_SINT" => GL_RG8I,
        "L8A8_UINT" => GL_RG8UI,
        "L16A16_UNORM" => GL_RG16_EXT,
        "L16A16_SINT" => GL_RG16I,
        "L16A16_UINT" => GL_RG16UI,
        "L16A16_FLOAT" => GL_RG16F,
        "L32A32_FLOAT" => GL_RG32F,
        "L32A32_SINT" => GL_RG32I,
        "L32A32_UINT" => GL_RG32UI,
        "I16_UNORM" => GL_R16_EXT,
        _ => GL_R8,
    }
}

// ---- clears ----

/// `vrend_color_encode_as_srgb`: one linear channel to sRGB.
fn encode_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

impl Context {
    /// `vrend_clear_prepare`: unmask what the clear writes, set the values.
    ///
    /// `surf` is the surface the colour lands on: a resource that cannot be viewed as the
    /// surface's format gets the view's conversion applied to the clear colour instead.
    fn clear_prepare(
        &mut self,
        host: &mut Host<'_>,
        fixup: ColorFixup,
        buffers: u32,
        mut color: [f32; 4],
        depth: f64,
        stencil: u32,
    ) {
        let gl = host.gl;
        let indep = host.has(Feature::indep_blend);
        if fixup.srgb_encode {
            for c in &mut color[..3] {
                *c = encode_srgb(*c);
            }
        }
        if fixup.alpha_in_red {
            color = [color[3], 0.0, 0.0, 0.0];
        } else if fixup.swap_red_blue {
            color.swap(0, 2);
        }
        let sub = self.sub_mut();
        if buffers & PIPE_CLEAR_COLOR != 0 {
            gl.clear_color(color);
            if sub.hw_blend.independent && indep {
                for i in 0..MAX_COLOR_BUFS {
                    gl.color_mask_i(i as GLuint, [true; 4]);
                }
            } else {
                gl.color_mask([true; 4]);
            }
        }
        if buffers & PIPE_CLEAR_DEPTH != 0 {
            gl.depth_mask(true);
            gl.clear_depth(depth);
        }
        if buffers & PIPE_CLEAR_STENCIL != 0 {
            gl.stencil_mask(!0);
            gl.clear_stencil(stencil as GLint);
        }
        if sub.hw_rs.rasterizer_discard {
            gl.disable(GL_RASTERIZER_DISCARD);
        }
    }

    /// `vrend_clear_finish`: restore the masks the clear lifted.
    fn clear_finish(&mut self, host: &mut Host<'_>, buffers: u32) {
        let gl = host.gl;
        let indep = host.has(Feature::indep_blend);
        let sub = self.sub_mut();
        if sub.hw_rs.rasterizer_discard {
            gl.enable(GL_RASTERIZER_DISCARD);
        }
        let dsa = sub.dsa_state();
        if buffers & PIPE_CLEAR_DEPTH != 0 && !dsa.depth.writemask {
            gl.depth_mask(false);
        }
        if buffers & PIPE_CLEAR_STENCIL != 0 {
            gl.stencil_mask_separate(GL_FRONT, dsa.stencil[0].writemask as GLuint);
            gl.stencil_mask_separate(GL_BACK, dsa.stencil[1].writemask as GLuint);
        }
        if buffers & PIPE_CLEAR_COLOR != 0 {
            let mask = |m: u8| [m & 1 != 0, m & 2 != 0, m & 4 != 0, m & 8 != 0];
            if sub.hw_blend.independent && indep {
                for (i, m) in sub.hw_blend.colormask.iter().enumerate() {
                    gl.color_mask_i(i as GLuint, mask(*m));
                }
            } else {
                gl.color_mask(mask(sub.hw_blend.colormask[0]));
            }
        }
        gl.set_enabled(GL_SCISSOR_TEST, sub.hw_rs.scissor);
    }

    /// `vrend_clear`.
    fn clear(
        &mut self,
        host: &mut Host<'_>,
        buffers: u32,
        color: [u32; 4],
        depth: f64,
        stencil: u32,
    ) {
        let gl = host.gl;
        self.flush_lazy_state(host);
        if host.has(Feature::separate_shader_objects) {
            gl.bind_program_pipeline_none();
        }
        gl.use_program(host.current.program(), None);
        gl.disable(GL_SCISSOR_TEST);
        let colorf = color.map(f32::from_bits);
        // What attachment 0 needs done to the colour, decided when it was bound. The C asks its
        // resource here instead, which is a second reading of a question the bind already
        // answered -- and one the guest can make unanswerable by freeing the resource meanwhile.
        let sub = self.sub();
        let fixup = ColorFixup {
            srgb_encode: sub.needs_manual_srgb_encode & 1 != 0,
            swap_red_blue: sub.swizzle_output_rgb_to_bgr & 1 != 0,
            alpha_in_red: sub
                .cbufs
                .first()
                .and_then(Option::as_ref)
                .is_some_and(|s| super::formats::is_emulated_alpha(host.formats, s.format)),
        };
        self.clear_prepare(host, fixup, buffers, colorf, depth, stencil);
        let sub = self.sub();
        let mut bits: GLbitfield = 0;
        let mask: u32 =
            sub.cbufs.iter().enumerate().filter(|(_, s)| s.is_some()).map(|(i, _)| 1 << i).sum();
        if mask == buffers >> 2 {
            if buffers & PIPE_CLEAR_COLOR != 0 {
                bits |= GL_COLOR_BUFFER_BIT;
            }
        } else {
            // The C's pure-integer tests here are on a constant, so it always clears as float.
            for i in 0..sub.cbufs.len() {
                if buffers & (PIPE_CLEAR_COLOR0 << i) != 0 && sub.cbufs[i].is_some() {
                    gl.clear_buffer_fv(GL_COLOR, i as GLint, &colorf);
                }
            }
        }
        if buffers & PIPE_CLEAR_DEPTH != 0 {
            bits |= GL_DEPTH_BUFFER_BIT;
        }
        if buffers & PIPE_CLEAR_STENCIL != 0 {
            bits |= GL_STENCIL_BUFFER_BIT;
        }
        if bits != 0 {
            gl.clear(bits);
        }
        self.clear_finish(host, buffers);
    }

    /// `vrend_renderer_pipe_resource_set_type`: say what an attached blob is.
    ///
    /// This is the upgrade, and the only command an untyped handle answers. Always a plain 2D
    /// image -- one level, one sample, one layer -- which is what the wire can describe here and
    /// what every path reading the result assumes.
    ///
    /// Describing a resource that is already typed succeeds and does nothing, as the C does: the
    /// guest may name a buffer twice, and the second telling asks for nothing new.
    #[allow(clippy::too_many_arguments)]
    fn set_resource_type(
        &mut self,
        host: &mut Host<'_>,
        resource: ResourceHandle,
        format: Format,
        bind: u32,
        width: u32,
        height: u32,
        planes: &[Plane],
        modifier: u64,
        wire: &[u32],
    ) -> Result<(), Fault> {
        let cmd = Cmd::PipeResourceSetType;
        if host.slot(cmd, resource)?.resource().is_some() {
            return Ok(());
        }
        let args = resource::Args {
            target: TextureTarget::Texture2d,
            format,
            bind: resource::Bind(bind),
            width,
            height,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: resource::ResourceFlags(0),
        };
        let Some(resource::Slot::Untyped(untyped)) = host.resources.remove(&resource) else {
            unreachable!("the slot was read as untyped a statement ago, under one borrow");
        };
        // Asked here and not held: the bytes are the VMM's or the exporter's, and the source
        // borrows the table for this call only.
        let pixels = host.guest.blob_pixels(host.ctx, resource);
        if let Some(src) = &pixels {
            host.traces.stream.blob_bytes(resource, || whole_source(src));
        }
        match untyped.upgrade(
            host.gl,
            host.winsys,
            host.features,
            host.formats,
            host.limits,
            args,
            pixels.as_ref(),
            planes,
            modifier,
            host.batch,
        ) {
            Ok(mut res) => {
                res.typed_by = Some(wire.to_vec());
                host.resources.insert(resource, resource::Slot::Resource(Box::new(res)));
                Ok(())
            }
            Err((untyped, why)) => {
                host.resources.insert(resource, resource::Slot::Untyped(untyped));
                Err(Fault::RefusedResource { cmd, handle: resource, why })
            }
        }
    }

    /// `vrend_clear_texture`, the GLES leg: `glClearTexSubImageEXT`, with BGRA's bytes swapped.
    fn clear_texture(
        &mut self,
        host: &mut Host<'_>,
        resource: ResourceHandle,
        level: u32,
        region: Box3,
        data: [u32; 4],
    ) -> Result<(), Fault> {
        let cmd = Cmd::ClearTexture;
        trace_scanout_write(host, cmd, "clear_texture", resource, None);
        let res = host.resource(cmd, resource)?;
        let Storage::Texture(t) = &res.storage else {
            return Err(Fault::IllegalResource { cmd, handle: resource });
        };
        let entry =
            res.entry(host.formats).ok_or(Fault::IllegalFormat { cmd, format: res.args.format })?;
        let mut bytes: Vec<u8> = data.iter().flat_map(|w| w.to_le_bytes()).collect();
        if entry.stores_bgra_as_rgba() {
            bytes.swap(0, 2);
        }
        if !host.has(Feature::clear_texture) {
            return Err(Fault::NoFeature { cmd, feature: Feature::clear_texture });
        }
        host.gl.clear_tex_sub_image(
            t.name,
            level as GLint,
            [region.x, region.y, region.z],
            [region.width, region.height, region.depth],
            entry.gl.glformat,
            entry.gl.gltype,
            &bytes,
        );
        Ok(())
    }
}

// ---- queries ----

impl Context {
    fn query(&self, cmd: Cmd, h: ObjectHandle) -> Result<&Query, Fault> {
        match self.sub().objects.get(&h) {
            Some(Object::Query(q)) => Ok(q),
            _ => Err(Fault::IllegalHandle { cmd, handle: h }),
        }
    }

    fn begin_query(&mut self, host: &mut Host<'_>, h: ObjectHandle) -> Result<(), Fault> {
        let cmd = Cmd::BeginQuery;
        let q = self.query(cmd, h)?;
        if q.index > 0 && !host.has(Feature::transform_feedback3) {
            return Err(Fault::NoFeature { cmd, feature: Feature::transform_feedback3 });
        }
        if q.gl_type == GL_TIMESTAMP_EXT || q.gl_type == 0 {
            return Ok(());
        }
        if q.index > 0 {
            host.gl.begin_query_indexed(q.gl_type, q.index, q.id);
        } else {
            host.gl.begin_query(q.gl_type, q.id);
        }
        Ok(())
    }

    fn end_query(&mut self, host: &mut Host<'_>, h: ObjectHandle) -> Result<(), Fault> {
        let cmd = Cmd::EndQuery;
        let q = self.query(cmd, h)?;
        if q.index > 0 && !host.has(Feature::transform_feedback3) {
            return Err(Fault::NoFeature { cmd, feature: Feature::transform_feedback3 });
        }
        // A timestamp has nothing to end: the END_QUERY is the moment it records. `create_query`
        // admits one only on a driver with timer queries, so the entry point is there.
        if q.gl_type == GL_TIMESTAMP_EXT {
            host.gl.query_timestamp(q.id);
            return Ok(());
        }
        if q.gl_type == 0 {
            return Ok(());
        }
        if q.index > 0 {
            host.gl.end_query_indexed(q.gl_type, q.index);
        } else {
            host.gl.end_query(q.gl_type);
        }
        Ok(())
    }

    /// `vrend_get_query_result_qbo`: have the GPU write the query's result -- or, for index -1,
    /// whether it is available -- into a buffer at `offset`, as a word of `width`.
    #[allow(clippy::too_many_arguments)]
    fn get_query_result_qbo(
        &mut self,
        host: &mut Host<'_>,
        h: ObjectHandle,
        buffer: ResourceHandle,
        wait: bool,
        width: QueryValueType,
        offset: u32,
        index: i32,
    ) -> Result<(), Fault> {
        let cmd = Cmd::GetQueryResultQbo;
        if !host.has(Feature::qbo) {
            return Err(Fault::NoFeature { cmd, feature: Feature::qbo });
        }
        let q = self.query(cmd, h)?;
        // A counter is faked only where the driver has no occlusion counters, which every
        // driver with query buffers has: the C's scaled copy for that case is never reached.
        assert!(!q.fake_samples_passed, "a host with query buffers counts occlusion samples");
        let id = q.id;
        let Storage::Buffer { name, .. } = host.resource(cmd, buffer)?.storage else {
            return Err(Fault::IllegalResource { cmd, handle: buffer });
        };
        let pname = match (index, wait) {
            (-1, _) => GL_QUERY_RESULT_AVAILABLE,
            (_, true) => GL_QUERY_RESULT,
            (_, false) => GL_QUERY_RESULT_NO_WAIT,
        };
        let width = match width {
            QueryValueType::I32 => QueryWord::I32,
            QueryValueType::U32 => QueryWord::U32,
            QueryValueType::I64 => QueryWord::I64,
            QueryValueType::U64 => QueryWord::U64,
        };
        let gl = host.gl;
        gl.bind_buffer(GL_QUERY_BUFFER, Some(name));
        gl.query_object_into_buffer(id, pname, width, offset);
        gl.bind_buffer(GL_QUERY_BUFFER, None);
        Ok(())
    }

    /// `vrend_get_query_result`: when the result is ready, write `virgl_host_query_state`
    /// into the query's buffer, and otherwise park the query until it is.
    ///
    /// The guest sends this once, at end-query, and is never going to ask again: it waits for
    /// the fence behind the request and then reads the buffer. So a parked query is answered by
    /// [`Context::answer_parked`], which the renderer runs before any fence covering it retires.
    fn get_query_result(
        &mut self,
        host: &mut Host<'_>,
        h: ObjectHandle,
        _wait: bool,
    ) -> Result<(), Fault> {
        let answered = answer_query(host, self.sub(), h)?;
        let parked = &mut self.sub_mut().unanswered;
        if answered {
            parked.retain(|p| *p != h);
        } else if !parked.contains(&h) {
            parked.push(h);
        }
        Ok(())
    }

    /// Whether any sub-context holds a query whose result has not been written yet.
    pub fn has_unanswered_queries(&self) -> bool {
        self.subs.iter().any(|(_, sub)| !sub.unanswered.is_empty())
    }

    /// `vrend_renderer_check_queries` for this context: answer every parked query whose result
    /// is ready now, each in the GL context that owns it, and keep the rest.
    ///
    /// A query that no longer resolves -- destroyed, or its buffer gone -- is dropped rather than
    /// faulted: nothing the guest sent just now was wrong, and there is no one left to answer.
    pub fn answer_parked(&mut self, host: &mut Host<'_>) {
        for (id, sub) in self.subs.iter_mut() {
            if sub.unanswered.is_empty() {
                continue;
            }
            host.make_current(id, &sub.gl_ctx);
            let parked = std::mem::take(&mut sub.unanswered);
            sub.unanswered = parked
                .into_iter()
                .filter(|h| matches!(answer_query(host, sub, *h), Ok(false)))
                .collect();
        }
    }

    /// `vrend_renderer_pipe_resource_get_layout`: write `virgl_resource_layout` for `target`
    /// into `out`.
    ///
    /// What lets the guest describe a shared texture truthfully. Without an answer its virgl
    /// driver assumes `LINEAR` at a stride of its own computing, and an importer handed that
    /// description of a texture the driver tiled samples the wrong bytes -- or, where the
    /// importer checks, refuses it. The answer is the exported surface's layout, which is the
    /// driver's own; a resource with no surface answers zeros, which the guest reads as "keep
    /// your own guess", and that guess is right for storage no descriptor of ever leaves the host.
    ///
    /// `out` is a staging buffer the guest reads back, so the reply goes where a query result
    /// does: into the shadow and into the guest's pages, with the two marked as agreeing or not.
    fn get_pipe_resource_layout(
        &mut self,
        host: &mut Host<'_>,
        out: ResourceHandle,
        target: ResourceHandle,
    ) -> Result<(), Fault> {
        let cmd = Cmd::GetPipeResourceLayout;
        let layout = host.resource(cmd, target)?.surface().and_then(|s| s.exported_layout());
        reply_into(host, cmd, out, &resource_layout_reply(layout.as_ref()))
    }

    /// `vrend_renderer_get_meminfo`: the host's memory, as `GL_NVX_gpu_memory_info` and
    /// `GL_ATI_meminfo` report it, written into the guest's `out`. The guest asks only when its
    /// caps said the host has one of the two; a field neither fills is zero, where the C leaves
    /// whatever the guest's buffer held.
    fn get_memory_info(&mut self, host: &mut Host<'_>, out: ResourceHandle) -> Result<(), Fault> {
        let cmd = Cmd::GetMemoryInfo;
        self.make_current(host);
        let gl = host.gl;
        // total_device, avail_device, total_staging, avail_staging, device_evicted,
        // device_evictions: `struct virgl_memory_info`, in KiB as both extensions count.
        let mut info = [0u32; 6];
        if host.has(Feature::nvx_gpu_memory_info) {
            let device = gl.get_integer(GL_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX);
            let total = gl.get_integer(GL_GPU_MEMORY_INFO_TOTAL_AVAILABLE_MEMORY_NVX);
            info[0] = device as u32;
            info[2] = total.wrapping_sub(device) as u32;
            info[5] = gl.get_integer(GL_GPU_MEMORY_INFO_EVICTION_COUNT_NVX) as u32;
            info[4] = gl.get_integer(GL_GPU_MEMORY_INFO_EVICTED_MEMORY_NVX) as u32;
        }
        if host.has(Feature::ati_meminfo) {
            let free = gl.vbo_free_memory_ati();
            info[1] = free[0] as u32;
            info[3] = free[2] as u32;
        }
        let reply: Vec<u8> = info.iter().flat_map(|w| w.to_le_bytes()).collect();
        reply_into(host, cmd, out, &reply)
    }
}

/// Write `reply` to the start of the guest's resource `out`: into its guest pages, and into its
/// host shadow when it has one, so a later read of either sees it. A resource the reply fits in
/// neither is the guest's mistake, and the C's answer to it: the resource is illegal for `cmd`.
fn reply_into(
    host: &mut Host<'_>,
    cmd: Cmd,
    out: ResourceHandle,
    reply: &[u8],
) -> Result<(), Fault> {
    let ctx = host.ctx;
    let guest = host.guest;
    let res = host.resource_mut(cmd, out)?;
    let mut wrote_shadow = false;
    if let Storage::Host(shadow) = &mut res.storage
        && shadow.bytes().len() >= reply.len()
    {
        shadow.bytes_mut()[..reply.len()].copy_from_slice(reply);
        wrote_shadow = true;
    }
    let delivered = guest.pages(ctx, out).is_some_and(|pages| pages.copy_in(0, reply));
    if let Storage::Host(shadow) = &mut res.storage {
        if delivered {
            shadow.mirrored();
        } else if wrote_shadow {
            shadow.unmirrored();
        }
    }
    if !delivered && !wrote_shadow {
        return Err(Fault::IllegalResource { cmd, handle: out });
    }
    Ok(())
}

/// `struct virgl_resource_layout`, as the guest's virgl driver reads it back.
///
/// Eighty bytes: the modifier, a plane count and a reserved word, then four planes of offset,
/// stride and size. Zeros for no layout, which is the C's reply for a resource with no GBM buffer.
/// A plane's size is the distance to the next plane's offset, and the last plane's runs to the end
/// of the allocation -- the guest reads only the modifier and the first stride, and the sizes are
/// filled so the struct says nothing the layout does not.
fn resource_layout_reply(layout: Option<&crate::surface::Layout>) -> [u8; 80] {
    let mut out = [0u8; 80];
    let Some(l) = layout else { return out };
    let planes: &[crate::surface::PlaneLayout] = &l.planes;
    out[0..8].copy_from_slice(&l.modifier.to_le_bytes());
    out[8..12].copy_from_slice(&(planes.len() as u32).to_le_bytes());
    for (i, p) in planes.iter().enumerate() {
        let end = planes.get(i + 1).map_or(l.alloc_size, |next| next.offset);
        let size = u32::try_from(end.saturating_sub(p.offset)).unwrap_or(u32::MAX);
        let at = 16 + i * 16;
        out[at..at + 8].copy_from_slice(&p.offset.to_le_bytes());
        out[at + 8..at + 12].copy_from_slice(&p.pitch.to_le_bytes());
        out[at + 12..at + 16].copy_from_slice(&size.to_le_bytes());
    }
    out
}

// ---- transfers ----

impl Context {
    fn info(t: &Transfer, offset: u64, synchronized: bool) -> Info {
        Info {
            level: t.level,
            stride: t.stride,
            layer_stride: t.layer_stride,
            offset,
            region: t.region,
            synchronized,
        }
    }

    /// `vrend_renderer_transfer_iov` from the stream: the resource's own pages.
    fn transfer3d(
        &mut self,
        host: &mut Host<'_>,
        t: Transfer,
        offset: u32,
        direction: TransferDirection,
    ) -> Result<(), Fault> {
        let cmd = Cmd::Transfer3d;
        if direction == TransferDirection::ToHost {
            trace_scanout_write(host, cmd, "transfer3d", t.resource, None);
        }
        let guest = host.guest;
        let ctx = host.ctx;
        let formats = host.formats;
        let features = host.features;
        let gl = host.gl;
        let Some(pages) = guest.pages(ctx, t.resource) else {
            return Err(Fault::IllegalResource { cmd, handle: t.resource });
        };
        let began = host.tally.mark();
        let stream = &host.traces.stream;
        let (res, bound, staging) = host.resource_to_transfer(cmd, t.resource)?;
        let info = Self::info(&t, offset as u64, false);
        let source = pages.source();
        let recorded = (direction == TransferDirection::ToHost).then_some(&source);
        transfer::record(stream, Some(ctx), t.resource, res, &info, recorded);
        let bytes = transfer::box_bytes(res, &info);
        let r = match direction {
            TransferDirection::ToHost => transfer::write(
                gl,
                bound,
                formats,
                staging,
                res,
                Some(&pages),
                &pages.source(),
                &info,
            ),
            TransferDirection::FromHost => transfer::read(
                gl,
                bound,
                features,
                formats,
                staging,
                res,
                Some(&pages),
                &pages,
                &info,
            ),
        };
        host.tally.transfer(began, TransferDoor::Stream, bytes);
        r.map_err(|error| Fault::Transfer { cmd, error })
    }

    /// `vrend_renderer_copy_transfer3d` and `_from_host`: the staging resource's pages.
    fn copy_transfer3d(
        &mut self,
        host: &mut Host<'_>,
        direction: CopyDirection,
        t: Transfer,
        staging: ResourceHandle,
        staging_offset: u32,
        synchronized: bool,
    ) -> Result<(), Fault> {
        let cmd = Cmd::CopyTransfer3d;
        let guest = host.guest;
        let ctx = host.ctx;
        let formats = host.formats;
        let features = host.features;
        let gl = host.gl;
        let Some(staging_pages) = guest.pages(ctx, staging) else {
            return Err(Fault::IllegalResource { cmd, handle: staging });
        };
        let own = guest.pages(ctx, t.resource);
        let began = host.tally.mark();
        let stream = &host.traces.stream;
        let (res, bound, staging) = host.resource_to_transfer(cmd, t.resource)?;
        let info = Self::info(&t, staging_offset as u64, synchronized);
        // Only a copy to the host is recorded, as the C records it: the replayer feeds its bytes
        // to the staging resource the command names.
        if direction == CopyDirection::ToHost {
            let source = staging_pages.source();
            transfer::record(stream, Some(ctx), t.resource, res, &info, Some(&source));
        }
        let bytes = transfer::box_bytes(res, &info);
        let r = match direction {
            CopyDirection::ToHost => transfer::write(
                gl,
                bound,
                formats,
                staging,
                res,
                own.as_ref(),
                &staging_pages.source(),
                &info,
            ),
            CopyDirection::FromHost => transfer::read(
                gl,
                bound,
                features,
                formats,
                staging,
                res,
                own.as_ref(),
                &staging_pages,
                &info,
            ),
        };
        host.tally.transfer(began, TransferDoor::Stream, bytes);
        r.map_err(|error| Fault::Transfer { cmd, error })
    }

    /// `vrend_transfer_inline_write`: the bytes are in the command.
    fn inline_write(
        &mut self,
        host: &mut Host<'_>,
        t: Transfer,
        data: &[u32],
    ) -> Result<(), Fault> {
        let cmd = Cmd::ResourceInlineWrite;
        let guest = host.guest;
        let ctx = host.ctx;
        let formats = host.formats;
        let gl = host.gl;
        let bytes: Vec<u8> = data.iter().flat_map(|w| w.to_le_bytes()).collect();
        let span = HostSpan::new(&bytes);
        let own = guest.pages(ctx, t.resource);
        let began = host.tally.mark();
        let (res, bound, staging) = host.resource_to_transfer(cmd, t.resource)?;
        let info = Self::info(&t, 0, false);
        let bytes = transfer::box_bytes(res, &info);
        let r =
            transfer::write(gl, bound, formats, staging, res, own.as_ref(), &span.source(), &info);
        host.tally.transfer(began, TransferDoor::Stream, bytes);
        r.map_err(|error| Fault::Transfer { cmd, error })
    }
}

/// Video handlers: the guest's codecs and decode targets, and the frames they decode.
///
/// What is here is resolution and nothing else -- every handle the wire carries is turned into
/// the thing it names, once, and [`video::Video`] never sees a handle it would have to look up
/// again later. That is the whole division: this module can reach the resource table and that
/// one cannot, so the lifetime question is settled here or not at all.
impl Context {
    fn create_video_codec(
        &mut self,
        host: &mut Host<'_>,
        codec: proto::VideoCodec,
        wire: &[u32],
    ) -> Result<(), Fault> {
        let at = Retained::new(self.seq.advance(), wire);
        // A journal holds an encoding codec only where one was offered. The host it is rebuilt on
        // may offer none, and the guest still has its codec: every frame of it fails, which a
        // program is ready for, where a codec that is not there would cost it its context.
        let encodes = host.encoder.is_some() || self.replay.is_some();
        let made = self.video.create_codec(at, &codec, host.video, encodes);
        video_result(Cmd::CreateVideoCodec, made)
    }

    /// ENCODE_BITSTREAM: take the picture as it stands and queue it for the encoder.
    ///
    /// The whole of a frame: the codec's BEGIN_FRAME and END_FRAME add nothing to it, so a
    /// snapshot that falls between the three loses nothing.
    ///
    /// What is wrong with the command itself -- a handle that names nothing, buffers that cannot
    /// hold an answer -- is the context's fault. What is wrong with the *frame* is answered in its
    /// feedback, and the program that sent it goes on.
    fn encode_bitstream(
        &mut self,
        host: &mut Host<'_>,
        codec: VideoCodecHandle,
        source: VideoBufferHandle,
        destination: ResourceHandle,
        descriptor: ResourceHandle,
        feedback: ResourceHandle,
    ) -> Result<(), Fault> {
        let cmd = Cmd::EncodeBitstream;
        // What has landed is holding coded bytes, and a guest that never asks for a fence would
        // pile them up.
        self.deliver_encodes(host);
        let descriptor = self.read_guest_bytes(
            host,
            cmd,
            descriptor,
            u32::try_from(encoder::DESCRIPTOR_BYTES).expect("the descriptor fits a u32"),
            false,
        )?;
        let coded = answerable(host, cmd, destination, 1)?;
        let room = host.resource(cmd, destination)?.args.width;
        let feedback = answerable(host, cmd, feedback, encoder::FEEDBACK_BYTES)?;
        if coded.handle() == feedback.handle() {
            return Err(Fault::OutOfRange { cmd, what: "one buffer for a frame and its feedback" });
        }
        host.gl.active_texture(host.scratch_unit());
        let (codec, source) =
            self.video.to_encode(codec, source).map_err(|why| Fault::Video { cmd, why })?;
        let landing = match take_frame(host, codec, source, &descriptor, room as usize) {
            Ok(landing) => {
                codec.accept();
                landing
            }
            Err(why) => {
                if codec.refuse() {
                    eprintln!("[virglrs] video encode: a frame was not encoded: {why}");
                }
                if self.encodes.len() >= encoder::MOST_OWED {
                    write_later(host, &feedback, &encoder::feedback(None));
                    return Ok(());
                }
                encoder::Landing::failed()
            }
        };
        self.encodes.push_back(Encode { landing, coded, feedback });
        Ok(())
    }

    /// CREATE_VIDEO_BUFFER: resolve every plane resource into a share of its texture.
    ///
    /// The resolution is the point. The C stores the plane's resource *handle* and looks it up
    /// again when a picture arrives, which is a lookup the guest can empty by freeing the plane
    /// mid-decode -- and the C's own delivery path logs "res not found" and drops the plane when
    /// it does. A share cannot be emptied.
    ///
    /// Two shapes arrive here, told apart by the resources themselves. A composite target is one
    /// plane-backed resource sent once per plane -- mesa builds the command from
    /// `plane_views[i]->texture`, and every plane view of a composite names the same texture --
    /// so seeing that resource in the first slot settles it. Anything else is the per-plane
    /// shape, a resource each.
    fn create_video_buffer(
        &mut self,
        host: &mut Host<'_>,
        target: &proto::VideoBuffer,
        wire: &[u32],
    ) -> Result<(), Fault> {
        let planes = &target.planes;
        let cmd = Cmd::CreateVideoBuffer;
        let at = Retained::new(self.seq.advance(), wire);
        if let Some(&first) = planes.first()
            && host.resource(cmd, first)?.planes().is_some()
        {
            // Every slot must name that one resource. Mesa sends nothing else, and a target
            // whose planes were split across a composite and something else has no delivery
            // that is right -- writing the composite's surface would leave the other resource
            // holding a stale plane, with nothing to say so.
            if planes.iter().any(|&plane| plane != first) {
                return video_result(
                    cmd,
                    Err(video::Refusal::Malformed(
                        "a composite decode target sharing its planes with another resource",
                    )),
                );
            }
            let texture = host
                .resource(cmd, first)?
                .texture()
                .ok_or(Fault::UntypedResource { cmd, handle: first })?
                .clone();
            let destination = video::Destination::Composite(texture);
            return video_result(cmd, self.video.create_buffer(at, target, destination));
        }

        #[cfg(target_os = "macos")]
        for &plane in planes {
            self.promote_plane(host, cmd, plane)?;
        }
        let mut resolved = Vec::with_capacity(planes.len());
        for &plane in planes {
            let resource = host.resource(cmd, plane)?;
            let texture =
                resource.texture().ok_or(Fault::UntypedResource { cmd, handle: plane })?.clone();
            // The GL triple comes from how the resource was actually created, never from the
            // decoded plane's size: an R8 luma plane and an RG8 chroma plane are the same bytes
            // at different widths, and a guessed format uploads them silently wrong.
            let format = resource.args.format;
            let entry = resource.entry(host.formats).ok_or(Fault::IllegalFormat { cmd, format })?;
            let description = format.describe().ok_or(Fault::IllegalFormat { cmd, format })?;
            resolved.push(
                video::Plane::new(
                    texture,
                    entry.gl,
                    description.block_bytes(),
                    resource.args.width,
                    resource.args.height,
                )
                .ok_or(Fault::IllegalFormat { cmd, format })?,
            );
        }
        video_result(
            cmd,
            self.video.create_buffer(at, target, video::Destination::PerPlane(resolved)),
        )
    }

    /// Make a video buffer's plane a surface ([`resource::Resource::promote_to_surface`]) before
    /// the buffer takes hold of its texture. The views made of the plane need nothing done: the
    /// objects they sample through live on the texture, so they die with the old storage, and the
    /// next bind in any context mints them over the surface.
    #[cfg(target_os = "macos")]
    fn promote_plane(
        &mut self,
        host: &mut Host<'_>,
        cmd: Cmd,
        plane: ResourceHandle,
    ) -> Result<(), Fault> {
        let (gl, winsys, features, formats, budget) =
            (host.gl, host.winsys, host.features, host.formats, host.budget);
        host.resource_mut(cmd, plane)?.promote_to_surface(gl, winsys, features, formats, budget);
        Ok(())
    }

    /// DECODE_BITSTREAM: read the descriptor and the bitstream out of the guest's own pages.
    ///
    /// Out of the *pages*, not out of the host mirror, because the guest writes both directly
    /// and sends no transfer for either -- the host copy is only whatever a previous read left
    /// there.
    ///
    /// The wire carries the bitstream as a resource handle beside a length, which is a pair the
    /// layers below must never see: what reaches [`video::Video`] is a slice, reconciled here
    /// against the resource that is supposed to hold it.
    fn decode_bitstream(
        &mut self,
        host: &mut Host<'_>,
        codec: VideoCodecHandle,
        target: VideoBufferHandle,
        descriptor: ResourceHandle,
        buffer: ResourceHandle,
        buffer_size: u32,
    ) -> Result<(), Fault> {
        let cmd = Cmd::DecodeBitstream;
        let descriptor = self.read_guest_bytes(
            host,
            cmd,
            descriptor,
            u32::try_from(video::DESCRIPTOR_BYTES).expect("the descriptor prefix fits a u32"),
            false,
        )?;
        let bitstream = self.read_guest_bytes(host, cmd, buffer, buffer_size, true)?;
        let importer = video::gpu_importer(host.winsys, host.features);
        let env = video::Env {
            gl: host.gl,
            importer: importer.as_ref(),
            unsettled: host.unsettled,
            budget: host.budget,
        };
        let out = self.video.decode_bitstream(&env, codec, target, &descriptor, &bitstream);
        video_result(cmd, out)
    }

    /// The first `want` bytes of a resource's guest pages.
    ///
    /// `exact` says what a resource smaller than `want` means. For the bitstream it is the guest
    /// declaring a length its own buffer cannot hold, which is refused; for the descriptor it is
    /// only a guest that wrote less of a fixed prefix than the prefix has room for, which is
    /// allowed and reads as zeros.
    fn read_guest_bytes(
        &self,
        host: &Host<'_>,
        cmd: Cmd,
        handle: ResourceHandle,
        want: u32,
        exact: bool,
    ) -> Result<Vec<u8>, Fault> {
        let resource = host.resource(cmd, handle)?;
        let capacity = resource.args.width;
        if exact && want > capacity {
            return Err(Fault::OutOfRange { cmd, what: "the declared bitstream length" });
        }
        let mut bytes = vec![0u8; want.min(capacity) as usize];
        if bytes.is_empty() {
            return Ok(bytes);
        }
        let pages =
            host.guest.pages(host.ctx, handle).ok_or(Fault::IllegalResource { cmd, handle })?;
        if !pages.copy_out(0, &mut bytes) {
            // The size came from the descriptor and the bytes come from guest memory, and the
            // two fail independently: pages shorter than the resource they back is the guest
            // having attached less than it declared.
            return Err(Fault::OutOfRange { cmd, what: "the attached pages" });
        }
        Ok(bytes)
    }
}

/// Check one frame against what it asks for and queue it. The error is why it failed, for the log.
fn take_frame(
    host: &mut Host<'_>,
    codec: &mut encoder::Codec,
    source: &video::Buffer,
    descriptor: &[u8],
    room: usize,
) -> Result<Arc<encoder::Landing>, String> {
    let service = host.encoder.as_deref_mut().ok_or("this host has no encoder")?;
    let request = encoder::Request::read(descriptor, codec, service.offer())
        .map_err(|why| why.to_string())?;
    let planes = source.source(host.gl).ok_or("the picture is not NV12")?;
    let around = encoder::Around {
        gl: host.gl,
        winsys: host.winsys,
        version: host.version,
        share: host.share,
        budget: host.budget,
    };
    service.encode(around, codec, request, planes, room)
}

/// A buffer an answer of at least `least` bytes will be written into later.
///
/// Asked while the command runs, when the guest can still be told that it cannot be: a buffer, not
/// a texture, with room and with pages of its own.
fn answerable(
    host: &mut Host<'_>,
    cmd: Cmd,
    handle: ResourceHandle,
    least: usize,
) -> Result<resource::Address, Fault> {
    let least = least as u64;
    let paged = host.guest.pages(host.ctx, handle).is_some_and(|pages| pages.len() >= least);
    let res = host.resource_mut(cmd, handle)?;
    if matches!(res.storage, Storage::Texture(_)) || !paged {
        return Err(Fault::IllegalResource { cmd, handle });
    }
    if u64::from(res.args.width) < least {
        return Err(Fault::OutOfRange { cmd, what: "the buffer an encode answers into" });
    }
    Ok(res.address(handle))
}

/// Write `bytes` to the start of the buffer `to` was made for: into the guest's pages, which is
/// what the guest reads, and into the host's own copy where there is one, so that the two agree.
/// Whether both have them.
///
/// Nothing is written to a buffer that has gone, or to the one that has its handle now.
fn write_later(host: &mut Host<'_>, to: &resource::Address, bytes: &[u8]) -> bool {
    let (ctx, handle) = (host.ctx, to.handle());
    let guest = host.guest;
    if !guest.attached(ctx, handle) {
        return false;
    }
    let Some(res) = host.resources.get_mut(&handle).and_then(resource::Slot::resource_mut) else {
        return false;
    };
    // The guest's own size for the buffer bounds the write as well as its pages do, since what it
    // attached may run past what it said.
    if !to.names(res) || bytes.len() > res.args.width as usize {
        return false;
    }
    if !guest.pages(ctx, handle).is_some_and(|pages| pages.copy_in(0, bytes)) {
        return false;
    }
    match &mut res.storage {
        Storage::Host(shadow) => {
            if let Some(copy) = shadow.bytes_mut().get_mut(..bytes.len()) {
                copy.copy_from_slice(bytes);
            }
            shadow.mirrored();
        }
        Storage::Buffer { name, .. } => return write_buffer(host.gl, *name, bytes),
        Storage::Guest => {}
        Storage::Texture(_) => unreachable!("`answerable` addresses no texture"),
    }
    true
}

/// Write `bytes` to the start of buffer `name`, through a scratch copy: a buffer the guest asked to
/// have mapped is an immutable store that takes no `glBufferSubData`, and is perhaps mapped already
/// and not to be mapped again. No draw reads from the binding points used.
fn write_buffer(gl: &Gl, name: BufferName, bytes: &[u8]) -> bool {
    let scratch = gl.gen_buffer();
    gl.drain_errors();
    gl.bind_buffer(GL_COPY_READ_BUFFER, Some(scratch));
    gl.bind_buffer(GL_COPY_WRITE_BUFFER, Some(name));
    let written = gl.buffer_data(GL_COPY_READ_BUFFER, bytes, GL_STREAM_DRAW)
        && gl.copy_buffer_sub_data(0, 0, bytes.len());
    gl.bind_buffer(GL_COPY_READ_BUFFER, None);
    gl.bind_buffer(GL_COPY_WRITE_BUFFER, None);
    gl.delete_buffer(scratch);
    written && gl.drain_errors() == GL_NO_ERROR
}

/// Turn a video refusal into a fault, or into the silence a lost frame gets.
///
/// A host that would not decode a frame is not the guest's fault and does not poison its
/// context: the frame is gone, the log said so, and the stream carries on to the next one.
fn video_result(cmd: Cmd, result: Result<(), video::Refusal>) -> Result<(), Fault> {
    match result {
        Ok(()) | Err(video::Refusal::HostRefusedFrame) => Ok(()),
        Err(why) => Err(Fault::Video { cmd, why }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each of gallium's barrier bits asks for its own GL barrier, as the guest's Mesa numbers
    /// them: a shader-buffer barrier is the atomic-counter and storage barrier, not the element
    /// array's, and only the whole set is `GL_ALL_BARRIER_BITS`.
    #[test]
    fn each_gallium_barrier_bit_asks_for_its_own_gl_barrier() {
        let desktop = Features::probe(Api::Gl(46), std::iter::empty());
        let gles = Features::probe(Api::Gles(32), std::iter::empty());
        let shader_buffer = GL_ATOMIC_COUNTER_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT;
        assert_eq!(barrier_bits(1 << 1, &desktop), shader_buffer);
        assert_eq!(barrier_bits(1 << 2, &desktop), GL_QUERY_BUFFER_BARRIER_BIT);
        assert_eq!(barrier_bits(1 << 2, &gles), 0, "no query buffers on GLES");
        assert_eq!(barrier_bits(1 << 3, &desktop), GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT);
        assert_eq!(barrier_bits(1 << 6, &desktop), GL_COMMAND_BARRIER_BIT);
        assert_eq!(barrier_bits(1 << 8, &desktop), GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        assert_eq!(barrier_bits(1 << 11, &desktop), 0, "a global buffer has no GL barrier");
        assert_eq!(barrier_bits(1 << 13, &desktop), GL_TEXTURE_UPDATE_BARRIER_BIT);
        assert_eq!(barrier_bits((1 << 14) - 1, &desktop), GL_ALL_BARRIER_BITS);
        assert_eq!(barrier_bits(u32::MAX, &gles), GL_ALL_BARRIER_BITS);
    }

    /// The layout reply is the C's struct, byte for byte, and says nothing for storage with none.
    ///
    /// The guest reads the modifier at 0 and the first plane's stride at 24, and takes a zero
    /// stride as "no answer" -- so a reply that put either anywhere else would leave every shared
    /// texture described as `LINEAR`, which is exactly what this command exists to correct.
    #[test]
    fn a_resource_layout_reply_is_the_guests_struct() {
        use crate::surface::{Layout, PlaneLayout, PlaneLayouts};

        assert_eq!(resource_layout_reply(None), [0u8; 80], "no layout is all zeros");

        let x_tiled = 0x0100_0000_0000_0001u64;
        let layout = Layout {
            width: 1280,
            height: 656,
            fourcc: 0x3432_5258,
            modifier: x_tiled,
            planes: PlaneLayouts::new(&[
                PlaneLayout { offset: 0, pitch: 5120 },
                PlaneLayout { offset: 3_440_640, pitch: 2560 },
            ])
            .expect("two planes fit"),
            alloc_size: 4_194_304,
        };
        let r = resource_layout_reply(Some(&layout));
        let u64_at = |at: usize| u64::from_le_bytes(r[at..at + 8].try_into().unwrap());
        let u32_at = |at: usize| u32::from_le_bytes(r[at..at + 4].try_into().unwrap());
        assert_eq!(u64_at(0), x_tiled, "modifier");
        assert_eq!(u32_at(8), 2, "plane count");
        assert_eq!(u32_at(12), 0, "reserved");
        assert_eq!((u64_at(16), u32_at(24), u32_at(28)), (0, 5120, 3_440_640), "plane 0");
        assert_eq!((u64_at(32), u32_at(40), u32_at(44)), (3_440_640, 2560, 753_664), "plane 1");
        assert!(r[48..].iter().all(|b| *b == 0), "planes past the count stay zero");
    }

    /// The immutable texture every route test is about.
    const VIEWABLE: Immutable = Immutable::unbacked(TextureName::unbacked(7));

    /// An ordinary immutable texture: both needs go to a view, which is what the C does for the
    /// first and what the `vl_compositor` fix added for the second.
    const ORDINARY: ViewNeed = ViewNeed {
        reinterprets: false,
        private: false,
        supports_view: true,
        has_image: false,
        can_view: Some(VIEWABLE),
    };

    /// An IOSurface-backed BGR* texture: `glTextureView` over it is `GL_RGBA8` over BGRA8 storage
    /// and the driver refuses, so the only object it can have is a second import of its image.
    const UNVIEWABLE: ViewNeed = ViewNeed { supports_view: false, has_image: true, ..ORDINARY };

    /// A texture whose storage is an imported EGL image, in a format GL can name. It reports
    /// itself viewable and is immutable-format by the driver's own answer, and `glTextureView`
    /// over it is refused all the same: the storage is what decides.
    const IMPORTED: ViewNeed = ViewNeed { has_image: true, ..ORDINARY };

    #[test]
    fn a_view_that_asks_for_nothing_shares_the_texture() {
        assert_eq!(view_route(ORDINARY), Route::Shared);
        assert_eq!(view_route(UNVIEWABLE), Route::Shared);
    }

    /// The regression. A swizzle is per-view state GL keeps on the texture, so the view needs an
    /// object -- but not a *view* object, and asking for one here poisons the context for the
    /// rest of its life. A compositor sampling a Vulkan client's alpha-less swapchain image is
    /// exactly this, and it stopped painting.
    #[test]
    fn a_swizzle_over_an_unviewable_texture_reimports_rather_than_viewing() {
        let n = ViewNeed { private: true, ..UNVIEWABLE };
        assert_eq!(view_route(n), Route::Reimport);
    }

    /// And the counter-pressure the reimport exists to preserve: on a texture that can be viewed,
    /// a swizzle still gets its own object. Sharing one is what let `vl_compositor`'s three
    /// broadcast swizzles overwrite each other into a picture in a single colour.
    #[test]
    fn a_swizzle_over_an_ordinary_texture_still_gets_an_object_of_its_own() {
        let n = ViewNeed { private: true, ..ORDINARY };
        assert_eq!(view_route(n), Route::View(VIEWABLE));
    }

    /// The regression, and the shape a compositor sampling a Vulkan client's window takes: an
    /// imported swapchain image at its own format, own target and full range, with only the
    /// `W -> One` swizzle every alpha-less format carries to serve. Nothing reinterprets, so the
    /// whole need is a private object -- and taking that as a view is refused, which ends the
    /// compositor's context rather than one draw.
    #[test]
    fn a_swizzle_over_an_imported_texture_reimports_rather_than_viewing() {
        let n = ViewNeed { private: true, ..IMPORTED };
        assert_eq!(view_route(n), Route::Reimport);
    }

    /// Reinterpreting is the one need a second import cannot serve -- it hands back the whole
    /// surface in its own format. Where a view can be taken it gets one; where it cannot, the
    /// reinterpretation goes unserved, and the private need is still met by an import when there
    /// is an image to import.
    #[test]
    fn reinterpreting_asks_for_a_view_only_where_one_can_be_taken() {
        assert_eq!(view_route(ViewNeed { reinterprets: true, ..ORDINARY }), Route::View(VIEWABLE));
        assert_eq!(view_route(ViewNeed { reinterprets: true, ..UNVIEWABLE }), Route::Shared);
        assert_eq!(view_route(ViewNeed { reinterprets: true, ..IMPORTED }), Route::Shared);
        let n = ViewNeed { reinterprets: true, private: true, ..IMPORTED };
        assert_eq!(view_route(n), Route::Reimport);
    }

    /// A host with no `glTextureView`, or a mutable texture, has no object to give: the shared
    /// texture is worse than a private one and far better than a refusal.
    #[test]
    fn a_host_that_cannot_view_falls_back_rather_than_refusing() {
        let n = ViewNeed { private: true, reinterprets: true, can_view: None, ..ORDINARY };
        assert_eq!(view_route(n), Route::Shared);
    }

    /// The compensation is a substitution on the sources, so a swizzle that broadcasts one
    /// channel follows it. This is the case a destination swap gets wrong, and the shape mesa's
    /// vl_compositor addresses a packed surface's colour planes with.
    #[test]
    fn undoing_the_bgra_swap_follows_a_broadcast_swizzle() {
        let red = GL_RED as GLint;
        let green = GL_GREEN as GLint;
        let blue = GL_BLUE as GLint;
        let alpha = GL_ALPHA as GLint;
        let one = GL_ONE as GLint;

        let mut broadcast_red = [red, red, red, one];
        undo_bgra_swap(&mut broadcast_red);
        assert_eq!(broadcast_red, [blue, blue, blue, one]);

        let mut broadcast_blue = [blue, blue, blue, one];
        undo_bgra_swap(&mut broadcast_blue);
        assert_eq!(broadcast_blue, [red, red, red, one]);

        // Green, alpha and the constants name no channel that moved.
        let mut untouched = [green, alpha, one, green];
        undo_bgra_swap(&mut untouched);
        assert_eq!(untouched, [green, alpha, one, green]);

        // On a permutation it agrees with exchanging the two destinations, which is what the
        // identity swizzle -- every desktop path -- takes.
        let mut identity = [red, green, blue, alpha];
        undo_bgra_swap(&mut identity);
        assert_eq!(identity, [blue, green, red, alpha]);
    }

    /// A context holding nothing, for the bookkeeping a described blob needs and no GL at all.
    fn bare() -> Context {
        Context {
            subs: Subs::default(),
            fault: None,
            video: video::Video::default(),
            owed: Vec::new(),
            replay: None,
            seq: Seq::default(),
            described: crate::Map::default(),
            in_flight: super::super::in_flight::Gate::new(super::super::in_flight::Bell::default()),
            encodes: VecDeque::new(),
        }
    }

    fn buffer_args(width: u32) -> resource::Args {
        resource::Args {
            target: TextureTarget::Buffer,
            format: Format::from_wire(64).expect("R8_UNORM"),
            bind: resource::Bind::VERTEX_BUFFER,
            width,
            height: 1,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: resource::ResourceFlags::MAP_PERSISTENT,
        }
    }

    #[test]
    fn a_described_blob_is_claimed_once_and_by_the_context_that_described_it() {
        let mut ctx = bare();
        let id = BlobId(7);
        ctx.describable(id).expect("nothing holds it yet");
        let mut res = Resource::unbacked(buffer_args(0x1000));
        res.described_by = Some(vec![1, 2, 3]);
        ctx.described.insert(id, res);

        // Describing it again would leave two allocations under one name, and the claim would
        // hand out whichever the container found first -- a guest reading memory it believes it
        // replaced.
        assert!(
            matches!(
                ctx.describable(id),
                Err(Fault::DescribedResource { why: NotDescribed::IdTaken, .. })
            ),
            "an id already described cannot be described again"
        );

        // Zero is the wire's "no blob": no CREATE_BLOB can ever name it, so an allocation parked
        // under it is one nothing can reach and nothing will free until the context dies.
        assert!(
            matches!(
                ctx.describable(BlobId(0)),
                Err(Fault::DescribedResource { why: NotDescribed::ReservedId, .. })
            ),
            "zero names nothing, so it may not name a described resource"
        );

        // Another id is another resource, and untouched by either refusal.
        ctx.describable(BlobId(8)).expect("a free id is free");

        // The claim takes. Leaving the entry behind would let a second CREATE_BLOB give a
        // second handle to one allocation, and the two handles would free it twice.
        let res = ctx.claim_described(id).expect("described");
        assert_eq!(res.args.width, 0x1000);
        assert_eq!(
            res.described_by.as_deref(),
            Some(&[1, 2, 3][..]),
            "the claim carries what described it, for a rebuild"
        );
        assert!(ctx.claim_described(id).is_none(), "and the id names nothing afterwards");
        assert!(ctx.describable(id).is_ok(), "so the guest may describe it again");
    }

    fn format(name: &str) -> Format {
        (0..FORMAT_MAX)
            .map(|n| Format::from_wire(n).unwrap())
            .find(|f| f.name() == name)
            .unwrap_or_else(|| panic!("no format {name}"))
    }

    fn element(name: &str) -> VertexElement {
        VertexElement {
            src_offset: 0,
            instance_divisor: 0,
            vertex_buffer_index: 0,
            src_format: format(name),
        }
    }

    #[test]
    fn a_bind_uses_only_a_resource_this_context_attached_and_something_typed() {
        let untyped = resource::Slot::Untyped(resource::Untyped::new(None));

        // Attached but untyped: there is no resource yet, and a bind that took one would be
        // binding storage whose format and extent nothing has stated.
        assert!(bindable(true, Some(&untyped)).is_none());

        // Not attached: another context's resource, whatever it holds. The table is global and
        // the attach list is what makes it per-context, so skipping the question reads across
        // the boundary it draws.
        assert!(bindable(false, Some(&untyped)).is_none());

        // And a handle naming nothing is nothing, attached or not.
        assert!(bindable(true, None).is_none());
        assert!(bindable(false, None).is_none());
    }

    #[test]
    fn a_vertex_element_takes_its_gl_type_from_the_first_channel() {
        let v = vertex_elements(
            Api::Gles(32),
            &[
                element("R32G32B32_FLOAT"),
                element("R8G8B8A8_UNORM"),
                element("R16G16_SINT"),
                element("R10G10B10A2_UNORM"),
                element("R11G11B10_FLOAT"),
            ],
        )
        .expect("every element has a type");
        let got: Vec<(GLenum, bool, GLint)> =
            v.elements.iter().map(|e| (e.gl_type, e.normalized, e.nr_channels)).collect();
        assert_eq!(
            got,
            [
                (GL_FLOAT, false, 3),
                (GL_UNSIGNED_BYTE, true, 4),
                (GL_SHORT, false, 2),
                (GL_UNSIGNED_INT_2_10_10_10_REV, true, 4),
                (GL_UNSIGNED_INT_10F_11F_11F_REV, false, 3),
            ]
        );
        assert!(v.elements[2].pure_integer);
        assert!(!v.elements[1].pure_integer);
    }

    /// A blue-first element is swapped exactly once: by the shader on GLES, which has no
    /// `GL_BGRA` size, and by the fetch on desktop GL, where the shader must then leave it be.
    #[test]
    fn a_blue_first_vertex_element_is_swapped_once() {
        let gles = vertex_elements(Api::Gles(32), &[element("B8G8R8A8_UNORM")]).expect("typed");
        assert_eq!((gles.zyxw_bitmask, gles.elements[0].size), (1, 4), "the shader swaps");
        let desk = vertex_elements(Api::Gl(46), &[element("B8G8R8A8_UNORM")]).expect("typed");
        assert_eq!(
            (desk.zyxw_bitmask, desk.elements[0].size),
            (0, GL_BGRA as GLint),
            "the fetch swaps"
        );
    }

    #[test]
    fn a_vertex_format_with_no_gl_type_is_refused() {
        let r = vertex_elements(Api::Gles(32), &[element("DXT1_RGB")]);
        assert!(matches!(r, Err(Fault::IllegalVertexFormat(_))));
    }

    #[test]
    fn a_shader_must_end_in_its_terminator() {
        assert!(read_shader(b"VERT\0\0\0\0", 2).is_ok());
        assert!(read_shader(b"VERT\0", 2).is_ok());
        assert!(matches!(
            read_shader(b"VERTEXSH", 2),
            Err(Fault::Shader { what: "text without a terminator", .. })
        ));
        assert!(matches!(read_shader(b"VE\0", 2), Err(Fault::Shader { .. })));
    }

    #[test]
    fn shader_text_the_tgsi_layer_refuses_is_a_tgsi_fault() {
        assert!(matches!(
            read_shader(b"PIXEL\n\0\0", 2),
            Err(Fault::Tgsi { error: tgsi::Refusal::Text(_), .. })
        ));
        // The program fits the guest's count plus the C's allowance of ten, and no more.
        let text = b"VERT\nDCL IN[0]\nDCL OUT[0], POSITION\n0: MOV OUT[0], IN[0]\n1: END\n\0";
        assert!(read_shader(text, 1).is_ok());
        assert!(read_shader(text, 0).is_err());
        assert!(matches!(
            read_shader(b"VERT\nDCL IN[80]\n0: END\n\0", 20),
            Err(Fault::Tgsi { error: tgsi::Refusal::Scan(_), .. })
        ));
    }

    fn bound(view: Option<ViewKey>, textures: &Arc<resource::Texture>) -> BoundSurface {
        BoundSurface {
            resource: ResourceHandle::new(1).unwrap(),
            format: format("B8G8R8A8_UNORM"),
            level: 0,
            layer: None,
            view,
            plane: None,
            nr_samples: 0,
            tex_height: 16,
            y_0_top: false,
            attachment: GL_COLOR_ATTACHMENT0,
            textures: textures.clone(),
        }
    }

    #[test]
    fn a_bound_surface_is_told_apart_by_what_it_attaches() {
        let key =
            |first_layer| ViewKey { format: format("B8G8R8X8_UNORM"), first_layer, layers: 1 };
        let one = Arc::new(resource::Texture::unbacked(TextureName::unbacked(1)));
        let two = Arc::new(resource::Texture::unbacked(TextureName::unbacked(2)));
        // The framebuffer skips re-attaching a slot whose description is unchanged, so the
        // description has to name every difference that changes the attachment. A surface the
        // guest destroyed and recreated under the same handle is the same attachment only if it
        // describes the same thing -- which is why the slot holds no handle to compare instead.
        assert_eq!(bound(Some(key(0)), &one), bound(Some(key(0)), &one));
        assert_ne!(bound(Some(key(0)), &one), bound(Some(key(1)), &one));
        assert_ne!(bound(Some(key(0)), &one), bound(None, &one));
        // And a resource handle the guest freed and reused names different storage, however
        // exactly the description of it repeats.
        assert_ne!(bound(Some(key(0)), &one), bound(Some(key(0)), &two));
    }

    #[test]
    fn a_gl_fault_on_create_object_names_the_object_it_was_making() {
        // `CreateObject: GL error 0x502` sat in a passing test's diagnostics while a compositor's
        // context was dead, and it could not say which of the ten creates had failed. The kind is
        // the whole diagnostic value of the line.
        let f = Fault::Gl {
            cmd: Cmd::CreateObject,
            error: 0x502,
            object: Some(ObjectType::SamplerView),
        };
        assert_eq!(f.to_string(), "CreateObject(SamplerView): GL error 0x502");

        // Every other command is one operation, and gains nothing from an empty parenthesis.
        let f = Fault::Gl { cmd: Cmd::DrawVbo, error: 0x502, object: None };
        assert_eq!(f.to_string(), "DrawVbo: GL error 0x502");
    }

    #[test]
    fn the_todo_census_counts_by_shape() {
        let mut t = Todo::default();
        t.note("draws");
        t.note("draws");
        t.note("video");
        assert_eq!(t.by_frequency(), vec![("draws", 2), ("video", 1)]);
    }
}
