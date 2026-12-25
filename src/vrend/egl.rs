// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! EGL: the winsys the classic renderer draws through.
//!
//! One of the named unsafe modules (CLAUDE.md). libEGL is linked, not dlopened -- the argument is
//! `vulkan.rs`'s, unchanged -- and `eglGetProcAddress` is the one symbol taken from it: every EGL
//! and GLES entry point is resolved through it into a table generated from the Khronos registry.
//!
//! The display is surfaceless: there is no window and never will be, because what a guest sees is
//! an IOSurface a compositor presents (`metal.rs`), and vrend renders into textures that are
//! imported from those. So the platform is `EGL_PLATFORM_SURFACELESS_MESA`, every context is
//! made current with no surface, and the config is a formality the API insists on.
//!
//! What this module hands the rest of vrend is a [`Winsys`] that owns the display, [`Context`]s
//! that cannot outlive it, and a [`Procs`] table loaded once a context is current. Nothing else
//! sees an `EGLDisplay` or an `EGLContext`.

use core::ffi::CStr;
use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

pub(crate) use super::gl::types;
use super::gl::{ProcAddr, Procs};
use crate::surface::{Held, Surface};

#[allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code, clippy::all)]
pub mod proc {
    include!(concat!(env!("OUT_DIR"), "/gl/egl.rs"));
}

use proc::Egl;
use types::*;

// libEGL, linked. `eglGetProcAddress` is the root of every table below it: EGL 1.5 promises it
// answers for core EGL commands as well as extensions, and Mesa answers for GLES through it too.
#[link(name = "EGL")]
unsafe extern "C" {
    fn eglGetProcAddress(name: *const c_char) -> Option<ProcAddr>;
}

fn get_proc(name: &CStr) -> Option<ProcAddr> {
    // SAFETY: `name` is a `&CStr`, so it is NUL-terminated and live for the call; the function
    // takes nothing else.
    unsafe { eglGetProcAddress(name.as_ptr()) }
}

/// The EGL entry points, resolved once. Needs no display: the table is the library's, and a
/// missing entry is a missing extension, which the census below reports by name.
pub fn table() -> Egl {
    // SAFETY: `eglGetProcAddress` answers each name with null or with the address of the EGL
    // command of that name, which is the contract `Egl::load` requires.
    unsafe { Egl::load(&mut get_proc) }
}

/// An EGL call that returned failure, and what `eglGetError` said about it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EglError {
    pub call: &'static str,
    pub code: EGLint,
}

impl EglError {
    fn name(code: EGLint) -> &'static str {
        match code as u32 {
            proc::EGL_SUCCESS => "EGL_SUCCESS",
            proc::EGL_NOT_INITIALIZED => "EGL_NOT_INITIALIZED",
            proc::EGL_BAD_ACCESS => "EGL_BAD_ACCESS",
            proc::EGL_BAD_ALLOC => "EGL_BAD_ALLOC",
            proc::EGL_BAD_ATTRIBUTE => "EGL_BAD_ATTRIBUTE",
            proc::EGL_BAD_CONFIG => "EGL_BAD_CONFIG",
            proc::EGL_BAD_CONTEXT => "EGL_BAD_CONTEXT",
            proc::EGL_BAD_CURRENT_SURFACE => "EGL_BAD_CURRENT_SURFACE",
            proc::EGL_BAD_DISPLAY => "EGL_BAD_DISPLAY",
            proc::EGL_BAD_MATCH => "EGL_BAD_MATCH",
            proc::EGL_BAD_NATIVE_PIXMAP => "EGL_BAD_NATIVE_PIXMAP",
            proc::EGL_BAD_NATIVE_WINDOW => "EGL_BAD_NATIVE_WINDOW",
            proc::EGL_BAD_PARAMETER => "EGL_BAD_PARAMETER",
            proc::EGL_BAD_SURFACE => "EGL_BAD_SURFACE",
            proc::EGL_CONTEXT_LOST => "EGL_CONTEXT_LOST",
            _ => "an EGL error the registry has no name for",
        }
    }
}

impl fmt::Display for EglError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} failed: {} ({:#x})", self.call, Self::name(self.code), self.code)
    }
}

impl std::error::Error for EglError {}

/// Which client API a display of our own makes its contexts in. An embedder's contexts are of
/// whichever API it chose, which is read back from ctx0 rather than asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Flavour {
    Gles,
    /// Desktop GL, core profile.
    Gl,
}

impl Flavour {
    /// The EGL client API, and the config bit that renders it.
    fn api(self) -> (EGLenum, EGLenum) {
        match self {
            Flavour::Gles => (proc::EGL_OPENGL_ES_API, proc::EGL_OPENGL_ES2_BIT),
            Flavour::Gl => (proc::EGL_OPENGL_API, proc::EGL_OPENGL_BIT),
        }
    }
}

/// The GL contexts the renderer runs on, when something else mints them.
///
/// An embedder that already owns a GL stack -- a VMM drawing the guest's scanout into its own
/// window, a compositor hosting the renderer -- cannot simply be handed a texture name from a
/// display of ours: a name means nothing outside the share group it was created in. Implementing
/// this puts the renderer's contexts in *its* group, which is what makes the name it is given
/// nameable.
///
/// It is all of them or none. ctx0, every sub-context, the blitter's and the fence waiter's must
/// come from one factory, or they stop sharing with each other as well.
///
/// **Called only on the renderer's thread.** A GDK context can be made current on the thread that
/// created it and no other, and a windowed backend's is bound to a surface belonging to that
/// thread, so nothing here may be reached from a worker. [`Winsys::thread_display`] answers `None`
/// for a winsys backed by this, which is what stops a second thread from existing to try.
pub trait GlContexts: Send + Sync {
    /// The EGL display the contexts belong to, for the queries and images that need one. It is
    /// the embedder's: already initialised, and not ours to terminate.
    ///
    /// `None` when the embedder cannot name it -- which is not the same as having none. A VMM
    /// whose window toolkit owns the EGL stack may hold no display handle of its own to pass on:
    /// QEMU advertises `get_egl_display` only when it opened an EGL display itself, so its GTK
    /// console offers one and its SDL console does not. The display is then read off the first
    /// context this mints, which is the same display by construction.
    fn display(&self) -> Option<EGLDisplay>;

    /// Mint a context of `version`, in the share group of the ones already minted when `shared`.
    fn create(&self, version: Version, shared: bool) -> Option<EGLContext>;

    /// Bind `ctx` on the calling thread. The embedder is the only thing that knows what is
    /// current, so this is asked every time rather than cached.
    fn make_current(&self, ctx: EGLContext) -> Result<(), EglError>;

    /// Give back a context this minted.
    fn destroy(&self, ctx: EGLContext);
}

/// The reset notification attribute, as EGL 1.5 spells it for desktop GL and
/// `EGL_EXT_create_context_robustness` for GLES, and the strategy that reports a reset.
const EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY: EGLint = 0x31BD;
const EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY_EXT: EGLint = 0x3138;
const EGL_LOSE_CONTEXT_ON_RESET: EGLint = 0x31BF;

/// A client API version to ask `eglCreateContext` for.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Version {
    pub major: u32,
    pub minor: u32,
}

/// The display and everything a context needs to reach it. Shared by every [`Context`] and
/// [`Winsys`] so that a context cannot outlive the display it was created on.
struct Shared {
    egl: Egl,
    display: EGLDisplay,
    backing: Backing,
}

/// Who owns the display and mints the contexts on it.
///
/// The two differ in more than how a context is made: an embedder's display was initialised by
/// the embedder and must not be terminated here, and its context tokens are its own -- under GTK a
/// `GdkGLContext *`, which is not an `EGLContext` and must never be passed to EGL.
enum Backing {
    Own { config: EGLConfig, flavour: Flavour },
    Embedder(Box<dyn GlContexts>),
}

// SAFETY: an `EGLDisplay`, `EGLConfig` or `EGLContext` is a token the library hands out, not
// memory this crate reads: every use goes back through an EGL call, and EGL is specified to be
// callable from any thread, serialising its own state. Which thread a context is *current* on is
// EGL's own bookkeeping (`eglMakeCurrent` binds the calling thread), not a property of the handle,
// so moving the handle between threads asserts nothing. These impls are what lets the renderer
// root, which is `Send`, own the winsys; the make-current discipline is `Vrend`'s.
unsafe impl Send for Shared {}
// SAFETY: as above -- a shared reference grants only the ability to pass the tokens to EGL.
unsafe impl Sync for Shared {}

impl Shared {
    /// Bind `ctx` on the calling thread, with no surface. Binding what is already bound is
    /// nothing, and is asked of EGL rather than remembered.
    ///
    /// Which context a thread has current is EGL's state, not this renderer's, and this process
    /// is not its only writer: a VMM embedding the renderer makes its own context current on this
    /// thread between commands -- QEMU's `-display gtk,gl=on` does it on every scanout -- which
    /// no bookkeeping here can see. A cached answer is therefore a belief a foreign caller can
    /// falsify, and the failure it buys is silent: GL issued into someone else's share group,
    /// where a fresh texture name collides with a live one and the bindings the other context was
    /// relying on are trampled. `eglGetCurrentContext` is a thread-local read and costs far less
    /// than the `eglMakeCurrent` it saves, so the truth is cheaper here than the copy of it.
    fn make_current(&self, ctx: EGLContext) -> Result<(), EglError> {
        // The embedder's tokens are not EGL's, so there is nothing to compare them against and
        // every bind goes through: it is the only thing that knows what its own window has
        // current, and the backends that do this dedup a repeat bind themselves.
        if let Backing::Embedder(contexts) = &self.backing {
            return contexts.make_current(ctx);
        }
        // SAFETY: `eglGetCurrentContext` takes nothing and is defined on any thread.
        if unsafe { self.egl.eglGetCurrentContext()() } == ctx {
            return Ok(());
        }
        // SAFETY: the display is initialised, the context alive on it, and surfaceless contexts
        // are made current with `EGL_NO_SURFACE` twice.
        let ok = unsafe {
            self.egl.eglMakeCurrent()(self.display, proc::EGL_NO_SURFACE, proc::EGL_NO_SURFACE, ctx)
        };
        if ok == proc::EGL_FALSE {
            return Err(self.error("eglMakeCurrent"));
        }
        Ok(())
    }

    fn error(&self, call: &'static str) -> EglError {
        // SAFETY: `eglGetError` takes nothing and is defined on any thread.
        EglError { call, code: unsafe { self.egl.eglGetError()() } }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // An embedder's display is the embedder's: it initialised it, other things of its own are
        // on it, and terminating it here would take them with us.
        if matches!(self.backing, Backing::Embedder(_)) {
            return;
        }
        // SAFETY: `display` is the initialised display this struct owns, and every context and
        // image created on it holds an `Arc` of this struct, so all of them are gone by now.
        unsafe { self.egl.eglTerminate()(self.display) };
    }
}

/// The surfaceless EGL display, initialised, with the client API bound and a config chosen.
pub struct Winsys {
    shared: Arc<Shared>,
    version: Version,
    extensions: BTreeSet<String>,
    /// Which of [`Winsys::export_texture`]'s two answers has been reported.
    pub said: Said,
    /// The allocator shared buffers are made linear by, once [`Winsys::linear_shared`] has
    /// opened it on this display's render node. Locked because a GBM device takes one caller at a
    /// time and the winsys is reached from more than one thread.
    #[cfg(not(target_os = "macos"))]
    linear: Option<std::sync::Mutex<crate::gbm::Allocator>>,
    /// Which of [`Winsys::linear_surface`]'s two answers has been reported.
    pub linear_said: Said,
    /// Which of the host GL's two answers to a video plane's surface has been reported, for each
    /// plane format.
    #[cfg(target_os = "macos")]
    pub plane_surface_said: PlaneSaid,
}

/// Whether a driver's answer to a question it answers the same way every time has been reported
/// yet, each way. A needle that only fires on failure reads the same when the thing works and
/// when the gate in front of it quietly stopped matching anything, so success is said too -- and
/// one latch for both would print whichever came first and then hide a refusal after a success.
#[derive(Default)]
pub struct Said {
    yes: std::sync::atomic::AtomicBool,
    no: std::sync::atomic::AtomicBool,
}

impl Said {
    /// Whether the answer `ok` is being given for the first time.
    pub fn first(&self, ok: bool) -> bool {
        let latch = if ok { &self.yes } else { &self.no };
        !latch.swap(true, std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether the driver has refused and never accepted: since it answers the same way every
    /// time, asking again would only redo the work that ends in the same refusal.
    pub fn only_refused(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        self.no.load(Relaxed) && !self.yes.load(Relaxed)
    }
}

/// A [`Said`] for each video plane format. A host GL answers each format the same way every
/// time, but not necessarily the same way as the other: one latch for both would let an accepted
/// R8 hide a refused RG8, which would then be minted and freed for every plane.
#[cfg(target_os = "macos")]
#[derive(Default)]
pub struct PlaneSaid {
    r8: Said,
    rg8: Said,
}

#[cfg(target_os = "macos")]
impl PlaneSaid {
    /// The latch for the plane format `format`.
    pub fn of(&self, format: crate::surface::PixelFormat) -> &Said {
        use crate::surface::PixelFormat;
        match format {
            PixelFormat::R8 => &self.r8,
            PixelFormat::Rg8 => &self.rg8,
            other => unreachable!("{other:?} is no video plane format"),
        }
    }
}

/// An EGL context on the winsys's display. Destroyed with it; cannot outlive the display.
pub struct Context {
    shared: Arc<Shared>,
    ctx: EGLContext,
}

// SAFETY: `ctx` is an EGL token, for the reason `Shared`'s impl gives; which thread it is current
// on is EGL's bookkeeping, not the handle's.
unsafe impl Send for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        if let Backing::Embedder(contexts) = &self.shared.backing {
            contexts.destroy(self.ctx);
            return;
        }
        // SAFETY: `ctx` was returned by `eglCreateContext` on this display and has not been
        // destroyed, because only this drop destroys it.
        unsafe { self.shared.egl.eglDestroyContext()(self.shared.display, self.ctx) };
    }
}

/// The display, for a thread that owns a [`Context`] and only needs to bind it.
///
/// Handed out by [`Winsys::thread_display`]. It keeps the display alive for as long as the thread
/// holds it, and can do exactly two things -- bind and unbind -- so it cannot become a second
/// owner of anything on the display.
pub struct ThreadDisplay {
    shared: Arc<Shared>,
}

impl ThreadDisplay {
    /// Bind `ctx` on the calling thread, with no surface.
    pub fn make_current(&self, ctx: &Context) -> Result<(), EglError> {
        assert!(Arc::ptr_eq(&ctx.shared, &self.shared), "a context from another display");
        self.shared.make_current(ctx.ctx)
    }

    /// Release whatever context is current on the calling thread.
    pub fn release_current(&self) -> Result<(), EglError> {
        self.shared.make_current(proc::EGL_NO_CONTEXT)
    }
}

/// `EGL_IOSURFACE_LIMINA`: the `eglCreateImageKHR` target limina's Mesa accepts an `IOSurfaceRef`
/// as the client buffer of. The value is the one `egl_dri2.c` defines, and must stay so.
#[cfg(target_os = "macos")]
const EGL_IOSURFACE_LIMINA: EGLenum = 0x3B9A;

/// `EGL_LINUX_DMA_BUF_EXT` and the attributes of `EGL_EXT_image_dma_buf_import`.
///
/// The standard counterpart of the target above, and the reason this host needs no forked Mesa:
/// every driver with `EGL_EXT_image_dma_buf_import` accepts these, and the modifier attributes
/// come from `EGL_EXT_image_dma_buf_import_modifiers` on top of it.
///
/// A plane's three numbers are one fact -- descriptor, offset, pitch -- and the attribute ids are
/// consecutive per plane, so they are built from a base rather than written out sixteen times.
/// Writing them out is how plane 2's pitch ends up under plane 1's id.
#[cfg(not(target_os = "macos"))]
const EGL_LINUX_DMA_BUF_EXT: EGLenum = 0x3270;
/// `EGL_GL_TEXTURE_2D_KHR`: the `eglCreateImageKHR` target that takes a GL texture name as its
/// client buffer, which is how a texture this renderer already made becomes exportable.
#[cfg(not(target_os = "macos"))]
const EGL_GL_TEXTURE_2D_KHR: EGLenum = 0x30B1;
#[cfg(not(target_os = "macos"))]
const EGL_LINUX_DRM_FOURCC_EXT: EGLint = 0x3271;
#[cfg(not(target_os = "macos"))]
const EGL_WIDTH: EGLint = 0x3057;
#[cfg(not(target_os = "macos"))]
const EGL_HEIGHT: EGLint = 0x3056;

/// The `(fd, offset, pitch, modifier_lo, modifier_hi)` attribute ids for one plane.
///
/// Planes 0-2 are three consecutive ids from `0x3272`; plane 3 was added later and sits on its
/// own at `0x3440`. The modifier ids are a separate consecutive run for all four. This is the
/// registry's layout and not a pattern to extrapolate, so it is a table.
#[cfg(not(target_os = "macos"))]
const DMA_BUF_PLANE_ATTRS: [(EGLint, EGLint, EGLint, EGLint, EGLint); 4] = [
    (0x3272, 0x3273, 0x3274, 0x3443, 0x3444),
    (0x3275, 0x3276, 0x3277, 0x3445, 0x3446),
    (0x3278, 0x3279, 0x327A, 0x3447, 0x3448),
    (0x3440, 0x3441, 0x3442, 0x3449, 0x344A),
];

/// `EGL_IOSURFACE_PLANE_LIMINA` and `EGL_IOSURFACE_FOURCC_LIMINA`: which plane of a planar
/// surface an image is over, and how that plane's bytes are laid out. Same source as the target
/// above, and the same requirement that the values match.
#[cfg(target_os = "macos")]
const EGL_IOSURFACE_PLANE_LIMINA: EGLint = 0x3B9B;
#[cfg(target_os = "macos")]
const EGL_IOSURFACE_FOURCC_LIMINA: EGLint = 0x3B9C;

/// How one plane of a planar surface is read: the DRM FourCC limina's Mesa names it by.
///
/// A plane of a 4:2:0 biplanar surface is not YUV to the sampler -- it is one or two 8-bit
/// channels, and which one decides the texture format the driver lays over those bytes. The
/// index and the layout travel as one value because neither means anything alone: an index
/// without a layout names bytes with no interpretation, and a layout without an index names no
/// bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Plane {
    /// Plane 0 of a 4:2:0 surface: one 8-bit channel, full resolution. `R8`.
    Luma,
    /// Plane 1 of a 4:2:0 biplanar surface: two interleaved 8-bit channels at half resolution.
    /// `GR88`.
    ChromaPair,
}

impl Plane {
    /// The plane's index within the surface.
    fn index(self) -> EGLint {
        match self {
            Plane::Luma => 0,
            Plane::ChromaPair => 1,
        }
    }

    /// The DRM FourCC for the plane's own layout.
    fn fourcc(self) -> EGLint {
        let code = match self {
            Plane::Luma => u32::from_le_bytes(*b"R8  "),
            Plane::ChromaPair => u32::from_le_bytes(*b"GR88"),
        };
        code as EGLint
    }
}

/// An EGL image over an IOSurface, which is the surface's bytes seen as a GL texture's storage.
///
/// Holds a share of the surface it was made from, so the image cannot outlive what it images:
/// the driver keeps its own reference to the IOSurface, but ours is what keeps the id the
/// compositor was handed naming this surface and not a stranger's minted after it.
///
/// The share is the owner's, whoever that is -- see [`Held`]. An image over a venus allocation's
/// surface keeps that allocation's charge standing for exactly as long as the texture does.
pub struct Image {
    shared: Arc<Shared>,
    image: EGLImageKHR,
    held: Arc<dyn Held>,
}

// SAFETY: `image` is an EGL token, for the reason `Shared`'s impl gives, and the surface is
// `Send + Sync` on its own account.
unsafe impl Send for Image {}
// SAFETY: as above -- a shared reference grants only the ability to pass the token to EGL or GL.
unsafe impl Sync for Image {}

impl Image {
    /// The surface this images.
    pub fn surface(&self) -> &Surface {
        self.held.surface()
    }

    /// A share of the surface this images, for a holder outside the classic side: a venus context
    /// importing this resource keeps the surface alive for as long as it can still reach it,
    /// which is past the classic context that created it and past the resource itself.
    pub fn held(&self) -> Arc<dyn Held> {
        Arc::clone(&self.held)
    }

    /// The token GL binds as texture storage (`GLeglImageOES`). For the GL bindings only, which
    /// take the `Image` by reference and so cannot hold the token past it.
    pub(crate) fn raw(&self) -> EGLImageKHR {
        self.image
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: `image` was returned by `eglCreateImageKHR` on this display and has not been
        // destroyed, because only this drop destroys it. The surface is released after, by its
        // own drop, so the driver's last look at it (if any) precedes ours.
        unsafe { self.shared.egl.eglDestroyImageKHR()(self.shared.display, self.image) };
    }
}

/// The dma-buf importer, apart from the [`Winsys`] it came from, for a thread with no context of
/// its own: a video decode thread imaging the surfaces it decodes into, so that the render thread
/// only has to copy from them.
///
/// An image is made against no context -- it belongs to the display -- and EGL is callable from
/// any thread, so nothing about this needs the render thread. It holds the display, as every
/// [`Image`] does, and cannot outlive it.
#[derive(Clone)]
pub struct Importer {
    shared: Arc<Shared>,
}

impl Importer {
    /// An EGL image over one plane of an exported surface. See
    /// [`Winsys::image_from_surface_plane`].
    pub fn image_from_surface_plane(
        &self,
        held: Arc<dyn Held>,
        plane: Plane,
    ) -> Result<Image, EglError> {
        self.shared.image_of_surface(held, Some(plane))
    }
}

impl Shared {
    /// Import an exported dma-buf as an EGL image, through `EGL_EXT_image_dma_buf_import`.
    ///
    /// The mirror of the IOSurface path below and the same contract: the image holds a share of
    /// the surface, so the descriptor stays open for as long as the driver can reach it. EGL dups
    /// what it needs at import time, but that is the driver's business and not something to rely
    /// on -- the share is what makes the lifetime a property of the types.
    ///
    /// **A plane import is a different image of the same descriptor.** Asked for one plane, this
    /// imports a single-plane image at that plane's offset, pitch and own FourCC (`R8` or `GR88`),
    /// exactly as the Limina path does -- so a composite decode target's planes are separate
    /// textures over one allocation on both hosts.
    ///
    /// The modifier is sent only when the driver named one. `DRM_FORMAT_MOD_INVALID` means "no
    /// claim", and passing it as if it were a modifier tells the importer the buffer is laid out
    /// in a way it is not -- a driver may then read a tiled buffer as linear, which displays and
    /// displays wrong. Omitting the attributes instead asks EGL to work it out, which is the
    /// honest form of not knowing.
    #[cfg(not(target_os = "macos"))]
    fn image_of_surface(
        self: &Arc<Self>,
        held: Arc<dyn Held>,
        plane: Option<Plane>,
    ) -> Result<Image, EglError> {
        use crate::dmabuf::DRM_FORMAT_MOD_INVALID;

        let egl = &self.egl;
        let layout = *held.surface().layout();
        let fd = {
            use std::os::fd::AsRawFd;
            held.surface().fd().as_raw_fd()
        };

        // One plane asked for, or every plane the allocation has.
        let (first, count, fourcc, width, height) = match plane {
            Some(p) => {
                let idx = p.index() as usize;
                let Some((shape, _)) = held.surface().plane(p.index() as u32) else {
                    return Err(self.error("a plane the exported layout does not have"));
                };
                (idx, 1, p.fourcc(), shape.width, shape.height)
            }
            None => (0, layout.planes.len(), layout.fourcc as EGLint, layout.width, layout.height),
        };
        if count == 0 || first + count > crate::dmabuf::MAX_PLANES {
            return Err(self.error("an exported layout with no planes to import"));
        }

        let mut attribs: Vec<EGLint> = vec![
            EGL_WIDTH,
            width as EGLint,
            EGL_HEIGHT,
            height as EGLint,
            EGL_LINUX_DRM_FOURCC_EXT,
            fourcc,
        ];
        // A single-plane import of plane N still describes it as *plane 0* of the image it is
        // making: the attribute index is a position in the image being built, not in the
        // allocation being read. The offset is what carries which plane of the allocation it is.
        //
        // Every plane names the same descriptor because every plane *is* the same allocation --
        // checked where the export happens (`Winsys::export_image`), not assumed here.
        //
        // Measured against iris on this host: this list, built for a two-plane
        // `I915_FORMAT_MOD_Y_TILED_CCS` buffer with one descriptor named twice, is accepted. The
        // same buffer declared as one plane under that modifier is refused with `EGL_BAD_MATCH`,
        // which is what makes a wrong plane count an importer's refusal rather than wrong pixels.
        for (at, &(fd_a, off_a, pitch_a, mod_lo, mod_hi)) in
            DMA_BUF_PLANE_ATTRS.iter().enumerate().take(count)
        {
            let src = layout.planes[first + at];
            attribs.extend_from_slice(&[
                fd_a,
                fd,
                off_a,
                src.offset as EGLint,
                pitch_a,
                src.pitch as EGLint,
            ]);
            if layout.modifier != DRM_FORMAT_MOD_INVALID {
                attribs.extend_from_slice(&[
                    mod_lo,
                    (layout.modifier & 0xffff_ffff) as EGLint,
                    mod_hi,
                    (layout.modifier >> 32) as EGLint,
                ]);
            }
        }
        attribs.push(proc::EGL_NONE as EGLint);

        // SAFETY: the display is initialised; the target is the registry's dma-buf target and
        // takes a null client buffer, the attribute list is a live local this call outlives and
        // is `EGL_NONE`-terminated, and the descriptor it names is kept open by the share the
        // `Image` holds for as long as the image exists.
        let image = unsafe {
            egl.eglCreateImageKHR()(
                self.display,
                proc::EGL_NO_CONTEXT,
                EGL_LINUX_DMA_BUF_EXT,
                core::ptr::null_mut(),
                attribs.as_ptr(),
            )
        };
        if image.is_null() {
            return Err(self.error("eglCreateImageKHR(EGL_LINUX_DMA_BUF_EXT)"));
        }
        Ok(Image { shared: Arc::clone(self), image, held })
    }

    #[cfg(target_os = "macos")]
    fn image_of_surface(
        self: &Arc<Self>,
        held: Arc<dyn Held>,
        plane: Option<Plane>,
    ) -> Result<Image, EglError> {
        let egl = &self.egl;
        let attribs = plane.map(|plane| {
            [
                EGL_IOSURFACE_PLANE_LIMINA,
                plane.index(),
                EGL_IOSURFACE_FOURCC_LIMINA,
                plane.fourcc(),
                proc::EGL_NONE as EGLint,
            ]
        });
        // SAFETY: the display is initialised; the target is the one limina's Mesa defines for an
        // `IOSurfaceRef` client buffer, and `surface` is held by the `Image` for as long as the
        // image exists, so the reference passed here outlives every use the driver makes of it.
        // The attribute list, when there is one, is a live local this call outlives and is
        // `EGL_NONE`-terminated; `NULL` is the documented empty list when there is not.
        let image = unsafe {
            egl.eglCreateImageKHR()(
                self.display,
                proc::EGL_NO_CONTEXT,
                EGL_IOSURFACE_LIMINA,
                held.surface().client_buffer(),
                attribs.as_ref().map_or(core::ptr::null(), |a| a.as_ptr()),
            )
        };
        if image.is_null() {
            return Err(self.error("eglCreateImageKHR"));
        }
        Ok(Image { shared: Arc::clone(self), image, held })
    }
}

fn c_str_to_string(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: EGL returns a NUL-terminated string owned by the library, live for the display's
    // lifetime; it is copied out before anything else is called.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

impl Winsys {
    /// Open the surfaceless display, bind the flavour's API and choose a config.
    ///
    /// Fails, naming the call, when the library has no surfaceless platform, no display can be
    /// initialised (which is what a missing Vulkan ICD looks like from here: zink has nothing to
    /// stand on), or no config renders the API asked for.
    pub fn open(flavour: Flavour) -> Result<Winsys, EglError> {
        let egl = table();
        let client = {
            // SAFETY: `eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS)` is the client-extension
            // query and needs no display.
            let p = unsafe {
                egl.eglQueryString()(proc::EGL_NO_DISPLAY, proc::EGL_EXTENSIONS as EGLint)
            };
            c_str_to_string(p)
        };
        let has = |name: &str| client.split(' ').any(|e| e == name);
        if !has("EGL_EXT_platform_base") || !has("EGL_MESA_platform_surfaceless") {
            return Err(EglError {
                call: "eglGetPlatformDisplay (surfaceless)",
                code: proc::EGL_BAD_PARAMETER as EGLint,
            });
        }
        let get_platform_display = egl
            .try_eglGetPlatformDisplayEXT()
            .expect("EGL_EXT_platform_base is advertised and eglGetPlatformDisplayEXT is absent");
        // SAFETY: the surfaceless platform takes `EGL_DEFAULT_DISPLAY` and no attributes; the
        // extension that defines it was just checked for.
        let display = unsafe {
            get_platform_display(
                proc::EGL_PLATFORM_SURFACELESS_MESA,
                proc::EGL_DEFAULT_DISPLAY,
                core::ptr::null(),
            )
        };
        if display == proc::EGL_NO_DISPLAY {
            // SAFETY: takes nothing and reads this thread's last EGL error.
            let code = unsafe { egl.eglGetError()() };
            return Err(EglError { call: "eglGetPlatformDisplay", code });
        }
        let mut major = 0;
        let mut minor = 0;
        // SAFETY: `display` is the handle just returned; the out-pointers are live locals.
        if unsafe { egl.eglInitialize()(display, &mut major, &mut minor) } == proc::EGL_FALSE {
            let code = unsafe { egl.eglGetError()() };
            return Err(EglError { call: "eglInitialize", code });
        }
        // From here the display is owned, and `Shared`'s drop terminates it on any failure.
        let shared = Arc::new(Shared {
            egl,
            display,
            backing: Backing::Own { config: core::ptr::null_mut(), flavour },
        });
        let egl = &shared.egl;

        let extensions: BTreeSet<String> = {
            // SAFETY: `display` is initialised.
            let p = unsafe { egl.eglQueryString()(display, proc::EGL_EXTENSIONS as EGLint) };
            c_str_to_string(p).split(' ').filter(|s| !s.is_empty()).map(str::to_string).collect()
        };

        let (api, renderable) = flavour.api();
        // SAFETY: `eglBindAPI` takes an enum and nothing else.
        if unsafe { egl.eglBindAPI()(api) } == proc::EGL_FALSE {
            return Err(shared.error("eglBindAPI"));
        }

        let attribs: [EGLint; 13] = [
            proc::EGL_SURFACE_TYPE as EGLint,
            proc::EGL_PBUFFER_BIT as EGLint,
            proc::EGL_RENDERABLE_TYPE as EGLint,
            renderable as EGLint,
            proc::EGL_RED_SIZE as EGLint,
            1,
            proc::EGL_GREEN_SIZE as EGLint,
            1,
            proc::EGL_BLUE_SIZE as EGLint,
            1,
            proc::EGL_ALPHA_SIZE as EGLint,
            0,
            proc::EGL_NONE as EGLint,
        ];
        let mut config: EGLConfig = core::ptr::null_mut();
        let mut count: EGLint = 0;
        // SAFETY: `attribs` is NONE-terminated, `config` has room for the one config asked for,
        // and `count` is a live local.
        let ok =
            unsafe { egl.eglChooseConfig()(display, attribs.as_ptr(), &mut config, 1, &mut count) };
        if ok == proc::EGL_FALSE || count != 1 {
            return Err(shared.error("eglChooseConfig"));
        }
        // The config is the one field not known at construction; `Arc::get_mut` holds because
        // nothing else has cloned the `Arc` yet.
        let mut shared = shared;
        match &mut Arc::get_mut(&mut shared).expect("no context exists yet").backing {
            Backing::Own { config: slot, .. } => *slot = config,
            Backing::Embedder(_) => unreachable!("this constructor built an owned backing"),
        }

        Ok(Winsys {
            shared,
            version: Version { major: major as u32, minor: minor as u32 },
            extensions,
            said: Said::default(),
            #[cfg(not(target_os = "macos"))]
            linear: None,
            linear_said: Said::default(),
            #[cfg(target_os = "macos")]
            plane_surface_said: PlaneSaid::default(),
        })
    }

    /// A winsys over contexts the embedder mints, on the display it already owns.
    ///
    /// Nothing is initialised or configured here: the display is the embedder's, and the config a
    /// context is made with is its business, not ours. What is read from it is what a display can
    /// be asked without owning it -- its version and its extensions.
    ///
    /// The client API is the embedder's choice too, and is not knowable until a context exists
    /// and is current; [`Winsys::procs`]'s caller is what finds out what arrived.
    pub fn embedded(
        contexts: Box<dyn GlContexts>,
        versions: &[Version],
    ) -> Result<(Winsys, Context, Version), EglError> {
        let egl = table();
        // The first context is minted before the winsys exists because on an embedder that cannot
        // name its display the context is *how* the display is found: bind one, and
        // `eglGetCurrentDisplay` answers with the display it lives on. So a winsys over an
        // embedder never exists without a context of its own, and the return type says that rather
        // than leaving the order to a caller to get right.
        let mut first = None;
        for &v in versions {
            if let Some(ctx) = contexts.create(v, false) {
                first = Some((ctx, v));
                break;
            }
        }
        let (ctx, version_made) = first
            .ok_or(EglError { call: "create_gl_context", code: proc::EGL_BAD_CONTEXT as EGLint })?;
        if let Err(e) = contexts.make_current(ctx) {
            contexts.destroy(ctx);
            return Err(e);
        }
        // An embedder that names no display may still be on EGL, in which case the context just
        // bound is standing on the display we want. It may equally be on GLX, and then there is no
        // EGL display to find and none is needed: this mode runs on the embedder's contexts and
        // its GL, and the C -- which builds no winsys here either -- renders on GLX exactly so.
        let display = match contexts.display() {
            Some(display) => display,
            // SAFETY: `eglGetCurrentDisplay` takes nothing and is defined on any thread. A context
            // the embedder minted is current on this one, so this answers with that context's
            // display, or `EGL_NO_DISPLAY` if it is not an EGL context at all.
            None => unsafe { egl.eglGetCurrentDisplay()() },
        };
        let extensions: BTreeSet<String> = if display == proc::EGL_NO_DISPLAY {
            BTreeSet::new()
        } else {
            // SAFETY: the embedder initialised this display before handing it over.
            let p = unsafe { egl.eglQueryString()(display, proc::EGL_EXTENSIONS as EGLint) };
            c_str_to_string(p).split(' ').filter(|s| !s.is_empty()).map(str::to_string).collect()
        };
        let version = if display == proc::EGL_NO_DISPLAY {
            Version { major: 0, minor: 0 }
        } else {
            // SAFETY: as above.
            let p = unsafe { egl.eglQueryString()(display, proc::EGL_VERSION as EGLint) };
            parse_egl_version(&c_str_to_string(p))
        };
        let shared = Arc::new(Shared { egl, display, backing: Backing::Embedder(contexts) });
        let ctx0 = Context { shared: Arc::clone(&shared), ctx };
        Ok((
            Winsys {
                shared,
                version,
                extensions,
                said: Said::default(),
                #[cfg(not(target_os = "macos"))]
                linear: None,
                linear_said: Said::default(),
                #[cfg(target_os = "macos")]
                plane_surface_said: PlaneSaid::default(),
            },
            ctx0,
            version_made,
        ))
    }

    /// The EGL version the display reports.
    pub fn version(&self) -> Version {
        self.version
    }

    /// Whether the display advertises an extension, by its `EGL_*` name.
    pub fn has_extension(&self, name: &str) -> bool {
        self.extensions.contains(name)
    }

    /// Whether storage another context exported can become a texture's storage here.
    ///
    /// Deliberately not [`super::features::Features::adopts_iosurfaces`], which asks a different
    /// question: whether this host can *mint* storage of its own and back a texture with it. Only
    /// the minting host can, and `crate::dmabuf` has no constructor that makes storage at all --
    /// so the two answers differ per host and fusing them would switch the minting paths on where
    /// there is nothing to mint.
    ///
    /// Adopting is the other direction, and both hosts do it: one takes an IOSurface a context
    /// exported, the other a dma-buf. It is what a compositor sampling a client's window needs,
    /// and asking the minting question in its place answers `false` on every host that does not
    /// mint -- so a venus client's window on Linux is adopted by nothing and composites as a
    /// blank texture. Measured with `vkcube` under GNOME: a black 500x500 window, with every
    /// status line reading green.
    ///
    /// Both halves are needed and neither implies the other: the GL entry point that makes an
    /// EGLImage into texture storage, and the EGL extension that makes a descriptor into an
    /// EGLImage. Asked here rather than at the import, so the answer is a property of the host
    /// and not of the window being adopted -- and said once, in the renderer's init line, from
    /// [`Winsys::shared_storage_refusal`].
    pub fn adopts_shared_storage(&self, features: &super::features::Features) -> bool {
        self.shared_storage_refusal(features).is_none()
    }

    /// Why this host adopts no shared storage, or `None` where it does. See
    /// [`Winsys::adopts_shared_storage`].
    pub fn shared_storage_refusal(
        &self,
        features: &super::features::Features,
    ) -> Option<&'static str> {
        adoption_refusal(
            features.binds_egl_images(),
            // An IOSurface is imported through a Limina-specific target that needs no EGL
            // extension to advertise it; a dma-buf is imported through
            // `EGL_EXT_image_dma_buf_import`, and a display without it would refuse every
            // descriptor.
            cfg!(target_os = "macos") || self.has_extension("EGL_EXT_image_dma_buf_import"),
        )
    }

    /// Whether an sRGB drawable can be asked for -- `vrend_winsys_has_gl_colorspace`.
    ///
    /// On a display of ours it is the EGL extension. On an embedder's it is the extension when
    /// there is a display to have asked, and otherwise yes: a winsys with no EGL display is one
    /// whose contexts were configured by someone else, and the C answers the same way for the same
    /// reason (`use_context == CONTEXT_NONE`). Answering no instead would quietly drop
    /// `srgb_write_control` from a host that has it.
    pub fn has_gl_colorspace(&self) -> bool {
        self.shared.display == proc::EGL_NO_DISPLAY || self.has_extension("EGL_KHR_gl_colorspace")
    }

    pub fn extensions(&self) -> impl Iterator<Item = &str> {
        self.extensions.iter().map(String::as_str)
    }

    /// Create a context of the flavour's API at `version`, sharing objects with `shared` if
    /// given.
    pub fn create_context(
        &self,
        version: Version,
        shared: Option<&Context>,
    ) -> Result<Context, EglError> {
        let mut attribs = vec![
            proc::EGL_CONTEXT_MAJOR_VERSION as EGLint,
            version.major as EGLint,
            proc::EGL_CONTEXT_MINOR_VERSION as EGLint,
            version.minor as EGLint,
        ];
        let share = shared.map_or(proc::EGL_NO_CONTEXT, |c| {
            assert!(Arc::ptr_eq(&c.shared, &self.shared), "a share context from another display");
            c.ctx
        });
        if let Backing::Embedder(contexts) = &self.shared.backing {
            // The embedder is told whether to share, not what with: it mints every context of this
            // renderer into one group of its own, so naming one of them would say nothing it does
            // not already know.
            let ctx = contexts.create(version, shared.is_some()).ok_or(EglError {
                call: "create_gl_context",
                code: proc::EGL_BAD_CONTEXT as EGLint,
            })?;
            return Ok(Context { shared: Arc::clone(&self.shared), ctx });
        }
        let (config, flavour) = match &self.shared.backing {
            Backing::Own { config, flavour } => (*config, *flavour),
            Backing::Embedder(_) => unreachable!("returned just above"),
        };
        let egl = &self.shared.egl;
        // The API a context is made in is the calling thread's bound one, so it is bound here
        // rather than trusted to still be what `open` bound on whichever thread that was.
        let (api, _) = flavour.api();
        // SAFETY: `eglBindAPI` takes an enum and nothing else.
        if unsafe { egl.eglBindAPI()(api) } == proc::EGL_FALSE {
            return Err(self.shared.error("eglBindAPI"));
        }
        // Core is the only desktop profile vrend serves; a GLES context takes no profile.
        if flavour == Flavour::Gl {
            attribs.extend([
                proc::EGL_CONTEXT_OPENGL_PROFILE_MASK as EGLint,
                proc::EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT as EGLint,
            ]);
        }
        // Ask to be told when the driver resets this context for hanging the GPU, so the
        // context's guest can be refused (`Fault::Reset`) rather than left to hang it again.
        // EGL takes the request only with the robustness extension, spelt per API, and every
        // context of a share group has to make the same one, which holds: all of ours do.
        if self.has_extension("EGL_EXT_create_context_robustness") {
            let strategy = match flavour {
                Flavour::Gl => EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY,
                Flavour::Gles => EGL_CONTEXT_OPENGL_RESET_NOTIFICATION_STRATEGY_EXT,
            };
            attribs.extend([strategy, EGL_LOSE_CONTEXT_ON_RESET]);
        }
        attribs.push(proc::EGL_NONE as EGLint);
        // SAFETY: the display is initialised and the config chosen on it; `attribs` is
        // NONE-terminated; `share` is either no context or one alive on this display.
        let ctx =
            unsafe { egl.eglCreateContext()(self.shared.display, config, share, attribs.as_ptr()) };
        if ctx == proc::EGL_NO_CONTEXT {
            return Err(self.shared.error("eglCreateContext"));
        }
        Ok(Context { shared: Arc::clone(&self.shared), ctx })
    }

    /// Make `ctx` current on this thread, with no surface.
    pub fn make_current(&self, ctx: &Context) -> Result<(), EglError> {
        assert!(Arc::ptr_eq(&ctx.shared, &self.shared), "a context from another display");
        self.shared.make_current(ctx.ctx)
    }

    /// A handle to this display for another thread, which can bind a context it owns and nothing
    /// else.
    ///
    /// Currency is per thread and EGL's own bookkeeping, so a second thread binding its own
    /// context says nothing about what is current here -- which is what lets the fence waiter hold
    /// a context of the share group and wait on it while this thread carries on. It deliberately
    /// cannot create or destroy anything: a thread that could would be a second owner of the
    /// display's objects.
    /// `None` when the embedder mints the contexts: its factory may only be reached from the
    /// renderer's thread, so there is no handle for another one to hold. See [`GlContexts`].
    pub fn thread_display(&self) -> Option<ThreadDisplay> {
        match self.shared.backing {
            Backing::Own { .. } => Some(ThreadDisplay { shared: Arc::clone(&self.shared) }),
            Backing::Embedder(_) => None,
        }
    }

    /// Release whatever context is current on this thread.
    pub fn release_current(&self) -> Result<(), EglError> {
        assert!(
            matches!(self.shared.backing, Backing::Own { .. }),
            "an embedder's contexts are released by the embedder, not through a null token"
        );
        // `EGL_NO_CONTEXT` with no surfaces is the documented way to release.
        self.shared.make_current(proc::EGL_NO_CONTEXT)
    }

    /// Make every shared buffer linear from here on, by opening a GBM allocator on the render
    /// node this display renders with. `vrend_use_gbm_layout_feature`, as the C spells it.
    ///
    /// Why it is wanted: a guest that presents a shared buffer through virtio-gpu KMS can only
    /// scan out `LINEAR`, and a venus context that imports one must be told its true layout --
    /// which with this in place it is, because the layout query then has an answer worth giving.
    /// Without it, shared storage is GL's own and tiled as the driver likes.
    ///
    /// `Err` names why it could not be had: no device behind the display, a driver that does not
    /// import dma-bufs, or a node GBM would not open. The renderer then carries on without it,
    /// exactly as the C does when `gbm` is missing.
    #[cfg(not(target_os = "macos"))]
    pub fn linear_shared(&mut self) -> Result<std::path::PathBuf, String> {
        if !self.has_extension("EGL_EXT_image_dma_buf_import") {
            return Err("this display imports no dma-bufs".into());
        }
        let node = self.render_node().ok_or("this display names no DRM device")?;
        let allocator = crate::gbm::Allocator::open(&node).map_err(|e| e.to_string())?;
        self.linear = Some(std::sync::Mutex::new(allocator));
        Ok(node)
    }

    /// Whether shared buffers are being made linear, and so whether the guest is told layouts.
    pub fn reports_layouts(&self) -> bool {
        #[cfg(not(target_os = "macos"))]
        {
            self.linear.is_some()
        }
        #[cfg(target_os = "macos")]
        false
    }

    /// A linear buffer for a shared resource, or `None` where shared buffers are not made linear.
    #[cfg(not(target_os = "macos"))]
    pub fn linear_surface(
        &self,
        width: u32,
        height: u32,
        format: crate::surface::PixelFormat,
    ) -> Option<Result<crate::dmabuf::Surface, crate::gbm::NoBuffer>> {
        let allocator = self.linear.as_ref()?;
        let allocator = allocator.lock().expect("the allocator is never held across a panic");
        Some(allocator.linear(width, height, format))
    }

    /// The DRM node this display renders on: its render node where the driver names one, else
    /// its primary node. `EGL_EXT_device_query` asked of the display's own device, so a GBM
    /// device opened on the answer allocates on the GPU this display draws with.
    ///
    /// Mesa answers the display's device as null, and reports success, once a surfaceless display
    /// has been terminated and initialised again -- which a renderer reset does. The node is then
    /// taken from the device list, but only where that list holds a single GPU: with two, nothing
    /// says which one this display chose, and a buffer allocated on the other is one the driver
    /// would at best copy.
    #[cfg(not(target_os = "macos"))]
    fn render_node(&self) -> Option<std::path::PathBuf> {
        let egl = &self.shared.egl;
        let query_display = egl.try_eglQueryDisplayAttribEXT()?;
        let mut device: EGLAttrib = 0;
        // SAFETY: the display is initialised and `device` is a local the call writes.
        let ok = unsafe {
            query_display(self.shared.display, proc::EGL_DEVICE_EXT as EGLint, &mut device)
        };
        if ok != proc::EGL_FALSE && device != 0 {
            return self.device_node(device as EGLDeviceEXT);
        }
        let query_devices = egl.try_eglQueryDevicesEXT()?;
        let mut devices = [core::ptr::null_mut(); 8];
        let mut count: EGLint = 0;
        // SAFETY: an array of eight the call fills up to its length, and a local count.
        let ok =
            unsafe { query_devices(devices.len() as EGLint, devices.as_mut_ptr(), &mut count) };
        if ok == proc::EGL_FALSE {
            return None;
        }
        let found = usize::try_from(count).unwrap_or(0).min(devices.len());
        let mut nodes = devices[..found].iter().filter_map(|d| self.render_node_of(*d));
        let only = nodes.next()?;
        nodes.next().is_none().then_some(only)
    }

    /// A device's render node, else its primary node.
    #[cfg(not(target_os = "macos"))]
    fn device_node(&self, device: EGLDeviceEXT) -> Option<std::path::PathBuf> {
        const EGL_DRM_DEVICE_FILE_EXT: EGLint = 0x3233;
        self.render_node_of(device).or_else(|| self.device_string(device, EGL_DRM_DEVICE_FILE_EXT))
    }

    /// A device's render node, which a software device -- llvmpipe in the list -- has none of.
    #[cfg(not(target_os = "macos"))]
    fn render_node_of(&self, device: EGLDeviceEXT) -> Option<std::path::PathBuf> {
        // `EGL_EXT_device_drm_render_node`, newer than the registry's generated set.
        const EGL_DRM_RENDER_NODE_FILE_EXT: EGLint = 0x3377;
        self.device_string(device, EGL_DRM_RENDER_NODE_FILE_EXT)
    }

    #[cfg(not(target_os = "macos"))]
    fn device_string(&self, device: EGLDeviceEXT, name: EGLint) -> Option<std::path::PathBuf> {
        let query_string = self.shared.egl.try_eglQueryDeviceStringEXT()?;
        // SAFETY: a device EGL named; an attribute it does not have answers null.
        let p = unsafe { query_string(device, name) };
        (!p.is_null()).then(|| std::path::PathBuf::from(c_str_to_string(p)))
    }

    /// Export a texture this renderer made as a dma-buf, so it can be presented without a copy.
    ///
    /// The classic path's half of the export direction, and the mirror of `mint_surface`'s on the
    /// minting host. There the surface is made first and the texture adopts it; here the texture
    /// is GL's own, made in the ordinary way, and a descriptor of it is taken afterwards. Which
    /// means this must run *after* the texture has storage -- an image of a texture with none
    /// describes nothing.
    ///
    /// The EGL image is a means and not a result: it exists only to name the texture to the
    /// export call, and is destroyed here. What survives is the descriptor, which the kernel
    /// keeps alive independently of any EGL object.
    ///
    /// **The context matters and is EGL's, not this renderer's.** A `EGL_GL_TEXTURE_2D_KHR`
    /// client buffer is a name in a share group, so the image must be made against the context
    /// that owns it -- and under an embedder the token this renderer holds is not an `EGLContext`
    /// at all. `eglGetCurrentContext` reads EGL's own binding for this thread, which is true
    /// whoever made it current.
    #[cfg(not(target_os = "macos"))]
    pub fn export_texture(
        &self,
        name: crate::vrend::gl::TextureName,
        width: u32,
        height: u32,
        format: crate::surface::PixelFormat,
    ) -> Result<crate::surface::Surface, EglError> {
        use std::os::fd::FromRawFd;

        let egl = &self.shared.egl;
        let query = egl
            .try_eglExportDMABUFImageQueryMESA()
            .ok_or_else(|| self.shared.error("eglExportDMABUFImageQueryMESA"))?;
        let export = egl
            .try_eglExportDMABUFImageMESA()
            .ok_or_else(|| self.shared.error("eglExportDMABUFImageMESA"))?;

        // SAFETY: `eglGetCurrentContext` takes nothing and is defined on any thread.
        let ctx = unsafe { egl.eglGetCurrentContext()() };
        if ctx == proc::EGL_NO_CONTEXT {
            return Err(EglError { call: "export_texture with no context current", code: 0 });
        }

        // SAFETY: the display is initialised, `ctx` is the context EGL says is current on this
        // thread, and the client buffer is a texture name in that context's share group -- the
        // texture this call was given, which its caller has just finished giving storage to.
        // `NULL` is the documented empty attribute list.
        let image = unsafe {
            egl.eglCreateImageKHR()(
                self.shared.display,
                ctx,
                EGL_GL_TEXTURE_2D_KHR,
                name.raw() as usize as EGLClientBuffer,
                core::ptr::null(),
            )
        };
        if image.is_null() {
            return Err(self.shared.error("eglCreateImageKHR(EGL_GL_TEXTURE_2D_KHR)"));
        }
        // From here every path must destroy the image, so the export is done in a closure and the
        // destroy follows it once. An early return would leak an EGL object per resource, which
        // is invisible until a compositor has run for an hour.
        let got = self.export_image(query, export, image, width, height, format);
        // SAFETY: an image this call just made on this display, destroyed once.
        unsafe { egl.eglDestroyImageKHR()(self.shared.display, image) };

        let (fd, layout) = got?;
        // SAFETY: a descriptor the export call just produced and nothing else holds, so this is
        // its only owner and the drop is its only close.
        Ok(crate::surface::Surface::exported(
            unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) },
            layout,
        ))
    }

    /// What says two descriptors name one buffer: the device and inode behind them.
    ///
    /// `dma_buf_fd` installs each new descriptor on the *same* `struct file`, and DRM PRIME caches a
    /// buffer object's dma-buf, so every export of one allocation shares an inode and a second
    /// allocation does not. Measured on this host: two exports of one GBM buffer both report inode
    /// 2337, a separately created buffer 2338.
    ///
    /// `None` for a descriptor that will not stat, which is a reason to refuse rather than to guess:
    /// an unknown identity cannot be compared against another one.
    #[cfg(not(target_os = "macos"))]
    fn buffer_identity(fd: std::os::fd::BorrowedFd<'_>) -> Option<(libc::dev_t, libc::ino_t)> {
        use std::os::fd::AsRawFd;
        let mut st = core::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: an open descriptor the caller owns for the length of the borrow, and a `stat` this
        // call fills; it is read only where `fstat` reported success.
        let rc = unsafe { libc::fstat(fd.as_raw_fd(), st.as_mut_ptr()) };
        if rc != 0 {
            return None;
        }
        // SAFETY: `fstat` returned zero, so it initialised the struct.
        let st = unsafe { st.assume_init() };
        Some((st.st_dev, st.st_ino))
    }

    /// How many bytes the allocation behind a descriptor holds, asked of the kernel.
    ///
    /// A dma-buf answers `lseek(SEEK_END)` with the size of the whole buffer; that is what
    /// `dma_buf_llseek` is for. `None` for a descriptor that will not seek, leaving the caller its
    /// arithmetic -- which is right for one plane and short for more.
    #[cfg(not(target_os = "macos"))]
    fn buffer_size(fd: std::os::fd::BorrowedFd<'_>) -> Option<u64> {
        use std::os::fd::AsRawFd;
        // SAFETY: an open descriptor the caller owns for the length of the borrow. Seeking a
        // descriptor this renderer owns moves only its own file offset, which nothing here reads.
        let end = unsafe { libc::lseek(fd.as_raw_fd(), 0, libc::SEEK_END) };
        u64::try_from(end).ok().filter(|n| *n != 0)
    }

    /// Ask an EGL image what it is and take the descriptor. Split out so its caller can destroy
    /// the image on every path, including the ones that refuse.
    #[cfg(not(target_os = "macos"))]
    fn export_image(
        &self,
        query: unsafe extern "C" fn(
            EGLDisplay,
            EGLImageKHR,
            *mut core::ffi::c_int,
            *mut core::ffi::c_int,
            *mut EGLuint64KHR,
        ) -> EGLBoolean,
        export: unsafe extern "C" fn(
            EGLDisplay,
            EGLImageKHR,
            *mut core::ffi::c_int,
            *mut EGLint,
            *mut EGLint,
        ) -> EGLBoolean,
        image: EGLImageKHR,
        width: u32,
        height: u32,
        format: crate::surface::PixelFormat,
    ) -> Result<(core::ffi::c_int, crate::surface::Layout), EglError> {
        use crate::surface::{
            DRM_FORMAT_MOD_INVALID, Layout, MAX_PLANES, PlaneLayout, PlaneLayouts,
        };
        use std::os::fd::{AsFd, IntoRawFd};

        let (mut fourcc, mut planes, mut modifier) = (0, 0, 0u64);
        // SAFETY: an image on this display, and three locals.
        let ok =
            unsafe { query(self.shared.display, image, &mut fourcc, &mut planes, &mut modifier) };
        if ok == 0 {
            return Err(self.shared.error("eglExportDMABUFImageQueryMESA"));
        }
        // `MAX_PLANES` is what a `Layout` can describe and what the arrays below hold, so a
        // driver claiming more planes than that is refused before it is given anywhere to write
        // them. Zero planes is a successful query that described nothing.
        let Some(count) = usize::try_from(planes).ok().filter(|n| (1..=MAX_PLANES).contains(n))
        else {
            return Err(EglError {
                call: "a dma-buf export with no usable plane count",
                code: planes,
            });
        };

        let (mut fds, mut strides, mut offsets) =
            ([-1; MAX_PLANES], [0; MAX_PLANES], [0; MAX_PLANES]);
        // SAFETY: an image on this display, and three arrays of at least `planes` entries -- the
        // query above reported `count`, which was just bounded by `MAX_PLANES`.
        let ok = unsafe {
            export(
                self.shared.display,
                image,
                fds.as_mut_ptr(),
                strides.as_mut_ptr(),
                offsets.as_mut_ptr(),
            )
        };
        if ok == 0 {
            return Err(self.shared.error("eglExportDMABUFImageMESA"));
        }
        // Own every descriptor before anything below can refuse. From here each refusal is a
        // plain `return`, and the drop is what closes them -- a path that returned while holding
        // raw integers would leak one descriptor per plane, per export, invisibly.
        let owned: Vec<Option<std::os::fd::OwnedFd>> = fds[..count]
            .iter()
            .map(|&raw| {
                use std::os::fd::FromRawFd;
                // SAFETY: a descriptor the export just produced and nothing else holds, so
                // wrapping it makes this its only owner.
                (raw >= 0).then(|| unsafe { std::os::fd::OwnedFd::from_raw_fd(raw) })
            })
            .collect();
        // A driver that reported success and handed back nothing has exported nothing, and a
        // surface over `-1` would fail at every use with no memory of where it came from.
        let Some(owned) = owned.into_iter().collect::<Option<Vec<_>>>() else {
            return Err(EglError { call: "eglExportDMABUFImageMESA gave no descriptor", code: 0 });
        };

        // Every plane must be the same buffer at a different offset, because that is what the
        // rest of this renderer holds: a `Surface` is *one* descriptor plus a layout, and the
        // import reaches every plane through it. The export hands back a descriptor per plane
        // and they are ordinarily dups of one -- `dma_buf_fd` installs a new fd on the same
        // `struct file`, so they share an inode. Measured on this host's ICL: a 256x64 ARGB8888
        // buffer with `I915_FORMAT_MOD_Y_TILED_CCS` exports two planes, both inode 2339.
        //
        // Checked and not assumed, because a driver that laid the planes in separate allocations
        // would produce a layout whose plane 0 imports perfectly and whose plane 1 names the
        // wrong memory -- a picture missing its chroma, or a compression plane describing
        // another buffer. That refuses by name here instead.
        let identity = Self::buffer_identity(owned[0].as_fd());
        if identity.is_none()
            || owned[1..].iter().any(|f| Self::buffer_identity(f.as_fd()) != identity)
        {
            return Err(EglError {
                call: "a dma-buf export whose planes are not one allocation",
                code: planes,
            });
        }

        // The pitch is the driver's and is what everything downstream reads rows by; zero is not
        // a layout, and a surface built on it shears every row onto the one before. Every plane,
        // not just the first: an auxiliary plane with no pitch is as unreadable as a colour one.
        let mut plane_layout = [PlaneLayout { offset: 0, pitch: 0 }; MAX_PLANES];
        for at in 0..count {
            let Some(pitch) = u32::try_from(strides[at]).ok().filter(|p| *p != 0) else {
                return Err(EglError {
                    call: "eglExportDMABUFImageMESA gave no row pitch",
                    code: strides[at],
                });
            };
            // Refused, not clamped, for the same reason as the pitch two lines up: a negative
            // offset is not an offset, and reading it as zero would put the plane at the start of
            // the buffer and describe a picture that is not there.
            let Ok(offset) = u64::try_from(offsets[at]) else {
                return Err(EglError {
                    call: "eglExportDMABUFImageMESA gave a negative plane offset",
                    code: offsets[at],
                });
            };
            plane_layout[at] = PlaneLayout { offset, pitch };
        }
        // The FourCC the driver reports wins over the one this side would have named. They should
        // agree; where they do not, the driver is describing the bytes it actually wrote, and the
        // importer must be told those. `format` is only the fallback for a driver reporting none.
        let fourcc = if fourcc != 0 { fourcc as u32 } else { format.fourcc() };
        // How big the allocation is, asked of the kernel rather than derived. `pitch * height`
        // measures the colour plane and nothing else, so it is short by exactly the auxiliary
        // plane a compressed modifier adds -- on the ICL buffer above, 65536 against a real
        // 131072, and a mapping cut to the smaller number would fault on the plane past it.
        // `lseek(SEEK_END)` is what `dma_buf_llseek` exists to answer; the arithmetic stays as
        // the fallback for a descriptor that will not seek.
        let alloc_size = Self::buffer_size(owned[0].as_fd()).unwrap_or_else(|| {
            u64::from(plane_layout[0].pitch) * u64::from(height) + plane_layout[0].offset
        });
        let mut owned = owned;
        Ok((
            // The planes are one allocation, checked above, so plane 0's descriptor names all of
            // them and the rest are dups this has no further use for. They close on the drop.
            owned.swap_remove(0).into_raw_fd(),
            Layout {
                width,
                height,
                fourcc,
                // Zero is a real modifier (`LINEAR`), so it is passed through as reported. Only a
                // query that failed leaves `INVALID`, and that is caught above.
                modifier: if modifier == u64::MAX { DRM_FORMAT_MOD_INVALID } else { modifier },
                planes: PlaneLayouts::new(&plane_layout[..count])
                    .expect("count was bounded by MAX_PLANES above"),
                alloc_size,
            },
        ))
    }

    /// An EGL image whose pixels are `surface`'s, for a texture to take as its storage.
    ///
    /// Made against no context: the image belongs to the display, and any context on it may
    /// bind it. Fails, naming the call, when the driver will not import the surface -- the
    /// resource then keeps ordinary GL storage, and the caller says so.
    pub fn image_from_surface(&self, held: Arc<dyn Held>) -> Result<Image, EglError> {
        self.shared.image_of_surface(held, None)
    }

    /// An importer another thread can image dma-bufs through, or `None` where the display has no
    /// dma-buf import -- which is every macOS host, whose surfaces are IOSurfaces.
    pub fn importer(&self) -> Option<Importer> {
        (!cfg!(target_os = "macos") && self.has_extension("EGL_EXT_image_dma_buf_import"))
            .then(|| Importer { shared: Arc::clone(&self.shared) })
    }

    /// An EGL image over *one plane* of a planar surface, in that plane's own layout.
    ///
    /// The planes of a composite decode target share one allocation, so each is imaged
    /// separately and the images are what the plane resources take as storage. Each holds its
    /// own share of the surface: the surface outlives whichever plane image is dropped last,
    /// and no plane's image is a view into something already freed.
    pub fn image_from_surface_plane(
        &self,
        held: Arc<dyn Held>,
        plane: Plane,
    ) -> Result<Image, EglError> {
        self.shared.image_of_surface(held, Some(plane))
    }

    /// The GL entry points. Resolved through `eglGetProcAddress`, which for Mesa answers the
    /// same addresses whichever context is current -- dispatch happens behind them -- so one
    /// table serves every context of the display.
    pub fn procs(&self) -> Procs {
        // SAFETY: `eglGetProcAddress` answers each name with null or with the address of the GL
        // command of that name, which is the contract `Procs::load` requires.
        unsafe { Procs::load(&mut get_proc) }
    }

    /// The entry points less every name `hide` picks out. Mesa answers every name whichever API
    /// the context speaks, so a test of which spelling is asked for needs a table that lacks one.
    #[cfg(test)]
    pub fn procs_without(&self, hide: impl Fn(&CStr) -> bool) -> Procs {
        // SAFETY: as `procs`; a hidden name is answered with null, which the contract allows.
        unsafe { Procs::load(&mut |name| if hide(name) { None } else { get_proc(name) }) }
    }
}

/// The `major.minor` at the head of what `eglQueryString(EGL_VERSION)` answers, which is
/// specified to start with it. Zero for anything unreadable: a display that will not say is one we
/// ask nothing of by version.
fn parse_egl_version(s: &str) -> Version {
    let mut it = s.split(|c: char| !c.is_ascii_digit()).filter(|p| !p.is_empty());
    let major = it.next().and_then(|p| p.parse().ok()).unwrap_or(0);
    let minor = it.next().and_then(|p| p.parse().ok()).unwrap_or(0);
    Version { major, minor }
}

/// The reason a host with these two halves adopts no shared storage, naming the half it lacks.
fn adoption_refusal(binds_egl_images: bool, imports_descriptors: bool) -> Option<&'static str> {
    if !binds_egl_images {
        Some("the GL driver cannot make an EGLImage a texture's storage")
    } else if !imports_descriptors {
        Some("the EGL display has no EGL_EXT_image_dma_buf_import")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A refusal stops the asking only while nothing was accepted: a driver that said yes once
    /// can say yes again, and a refusal after it is that one case's, not the driver's.
    #[test]
    fn only_a_refusal_with_no_acceptance_stops_the_asking() {
        let said = Said::default();
        assert!(!said.only_refused(), "nothing answered yet");
        said.first(false);
        assert!(said.only_refused());
        said.first(true);
        assert!(!said.only_refused(), "accepted once");
    }

    // What a stubbed `eglExportDMABUFImageMESA` pair will answer. Thread-local because the two
    // are plain `extern "C"` pointers with nowhere to carry a receiver, and one test per thread
    // is what `cargo test` already gives.
    #[cfg(not(target_os = "macos"))]
    thread_local! {
        static STUB: std::cell::RefCell<Stub> = std::cell::RefCell::new(Stub::default());
    }

    #[cfg(not(target_os = "macos"))]
    #[derive(Default)]
    struct Stub {
        fourcc: core::ffi::c_int,
        planes: core::ffi::c_int,
        modifier: u64,
        /// One per plane, duplicated into the export's array so the code under test owns what it
        /// is handed -- which is the contract the real driver has.
        fds: Vec<std::os::fd::OwnedFd>,
        strides: Vec<EGLint>,
        offsets: Vec<EGLint>,
    }

    #[cfg(not(target_os = "macos"))]
    unsafe extern "C" fn stub_query(
        _d: EGLDisplay,
        _i: EGLImageKHR,
        fourcc: *mut core::ffi::c_int,
        planes: *mut core::ffi::c_int,
        modifier: *mut EGLuint64KHR,
    ) -> EGLBoolean {
        STUB.with_borrow(|s| {
            // SAFETY: three out-pointers the caller under test passed as live locals.
            unsafe {
                *fourcc = s.fourcc;
                *planes = s.planes;
                *modifier = s.modifier;
            }
        });
        1
    }

    #[cfg(not(target_os = "macos"))]
    unsafe extern "C" fn stub_export(
        _d: EGLDisplay,
        _i: EGLImageKHR,
        fds: *mut core::ffi::c_int,
        strides: *mut EGLint,
        offsets: *mut EGLint,
    ) -> EGLBoolean {
        use std::os::fd::AsRawFd;
        STUB.with_borrow(|s| {
            for (at, fd) in s.fds.iter().enumerate() {
                // SAFETY: duplicating a descriptor this stub owns; the copy is what the code
                // under test takes ownership of, exactly as the driver's export hands one over.
                let dup = unsafe { libc::dup(fd.as_raw_fd()) };
                assert!(dup >= 0, "dup: {}", std::io::Error::last_os_error());
                // SAFETY: arrays of `MAX_PLANES` entries, written within the plane count the
                // query above reported.
                unsafe {
                    *fds.add(at) = dup;
                    *strides.add(at) = s.strides[at];
                    *offsets.add(at) = s.offsets[at];
                }
            }
        });
        1
    }

    /// A winsys over an embedder that vouches for a display nothing dereferences. Enough to call
    /// [`Winsys::export_image`], which touches the display only by passing it to the two stubs.
    #[cfg(not(target_os = "macos"))]
    fn stub_winsys() -> Winsys {
        let (winsys, _ctx0, _made) =
            Winsys::embedded(Box::new(FakeEmbedder::default()), &[Version { major: 3, minor: 2 }])
                .expect("a display the embedder vouched for");
        winsys
    }

    #[cfg(not(target_os = "macos"))]
    fn memfd(len: usize) -> std::os::fd::OwnedFd {
        use std::os::fd::{AsRawFd, FromRawFd};
        // SAFETY: a name that outlives the call, and no flags.
        let fd = unsafe { libc::memfd_create(c"virglrs-egl-test".as_ptr(), 0) };
        assert!(fd >= 0, "memfd_create: {}", std::io::Error::last_os_error());
        // SAFETY: a fresh descriptor nothing else holds.
        let fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) };
        // SAFETY: sizing a fresh memfd nothing has mapped.
        let rc = unsafe { libc::ftruncate(fd.as_raw_fd(), len as libc::off_t) };
        assert!(rc == 0, "ftruncate: {}", std::io::Error::last_os_error());
        fd
    }

    /// A compressed modifier's auxiliary plane travels with the buffer it describes.
    ///
    /// The numbers are this host's, measured through GBM: a 256x64 `ARGB8888` buffer created with
    /// `I915_FORMAT_MOD_Y_TILED_CCS` exports two planes -- colour at offset 0 pitch 1024, the
    /// compression plane at offset 65536 pitch 128 -- both descriptors naming one 131072-byte
    /// allocation. Taking plane 0 alone would hand an importer a buffer whose modifier promises a
    /// compression plane that is not in the layout.
    ///
    /// `alloc_size` is the other half of the point: `pitch * height` is 65536, which is the
    /// colour plane and not the buffer, and a mapping cut to it stops before the aux plane.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn a_compressed_modifiers_aux_plane_is_exported_with_the_colour_plane() {
        const Y_TILED_CCS: u64 = 0x0100_0000_0000_0004;
        let buffer = memfd(131072);
        let second = buffer.try_clone().expect("dup");
        STUB.with_borrow_mut(|s| {
            *s = Stub {
                fourcc: 0x3432_5241, // DRM_FORMAT_ARGB8888
                planes: 2,
                modifier: Y_TILED_CCS,
                fds: vec![buffer, second],
                strides: vec![1024, 128],
                offsets: vec![0, 65536],
            };
        });

        let winsys = stub_winsys();
        let (fd, layout) = winsys
            .export_image(
                stub_query,
                stub_export,
                core::ptr::dangling_mut(),
                256,
                64,
                crate::surface::PixelFormat::Bgra,
            )
            .expect("an export whose planes are one allocation");
        use std::os::fd::FromRawFd;
        // SAFETY: the descriptor the call handed back, owned here so the test closes it.
        drop(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) });

        assert_eq!(layout.planes.len(), 2, "both planes are described");
        assert_eq!(layout.planes[0], crate::surface::PlaneLayout { offset: 0, pitch: 1024 });
        assert_eq!(layout.planes[1], crate::surface::PlaneLayout { offset: 65536, pitch: 128 });
        assert_eq!(layout.modifier, Y_TILED_CCS);
        assert_eq!(
            layout.alloc_size, 131072,
            "the kernel's size for the whole buffer, not the colour plane's arithmetic"
        );
    }

    /// Planes in two allocations are refused, and every descriptor is closed on the way out.
    ///
    /// A `Surface` is one descriptor plus a layout, so a layout whose planes are separate buffers
    /// cannot be represented -- plane 1 would be imported at an offset into plane 0's memory.
    /// Two pipes stand in for two allocations: they have different inodes, and the read ends
    /// answer whether the write ends this handed out were closed, which no test of fd numbers
    /// could do without racing another thread's opens.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn planes_in_separate_allocations_are_refused_and_their_descriptors_closed() {
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

        let mut ends = Vec::new();
        let mut write_ends = Vec::new();
        for _ in 0..2 {
            let mut fds = [0 as core::ffi::c_int; 2];
            // SAFETY: a two-element array this call fills.
            let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_NONBLOCK) };
            assert!(rc == 0, "pipe2: {}", std::io::Error::last_os_error());
            // SAFETY: two fresh descriptors nothing else holds.
            ends.push(unsafe { OwnedFd::from_raw_fd(fds[0]) });
            write_ends.push(unsafe { OwnedFd::from_raw_fd(fds[1]) });
        }
        STUB.with_borrow_mut(|s| {
            *s = Stub {
                fourcc: 0x3432_5241,
                planes: 2,
                modifier: 0,
                fds: write_ends,
                strides: vec![1024, 1024],
                offsets: vec![0, 65536],
            };
        });

        let winsys = stub_winsys();
        let got = winsys.export_image(
            stub_query,
            stub_export,
            core::ptr::dangling_mut(),
            256,
            64,
            crate::surface::PixelFormat::Bgra,
        );
        let err = got.expect_err("two allocations cannot be one surface");
        assert_eq!(err.call, "a dma-buf export whose planes are not one allocation");

        // Drop the stub's own write ends, so the only thing that could still hold one open is a
        // descriptor the refusal leaked.
        STUB.with_borrow_mut(|s| s.fds.clear());
        for read_end in &ends {
            let mut byte = 0u8;
            // SAFETY: a descriptor this test owns, read into one live local byte.
            let n = unsafe { libc::read(read_end.as_raw_fd(), (&raw mut byte).cast(), 1) };
            assert_eq!(
                n, 0,
                "the refusal must close every descriptor it was handed; a leaked write end \
                 leaves this pipe open and the read returns EAGAIN instead of end-of-file"
            );
        }
    }

    /// More planes than a layout can hold is refused before anything is written into one.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn a_plane_count_a_layout_cannot_hold_is_refused() {
        STUB.with_borrow_mut(|s| {
            *s = Stub { fourcc: 0x3432_5241, planes: 5, ..Stub::default() };
        });
        let winsys = stub_winsys();
        let err = winsys
            .export_image(
                stub_query,
                stub_export,
                core::ptr::dangling_mut(),
                256,
                64,
                crate::surface::PixelFormat::Bgra,
            )
            .expect_err("five planes is past MAX_PLANES");
        assert_eq!(err.call, "a dma-buf export with no usable plane count");
    }

    /// An embedder that hands out tokens of its own and counts what it was asked for. The
    /// display is never dereferenced by anything this exercises, only compared against
    /// `EGL_NO_DISPLAY` and passed to `eglQueryString`, which answers null for a display it does
    /// not know.
    #[derive(Default)]
    struct FakeEmbedder {
        /// Whether this embedder can name its display, which is what decides between the two
        /// ways a winsys finds one. See [`GlContexts::display`].
        nameless: bool,
        minted: std::sync::Mutex<Vec<usize>>,
        destroyed: std::sync::Mutex<Vec<usize>>,
        bound: std::sync::Mutex<Vec<usize>>,
        shared_asked: std::sync::Mutex<Vec<bool>>,
        /// Refuse every bind from now on, as a display that lost its contexts would.
        refuse: std::sync::atomic::AtomicBool,
    }

    impl GlContexts for FakeEmbedder {
        fn display(&self) -> Option<EGLDisplay> {
            // Not null, so the winsys accepts it; never dereferenced.
            (!self.nameless).then(core::ptr::dangling_mut)
        }

        fn create(&self, _version: Version, shared: bool) -> Option<EGLContext> {
            let mut minted = self.minted.lock().expect("test");
            // Tokens of the embedder's own choosing, deliberately not EGL contexts.
            let token = 0x1000 + minted.len();
            minted.push(token);
            self.shared_asked.lock().expect("test").push(shared);
            Some(core::ptr::without_provenance_mut(token))
        }

        fn make_current(&self, ctx: EGLContext) -> Result<(), EglError> {
            if self.refuse.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(EglError {
                    call: "eglMakeCurrent",
                    code: proc::EGL_BAD_ACCESS as EGLint,
                });
            }
            self.bound.lock().expect("test").push(ctx.addr());
            Ok(())
        }

        fn destroy(&self, ctx: EGLContext) {
            self.destroyed.lock().expect("test").push(ctx.addr());
        }
    }

    /// The shadow of the current context moves only with the switch that makes it true. A
    /// switch the winsys refuses leaves the thread on the context it was on, and a record that
    /// moved anyway would have the next bind skipped on the belief that the program shadow is
    /// the new context's.
    #[test]
    fn a_refused_switch_leaves_the_shadow_on_the_context_the_thread_kept() {
        use super::super::current::{Current, GlContext};
        use super::super::proto::SubContextId;
        use std::sync::atomic::Ordering;

        let fake = Arc::new(FakeEmbedder::default());
        let embedder = Arc::clone(&fake);

        struct Lent(Arc<FakeEmbedder>);
        impl GlContexts for Lent {
            fn display(&self) -> Option<EGLDisplay> {
                self.0.display()
            }
            fn create(&self, version: Version, shared: bool) -> Option<EGLContext> {
                self.0.create(version, shared)
            }
            fn make_current(&self, ctx: EGLContext) -> Result<(), EglError> {
                self.0.make_current(ctx)
            }
            fn destroy(&self, ctx: EGLContext) {
                self.0.destroy(ctx);
            }
        }

        let v = Version { major: 3, minor: 2 };
        let (winsys, ctx0, _) = Winsys::embedded(Box::new(Lent(fake)), &[v])
            .expect("a display the embedder vouched for");
        let sub_ctx = winsys.create_context(v, Some(&ctx0)).expect("a second context");
        let sub = GlContext::Sub(crate::ids::ContextId::new(1).expect("non-zero"), SubContextId(0));

        let mut current = Current::ctx0();
        current.switch_to(&winsys, &sub_ctx, sub).expect("the embedder binds it");
        assert_eq!(current.on(), sub);

        embedder.refuse.store(true, Ordering::Relaxed);
        current
            .switch_to(&winsys, &ctx0, GlContext::Ctx0)
            .expect_err("the embedder refused the bind");
        assert_eq!(current.on(), sub, "the thread never left the context it was on");
    }

    /// Every context of an embedder-backed winsys is the embedder's, and goes back to it.
    ///
    /// The point is that it is all of them: a context this renderer minted for itself would be in
    /// a share group of its own, and the texture names it created there would mean nothing to the
    /// embedder that was handed one. Nothing here touches a GPU -- what is being pinned is which
    /// side of the boundary each context came from, which is a fact about the wiring.
    #[test]
    fn an_embedders_contexts_are_all_the_embedders() {
        let fake = Arc::new(FakeEmbedder::default());
        let counts = Arc::clone(&fake);

        struct Lent(Arc<FakeEmbedder>);
        impl GlContexts for Lent {
            fn display(&self) -> Option<EGLDisplay> {
                self.0.display()
            }
            fn create(&self, version: Version, shared: bool) -> Option<EGLContext> {
                self.0.create(version, shared)
            }
            fn make_current(&self, ctx: EGLContext) -> Result<(), EglError> {
                self.0.make_current(ctx)
            }
            fn destroy(&self, ctx: EGLContext) {
                self.0.destroy(ctx);
            }
        }

        let v = Version { major: 3, minor: 2 };
        // ctx0 comes back with the winsys: it is minted and bound to find the display, so it
        // cannot be left for the caller to remember.
        let (winsys, ctx0, made) = Winsys::embedded(Box::new(Lent(fake)), &[v])
            .expect("a display the embedder vouched for");
        assert_eq!(made, v);

        // No second thread can reach a factory that is only callable on this one.
        assert!(winsys.thread_display().is_none());

        let sub = winsys.create_context(v, Some(&ctx0)).expect("and every context beside it");
        winsys.make_current(&sub).expect("bound through the embedder");

        assert_eq!(*counts.minted.lock().expect("test"), vec![0x1000, 0x1001]);
        assert_eq!(*counts.bound.lock().expect("test"), vec![0x1000, 0x1001]);
        // The first has nothing to share with yet; everything after it says so.
        assert_eq!(*counts.shared_asked.lock().expect("test"), vec![false, true]);
        assert!(counts.destroyed.lock().expect("test").is_empty());

        drop(sub);
        drop(ctx0);
        assert_eq!(*counts.destroyed.lock().expect("test"), vec![0x1001, 0x1000]);
    }

    /// An embedder that can name no EGL display still gets a winsys, and it is not a lesser one.
    ///
    /// This is the shape QEMU's SDL console has: contexts on GLX, and so nothing for
    /// `get_egl_display` or `eglGetCurrentDisplay` to answer with. The renderer runs on the
    /// embedder's contexts and its GL, which is what this mode is; the C builds no winsys here
    /// either and renders. What must not happen is the display's absence being read as a host
    /// that cannot do sRGB -- `has_gl_colorspace` follows the C and says yes.
    ///
    /// Nothing is current on this thread and the fake's tokens are not EGL contexts, so
    /// `eglGetCurrentDisplay` answers `EGL_NO_DISPLAY` by specification. That is the case under
    /// test, not a shortcoming of the fake.
    #[test]
    fn an_embedder_that_names_no_display_still_gets_a_winsys() {
        let fake = Arc::new(FakeEmbedder { nameless: true, ..FakeEmbedder::default() });
        let counts = Arc::clone(&fake);

        struct Lent(Arc<FakeEmbedder>);
        impl GlContexts for Lent {
            fn display(&self) -> Option<EGLDisplay> {
                self.0.display()
            }
            fn create(&self, version: Version, shared: bool) -> Option<EGLContext> {
                self.0.create(version, shared)
            }
            fn make_current(&self, ctx: EGLContext) -> Result<(), EglError> {
                self.0.make_current(ctx)
            }
            fn destroy(&self, ctx: EGLContext) {
                self.0.destroy(ctx);
            }
        }

        let v = Version { major: 3, minor: 2 };
        let (winsys, ctx0, _) = Winsys::embedded(Box::new(Lent(fake)), &[v])
            .expect("an embedder with no display to name is still an embedder");

        assert!(winsys.has_gl_colorspace(), "the C says yes with no winsys, and so must this");
        assert_eq!(winsys.extensions().count(), 0, "there was no display to ask");
        // The context minted to look for a display is ctx0, not a probe to be thrown away.
        assert_eq!(*counts.minted.lock().expect("test"), vec![0x1000]);
        assert!(counts.destroyed.lock().expect("test").is_empty());

        drop(ctx0);
        assert_eq!(*counts.destroyed.lock().expect("test"), vec![0x1000]);
    }

    /// libEGL has to be there and answer for every core EGL command through
    /// `eglGetProcAddress`. It needs no display and no GPU: if this fails the link is wrong,
    /// not the driver.
    #[test]
    fn the_library_answers_for_every_core_command() {
        let egl = table();
        for feature in ["EGL_VERSION_1_0", "EGL_VERSION_1_4", "EGL_VERSION_1_5"] {
            assert!(egl.has_all_of(feature), "{feature}: missing {:?}", egl.missing());
        }
        assert!(egl.has_all_of("EGL_EXT_platform_base"));
        assert!(egl.has_all_of("EGL_KHR_image_base"));
    }

    /// `OpenGL ES <major>.<minor> ...` as the two numbers, for a comparison against a floor.
    fn parse_gl_version(s: &str) -> (u32, u32) {
        let mut it = s.split(|c: char| !c.is_ascii_digit()).filter(|p| !p.is_empty());
        let major = it.next().and_then(|p| p.parse().ok()).unwrap_or(0);
        let minor = it.next().and_then(|p| p.parse().ok()).unwrap_or(0);
        (major, minor)
    }

    /// A GLES 3.1 context on the surfaceless display, and the whole 3.1 core resolved through
    /// it. Needs a GPU with a surfaceless EGL: on Darwin that is the zink-on-KosmicKrisp stack,
    /// with `VK_ICD_FILENAMES` at the KK ICD and `MESA_LOADER_DRIVER_OVERRIDE=zink` the way
    /// `harness/replay/vkr-replay.sh` sets them; on a Linux host with Mesa it is nothing at all.
    #[test]
    fn a_gles_31_context_comes_up_surfaceless() {
        let _display = crate::vrend::one_display_at_a_time();
        let winsys = Winsys::open(Flavour::Gles).expect("the surfaceless display opens");
        assert!(winsys.version() >= Version { major: 1, minor: 4 });
        assert!(
            winsys.has_extension("EGL_KHR_image_base"),
            "{:?}",
            winsys.extensions().collect::<Vec<_>>()
        );
        let ctx =
            winsys.create_context(Version { major: 3, minor: 1 }, None).expect("a 3.1 context");
        winsys.make_current(&ctx).expect("current");
        let gl = winsys.procs();
        for feature in ["GL_ES_VERSION_2_0", "GL_ES_VERSION_3_0", "GL_ES_VERSION_3_1"] {
            assert!(gl.has_all_of(feature), "{feature}: missing {:?}", gl.missing());
        }
        // SAFETY: a context is current on this thread and `GL_VERSION` is a valid name.
        let version =
            c_str_to_string(
                unsafe { gl.glGetString()(super::super::gl::gles::GL_VERSION) } as *const c_char
            );
        // A version is a floor, not a request: `EGL_CONTEXT_MINOR_VERSION` asks for a context
        // that can do 3.1, and a driver is free to hand back one that can do more. Mesa answers
        // 3.2 here. What is being pinned is that 3.1 arrived, so read the number.
        let (major, minor) = parse_gl_version(&version);
        assert!((major, minor) >= (3, 1), "{version}");
        let second = winsys
            .create_context(Version { major: 3, minor: 1 }, Some(&ctx))
            .expect("a shared context");
        winsys.make_current(&second).expect("current");
        winsys.release_current().expect("released");
    }

    /// Every context vrend makes asks to be told when the driver resets it, on both flavours:
    /// a context that does not is never told it hung the GPU, so its guest is never refused
    /// and goes on hanging it (`Fault::Reset`).
    #[test]
    fn a_context_of_either_flavour_loses_itself_on_reset() {
        use super::super::gl::gles;
        let _display = crate::vrend::one_display_at_a_time();
        for (flavour, version) in [
            (Flavour::Gles, Version { major: 3, minor: 1 }),
            (Flavour::Gl, Version { major: 3, minor: 3 }),
        ] {
            let winsys = Winsys::open(flavour).expect("the surfaceless display opens");
            assert!(winsys.has_extension("EGL_EXT_create_context_robustness"), "{flavour:?}");
            let ctx = winsys.create_context(version, None).expect("a robust context");
            winsys.make_current(&ctx).expect("current");
            let mut strategy = 0;
            // SAFETY: a context is current on this thread, and the name writes one integer.
            unsafe {
                winsys.procs().glGetIntegerv()(gles::GL_RESET_NOTIFICATION_STRATEGY, &mut strategy)
            };
            assert_eq!(strategy as u32, gles::GL_LOSE_CONTEXT_ON_RESET, "{flavour:?}");
            winsys.release_current().expect("released");
        }
    }

    #[cfg(target_os = "macos")]
    /// The two planes of one planar surface import as two images, each in its own layout.
    ///
    /// This is the whole storage model behind a composite decode target: the planes share an
    /// allocation and are reached separately, so if the driver will not take the plane
    /// attributes there is nothing above this that can work. It asks the driver rather than
    /// asserting the attribute values, because the values are only right if Mesa agrees.
    #[test]
    fn each_plane_of_a_planar_surface_imports_as_its_own_image() {
        use crate::surface::{PlanarFormat, Surface};

        let _display = crate::vrend::one_display_at_a_time();
        let winsys = Winsys::open(Flavour::Gles).expect("the surfaceless display opens");
        let surface: Arc<dyn Held> = Arc::new(
            Surface::planar(64, 64, PlanarFormat::BiPlanar420, None).expect("a planar surface"),
        );
        let id = surface.surface().id();

        let luma = winsys
            .image_from_surface_plane(Arc::clone(&surface), Plane::Luma)
            .expect("the driver imports the luma plane");
        let chroma = winsys
            .image_from_surface_plane(Arc::clone(&surface), Plane::ChromaPair)
            .expect("the driver imports the chroma plane");

        assert_ne!(luma.raw(), chroma.raw(), "a plane image per plane, not one image twice");
        assert_eq!(luma.surface().id(), id, "both image the surface they were made from");
        assert_eq!(chroma.surface().id(), id);

        // Each holds its own share, so dropping one leaves the other imaging a live surface.
        drop(luma);
        assert_eq!(chroma.surface().id(), id);
    }

    #[cfg(target_os = "macos")]
    /// A plane image samples the plane it asked for, asked by content.
    ///
    /// The import succeeding proves only that the driver took the attributes, and the image's
    /// own width and height cannot settle it either: they are set from the geometry the import
    /// was handed, so a chroma image reports half-resolution because that is what it was told,
    /// whether or not the plane index reached Metal underneath. Both are measurements of this
    /// side's own input.
    ///
    /// Content is the oracle that cannot lie. Each plane gets a different byte through the CPU,
    /// and each image is read back through a framebuffer. If the index is dropped anywhere
    /// between EGL and Metal, both images are plane 0 and the chroma read returns the luma
    /// pattern.
    #[test]
    fn a_plane_image_samples_the_plane_it_asked_for() {
        use super::super::gl::Gl;
        use super::super::gl::gles::{
            GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER, GL_FRAMEBUFFER_COMPLETE, GL_RED, GL_RG,
            GL_TEXTURE_2D, GL_UNSIGNED_BYTE,
        };
        use crate::surface::{PlanarFormat, Surface};

        let _display = crate::vrend::one_display_at_a_time();

        const LUMA_BYTE: u8 = 0x10;
        const CHROMA_BYTE: u8 = 0x80;

        let winsys = Winsys::open(Flavour::Gles).expect("the surfaceless display opens");
        let ctx =
            winsys.create_context(Version { major: 3, minor: 1 }, None).expect("a 3.1 context");
        winsys.make_current(&ctx).expect("current");
        let gl = Gl::new(winsys.procs(), crate::vrend::features::Api::Gles(30));

        let surface =
            Surface::planar(64, 64, PlanarFormat::BiPlanar420, None).expect("a planar surface");
        assert!(surface.fill_plane(0, LUMA_BYTE), "the luma plane fills");
        assert!(surface.fill_plane(1, CHROMA_BYTE), "the chroma plane fills");
        let surface: Arc<dyn Held> = Arc::new(surface);

        let read = |plane: Plane, format, w, h| -> Vec<u8> {
            let image = winsys
                .image_from_surface_plane(Arc::clone(&surface), plane)
                .expect("the driver imports the plane");
            let texture = gl.gen_texture();
            gl.bind_texture(GL_TEXTURE_2D, Some(texture));
            gl.egl_image_target_texture_2d(GL_TEXTURE_2D, &image);
            let fb = gl.gen_framebuffer();
            gl.bind_framebuffer(GL_FRAMEBUFFER, Some(fb));
            gl.framebuffer_texture_2d(GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, Some(texture), 0);
            assert_eq!(
                gl.check_framebuffer_status(),
                GL_FRAMEBUFFER_COMPLETE,
                "a plane texture is not renderable, so this test cannot read it"
            );
            let mut out = vec![0u8; (w * h) as usize * if format == GL_RG { 2 } else { 1 }];
            assert!(gl.read_pixels(0, 0, w, h, format, GL_UNSIGNED_BYTE, &mut out), "readback");
            gl.bind_framebuffer(GL_FRAMEBUFFER, None);
            out
        };

        let luma = read(Plane::Luma, GL_RED, 64, 64);
        let chroma = read(Plane::ChromaPair, GL_RG, 32, 32);

        assert!(luma.iter().all(|&b| b == LUMA_BYTE), "luma read {:?}", &luma[..8]);
        assert!(
            chroma.iter().all(|&b| b == CHROMA_BYTE),
            "the chroma image did not sample the chroma plane; it read {:?}. A read of \
             {LUMA_BYTE:#04x} means the plane index was dropped between EGL and Metal and both \
             images are plane 0.",
            &chroma[..8]
        );
    }

    /// A shared buffer made linear is linear: the allocator answers `LINEAR`, the driver images
    /// it as a render target, and what GL draws lands in the descriptor's bytes as plain rows.
    ///
    /// That last half is what the layout query promises the guest. A buffer GBM called linear
    /// and GL then rendered tiled into would pass every check on the descriptor and still hand a
    /// KMS scanout or a venus import a sheared picture, so the rows are read back and compared.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn a_linear_shared_buffer_is_rendered_into_as_rows() {
        use crate::dmabuf::PixelFormat;
        use crate::surface::DRM_FORMAT_MOD_LINEAR;
        use crate::vrend::gl::Gl;
        use crate::vrend::gl::gles::{
            GL_COLOR_ATTACHMENT0, GL_COLOR_BUFFER_BIT, GL_FRAMEBUFFER, GL_FRAMEBUFFER_COMPLETE,
            GL_TEXTURE_2D,
        };

        let _display = crate::vrend::one_display_at_a_time();
        const W: u32 = 64;
        const H: u32 = 48;

        let mut winsys = Winsys::open(Flavour::Gles).expect("the surfaceless display opens");
        let ctx =
            winsys.create_context(Version { major: 3, minor: 1 }, None).expect("a 3.1 context");
        winsys.make_current(&ctx).expect("current");
        assert!(winsys.linear_surface(W, H, PixelFormat::Bgra).is_none(), "off until asked for");
        assert!(!winsys.reports_layouts(), "and no layouts are reported while it is");
        let node = winsys.linear_shared().expect("this host has a render node GBM opens");
        assert!(winsys.reports_layouts());

        let surface = winsys
            .linear_surface(W, H, PixelFormat::Bgra)
            .expect("asked for")
            .expect("GBM makes a linear BGRA render target");
        let layout = *surface.layout();
        assert_eq!(layout.modifier, DRM_FORMAT_MOD_LINEAR, "from {}", node.display());
        assert!(layout.bytes_per_row() >= W * 4, "a pitch that holds a row");
        let surface = Arc::new(surface);

        let gl = Gl::new(winsys.procs(), crate::vrend::features::Api::Gles(30));
        let image = winsys
            .image_from_surface(Arc::clone(&surface) as Arc<dyn Held>)
            .expect("the driver images its own allocator's buffer");
        let texture = gl.gen_texture();
        gl.bind_texture(GL_TEXTURE_2D, Some(texture));
        gl.egl_image_target_texture_2d(GL_TEXTURE_2D, &image);
        let fb = gl.gen_framebuffer();
        gl.bind_framebuffer(GL_FRAMEBUFFER, Some(fb));
        gl.framebuffer_texture_2d(GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, Some(texture), 0);
        assert_eq!(gl.check_framebuffer_status(), GL_FRAMEBUFFER_COMPLETE, "renderable");
        gl.viewport(0, 0, W as i32, H as i32);
        // Blue, so the byte order is checked too: ARGB8888 is B, G, R, A in memory.
        gl.clear_color([0.0, 0.0, 1.0, 1.0]);
        gl.clear(GL_COLOR_BUFFER_BIT);
        gl.finish();

        let mut rows = vec![0u8; (W * 4 * H) as usize];
        assert_eq!(surface.read_rows(&mut rows, (W * 4) as usize, H), H, "every row maps");
        let blue = [0xff, 0x00, 0x00, 0xff];
        assert!(
            rows.as_chunks::<4>().0.iter().all(|px| *px == blue),
            "the rows are not the clear colour, so the bytes are not laid out as rows: {:?}",
            &rows[..16]
        );
    }

    /// A host lacking either half of adoption says which, so the init line can name it; one with
    /// both says nothing.
    #[test]
    fn adoption_names_the_half_the_host_lacks() {
        assert_eq!(adoption_refusal(true, true), None);
        let no_import = adoption_refusal(true, false).expect("no import is a refusal");
        assert!(no_import.contains("EGL_EXT_image_dma_buf_import"), "{no_import}");
        let no_bind = adoption_refusal(false, true).expect("no bind is a refusal");
        assert!(no_bind.contains("EGLImage"), "{no_bind}");
    }
}
