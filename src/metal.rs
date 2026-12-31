// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! IOSurfaces: the only currency a macOS host has for handing pixels to another process.
//!
//! There is no dma-buf here. A scanout blob's storage is an IOSurface, the supervisor composites
//! from it without a copy, and a guest's `VkImage` is imported *over* it -- which is why this
//! module mints them rather than asking Vulkan for one. It has to: KosmicKrisp supports
//! `VK_EXT_external_memory_metal`, so it will import an IOSurface, but not `VK_EXT_metal_objects`,
//! so no `VkImage` can produce one. The surface is the host's to create and the guest's to render
//! into.
//!
//! One of the named unsafe modules (CLAUDE.md). The unsafe here is entirely foreign calls into
//! IOSurface and CoreFoundation, and the invariant it all rests on is refcounting: this module
//! owns exactly the references it took, and [`Surface`] is what makes owning them a type rather
//! than a discipline.
//!
//! **An id is worth nothing after its surface dies.** Ids are recycled immediately, so a stored
//! one names a stranger's surface as soon as ours is freed, and releasing a stranger's surface
//! frees storage its owner cannot re-mint. [`Surface::id`] asks the live surface every time, and
//! there is no way to name a surface except by holding one. The one table keyed by id is the
//! registry of published surfaces, and it is safe for the same reason: an entry leaves before its
//! surface dies.
//!
//! **A surface reaches another process by Mach port, not by id.** The embedder installs a
//! [`Publisher`], and every surface minted under one is created non-global and handed to it as a
//! [`SurfacePort`]; a global surface can be read by any process on the machine that guesses its
//! id, which for a guest's screen is a leak. With no publisher installed surfaces are global,
//! because then an id is the only transport there is.
//!
//! Metal is here for one question: the row pitch a linear Metal texture of a given width takes.
//! The venus scanout path never asks it -- its pitch is the driver's own
//! `VkSubresourceLayout::rowPitch` for the image the surface will back -- but a classic scanout
//! has no `VkImage` to ask, and the importer that will one day lay a linear image over its bytes
//! computes its pitch from exactly this alignment. That one Objective-C message lives here and
//! nowhere else.

use std::collections::BTreeMap;
use std::ffi::{c_char, c_void};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use crate::ids::SurfaceId;
use crate::surface::PlaneShape;
use crate::vrend::formats::DrmFourcc;

// ------------------------------------------------------------------ foreign

/// An opaque CoreFoundation object. Every type below is one; they are distinguished by the
/// functions that accept them, exactly as they are in C.
#[repr(C)]
struct CfType {
    _private: [u8; 0],
}

type CfTypeRef = *const CfType;

/// `CFIndex`, and `CFNumberType` which is one.
type CfIndex = isize;

/// `kCFNumberSInt32Type`. The only number this module makes: every IOSurface property it sets is
/// a 32-bit count, and giving them all one type keeps the pointer-to-value cast below honest.
const CF_NUMBER_SINT32: CfIndex = 3;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFBooleanTrue: CfTypeRef;
    static kCFBooleanFalse: CfTypeRef;
    static kCFTypeDictionaryKeyCallBacks: CfType;
    static kCFTypeDictionaryValueCallBacks: CfType;
    static kCFTypeArrayCallBacks: CfType;

    fn CFRelease(cf: CfTypeRef);
    fn CFArrayCreate(
        allocator: CfTypeRef,
        values: *const CfTypeRef,
        count: CfIndex,
        callbacks: *const CfType,
    ) -> CfTypeRef;
    fn CFNumberCreate(allocator: CfTypeRef, ty: CfIndex, value: *const c_void) -> CfTypeRef;
    fn CFDictionaryCreate(
        allocator: CfTypeRef,
        keys: *const CfTypeRef,
        values: *const CfTypeRef,
        count: CfIndex,
        key_callbacks: *const CfType,
        value_callbacks: *const CfType,
    ) -> CfTypeRef;
}

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    static kIOSurfaceWidth: CfTypeRef;
    static kIOSurfaceHeight: CfTypeRef;
    static kIOSurfaceBytesPerElement: CfTypeRef;
    static kIOSurfaceBytesPerRow: CfTypeRef;
    static kIOSurfacePixelFormat: CfTypeRef;
    static kIOSurfaceIsGlobal: CfTypeRef;
    static kIOSurfacePlaneInfo: CfTypeRef;
    static kIOSurfacePlaneWidth: CfTypeRef;
    static kIOSurfacePlaneHeight: CfTypeRef;
    static kIOSurfacePlaneBytesPerElement: CfTypeRef;
    static kIOSurfacePlaneBytesPerRow: CfTypeRef;
    static kIOSurfacePlaneOffset: CfTypeRef;
    static kIOSurfaceAllocSize: CfTypeRef;

    fn IOSurfaceCreate(properties: CfTypeRef) -> CfTypeRef;
    fn IOSurfaceCreateMachPort(surface: CfTypeRef) -> u32;
    #[cfg(test)]
    fn IOSurfaceLookupFromMachPort(port: u32) -> CfTypeRef;
    fn IOSurfaceGetID(surface: CfTypeRef) -> u32;
    fn IOSurfaceGetBaseAddress(surface: CfTypeRef) -> *mut c_void;
    fn IOSurfaceGetAllocSize(surface: CfTypeRef) -> usize;
    fn IOSurfaceGetBytesPerRow(surface: CfTypeRef) -> usize;
    fn IOSurfaceGetWidth(surface: CfTypeRef) -> usize;
    fn IOSurfaceGetHeight(surface: CfTypeRef) -> usize;
    fn IOSurfaceGetBytesPerElement(surface: CfTypeRef) -> usize;
    fn IOSurfaceGetPixelFormat(surface: CfTypeRef) -> u32;
    fn IOSurfaceIsInUse(surface: CfTypeRef) -> u8;
    fn IOSurfaceGetPlaneCount(surface: CfTypeRef) -> usize;
    fn IOSurfaceGetWidthOfPlane(surface: CfTypeRef, plane: usize) -> usize;
    fn IOSurfaceGetHeightOfPlane(surface: CfTypeRef, plane: usize) -> usize;
    fn IOSurfaceGetBytesPerRowOfPlane(surface: CfTypeRef, plane: usize) -> usize;
    fn IOSurfaceGetBaseAddressOfPlane(surface: CfTypeRef, plane: usize) -> *mut c_void;
    fn IOSurfaceLock(surface: CfTypeRef, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceUnlock(surface: CfTypeRef, options: u32, seed: *mut u32) -> i32;
}

/// `kIOSurfaceLockReadOnly`. Read-only is not an optimisation here: locking for write would
/// invalidate the GPU's copy of pixels the guest is still rendering into.
const LOCK_READ_ONLY: u32 = 1;

/// `kIOSurfaceLockReadWrite`, the absence of every option. The only writer here is the decode
/// path putting a picture into a plane; everything else reads.
const LOCK_READ_WRITE: u32 = 0;

// libSystem: the two Mach calls a surface's send right needs. `mach_task_self` is a macro over
// this variable in C.
unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_port_deallocate(task: u32, name: u32) -> i32;
}

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> *mut c_void;
}

#[link(name = "objc", kind = "dylib")]
unsafe extern "C" {
    fn sel_registerName(name: *const c_char) -> *const c_void;
    fn objc_msgSend();
}

/// The system Metal device, created once and never released, exactly as the C caches it: it is
/// asked one alignment on the resource-create path and outlives every surface.
struct Device(NonNull<c_void>);

// SAFETY: an `id<MTLDevice>` is documented thread-safe, and the only message sent to it is a
// query of a fixed device property.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

fn device() -> Option<&'static Device> {
    static DEVICE: OnceLock<Option<Device>> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            // SAFETY: a plain C entry point of the Metal framework, returning a +1 reference or
            // null. The reference is kept for the life of the process.
            NonNull::new(unsafe { MTLCreateSystemDefaultDevice() }).map(Device)
        })
        .as_ref()
}

/// `[device minimumLinearTextureAlignmentForPixelFormat:]`, or `None` when there is no device
/// or it answers zero.
fn linear_alignment(mtl_format: u64) -> Option<u64> {
    let device = device()?;
    // SAFETY: `objc_msgSend` is called through a signature matching the selector's -- receiver,
    // selector, one `MTLPixelFormat` (an `NSUInteger`), returning an `NSUInteger` -- which is
    // the documented way to send a message from C on arm64. The selector is a literal, the
    // receiver a live device.
    let align = unsafe {
        let send: unsafe extern "C" fn(*mut c_void, *const c_void, u64) -> u64 =
            core::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        send(
            device.0.as_ptr(),
            sel_registerName(c"minimumLinearTextureAlignmentForPixelFormat:".as_ptr()),
            mtl_format,
        )
    };
    (align != 0).then_some(align)
}

// ------------------------------------------------------------------- pixels

/// A pixel format a surface can be minted in.
///
/// An enum rather than a newtype over IOSurface's FourCC, so that the two things this module must
/// know about a format -- its code and its pixel size -- are derived from one variant instead of
/// travelling as a pair a caller could mismatch. A format we do not handle is then a build error
/// at the call site rather than a surface laid out to the wrong stride.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PixelFormat {
    /// 32-bit BGRA, what a compositor presents.
    Bgra,
    /// 32-bit RGBA. The same bytes in the other order, and a scanout is minted in whichever the
    /// image was created in -- the surface describes its own channel order, so presenting one is
    /// no more work than the other, and swapping to a canonical one would mean a copy per frame.
    Rgba,
    /// One 8-bit channel: the luma plane of a picture a guest's video decoder shares plane by
    /// plane, each plane a resource of its own. Never a scanout.
    R8,
    /// Two interleaved 8-bit channels: that picture's chroma plane. Never a scanout.
    Rg8,
}

impl PixelFormat {
    /// Every format, for a caller that has a code and wants the format it names.
    const ALL: [PixelFormat; 4] =
        [PixelFormat::Bgra, PixelFormat::Rgba, PixelFormat::R8, PixelFormat::Rg8];

    /// The DRM fourcc a guest and an embedder name it by.
    ///
    /// One code per format, and [`PixelFormat::from_drm`] takes exactly these back, so a code
    /// taken in is the code answered. An opaque `XR24` or `XB24` is refused rather than taken as
    /// an alias: an alias is a code that comes back different from the one sent.
    pub fn drm_fourcc(self) -> DrmFourcc {
        match self {
            PixelFormat::Bgra => DrmFourcc::new(*b"AR24"),
            PixelFormat::Rgba => DrmFourcc::new(*b"AB24"),
            PixelFormat::R8 => DrmFourcc::new(*b"R8  "),
            PixelFormat::Rg8 => DrmFourcc::new(*b"GR88"),
        }
    }

    /// The format a DRM fourcc names, or `None` for one no surface is minted in.
    pub fn from_drm(code: DrmFourcc) -> Option<PixelFormat> {
        Self::ALL.into_iter().find(|f| f.drm_fourcc() == code)
    }

    /// The FourCC IOSurface names it by.
    fn fourcc(self) -> u32 {
        match self {
            PixelFormat::Bgra => u32::from_be_bytes(*b"BGRA"),
            PixelFormat::Rgba => u32::from_be_bytes(*b"RGBA"),
            PixelFormat::R8 => u32::from_be_bytes(*b"L008"),
            PixelFormat::Rg8 => u32::from_be_bytes(*b"2C08"),
        }
    }

    /// How many bytes one pixel takes.
    fn bytes_per_element(self) -> u32 {
        match self {
            PixelFormat::Bgra | PixelFormat::Rgba => 4,
            PixelFormat::R8 => 1,
            PixelFormat::Rg8 => 2,
        }
    }

    /// The `MTLPixelFormat` a linear texture over these bytes would be.
    fn mtl_format(self) -> u64 {
        match self {
            PixelFormat::Bgra => 80, // MTLPixelFormatBGRA8Unorm
            PixelFormat::Rgba => 70, // MTLPixelFormatRGBA8Unorm
            PixelFormat::R8 => 10,   // MTLPixelFormatR8Unorm
            PixelFormat::Rg8 => 30,  // MTLPixelFormatRG8Unorm
        }
    }

    /// The row pitch a linear Metal texture `width` pixels wide takes in this format: the tight
    /// row, aligned up to what the device demands. `None` when there is no device to ask.
    ///
    /// This is the pitch an importer laying a linear `VkImage` over the surface's bytes will
    /// compute for itself, so a surface minted at any other pitch shears under it.
    pub fn linear_pitch(self, width: u32) -> Option<u32> {
        let align = linear_alignment(self.mtl_format())?;
        let row = u64::from(width) * u64::from(self.bytes_per_element());
        u32::try_from(row.div_ceil(align) * align).ok()
    }
}

/// The layout of a planar surface.
///
/// A separate type from [`PixelFormat`], not another variant of it, because a planar surface has
/// no single pixel size: each plane has its own, and a format that answered `bytes_per_element`
/// with one number would be answering for a plane it was not asked about. The kernel lays a
/// planar surface out from the plane list alone, so that list is the whole description.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlanarFormat {
    /// `'420f'` -- `kCVPixelFormatType_420YpCbCr8BiPlanarFullRange`. A full-resolution 8-bit luma
    /// plane, then a half-resolution plane of interleaved two-byte chroma. What VideoToolbox
    /// decodes 8-bit 4:2:0 into, and what NV12 names on the wire.
    BiPlanar420,
    /// `'420v'` -- `kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange`. The same planes, named so that
    /// whoever reads the surface takes its samples for limited range: an encoder writes the range
    /// into its stream, and has nothing but the name to go by.
    BiPlanar420Video,
}

impl PlanarFormat {
    /// The FourCC IOSurface names it by.
    fn fourcc(self) -> u32 {
        match self {
            PlanarFormat::BiPlanar420 => u32::from_be_bytes(*b"420f"),
            PlanarFormat::BiPlanar420Video => u32::from_be_bytes(*b"420v"),
        }
    }

    /// The DRM fourcc a guest and an embedder name it by.
    pub fn drm_fourcc(self) -> DrmFourcc {
        match self {
            PlanarFormat::BiPlanar420 | PlanarFormat::BiPlanar420Video => DrmFourcc::new(*b"NV12"),
        }
    }

    /// The `MTLPixelFormat` a plane is *sampled* as, which is what its pitch must suit.
    ///
    /// Asked per plane rather than of the surface, because the surface has no Metal format at
    /// all: `420f` names the pair, and a plane is imported as its own single- or two-component
    /// texture. Aligning a plane as if for the composite is a measured way to slide every row
    /// sideways.
    fn plane_mtl_format(self, plane: usize) -> u64 {
        match (self, plane) {
            (PlanarFormat::BiPlanar420 | PlanarFormat::BiPlanar420Video, 0) => 10, // MTLPixelFormatR8Unorm
            (PlanarFormat::BiPlanar420 | PlanarFormat::BiPlanar420Video, _) => 30, // MTLPixelFormatRG8Unorm
        }
    }

    /// How many bytes one sample of a plane is.
    ///
    /// Stated here and read everywhere, because it is the number a copy into the plane strides
    /// by and the one its row length is built from -- and a second statement of it somewhere
    /// else is a sheared plane waiting to happen.
    pub fn bytes_per_element(self, plane: usize) -> u32 {
        match (self, plane) {
            (PlanarFormat::BiPlanar420 | PlanarFormat::BiPlanar420Video, 0) => 1,
            (PlanarFormat::BiPlanar420 | PlanarFormat::BiPlanar420Video, _) => 2,
        }
    }

    /// What each plane of a `width` x `height` surface is, laid out.
    ///
    /// Chroma rounds *up*: an odd-sized picture still has a chroma sample for its last column,
    /// and a plane a row short of the luma it subsamples is one the decoder writes past.
    ///
    /// `None` when there is no Metal device to ask for an alignment -- the pitch is not
    /// something to guess at, since a guess that is too small is a sheared plane and a guess
    /// that is too large is silently wasted memory.
    pub fn planes(self, width: u32, height: u32) -> Option<[PlaneShape; 2]> {
        let extents = match self {
            PlanarFormat::BiPlanar420 | PlanarFormat::BiPlanar420Video => {
                [(width, height), (width.div_ceil(2), height.div_ceil(2))]
            }
        };
        let mut offset = 0u32;
        let mut planes =
            [PlaneShape { width: 0, height: 0, bytes_per_element: 0, bytes_per_row: 0, offset: 0 };
                2];
        for (i, (width, height)) in extents.into_iter().enumerate() {
            let bytes_per_element = self.bytes_per_element(i);
            let align = u32::try_from(linear_alignment(self.plane_mtl_format(i))?).ok()?;
            let bytes_per_row = (width * bytes_per_element).div_ceil(align) * align;
            planes[i] = PlaneShape { width, height, bytes_per_element, bytes_per_row, offset };
            offset = offset.checked_add(bytes_per_row.checked_mul(height)?)?;
        }
        Some(planes)
    }
}

// ------------------------------------------------------------------ surface

/// A live IOSurface, and the one way to name one.
///
/// Owns a single reference, released on drop. Everything about the surface is asked of the
/// surface -- see the module docs on why nothing is cached here, ids least of all.
pub struct Surface {
    surface: NonNull<CfType>,
    /// Who it was handed to, if anyone: the one it must be released to.
    publisher: Option<Arc<dyn Publisher>>,
    /// Whether a reader outside vrend has been lent this surface. See [`Self::mark_lent`].
    lent: std::sync::atomic::AtomicBool,
}

// SAFETY: an `IOSurfaceRef` is a CoreFoundation object whose accessors are read-only queries of
// immutable creation-time properties, and whose refcount is atomic. This type hands out no
// interior pointers except `host_addr`, which is an address rather than a reference and which the
// caller may only use through a mapping it establishes itself.
unsafe impl Send for Surface {}
unsafe impl Sync for Surface {}

impl crate::surface::Held for Surface {
    fn surface(&self) -> &Surface {
        self
    }
}

impl Surface {
    /// Mint a scanout surface whose rows are laid out exactly as `bytes_per_row` says.
    ///
    /// The pitch is the caller's because only the caller knows it: for a venus scanout it is the
    /// driver's own `VkSubresourceLayout::rowPitch` for the linear image whose memory these bytes
    /// will back. IOSurface may refuse to lay the surface out that way and pick its own -- so the
    /// surface reports what it *did*, in [`Self::bytes_per_row`], and the caller compares. This
    /// module does not decide what a mismatch means: for a zero-copy import it is fatal, and for
    /// a surface that will be copied into it is not, and neither call site is here.
    pub fn scanout(
        width: u32,
        height: u32,
        format: PixelFormat,
        bytes_per_row: u32,
        publisher: Option<&Arc<dyn Publisher>>,
    ) -> Result<Surface, SurfaceError> {
        Self::linear(
            width,
            height,
            format.bytes_per_element(),
            bytes_per_row,
            format.fourcc(),
            publisher,
        )
    }

    /// Mint a surface laid out exactly like `like`: same size, pixel format and row pitch, so its
    /// bytes can be copied from `like`'s as one block, and handed to whoever `like` was. What a
    /// presented frame is copied into.
    pub fn scanout_like(like: &Surface) -> Result<Surface, SurfaceError> {
        // SAFETY: we hold a reference to `like`; these read immutable creation-time properties.
        let (bytes_per_element, fourcc) = unsafe {
            (IOSurfaceGetBytesPerElement(like.as_ref()), IOSurfaceGetPixelFormat(like.as_ref()))
        };
        Self::linear(
            like.width(),
            like.height(),
            u32::try_from(bytes_per_element).map_err(|_| SurfaceError::Refused)?,
            like.bytes_per_row(),
            fourcc,
            like.publisher.as_ref(),
        )
    }

    /// One plane, `width` x `height`, rows `bytes_per_row` apart.
    fn linear(
        width: u32,
        height: u32,
        bytes_per_element: u32,
        bytes_per_row: u32,
        fourcc: u32,
        publisher: Option<&Arc<dyn Publisher>>,
    ) -> Result<Surface, SurfaceError> {
        // A surface with no pixels has no storage, and IOSurface's own refusal of one arrives as
        // a null with no reason attached. Name it here instead.
        if width == 0 || height == 0 {
            return Err(SurfaceError::ZeroExtent);
        }
        if bytes_per_row == 0 {
            return Err(SurfaceError::NoPitch);
        }

        let global = global_for(publisher);

        // SAFETY: the statics are the framework's exported property keys, and every value is a
        // `CFNumber` this call makes and releases below. `CFDictionaryCreate` copies the array and
        // retains what it holds, so the numbers are ours to release the moment it returns.
        let surface = unsafe {
            let numbers = [
                Number::new(width),
                Number::new(height),
                Number::new(bytes_per_element),
                Number::new(bytes_per_row),
                Number::new(fourcc),
            ];
            if numbers.iter().any(|n| n.0.is_null()) {
                return Err(SurfaceError::Refused);
            }
            let keys = [
                kIOSurfaceWidth,
                kIOSurfaceHeight,
                kIOSurfaceBytesPerElement,
                kIOSurfaceBytesPerRow,
                kIOSurfacePixelFormat,
                kIOSurfaceIsGlobal,
            ];
            let values = [
                numbers[0].0,
                numbers[1].0,
                numbers[2].0,
                numbers[3].0,
                numbers[4].0,
                // Global only when there is no publisher to hand it to (or it asked): a global
                // surface is resolvable by any process on the machine.
                global,
            ];
            let properties = CFDictionaryCreate(
                std::ptr::null(),
                keys.as_ptr(),
                values.as_ptr(),
                keys.len() as CfIndex,
                &raw const kCFTypeDictionaryKeyCallBacks,
                &raw const kCFTypeDictionaryValueCallBacks,
            );
            if properties.is_null() {
                return Err(SurfaceError::Refused);
            }
            let surface = IOSurfaceCreate(properties);
            CFRelease(properties);
            surface
        };

        // SAFETY: `IOSurfaceCreate` returns a +1 reference or null, and `Surface` takes that one
        // reference -- there is no second owner and no second release.
        NonNull::new(surface.cast_mut())
            .map(|surface| {
                Surface { surface, publisher: None, lent: Default::default() }
                    .handed_over(publisher.cloned())
            })
            .ok_or(SurfaceError::Refused)
    }

    /// Mint a surface for a classic resource, at the pitch a linear Metal texture of its width
    /// takes.
    ///
    /// There is no driver layout to match here -- the resource is a GL texture whose storage
    /// this surface becomes -- but there will be an importer: a venus context that lays a linear
    /// image over these bytes computes its pitch from the device's alignment, and this is that
    /// pitch. IOSurface may still lay the rows out its own way; unlike the venus path, a
    /// mismatch is not fatal, because refusing the surface would take every shared buffer down
    /// with it. It is reported instead, once, as the only warning an importer's shear will get.
    pub fn plain(
        width: u32,
        height: u32,
        format: PixelFormat,
        publisher: Option<&Arc<dyn Publisher>>,
    ) -> Result<Surface, SurfaceError> {
        let pitch = format.linear_pitch(width).ok_or(SurfaceError::NoPitch)?;
        let surface = Surface::scanout(width, height, format, pitch, publisher)?;
        if surface.bytes_per_row() != pitch {
            eprintln!(
                "[virglrs] IOSurface overrode the row pitch (asked {pitch}, got {}) for \
                 {width}x{height}: a linear importer will shear",
                surface.bytes_per_row()
            );
        }
        Ok(surface)
    }

    /// The surface as the `EGLClientBuffer` an EGL image is created from.
    ///
    /// The one place a raw reference leaves this module, and it leaves as a pointer for the
    /// importer's call and nothing else: the importer holds the `Surface` for the whole life of
    /// its import, which is what makes the pointer good for that long.
    pub(crate) fn client_buffer(&self) -> *mut c_void {
        self.surface.as_ptr().cast()
    }
    /// Mint a planar surface: one allocation, every plane inside it, laid out as this side says.
    ///
    /// This is the storage a composite decode target needs -- the shape where the guest creates
    /// *one* resource in a planar format and chains its planes behind it, rather than one
    /// resource per plane.
    ///
    /// **Offsets and pitches are dictated, never discovered.** The guest is told this layout and
    /// addresses the planes by it, so a surface IOSurface laid out its own way shears every
    /// plane after the first. Left to itself the kernel does exactly that -- a 64-byte luma row
    /// comes back with a 128-byte pitch -- so all five numbers are sent per plane and the result
    /// is read back and checked. A surface that came back different is refused rather than
    /// accepted, because accepting hands the guest offsets that do not describe the surface.
    ///
    /// `None` from [`PlanarFormat::planes`] when there is no Metal device to ask for the
    /// alignment; a pitch is not something to guess at.
    pub fn planar(
        width: u32,
        height: u32,
        format: PlanarFormat,
        publisher: Option<&Arc<dyn Publisher>>,
    ) -> Result<Surface, SurfaceError> {
        if width == 0 || height == 0 {
            return Err(SurfaceError::ZeroExtent);
        }
        let shapes = format.planes(width, height).ok_or(SurfaceError::NoPitch)?;
        let total = shapes
            .last()
            .and_then(|last| last.offset.checked_add(last.bytes_per_row.checked_mul(last.height)?))
            .ok_or(SurfaceError::NoPitch)?;
        let global = global_for(publisher);

        // SAFETY: every object below is one this call creates and owns; each guard releases its
        // own reference on the way out, and the containers retain what they hold, so the guards
        // are free to release the moment the container exists. The statics are the framework's
        // exported property keys.
        let surface = unsafe {
            let mut planes = Vec::with_capacity(shapes.len());
            for shape in shapes {
                let numbers = [
                    Number::new(shape.width),
                    Number::new(shape.height),
                    Number::new(shape.bytes_per_element),
                    Number::new(shape.bytes_per_row),
                    Number::new(shape.offset),
                ];
                if numbers.iter().any(|n| n.0.is_null()) {
                    return Err(SurfaceError::Refused);
                }
                let keys = [
                    kIOSurfacePlaneWidth,
                    kIOSurfacePlaneHeight,
                    kIOSurfacePlaneBytesPerElement,
                    kIOSurfacePlaneBytesPerRow,
                    kIOSurfacePlaneOffset,
                ];
                let values = [numbers[0].0, numbers[1].0, numbers[2].0, numbers[3].0, numbers[4].0];
                let dict = Cf(CFDictionaryCreate(
                    std::ptr::null(),
                    keys.as_ptr(),
                    values.as_ptr(),
                    keys.len() as CfIndex,
                    &raw const kCFTypeDictionaryKeyCallBacks,
                    &raw const kCFTypeDictionaryValueCallBacks,
                ));
                if dict.0.is_null() {
                    return Err(SurfaceError::Refused);
                }
                planes.push(dict);
            }

            let refs: Vec<CfTypeRef> = planes.iter().map(|p| p.0).collect();
            let list = Cf(CFArrayCreate(
                std::ptr::null(),
                refs.as_ptr(),
                refs.len() as CfIndex,
                &raw const kCFTypeArrayCallBacks,
            ));
            if list.0.is_null() {
                return Err(SurfaceError::Refused);
            }

            let numbers = [
                Number::new(width),
                Number::new(height),
                Number::new(format.fourcc()),
                Number::new(total),
            ];
            if numbers.iter().any(|n| n.0.is_null()) {
                return Err(SurfaceError::Refused);
            }
            let keys = [
                kIOSurfaceWidth,
                kIOSurfaceHeight,
                kIOSurfacePixelFormat,
                kIOSurfaceAllocSize,
                kIOSurfacePlaneInfo,
                kIOSurfaceIsGlobal,
            ];
            let values = [numbers[0].0, numbers[1].0, numbers[2].0, numbers[3].0, list.0, global];
            let properties = Cf(CFDictionaryCreate(
                std::ptr::null(),
                keys.as_ptr(),
                values.as_ptr(),
                keys.len() as CfIndex,
                &raw const kCFTypeDictionaryKeyCallBacks,
                &raw const kCFTypeDictionaryValueCallBacks,
            ));
            if properties.0.is_null() {
                return Err(SurfaceError::Refused);
            }
            IOSurfaceCreate(properties.0)
        };

        // SAFETY: `IOSurfaceCreate` returns a +1 reference or null, and `Surface` takes that one
        // reference -- there is no second owner and no second release.
        let surface = NonNull::new(surface.cast_mut())
            .map(|surface| Surface { surface, publisher: None, lent: Default::default() })
            .ok_or(SurfaceError::Refused)?;

        // What came back has to be what was asked for, plane by plane. A surface the kernel laid
        // out its own way is not a worse surface, it is a different one, and every offset the
        // guest was told describes the one that was asked for.
        if surface.plane_count() != shapes.len() as u32 {
            return Err(SurfaceError::Overridden);
        }
        for (i, shape) in shapes.iter().enumerate() {
            let (got, pitch) = surface.plane(i as u32).ok_or(SurfaceError::Overridden)?;
            if pitch != shape.bytes_per_row
                || got.width != shape.width
                || got.height != shape.height
            {
                eprintln!(
                    "[virglrs] metal: IOSurface overrode the layout of plane {i} of a {width}x\
                     {height} surface (asked {}x{} pitch {}, got {}x{} pitch {pitch})",
                    shape.width, shape.height, shape.bytes_per_row, got.width, got.height,
                );
                return Err(SurfaceError::Overridden);
            }
        }
        Ok(surface.handed_over(publisher.cloned()))
    }

    /// Copy a decoded plane's rows into one plane of this surface.
    ///
    /// This is the whole of delivery into a composite target. There is no GL upload on that path
    /// and nothing to upload into: the guest samples this plane directly through a view of its
    /// own, so the pixels belong in the surface and nowhere else.
    ///
    /// The source's stride is the decoder's and this plane's is the kernel's, and neither pads
    /// the way the other does, so the copy walks the two separately and moves `row_bytes` --
    /// the picture's own row, tight -- out of each. Passing this plane's pitch as `row_bytes`
    /// would write padding into the picture and shear it.
    ///
    /// Rows and bytes are clamped to what the plane holds. A source larger than the plane is a
    /// source for a different picture; copying all of it would run off the end.
    ///
    /// `false` if the plane is not there, the surface will not lock or has no address for it, or
    /// `src` is short of the rows it claims.
    pub fn write_plane(
        &self,
        plane: u32,
        src: &[u8],
        src_pitch: usize,
        rows: u32,
        row_bytes: usize,
    ) -> bool {
        let Some((shape, pitch)) = self.plane(plane) else {
            return false;
        };
        let rows = rows.min(shape.height);
        let row_bytes = row_bytes.min(pitch as usize);
        if rows == 0 || row_bytes == 0 {
            return true;
        }
        // The last row is only `row_bytes` long, not a whole stride: a source sized exactly to
        // its picture ends there, and demanding a final stride would refuse it.
        if src.len() < (rows as usize - 1) * src_pitch + row_bytes {
            return false;
        }

        // SAFETY: the surface is live and owned by `self`; the lock is balanced by the unlock
        // below with the same options, as IOSurface requires.
        if unsafe { IOSurfaceLock(self.as_ref(), LOCK_READ_WRITE, core::ptr::null_mut()) } != 0 {
            return false;
        }
        // SAFETY: the plane index was checked against the surface's own plane count above, so
        // the base address is the kernel's for a plane that exists. Each row writes `row_bytes`
        // at an offset of at most `(rows - 1) * pitch`, with `rows <= shape.height` and
        // `row_bytes <= pitch`, so every byte lands inside the region the kernel reported. The
        // source is a slice whose length was just checked against what is read out of it, and
        // the two regions cannot overlap -- one is this surface, the other is not.
        unsafe {
            let base = IOSurfaceGetBaseAddressOfPlane(self.as_ref(), plane as usize).cast::<u8>();
            if !base.is_null() {
                for row in 0..rows as usize {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr().add(row * src_pitch),
                        base.add(row * pitch as usize),
                        row_bytes,
                    );
                }
            }
            // SAFETY: balanced against the lock above, with the same options.
            IOSurfaceUnlock(self.as_ref(), LOCK_READ_WRITE, core::ptr::null_mut());
            !base.is_null()
        }
    }

    /// Copy a box of one plane out of this surface or into it: `rows` rows of `row_bytes`, from
    /// byte `at[0]` of row `at[1]`.
    ///
    /// `false`, with nothing copied, if the box is not wholly inside the plane, the caller's slice
    /// is not the box's size, or the surface will not lock or has no address for the plane.
    pub fn copy_box(
        &self,
        plane: u32,
        at: [usize; 2],
        row_bytes: usize,
        rows: usize,
        copy: crate::surface::BoxCopy<'_>,
    ) -> bool {
        use crate::surface::BoxCopy;
        let Some((shape, pitch)) = self.plane(plane) else {
            return false;
        };
        let pitch = pitch as usize;
        let fits = |from: usize, n: usize, size: usize| from <= size && n <= size - from;
        if !fits(at[0], row_bytes, pitch) || !fits(at[1], rows, shape.height as usize) {
            return false;
        }
        let (theirs, lock) = match &copy {
            BoxCopy::Out(dst) => (dst.len(), LOCK_READ_ONLY),
            BoxCopy::In(src) => (src.len(), LOCK_READ_WRITE),
        };
        if row_bytes.checked_mul(rows) != Some(theirs) {
            return false;
        }
        if theirs == 0 {
            return true;
        }
        // SAFETY: the surface is live and owned by `self`; the lock is balanced by the unlock
        // below with the same options, as IOSurface requires.
        if unsafe { IOSurfaceLock(self.as_ref(), lock, core::ptr::null_mut()) } != 0 {
            return false;
        }
        // SAFETY: the plane index was checked against the surface's own plane count, so the base
        // address is the kernel's for a plane that exists. Every row is `row_bytes` from byte
        // `at[0]` of a row below `shape.height`, and `at[0] + row_bytes <= pitch`, so it is inside
        // the plane. The caller's slice was just checked to hold `rows` rows of `row_bytes`, and
        // is a Rust slice, which this mapping is never handed out as.
        unsafe {
            let base = IOSurfaceGetBaseAddressOfPlane(self.as_ref(), plane as usize).cast::<u8>();
            if !base.is_null() {
                let first = base.add(at[1] * pitch + at[0]);
                match copy {
                    BoxCopy::Out(dst) => {
                        for (r, to) in dst.chunks_exact_mut(row_bytes).enumerate() {
                            let from = first.add(r * pitch);
                            core::ptr::copy_nonoverlapping(from, to.as_mut_ptr(), row_bytes);
                        }
                    }
                    BoxCopy::In(src) => {
                        for (r, from) in src.chunks_exact(row_bytes).enumerate() {
                            let to = first.add(r * pitch);
                            core::ptr::copy_nonoverlapping(from.as_ptr(), to, row_bytes);
                        }
                    }
                }
            }
            // SAFETY: balanced against the lock above, with the same options.
            IOSurfaceUnlock(self.as_ref(), lock, core::ptr::null_mut());
            !base.is_null()
        }
    }

    /// Copy a decoded plane's rows into this surface, which has no planes of its own: one plane
    /// of a decode target that is a resource per plane. [`Self::write_plane`]'s contract, with
    /// the surface's own extent and pitch standing for the plane's.
    pub fn write_rows(&self, src: &[u8], src_pitch: usize, rows: u32, row_bytes: usize) -> bool {
        if self.plane_count() != 0 {
            return false;
        }
        let pitch = self.bytes_per_row() as usize;
        let rows = rows.min(self.height());
        let row_bytes = row_bytes.min(pitch);
        if rows == 0 || row_bytes == 0 {
            return true;
        }
        if src.len() < (rows as usize - 1) * src_pitch + row_bytes {
            return false;
        }
        // SAFETY: the surface is live and owned by `self`; the lock is balanced by the unlock
        // below with the same options, as IOSurface requires.
        if unsafe { IOSurfaceLock(self.as_ref(), LOCK_READ_WRITE, core::ptr::null_mut()) } != 0 {
            return false;
        }
        // SAFETY: the surface has no planes, so its base address is its one region, `height`
        // rows `pitch` apart. Each row writes `row_bytes <= pitch` at an offset of at most
        // `(rows - 1) * pitch` with `rows <= height`, so every byte lands inside it. The source's
        // length was just checked against what is read out of it, and the two regions cannot
        // overlap -- one is this surface, the other is not.
        //
        // A surface with no base address takes none of the rows, and answers `false`: success
        // would report a picture that never reached it.
        unsafe {
            let base = IOSurfaceGetBaseAddress(self.as_ref()).cast::<u8>();
            if !base.is_null() {
                for row in 0..rows as usize {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr().add(row * src_pitch),
                        base.add(row * pitch),
                        row_bytes,
                    );
                }
            }
            // SAFETY: balanced against the lock above, with the same options.
            IOSurfaceUnlock(self.as_ref(), LOCK_READ_WRITE, core::ptr::null_mut());
            !base.is_null()
        }
    }

    /// Copy one plane of another surface into the same plane of this one.
    ///
    /// This is how a picture is replicated from one decode target into another: the pixels of a
    /// composite target live in its surface planes and nowhere else, so the copy is between two
    /// surfaces and touches no GL. The rows and the row length are clamped to what *both* planes
    /// hold, so a pair the caller has not matched up truncates rather than running off either.
    ///
    /// `false` if either plane is missing, or either surface will not lock or has no address for
    /// it.
    pub fn copy_plane_from(&self, src: &Surface, plane: u32) -> bool {
        let (Some((src_shape, src_pitch)), Some((dst_shape, dst_pitch))) =
            (src.plane(plane), self.plane(plane))
        else {
            return false;
        };
        let rows = src_shape.height.min(dst_shape.height) as usize;
        let row_bytes = src_pitch.min(dst_pitch) as usize;
        if rows == 0 || row_bytes == 0 {
            return true;
        }

        // SAFETY: both surfaces are live and owned by their `Surface`s; each lock is balanced by
        // an unlock below with the same options. The source is taken read-only and released
        // first, so nothing is held if the destination refuses to lock.
        if unsafe { IOSurfaceLock(src.as_ref(), LOCK_READ_ONLY, core::ptr::null_mut()) } != 0 {
            return false;
        }
        // SAFETY: as above, for the destination.
        if unsafe { IOSurfaceLock(self.as_ref(), LOCK_READ_WRITE, core::ptr::null_mut()) } != 0 {
            // SAFETY: balanced against the source lock taken just above.
            unsafe { IOSurfaceUnlock(src.as_ref(), LOCK_READ_ONLY, core::ptr::null_mut()) };
            return false;
        }
        // SAFETY: the plane index was checked against both surfaces' own plane counts above. Each
        // row moves `row_bytes` at an offset of at most `(rows - 1) * pitch` on either side, with
        // `rows` no more than either height and `row_bytes` no more than either pitch, so every
        // byte read and every byte written is inside the region the kernel reported for that
        // plane. The two surfaces are distinct allocations -- the caller has already established
        // they are not the same target -- so the regions cannot overlap.
        unsafe {
            let from = IOSurfaceGetBaseAddressOfPlane(src.as_ref(), plane as usize).cast::<u8>();
            let to = IOSurfaceGetBaseAddressOfPlane(self.as_ref(), plane as usize).cast::<u8>();
            if !from.is_null() && !to.is_null() {
                for row in 0..rows {
                    std::ptr::copy_nonoverlapping(
                        from.add(row * src_pitch as usize),
                        to.add(row * dst_pitch as usize),
                        row_bytes,
                    );
                }
            }
            // SAFETY: both balanced against the locks above, with the same options.
            IOSurfaceUnlock(self.as_ref(), LOCK_READ_WRITE, core::ptr::null_mut());
            IOSurfaceUnlock(src.as_ref(), LOCK_READ_ONLY, core::ptr::null_mut());
            !from.is_null() && !to.is_null()
        }
    }

    /// Fill one plane with a single byte.
    ///
    /// Only a test wants this, and it exists for one question that has no other answer: whether
    /// an image imported over plane *n* really samples plane *n*. The image's own width and
    /// height cannot answer it, because they are set from the geometry the import was handed
    /// rather than from whatever the driver went on to sample. Content can: put a different byte
    /// in each plane and ask what comes back.
    #[cfg(test)]
    pub fn fill_plane(&self, plane: u32, value: u8) -> bool {
        let Some((shape, pitch)) = self.plane(plane) else {
            return false;
        };
        // One row, replayed with a zero source stride: every destination row reads the same
        // source bytes, so a whole plane costs one row's worth of memory.
        let row = vec![value; pitch as usize];
        self.write_plane(plane, &row, 0, shape.height, pitch as usize)
    }

    /// One row of a plane, read back. The other half of [`Self::write_plane`]'s oracle.
    #[cfg(test)]
    pub fn read_plane_row(&self, plane: u32, row: u32) -> Option<Vec<u8>> {
        let (shape, pitch) = self.plane(plane)?;
        if row >= shape.height {
            return None;
        }
        // SAFETY: a read lock on the live surface this type owns, balanced below.
        if unsafe { IOSurfaceLock(self.as_ref(), LOCK_READ_ONLY, core::ptr::null_mut()) } != 0 {
            return None;
        }
        // SAFETY: the plane index and the row were both checked against what the kernel
        // reports, so `pitch` bytes at `row * pitch` are inside the plane's own allocation.
        unsafe {
            let base = IOSurfaceGetBaseAddressOfPlane(self.as_ref(), plane as usize).cast::<u8>();
            let out = (!base.is_null()).then(|| {
                std::slice::from_raw_parts(base.add((row * pitch) as usize), pitch as usize)
                    .to_vec()
            });
            IOSurfaceUnlock(self.as_ref(), LOCK_READ_ONLY, core::ptr::null_mut());
            out
        }
    }

    /// The layout of a single-plane surface, or `None` for a planar one or any other pixel
    /// format.
    pub fn pixel_format(&self) -> Option<PixelFormat> {
        if self.plane_count() != 0 {
            return None;
        }
        // SAFETY: a read-only query of the live surface this type owns.
        let code = unsafe { IOSurfaceGetPixelFormat(self.as_ref()) };
        PixelFormat::ALL.into_iter().find(|f| f.fourcc() == code)
    }

    /// The layout of a planar surface, or `None` for one that is not, or is in any other.
    pub fn planar_format(&self) -> Option<PlanarFormat> {
        // SAFETY: a read-only query of the live surface this type owns.
        let code = unsafe { IOSurfaceGetPixelFormat(self.as_ref()) };
        [PlanarFormat::BiPlanar420, PlanarFormat::BiPlanar420Video]
            .into_iter()
            .find(|f| f.fourcc() == code)
    }

    /// How many planes the surface has. Zero for a surface that is not planar.
    pub fn plane_count(&self) -> u32 {
        // SAFETY: a read-only query of the live surface this type owns.
        let count = unsafe { IOSurfaceGetPlaneCount(self.as_ref()) };
        u32::try_from(count).expect("an IOSurface plane count does not exceed a u32")
    }

    /// One plane's extent and row pitch, read back from the surface.
    ///
    /// `None` for a plane the surface does not have, which is every plane of a surface that is
    /// not planar. The returned shape carries only what the kernel reports -- extent and pitch;
    /// the element size and offset are the caller's own and are not invented here.
    pub fn plane(&self, plane: u32) -> Option<(PlaneShape, u32)> {
        if plane >= self.plane_count() {
            return None;
        }
        let index = plane as usize;
        // SAFETY: read-only queries of the live surface this type owns, at an index just
        // checked against its own plane count.
        let (width, height, pitch) = unsafe {
            (
                IOSurfaceGetWidthOfPlane(self.as_ref(), index),
                IOSurfaceGetHeightOfPlane(self.as_ref(), index),
                IOSurfaceGetBytesPerRowOfPlane(self.as_ref(), index),
            )
        };
        let as_u32 = |v: usize| u32::try_from(v).expect("an IOSurface plane extent fits a u32");
        // The element size is the caller's own -- the kernel does not report one per plane --
        // so it is left out of the shape rather than invented here.
        Some((
            PlaneShape {
                width: as_u32(width),
                height: as_u32(height),
                bytes_per_element: 0,
                bytes_per_row: as_u32(pitch),
                offset: 0,
            },
            as_u32(pitch),
        ))
    }

    /// Whether the bytes are pixels the CPU can read in row order, which for an IOSurface is
    /// always: the minting path exists precisely because these pages are addressable, and a
    /// surface whose rows the host could not read could not be presented from either.
    pub fn readable(&self) -> bool {
        true
    }

    /// A descriptor another process could import this by, and how to read it -- which on this
    /// host is neither.
    ///
    /// An IOSurface travels as a global id and a Mach send right, never as a file descriptor, and
    /// there is nothing to synthesise: a descriptor over these pages would name memory the
    /// importer's driver has no way to interpret. `None` rather than a refusal type, because the
    /// caller is choosing between two transports and this says which one is available.
    pub fn export(&self) -> Option<(std::os::fd::OwnedFd, crate::surface::Layout)> {
        None
    }

    /// The layout an [`Self::export`] would carry, without taking a descriptor: none, for the
    /// same reason. No guest importer is ever handed these pages as a dma-buf, so there is no
    /// layout the guest has to be told.
    pub fn exported_layout(&self) -> Option<crate::surface::Layout> {
        None
    }

    /// Note that this surface was lent to a venus context or to the embedder's own renderer, which
    /// read it on a queue of theirs with nothing on this side in between. Latched: a lent share can
    /// be imported again at any time.
    ///
    /// Called by [`crate::venus::driver::Lent::new`], the only way to build the share a venus
    /// context reads through, and by [`crate::renderer::Renderer::resource_surface_port`], the only
    /// way an embedder gets one, so a surface cannot be lent without it. What asks is the hardware
    /// decode, which delivers a picture into a surface only once every read of it is known to
    /// wait -- and theirs do not.
    pub fn mark_lent(&self) {
        self.lent.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Whether [`Self::mark_lent`] has run.
    pub fn is_lent(&self) -> bool {
        self.lent.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The global id another process looks this surface up by.
    ///
    /// Asked of the surface, never stored. See the module docs: an id outliving its surface is
    /// the bug this whole module is shaped to prevent.
    pub fn id(&self) -> SurfaceId {
        // SAFETY: we hold a reference to the surface for the duration of this call.
        SurfaceId(unsafe { IOSurfaceGetID(self.as_ref()) })
    }

    /// How the surface actually laid its rows out, which is not necessarily what was asked for.
    /// Minted here, so a refusal to adopt one is this renderer's own bug. See
    /// [`crate::surface::Layouter`].
    pub fn layouter(&self) -> crate::surface::Layouter {
        crate::surface::Layouter::ThisHost
    }

    /// A send right for this surface, for an embedder that hands it to a process of its own.
    pub fn port(&self) -> Option<SurfacePort> {
        // SAFETY: we hold a reference to the surface for the duration of this call.
        unsafe { SurfacePort::of(self.as_ref()) }
    }

    pub fn bytes_per_row(&self) -> u32 {
        // SAFETY: as above. A row pitch is bounded by the surface's own allocation.
        let bytes = unsafe { IOSurfaceGetBytesPerRow(self.as_ref()) };
        u32::try_from(bytes).expect("an IOSurface row pitch does not exceed a u32")
    }

    pub fn width(&self) -> u32 {
        // SAFETY: as above.
        let w = unsafe { IOSurfaceGetWidth(self.as_ref()) };
        u32::try_from(w).expect("an IOSurface width fits a u32")
    }

    pub fn height(&self) -> u32 {
        // SAFETY: as above.
        let h = unsafe { IOSurfaceGetHeight(self.as_ref()) };
        u32::try_from(h).expect("an IOSurface height fits a u32")
    }

    /// Whether any process is using the surface: the window server holds a use count on one it is
    /// compositing, so a surface in use may be on screen and must not be written.
    pub fn in_use(&self) -> bool {
        // SAFETY: as above.
        unsafe { IOSurfaceIsInUse(self.as_ref()) != 0 }
    }

    /// How many bytes of storage it has, which is what bounds any read of it.
    pub fn alloc_size(&self) -> u64 {
        // SAFETY: as above.
        unsafe { IOSurfaceGetAllocSize(self.as_ref()) as u64 }
    }

    /// Where its pixels live in this process.
    ///
    /// An address rather than a pointer, for the reason [`crate::guest_mem::GuestMap::host_addr`]
    /// gives: this is for handing to something that will map or import it, and nothing in safe
    /// Rust may dereference it.
    pub fn host_addr(&self) -> usize {
        // SAFETY: as above. The surface is not locked, which is correct for the scanout path: the
        // GPU writes these bytes and the address is what an importer binds, not what we read.
        unsafe { IOSurfaceGetBaseAddress(self.as_ref()) as usize }
    }

    /// These bytes as a host allocation another device may import.
    ///
    /// An IOSurface is host memory this renderer minted, which is exactly what
    /// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT` is for: a second device is handed
    /// the address and binds its own image to the same pages. See
    /// [`crate::surface::Surface::as_host_allocation`] for the question, and `dmabuf.rs` for the
    /// host that answers `None` to it.
    pub fn as_host_allocation(&self) -> Option<usize> {
        Some(self.host_addr()).filter(|addr| *addr != 0)
    }

    /// Copy the surface's bytes out, returning how many landed in `dst`.
    ///
    /// This is how a scanout allocation is read back at all: its storage *is* the surface, and
    /// `vkMapMemory` refuses memory the host imported rather than allocated. A short buffer is
    /// the caller's business and not an error -- the census caps what it reads -- so the count
    /// comes back rather than being inferred from `dst`.
    ///
    /// Locked for the duration. The lock is what makes the GPU's writes visible to this process;
    /// reading the base address without it returns whatever the CPU's view last held, which on a
    /// surface being actively rendered into is neither the old frame nor the new one.
    pub fn read_into(&self, dst: &mut [u8]) -> usize {
        let n = dst.len().min(self.alloc_size() as usize);
        if n == 0 {
            return 0;
        }
        // SAFETY: `IOSurfaceLock` takes the surface we hold a reference to; a null seed is
        // documented as "do not report the seed" rather than as an out parameter we must supply.
        // A failed lock leaves nothing locked, so there is nothing to unlock and nothing to read.
        if unsafe { IOSurfaceLock(self.as_ref(), LOCK_READ_ONLY, core::ptr::null_mut()) } != 0 {
            return 0;
        }
        // SAFETY: the lock is held, so the base address addresses `alloc_size` readable bytes
        // that no one else is writing through the CPU's view; `n` is bounded by that above and by
        // `dst`'s own length. The regions cannot overlap -- `dst` is the caller's memory and this
        // is the surface's.
        unsafe {
            core::ptr::copy_nonoverlapping(
                IOSurfaceGetBaseAddress(self.as_ref()).cast::<u8>(),
                dst.as_mut_ptr(),
                n,
            );
            // Balanced against the lock above, with the same options, as IOSurface requires.
            IOSurfaceUnlock(self.as_ref(), LOCK_READ_ONLY, core::ptr::null_mut());
        }
        n
    }

    /// Copy bytes into the surface, returning how many landed in it.
    ///
    /// [`Self::read_into`] backwards, for the restore that puts a captured scanout back: the
    /// storage *is* the surface, so there is nothing for `vkMapMemory` to write through. A source
    /// shorter than the surface writes a prefix and says so, which is the same contract the read
    /// side has and for the same reason -- the caller decides how much of an allocation it kept.
    ///
    /// Locked for write, not read-only: the read-only lock promises the kernel this process will
    /// not dirty the pages, and writing through it is how a restore lands nowhere.
    pub fn write_from(&self, src: &[u8]) -> usize {
        let n = src.len().min(self.alloc_size() as usize);
        if n == 0 {
            return 0;
        }
        // SAFETY: `IOSurfaceLock` takes the surface we hold a reference to; a null seed is
        // documented as "do not report the seed" rather than as an out parameter we must supply.
        // A failed lock leaves nothing locked, so there is nothing to unlock and nothing to write.
        if unsafe { IOSurfaceLock(self.as_ref(), LOCK_READ_WRITE, core::ptr::null_mut()) } != 0 {
            return 0;
        }
        // SAFETY: the lock is held, so the base address addresses `alloc_size` writable bytes
        // that no one else is reading through the CPU's view; `n` is bounded by that above and by
        // `src`'s own length. The regions cannot overlap -- `src` is the caller's memory and this
        // is the surface's.
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr(),
                IOSurfaceGetBaseAddress(self.as_ref()).cast::<u8>(),
                n,
            );
            // Balanced against the lock above, with the same options, as IOSurface requires.
            IOSurfaceUnlock(self.as_ref(), LOCK_READ_WRITE, core::ptr::null_mut());
        }
        n
    }

    /// Copy the surface's rows into a buffer whose own rows are `stride` bytes apart.
    ///
    /// Two pitches, and they are not the same number: a surface lays its rows out however
    /// IOSurface chose to, and the caller's buffer is laid out however the caller chose to. Each
    /// row is copied by the narrower of the two, so neither side is read or written past its own
    /// row, and the count of rows that landed comes back.
    ///
    /// It stops early rather than repairing anything: a row that would read past the surface's
    /// allocation or write past `dst` ends the copy, and the caller is told how far it got. The C
    /// this replaces copies `height` rows unconditionally and reads off the end of a short
    /// surface to do it.
    pub fn read_rows(&self, dst: &mut [u8], stride: usize, height: u32) -> u32 {
        let src_stride = self.bytes_per_row() as usize;
        let alloc = self.alloc_size() as usize;
        let row_bytes = stride.min(src_stride);
        if row_bytes == 0 {
            return 0;
        }
        // SAFETY: as `read_into` -- the lock is what makes the GPU's writes visible to this
        // process, and a failed lock leaves nothing to unlock and nothing to read.
        if unsafe { IOSurfaceLock(self.as_ref(), LOCK_READ_ONLY, core::ptr::null_mut()) } != 0 {
            return 0;
        }
        // SAFETY: the lock is held, so the base address addresses `alloc` readable bytes that no
        // one else is writing through the CPU's view.
        let base = unsafe { IOSurfaceGetBaseAddress(self.as_ref()) }.cast::<u8>();
        let mut rows = 0;
        while rows < height {
            let (from, to) = (rows as usize * src_stride, rows as usize * stride);
            if from + row_bytes > alloc || to + row_bytes > dst.len() {
                break;
            }
            // SAFETY: both ends were bounded above -- `from + row_bytes` against the surface's
            // own allocation and `to + row_bytes` against `dst`'s length. The regions cannot
            // overlap: one is the caller's memory and the other is the surface's.
            unsafe {
                core::ptr::copy_nonoverlapping(base.add(from), dst.as_mut_ptr().add(to), row_bytes);
            }
            rows += 1;
        }
        // SAFETY: balanced against the lock above, with the same options, as IOSurface requires.
        unsafe { IOSurfaceUnlock(self.as_ref(), LOCK_READ_ONLY, core::ptr::null_mut()) };
        rows
    }

    fn as_ref(&self) -> CfTypeRef {
        self.surface.as_ptr()
    }
}

// ------------------------------------------------------------------ handoff

/// A send right to one surface's Mach port. Owned: dropped unsent, it is deallocated.
///
/// This is how a surface reaches another process without a global id. The right is the
/// capability -- holding it is what lets the receiver look the surface up -- so it travels as a
/// value that cannot be copied, and whoever ends up with it either sends it on or gives it back.
pub struct SurfacePort(u32);

impl SurfacePort {
    /// Give the right up, to be moved into a message or deallocated by the caller.
    pub fn into_raw(self) -> u32 {
        let port = self.0;
        std::mem::forget(self);
        port
    }

    /// A right for a surface this thread holds alive, or `None` if the kernel will not make one.
    ///
    /// # Safety
    /// `surface` must be a live IOSurface for the length of the call.
    unsafe fn of(surface: CfTypeRef) -> Option<SurfacePort> {
        // SAFETY: the caller keeps the surface alive; the call returns a send right we own, or
        // `MACH_PORT_NULL`.
        let port = unsafe { IOSurfaceCreateMachPort(surface) };
        (port != 0).then_some(SurfacePort(port))
    }

    /// Whether this right names the surface `id` -- the receiver's half, done in-process.
    #[cfg(test)]
    pub(crate) fn resolves_to(&self, id: u32) -> bool {
        // SAFETY: the lookup returns a +1 reference or null, released before returning; the
        // right itself is only borrowed.
        unsafe {
            let found = IOSurfaceLookupFromMachPort(self.0);
            if found.is_null() {
                return false;
            }
            let same = IOSurfaceGetID(found) == id;
            CFRelease(found);
            same
        }
    }
}

impl Drop for SurfacePort {
    fn drop(&mut self) {
        // SAFETY: the one send right this value owns, deallocated once, in our own task.
        unsafe { mach_port_deallocate(mach_task_self_, self.0) };
    }
}

/// Where minted surfaces go when another process has to present them.
///
/// The embedder's to give ([`Callbacks`](crate::embedder::Callbacks)), because the crate knows how to make a surface reachable and not
/// who should reach it: on limina the answer is a supervisor's Mach receiver, found by a name
/// the crate has no business knowing. Without one, surfaces are minted global, which leaves any
/// process on the machine able to read them by guessing ids -- tolerable for a harness, not for
/// a guest's screen.
pub trait Publisher: Send + Sync {
    /// Hand over `port` for the surface `id`. Called when a surface is minted, and again from
    /// [`republish`] when the receiver has let go of it and asks for it back.
    fn publish(&self, id: u32, port: SurfacePort);

    /// The surface `id` is about to die. Called while it is still alive, so the id cannot yet
    /// name anything else -- the receiver would otherwise drop a stranger that inherited it.
    fn release(&self, id: u32);

    /// Also mark surfaces global. A debug widening for an oracle that reads surfaces by id from
    /// another process; the handover happens either way.
    fn also_global(&self) -> bool {
        false
    }
}

/// A published surface, as the registry holds it: the address it can be reached at while it is
/// alive, and the publisher it answers to.
struct Published {
    surface: usize,
    publisher: Arc<dyn Publisher>,
}

/// Every published surface that is still alive, by id -- the one place this module keeps an id,
/// and safe for one reason: an entry leaves in [`Surface::drop`], under this lock, before the
/// surface's reference is released. No entry can outlive the surface it names, so no id here can
/// have been recycled. The receiver needs it: a surface it evicted cannot be looked up again from
/// its side, and asking by id is the only way it can get one back.
static PUBLISHED: Mutex<BTreeMap<u32, Published>> = Mutex::new(BTreeMap::new());

fn published() -> MutexGuard<'static, BTreeMap<u32, Published>> {
    PUBLISHED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Hand the surface `id` to its publisher again. `false` if no live published surface has it.
pub fn republish(id: u32) -> bool {
    let published = published();
    let Some(entry) = published.get(&id) else {
        return false;
    };
    // SAFETY: the entry is only removed under this lock, before the surface is released, so the
    // surface is alive for as long as the lock is held.
    let Some(port) = (unsafe { SurfacePort::of(entry.surface as CfTypeRef) }) else {
        return false;
    };
    entry.publisher.publish(id, port);
    true
}

/// `kIOSurfaceIsGlobal`'s value for a surface about to be minted under `publisher`.
fn global_for(publisher: Option<&Arc<dyn Publisher>>) -> CfTypeRef {
    let global = publisher.is_none_or(|p| p.also_global());
    // SAFETY: two framework constants, read.
    unsafe { if global { kCFBooleanTrue } else { kCFBooleanFalse } }
}

impl Surface {
    /// Hand a freshly minted surface over to the publisher it was minted under, if any.
    ///
    /// Last, after every check a mint makes: a surface refused for its layout is never published,
    /// so the receiver is never told about one that will not be used.
    fn handed_over(mut self, publisher: Option<Arc<dyn Publisher>>) -> Surface {
        self.publisher = publisher;
        let surface = self;
        if let Some(publisher) = &surface.publisher {
            let id = surface.id().0;
            let mut published = published();
            published.insert(
                id,
                Published { surface: surface.as_ref() as usize, publisher: publisher.clone() },
            );
            // SAFETY: the surface is ours and alive.
            match unsafe { SurfacePort::of(surface.as_ref()) } {
                Some(port) => publisher.publish(id, port),
                None => eprintln!(
                    "[virglrs] metal: no Mach port for surface {id}; it cannot be presented"
                ),
            }
        }
        surface
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        if let Some(publisher) = &self.publisher {
            let id = self.id().0;
            published().remove(&id);
            publisher.release(id);
        }
        // SAFETY: the one reference `scanout` took, released once. `self` is gone after this, so
        // nothing can reach the surface through it again.
        unsafe { CFRelease(self.as_ref()) };
    }
}

impl std::fmt::Debug for Surface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Surface")
            .field("id", &self.id())
            .field("bytes_per_row", &self.bytes_per_row())
            .field("alloc_size", &self.alloc_size())
            .finish()
    }
}

/// Why a surface could not be minted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SurfaceError {
    /// Zero width or height. A surface with no pixels has no storage to hand anyone.
    ZeroExtent,
    /// No row pitch. The caller is the only one who knows how the importer will read these rows,
    /// so letting IOSurface pick would produce a surface nothing can bind.
    NoPitch,
    /// IOSurface would not create it. It gives no reason; the usual one is an extent or a pitch
    /// the kernel will not back.
    Refused,
    /// The surface came back laid out differently from the layout that was asked for. The guest
    /// is told the layout this side computed, so a surface that does not match it would shear
    /// every plane after the first.
    Overridden,
}

/// Any CoreFoundation object this module creates, released on drop.
///
/// The planar path builds a dictionary per plane, an array of them, and a dictionary around
/// that, with a fallible step between each -- so every one of them needs an owner that survives
/// an early return. [`Number`] is the same idea for the one type that predates it.
struct Cf(CfTypeRef);

impl Drop for Cf {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the +1 from the create call this wraps, released once.
            unsafe { CFRelease(self.0) };
        }
    }
}

/// A `CFNumber` that releases itself, so the properties dictionary can be built without a leak on
/// every early return between the first number and the last.
struct Number(CfTypeRef);

impl Number {
    /// # Safety
    /// The caller must keep this alive until the dictionary that retains it has been created.
    unsafe fn new(value: u32) -> Number {
        let value = value as i32;
        // SAFETY: `CF_NUMBER_SINT32` matches the `i32` whose address is passed, and CoreFoundation
        // copies the value rather than borrowing it.
        Number(unsafe {
            CFNumberCreate(std::ptr::null(), CF_NUMBER_SINT32, (&raw const value).cast())
        })
    }
}

impl Drop for Number {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the +1 from `CFNumberCreate`, released once.
            unsafe { CFRelease(self.0) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every format has one DRM code, the codes are the ones `drm_fourcc.h` gives, and each comes
    /// back as the format it was taken from -- so an embedder that names a surface by code and is
    /// answered by code never sees one change under it.
    #[test]
    fn a_drm_fourcc_names_one_format_and_comes_back_as_itself() {
        let codes = [
            (PixelFormat::Bgra, 0x3432_5241), // DRM_FORMAT_ARGB8888
            (PixelFormat::Rgba, 0x3432_4241), // DRM_FORMAT_ABGR8888
            (PixelFormat::R8, 0x2020_3852),   // DRM_FORMAT_R8
            (PixelFormat::Rg8, 0x3838_5247),  // DRM_FORMAT_GR88
        ];
        assert_eq!(codes.len(), PixelFormat::ALL.len(), "every format is checked");
        for (format, code) in codes {
            assert_eq!(format.drm_fourcc().get(), code, "{format:?}");
            assert_eq!(PixelFormat::from_drm(format.drm_fourcc()), Some(format), "{format:?}");
        }
        for opaque in [*b"XR24", *b"XB24"] {
            assert_eq!(PixelFormat::from_drm(DrmFourcc::new(opaque)), None, "no alias");
        }
    }

    /// A planar surface is one allocation with every plane inside it, laid out as this side
    /// dictated -- which is the whole reason to ask for one rather than mint a surface per plane.
    #[test]
    fn a_planar_surface_carries_every_plane_where_it_was_told_to() {
        let surface =
            Surface::planar(64, 64, PlanarFormat::BiPlanar420, None).expect("the system minted");
        assert_eq!(surface.plane_count(), 2);

        let (luma, luma_pitch) = surface.plane(0).expect("a luma plane");
        assert_eq!((luma.width, luma.height), (64, 64));

        // Half resolution, and two bytes a sample: the chroma plane is a quarter of the pixels
        // and half the bytes of the luma one.
        let (chroma, chroma_pitch) = surface.plane(1).expect("a chroma plane");
        assert_eq!((chroma.width, chroma.height), (32, 32));

        assert_eq!(surface.plane(2), None, "there is no third plane to index");
        let least = u64::from(luma_pitch) * 64 + u64::from(chroma_pitch) * 32;
        assert!(surface.alloc_size() >= least, "{} < {least}", surface.alloc_size());
    }

    /// A picture copied into a plane lands row by row at the plane's pitch, not the source's.
    ///
    /// The shear oracle. Three row lengths meet in this copy -- the decoder's pitch, the
    /// surface's pitch, and the picture's own tight row -- and no two of them are equal at a
    /// width the alignment does not divide. Getting the pairing wrong does not fail: it walks
    /// one side by the other's stride and slides every row sideways by a little more than the
    /// last, which is a picture that leans. So the test picks an extent where all three differ
    /// and asks where each row actually landed.
    #[test]
    fn a_picture_copied_into_a_plane_lands_at_the_plane_pitch() {
        let (w, h) = (65u32, 8u32);
        let surface = Surface::planar(w, h, PlanarFormat::BiPlanar420, None).expect("minted");
        let (shape, pitch) = surface.plane(0).expect("a luma plane");

        // The decoder's stride is its own and is not either of the others.
        let row_bytes = w as usize;
        let src_pitch = row_bytes + 37;
        assert!(pitch as usize != src_pitch && pitch as usize != row_bytes, "three lengths");

        // Row `r` is filled with `r + 1`, and the padding with a byte no row uses -- so a row
        // read back out of position, or a copy that took the padding for picture, is visible as
        // a value rather than as an absence.
        let mut src = vec![0xEEu8; src_pitch * h as usize];
        for r in 0..h as usize {
            src[r * src_pitch..r * src_pitch + row_bytes].fill(r as u8 + 1);
        }

        assert!(surface.write_plane(0, &src, src_pitch, h, row_bytes), "the plane took it");
        for r in 0..h {
            let got = surface.read_plane_row(0, r).expect("a row of the luma plane");
            assert!(
                got[..row_bytes].iter().all(|&b| b == r as u8 + 1),
                "row {r} of the plane is not row {r} of the picture"
            );
        }
        assert_eq!(shape.height, h);
    }

    /// A source shorter than the rows it claims is refused rather than read past.
    #[test]
    fn a_plane_write_refuses_a_source_that_is_not_all_there() {
        let surface = Surface::planar(64, 8, PlanarFormat::BiPlanar420, None).expect("minted");
        let short = vec![0u8; 64 * 7];
        assert!(!surface.write_plane(0, &short, 64, 8, 64), "eight rows are not in seven");
        // Exactly the rows it claims, with no final stride's worth of padding, is enough: a
        // picture sized to itself ends at the last row's last byte.
        assert!(surface.write_plane(0, &short, 64, 7, 64), "seven rows are in seven");
    }

    /// The surface is laid out as this side dictated, and that layout is not the tight one.
    ///
    /// Two facts, each interesting only beside the other. The pitch is Metal's alignment for the
    /// format the plane is *sampled* as, not the tight row -- so a layout computed tight and this
    /// one disagree at every width the alignment does not already divide. And the kernel took it:
    /// left to itself it lays a 64-byte luma row out at a 128-byte pitch, so a surface that comes
    /// back matching is one that was told, not one that was asked.
    #[test]
    fn a_planar_surface_is_laid_out_as_this_side_dictated() {
        let mut wider_than_tight = 0;
        for (w, h) in [(64u32, 64u32), (65, 33), (352, 240), (1280, 720), (1920, 1080)] {
            let surface = Surface::planar(w, h, PlanarFormat::BiPlanar420, None).expect("minted");
            let shapes = PlanarFormat::BiPlanar420.planes(w, h).expect("a device to align to");
            let mut offset = 0;
            for (i, shape) in shapes.iter().enumerate() {
                let (got, pitch) = surface.plane(i as u32).expect("a plane");
                // What was asked for is what came back -- `planar` refuses otherwise, so this
                // asserts that the refusal never had to fire.
                assert_eq!((got.width, got.height), (shape.width, shape.height), "{w}x{h}/{i}");
                assert_eq!(pitch, shape.bytes_per_row, "{w}x{h}/{i}");
                // The planes are packed against each other, in order.
                assert_eq!(shape.offset, offset, "{w}x{h}/{i}");
                offset += shape.bytes_per_row * shape.height;
                wider_than_tight +=
                    u32::from(shape.bytes_per_row > shape.width * shape.bytes_per_element);
            }
            assert!(surface.alloc_size() >= u64::from(offset), "{w}x{h}");
        }
        // Were the alignment ever 1, this would still pass while measuring nothing, and every
        // caller reading a pitch back would look like dead caution.
        assert!(wider_than_tight > 0, "no plane was aligned past its tight row");
    }

    /// A surface's bytes go out and come back the same, which is the whole of what a restore
    /// needs of it: the scanout's storage *is* the surface, so this pair is the only route a
    /// captured frame has back in.
    #[test]
    fn a_surface_reads_back_what_was_written_into_it() {
        let surface =
            Surface::scanout(64, 8, PixelFormat::Bgra, 256, None).expect("the system minted");
        let extent = surface.alloc_size() as usize;
        let src: Vec<u8> = (0..extent).map(|i| (i % 251) as u8).collect();
        assert_eq!(surface.write_from(&src), extent, "all of it lands");

        let mut back = vec![0u8; extent];
        assert_eq!(surface.read_into(&mut back), extent);
        assert_eq!(back, src, "and reads back as itself");

        // A source shorter than the surface writes a prefix and says how much, the same contract
        // the read side has: the caller decides how much of a frame it kept.
        assert_eq!(surface.write_from(&[0xcd; 16]), 16);
        let mut head = [0u8; 16];
        assert_eq!(surface.read_into(&mut head), 16);
        assert_eq!(head, [0xcd; 16]);

        // And a source longer than it stops at the surface's own allocation rather than past it.
        assert_eq!(surface.write_from(&vec![0u8; extent * 2]), extent);
    }

    /// Chroma rounds up, so an odd picture keeps a sample for its last row and column. A plane
    /// short of the luma it subsamples is one the decoder writes past.
    #[test]
    fn an_odd_extent_rounds_its_chroma_plane_up() {
        let planes = PlanarFormat::BiPlanar420.planes(65, 33).expect("a device to align to");
        assert_eq!((planes[0].width, planes[0].height, planes[0].bytes_per_element), (65, 33, 1));
        assert_eq!((planes[1].width, planes[1].height, planes[1].bytes_per_element), (33, 17, 2));
        let surface =
            Surface::planar(65, 33, PlanarFormat::BiPlanar420, None).expect("the system minted");
        let (chroma, _) = surface.plane(1).expect("a chroma plane");
        assert_eq!((chroma.width, chroma.height), (33, 17));
    }

    /// A surface with no pixels is named here rather than left to arrive as a bare null.
    #[test]
    fn a_planar_surface_with_no_pixels_is_refused_by_name() {
        assert_eq!(
            Surface::planar(0, 64, PlanarFormat::BiPlanar420, None).expect_err("refused"),
            SurfaceError::ZeroExtent
        );
        assert_eq!(
            Surface::planar(64, 0, PlanarFormat::BiPlanar420, None).expect_err("refused"),
            SurfaceError::ZeroExtent
        );
    }

    // Resolving an id to a surface is the *importer's* half of this path and arrives with it.
    // It is declared here because the test below is about what another process can reach, and
    // asking the system is the only way to make that claim rather than assume it.
    #[link(name = "IOSurface", kind = "framework")]
    unsafe extern "C" {
        fn IOSurfaceLookup(id: u32) -> CfTypeRef;
    }

    /// Held across every mint in this file. Ids recycle immediately -- the fact the module is
    /// shaped around -- so a surface minted on another test thread can be handed the id the
    /// lifetime test below has just dropped, and that test would then see its own dead id
    /// resolve. The hazard is real and the serialization is the fix; a retry would only be
    /// hiding it.
    static MINT: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Look a surface up the way another process would, and release what the lookup returns.
    ///
    /// Null is the answer for an id naming nothing -- which is the whole point of the test below.
    fn looks_up(id: SurfaceId) -> bool {
        // SAFETY: `IOSurfaceLookup` takes a bare id and returns either null or a +1 reference,
        // which is released immediately. Nothing outlives this function.
        unsafe {
            let found = IOSurfaceLookup(id.0);
            if found.is_null() {
                return false;
            }
            CFRelease(found);
            true
        }
    }

    /// The first rule this module exists to enforce: an id is worth nothing after its surface
    /// dies. Ids are recycled immediately, so anything that cached one would go on resolving --
    /// to a stranger's surface, whose storage it could then release out from under its owner.
    ///
    /// Written as a lookup rather than an assertion about our own state, because the claim is
    /// about what the *rest of the machine* can still reach.
    #[test]
    fn a_surface_is_reachable_by_id_only_while_it_is_alive() {
        let _mint = MINT.lock().expect("the mint lock is never poisoned");
        let surface = Surface::scanout(64, 32, PixelFormat::Bgra, 64 * 4, None).expect("minted");
        let id = surface.id();
        assert!(id.0 != 0, "a global surface has an id");
        assert!(looks_up(id), "another process can reach it while we hold it");

        drop(surface);
        assert!(!looks_up(id), "and cannot the moment we let go");
    }

    /// Whether a *different* process can reach `id`. A surface is always resolvable by the
    /// process holding it, global or not, so hiding is only observable from outside: this
    /// re-runs the test binary as [`stranger_role`] to ask.
    fn a_stranger_finds(id: SurfaceId) -> bool {
        let exe = std::env::current_exe().expect("the test binary");
        std::process::Command::new(exe)
            .args(["--exact", "metal::tests::stranger_role"])
            .env("VIRGLRS_STRANGER_LOOKS_UP", id.0.to_string())
            .status()
            .expect("a stranger process")
            .success()
    }

    /// The stranger: exits 0 if it finds the surface it was asked about, 1 if not. A normal run
    /// has nothing to ask and passes.
    #[test]
    fn stranger_role() {
        let Ok(id) = std::env::var("VIRGLRS_STRANGER_LOOKS_UP") else {
            return;
        };
        let id = SurfaceId(id.parse().expect("an id"));
        std::process::exit(i32::from(!looks_up(id)));
    }

    /// What a test publisher was told, in order. Other tests mint concurrently without the mint
    /// lock and are published too, so every assertion reads through a [`Watched`] surface.
    #[derive(Default)]
    struct Recorder {
        events: std::sync::Mutex<Vec<(&'static str, u32, bool)>>,
        also_global: bool,
    }

    impl Publisher for Recorder {
        fn publish(&self, id: u32, port: SurfacePort) {
            // The right has to name the surface it was minted for, or the supervisor would
            // present a stranger's pixels under this id.
            let names_it = port.resolves_to(id);
            self.events.lock().unwrap().push(("publish", id, names_it));
        }

        fn release(&self, id: u32) {
            // Sent while the surface is alive -- the ordering that keeps a recycled id from
            // releasing someone else's surface on the supervisor's side.
            self.events.lock().unwrap().push(("release", id, looks_up(SurfaceId(id))));
        }

        fn also_global(&self) -> bool {
            self.also_global
        }
    }

    /// One surface's place in the record, taken right after it is minted.
    ///
    /// Filtering by id alone is not enough, because ids are recycled: a surface another test
    /// minted and released before this one can have held the same id, and one minted after this
    /// one dies can take it again. Right after the mint the id is this surface's, so the last
    /// publish under it is this surface's own; its events run from there to its release.
    struct Watched {
        id: SurfaceId,
        from: usize,
    }

    impl Recorder {
        fn watch(&self, id: SurfaceId) -> Watched {
            let events = self.events.lock().unwrap();
            let from = events
                .iter()
                .rposition(|e| e.0 == "publish" && e.1 == id.0)
                .expect("a surface minted under a publisher was published");
            Watched { id, from }
        }

        fn about(&self, w: &Watched) -> Vec<(&'static str, bool)> {
            let events = self.events.lock().unwrap();
            let mine = events[w.from..].iter().filter(|e| e.1 == w.id.0);
            let mut out = Vec::new();
            for e in mine {
                out.push((e.0, e.2));
                if e.0 == "release" {
                    break;
                }
            }
            out
        }
    }

    /// With somewhere to hand them, surfaces are not global: another process cannot find the
    /// guest's screen by guessing ids, and the one it is meant for gets a right to it instead.
    #[test]
    fn a_published_surface_is_handed_over_not_exposed() {
        let _mint = MINT.lock().expect("the mint lock is never poisoned");
        let recorder = Arc::new(Recorder::default());
        let publisher: Arc<dyn Publisher> = recorder.clone();

        let surface =
            Surface::scanout(64, 32, PixelFormat::Bgra, 64 * 4, Some(&publisher)).expect("minted");
        let id = surface.id();
        let it = recorder.watch(id);
        assert!(!a_stranger_finds(id), "no stranger can reach it by id");
        assert_eq!(recorder.about(&it), [("publish", true)], "the publisher got a right to it");

        assert!(republish(id.0), "and can ask for it again while it lives");
        assert_eq!(recorder.about(&it).len(), 2);

        drop(surface);
        let events = recorder.about(&it);
        assert_eq!(events.len(), 3, "released exactly once");
        assert_eq!(events[2].0, "release");
        assert!(!republish(id.0), "and never handed over again");
    }

    /// The planar path mints its own surfaces and has to follow the same rule.
    #[test]
    fn a_published_planar_surface_is_handed_over_not_exposed() {
        let _mint = MINT.lock().expect("the mint lock is never poisoned");
        let recorder = Arc::new(Recorder::default());
        let publisher: Arc<dyn Publisher> = recorder.clone();

        let surface =
            Surface::planar(64, 32, PlanarFormat::BiPlanar420, Some(&publisher)).expect("minted");
        let id = surface.id();
        let it = recorder.watch(id);
        assert!(!a_stranger_finds(id), "no stranger can reach it by id");
        assert_eq!(recorder.about(&it), [("publish", true)]);
    }

    /// The debug oracle reads surfaces by id from another process, so it can ask for them to be
    /// global as well -- in addition to being handed over, not instead.
    #[test]
    fn a_publisher_can_ask_for_global_surfaces_as_well() {
        let _mint = MINT.lock().expect("the mint lock is never poisoned");
        let recorder = Arc::new(Recorder { also_global: true, ..Default::default() });
        let publisher: Arc<dyn Publisher> = recorder.clone();

        let surface =
            Surface::scanout(64, 32, PixelFormat::Bgra, 64 * 4, Some(&publisher)).expect("minted");
        let id = surface.id();
        let it = recorder.watch(id);
        assert!(a_stranger_finds(id), "global for the oracle");
        assert_eq!(recorder.about(&it), [("publish", true)], "and handed over all the same");

        // A global surface is the one kind whose aliveness a lookup can witness, so this is
        // where the ordering is checked: the release goes out while the id still names it.
        drop(surface);
        assert_eq!(recorder.about(&it)[1..], [("release", true)], "released before it died");
    }

    /// The pitch is the caller's, because the importer's layout is the caller's. A surface that
    /// quietly chose its own would put every row of the guest's image at the wrong offset -- the
    /// shear this parameter exists to prevent -- so what it chose is reported, not assumed.
    #[test]
    fn a_surface_lays_its_rows_out_where_it_was_asked_to() {
        // Deliberately padded well past `width * 4`: a driver's `rowPitch` is aligned up, and a
        // surface that ignored the request would land on the tight pitch instead.
        const WIDTH: u32 = 1968;
        const HEIGHT: u32 = 64;
        const PITCH: u32 = 1968 * 4 + 256;

        let _mint = MINT.lock().expect("the mint lock is never poisoned");
        let surface =
            Surface::scanout(WIDTH, HEIGHT, PixelFormat::Bgra, PITCH, None).expect("minted");
        assert_eq!(surface.bytes_per_row(), PITCH, "the rows are where the importer will look");
        assert!(
            surface.alloc_size() >= u64::from(PITCH) * u64::from(HEIGHT),
            "and there is storage behind all of them"
        );
        assert!(surface.host_addr() != 0, "which is addressable");
    }

    /// A scanout's bytes are read back through the surface because they are not anywhere else:
    /// once the allocation is a host-pointer import of these pages, `vkMapMemory` has nothing to
    /// hand back. Written through the base address here because in the real path the writer is a
    /// GPU this test does not have.
    #[test]
    fn a_surface_hands_back_the_bytes_it_holds() {
        const PITCH: u32 = 256;
        const HEIGHT: u32 = 4;

        let _mint = MINT.lock().expect("the mint lock is never poisoned");
        let surface = Surface::scanout(64, HEIGHT, PixelFormat::Bgra, PITCH, None).expect("minted");

        // SAFETY: the surface is alive and this is its own storage, sized by `alloc_size`; the
        // slice is dropped before anything else touches the surface.
        let pixels = unsafe {
            std::slice::from_raw_parts_mut(
                surface.host_addr() as *mut u8,
                surface.alloc_size() as usize,
            )
        };
        pixels.fill(0);
        pixels[0] = 0xf0;
        pixels[(PITCH * (HEIGHT - 1)) as usize] = 0x0f;

        let mut out = vec![0u8; surface.alloc_size() as usize];
        assert_eq!(surface.read_into(&mut out), out.len(), "all of it");
        assert_eq!(out[0], 0xf0, "the first row");
        assert_eq!(out[(PITCH * (HEIGHT - 1)) as usize], 0x0f, "and the last");

        // A short buffer takes a prefix rather than failing: the census caps every read.
        let mut short = [0u8; 8];
        assert_eq!(surface.read_into(&mut short), 8);
        assert_eq!(short[0], 0xf0);

        assert_eq!(surface.read_into(&mut []), 0, "and asking for nothing reads nothing");
    }

    /// Every refusal is a caller's mistake, and each says which -- a null with no reason is what
    /// this boundary exists to translate.
    #[test]
    fn a_surface_that_cannot_exist_is_refused_by_name() {
        for format in [PixelFormat::Bgra, PixelFormat::Rgba] {
            let refused =
                |w, h, pitch| Surface::scanout(w, h, format, pitch, None).expect_err("refused");
            assert_eq!(refused(0, 32, 256), SurfaceError::ZeroExtent);
            assert_eq!(refused(64, 0, 256), SurfaceError::ZeroExtent);
            assert_eq!(refused(64, 32, 0), SurfaceError::NoPitch);

            // And each is a format the system actually has: a variant IOSurface would refuse
            // would fail here and nowhere else, because every other test names only one of them.
            let _guard = MINT.lock().expect("the mint lock");
            Surface::scanout(64, 32, format, 256, None).expect("the system minted it");
        }
    }
}

#[cfg(test)]
mod plain_tests {
    use super::*;

    /// A classic scanout's pitch is the device's answer, not a guess: the tight row aligned up to
    /// what a linear Metal texture demands, which is what a venus importer laying a linear image
    /// over the bytes will compute for itself.
    #[test]
    fn a_plain_surface_takes_the_linear_texture_pitch() {
        for format in [PixelFormat::Bgra, PixelFormat::Rgba] {
            let pitch = format.linear_pitch(1).expect("this host has a Metal device");
            assert!(pitch >= 4 && pitch.is_multiple_of(4), "one pixel, aligned up: {pitch}");
            assert!(pitch.is_power_of_two(), "the alignment is one: {pitch}");
            let wide = format.linear_pitch(1280).expect("a device");
            assert!(wide >= 1280 * 4 && wide.is_multiple_of(pitch), "{wide}");

            let surface = Surface::plain(48, 48, format, None).expect("minted");
            assert_eq!(surface.bytes_per_row(), format.linear_pitch(48).expect("a device"));
            assert!(surface.alloc_size() >= u64::from(surface.bytes_per_row()) * 48);
        }
    }

    /// A picture replicated from one surface into another, which is what a dropped video frame
    /// shows: every plane must arrive, and the plane it arrives in must be the plane it left.
    #[test]
    fn a_plane_is_copied_into_the_same_plane_of_another_surface() {
        let from = Surface::planar(64, 32, PlanarFormat::BiPlanar420, None).expect("minted");
        let into = Surface::planar(64, 32, PlanarFormat::BiPlanar420, None).expect("minted");
        for plane in 0..from.plane_count() {
            // A different byte per plane: a copy that crossed the planes would come back with
            // the values swapped, and identical fills could not tell that apart.
            assert!(from.fill_plane(plane, 0xa0 + plane as u8));
            assert!(into.fill_plane(plane, 0x00));
        }

        for plane in 0..from.plane_count() {
            assert!(into.copy_plane_from(&from, plane), "plane {plane}");
        }
        for plane in 0..from.plane_count() {
            let (shape, _) = into.plane(plane).expect("a plane of a biplanar surface");
            for row in [0, shape.height / 2, shape.height - 1] {
                assert_eq!(
                    into.read_plane_row(plane, row),
                    from.read_plane_row(plane, row),
                    "plane {plane} row {row}"
                );
            }
        }

        // A plane neither surface has is not a copy that silently succeeded.
        assert!(!into.copy_plane_from(&from, from.plane_count()));
    }
}
