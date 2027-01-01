// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! Transfers: guest pages to a host resource and back.
//!
//! Every transfer goes through a tightly packed host buffer. The C hands the driver a pointer
//! into guest memory whenever it can, and pays for it with a pixel-store state machine, a
//! zero-copy path with different rules from the copying path, and a depth rescale that runs over
//! whatever guest memory follows the box. Here the box is gathered from the pages by stride,
//! worked on as a slice, and handed to the driver tight; the readback is the mirror. What the
//! guest sees in its pages is the same bytes at the same places -- the stride and layer-stride
//! contract of `harness/README.md`'s invariants -- with one copy in between.
//!
//! Bounds are checked in `u64` and refused, never truncated: the C computes its sizes in
//! `GLuint`, and a box past 4 GiB wraps into an accepted transfer.

use super::features::{Feature, Features};
use super::formats::{Description, Entry, Table};
use super::gl::gles::*;
use super::gl::{BoundProgram, GLenum, GLint, GLsizei, Gl, TextureName, pixel_bytes};
use super::proto::{Box3, Format};
use super::resource::{Planes, Resource, Storage};
use crate::guest_mem::{Cursor, Iov, Source};
use crate::ids::{ContextId, ResourceHandle};
use crate::surface::BoxCopy;
use std::fmt;

/// Where a transfer lands in the resource, and how the guest laid it out in the pages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Info {
    pub level: u32,
    /// Bytes between rows in the pages; zero for the level's tight pitch.
    pub stride: u32,
    /// Bytes between layers in the pages; zero for the level's tight 2D size.
    pub layer_stride: u32,
    /// Where the box starts in the pages.
    pub offset: u64,
    pub region: Box3,
    /// Only a `COPY_TRANSFER3D` sets this; it decides whether a buffer write may orphan.
    pub synchronized: bool,
}

/// Which way a transfer moves the bytes.
///
/// One body serves both ways and branches on this once. The C spells it as two entry points
/// sharing a flag; a flag is a value a caller can hand over backwards, and the compiler cannot
/// say so. A name can only be the way it says.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Direction {
    /// Guest pages into the resource: `virgl_renderer_transfer_write_iov`.
    ToHost,
    /// The resource into guest pages: `virgl_renderer_transfer_read_iov`.
    ToGuest,
}

/// A transfer's direction and the pages it goes through, as one value: pages a transfer to the
/// host only reads, and pages a transfer to the guest writes. A span that may only be read -- see
/// [`Source`] -- therefore cannot be named as the destination of a readback.
pub enum Through<'p, 'a> {
    ToHost(Source<'a>),
    ToGuest(&'p Iov<'a>),
}

impl Through<'_, '_> {
    pub fn is_empty(&self) -> bool {
        match self {
            Through::ToHost(pages) => pages.is_empty(),
            Through::ToGuest(pages) => pages.is_empty(),
        }
    }
}

/// Why a transfer did not happen.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// The box is not inside the resource at that level.
    BoxOutOfRange,
    /// The pages do not hold the bytes the box and strides describe.
    IovOutOfRange,
    /// The guest's row pitch is shorter than one row of the box.
    StrideShort { stride: u64, row: u64 },
    /// The guest's layer pitch is shorter than the box's rows at its row pitch.
    LayerStrideShort { layer_stride: u64, layer: u64 },
    /// The offset plus the bytes the box spans does not fit in 64 bits.
    SpanOverflows { offset: u64, span: u64 },
    /// The box ends past the pages.
    PastPages { end: u64, pages: u64 },
    /// The resource has no pages attached and none were given.
    NoPages,
    /// A shape the host cannot serve: a format with no GL triple, a multisample upload.
    Unsupported,
    /// The format cannot be read back through GL, and the destination is not the resource's own
    /// pages -- so there is nothing to say the guest does not already hold.
    NotReadable,
    /// The format lays the picture out in more than one plane, and nothing says which of them the
    /// transfer is for: see [`plane_box`].
    PlanarTexture,
    /// The driver refused.
    GlError(GLenum),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::BoxOutOfRange => f.write_str("the box is outside the resource"),
            Error::IovOutOfRange => f.write_str("the pages do not hold the transfer"),
            Error::StrideShort { stride, row } => {
                write!(f, "the stride {stride} is shorter than a row of the box ({row} bytes)")
            }
            Error::LayerStrideShort { layer_stride, layer } => write!(
                f,
                "the layer stride {layer_stride} is shorter than a layer of the box ({layer} bytes)"
            ),
            Error::SpanOverflows { offset, span } => {
                write!(f, "the offset {offset} plus the box's {span} bytes overflows")
            }
            Error::PastPages { end, pages } => {
                write!(f, "the box ends at byte {end}, past the pages' {pages}")
            }
            Error::NoPages => f.write_str("the resource has no pages attached"),
            Error::Unsupported => f.write_str("the host cannot serve that transfer"),
            Error::NotReadable => f.write_str("the format cannot be read back"),
            Error::PlanarTexture => {
                f.write_str("the format has more than one plane and the transfer names none")
            }
            Error::GlError(e) => write!(f, "GL error {e:#x}"),
        }
    }
}

/// The box's geometry in blocks and bytes, settled once from the format and the level.
#[derive(Clone)]
struct Layout {
    /// Bytes per block.
    block: u64,
    /// Blocks across the box.
    blocks_wide: u64,
    /// Block rows down the box.
    blocks_high: u64,
    depth: u64,
    /// The row pitch in the pages.
    stride: u64,
    /// The layer pitch in the pages.
    layer_stride: u64,
    compressed: bool,
}

impl Layout {
    /// Tight bytes per row of the box.
    fn row(&self) -> u64 {
        self.blocks_wide * self.block
    }

    /// Tight bytes per layer of the box.
    fn layer(&self) -> u64 {
        self.row() * self.blocks_high
    }

    /// Tight bytes for the whole box.
    fn total(&self) -> u64 {
        self.layer() * self.depth
    }

    /// `vrend_transfer_size`: the bytes the box spans in the pages, last row and layer tight.
    fn span(&self) -> u64 {
        (self.depth - 1) * self.layer_stride + (self.blocks_high - 1) * self.stride + self.row()
    }

    /// The layout the driver reads and writes, which is not always the one gallium describes.
    ///
    /// The bounds check is gallium's -- a block of `block_bytes` per `block.width` pixels -- but
    /// the driver moves `w` pixels of `pixel_bytes(glformat, gltype)` each, and the C's
    /// zero-copy path hands it the guest's pointer with a row length of `stride / block_bytes`
    /// *pixels*. Where the two sizes agree, which is every plain format, this is the identity.
    /// Where they do not -- `R8G8_R8B8_422_UNORM`, which the guest creates as a 4-byte-per-pixel
    /// RGBA8 and gallium describes as 4 bytes per two pixels; `X24S8_UINT`, 4 bytes described and
    /// one byte moved -- the bytes land where the C's driver call put them, at the driver's pitch.
    /// Compressed formats hand the driver the described bytes as-is.
    fn as_gl(&self, entry: &Entry, w: u64, h: u64) -> Layout {
        if self.compressed {
            return self.clone();
        }
        let Some(px) = pixel_bytes(entry.gl.glformat, entry.gl.gltype) else {
            return self.clone();
        };
        let px = px as u64;
        let pitch = self.stride / self.block * px;
        Layout {
            block: px,
            blocks_wide: w,
            blocks_high: h,
            depth: self.depth,
            stride: pitch,
            layer_stride: self.layer_stride / self.stride * pitch,
            compressed: false,
        }
    }
}

/// `resource_contains_box`.
pub fn contains_box(res: &Resource, b: &Box3, level: u32) -> bool {
    if level > res.args.last_level {
        return false;
    }
    let extent = [res.width_at(level), res.height_at(level), res.depth_at(level)];
    let start = [b.x, b.y, b.z];
    let size = [b.width, b.height, b.depth];
    (0..3).all(|i| {
        start[i] >= 0
            && size[i] >= 0
            && (start[i] as u32) <= extent[i]
            && (start[i] as i64 + size[i] as i64) <= extent[i] as i64
    })
}

/// `check_iov_bounds`, with the layout it computes on the way.
fn layout(res: &Resource, info: &Info, size: u64) -> Result<Layout, Error> {
    let desc = res.args.format.describe().ok_or(Error::Unsupported)?;
    let b = &info.region;
    let (w, h, d) = (b.width.max(1) as u32, b.height.max(1) as u32, b.depth.max(1) as u64);
    let block = desc.block_bytes() as u64;
    let blocks_wide = desc.blocks_wide(w) as u64;
    let blocks_high = desc.blocks_high(h) as u64;
    let stride = if info.stride != 0 {
        let row = blocks_wide * block;
        if (info.stride as u64) < row {
            return Err(Error::StrideShort { stride: info.stride as u64, row });
        }
        info.stride as u64
    } else {
        desc.stride(res.width_at(info.level))
    };
    let layer_stride = if info.layer_stride != 0 {
        let layer = blocks_high * stride;
        if (info.layer_stride as u64) < layer {
            return Err(Error::LayerStrideShort { layer_stride: info.layer_stride as u64, layer });
        }
        info.layer_stride as u64
    } else {
        desc.blocks_high(res.height_at(info.level)) as u64 * stride
    };
    let l = Layout {
        block,
        blocks_wide,
        blocks_high,
        depth: d,
        stride,
        layer_stride,
        compressed: desc.is_compressed(),
    };
    let span = l.span();
    let end =
        info.offset.checked_add(span).ok_or(Error::SpanOverflows { offset: info.offset, span })?;
    if end > size {
        return Err(Error::PastPages { end, pages: size });
    }
    Ok(l)
}

/// The bytes a whole level of a resource spans when it is laid out tight -- the buffer a capture
/// of that level needs, and the same number [`layout`] arrives at for the level's own box with no
/// strides given.
///
/// `None` for a format this tree cannot describe, which is a resource a capture leaves out rather
/// than one it sizes by guessing.
pub fn level_span(res: &Resource, level: u32) -> Option<u64> {
    let desc = res.args.format.describe()?;
    let stride = desc.stride(res.width_at(level));
    let rows = desc.blocks_high(res.height_at(level)) as u64;
    Some(stride * rows * res.depth_at(level).max(1) as u64)
}

/// The bytes a transfer's box spans laid out tight: what a transfer of it moves, whatever the
/// strides in the pages. Zero for a format this tree cannot describe, which the transfer will
/// refuse anyway.
pub fn box_bytes(res: &Resource, info: &Info) -> u64 {
    res.args.format.describe().map_or(0, |desc| tight_bytes(desc, &info.region))
}

/// The bytes `r` spans laid out tight in `desc`'s blocks. The box is the guest's and not yet
/// checked against anything, so a size that does not fit a `u64` is zero: the transfer that
/// follows refuses a box that large as outside the resource.
fn tight_bytes(desc: &Description, r: &Box3) -> u64 {
    let extent = |v: i32| v.max(0) as u32;
    desc.size_2d(desc.stride(extent(r.width)), extent(r.height))
        .and_then(|layer| layer.checked_mul(extent(r.depth) as u64))
        .unwrap_or(0)
}

/// The whole of a level, as the box a capture reads and a restore writes.
pub fn level_region(res: &Resource, level: u32) -> Box3 {
    Box3 {
        x: 0,
        y: 0,
        z: 0,
        width: res.width_at(level) as i32,
        height: res.height_at(level) as i32,
        depth: res.depth_at(level) as i32,
    }
}

/// Gather the box out of the pages into a tight buffer, rows in the order they are in the
/// pages. `false` if a row fell outside the pages, which `layout` has already ruled out.
fn gather(pages: &Source<'_>, info: &Info, l: &Layout, out: &mut [u8]) -> bool {
    let row = l.row() as usize;
    // Rows ascend through the pages, so one cursor crosses the list once for the whole box.
    let mut cursor = Cursor::default();
    for d in 0..l.depth {
        for r in 0..l.blocks_high {
            let at = info.offset + d * l.layer_stride + r * l.stride;
            let into = ((d * l.blocks_high + r) as usize) * row;
            if !pages.copy_out_from(&mut cursor, at, &mut out[into..into + row]) {
                return false;
            }
        }
    }
    true
}

/// Scatter a tight buffer into the pages, the inverse of [`gather`].
fn scatter(pages: &Iov<'_>, info: &Info, l: &Layout, data: &[u8]) -> bool {
    let row = l.row() as usize;
    let mut cursor = Cursor::default();
    for d in 0..l.depth {
        for r in 0..l.blocks_high {
            let at = info.offset + d * l.layer_stride + r * l.stride;
            let from = ((d * l.blocks_high + r) as usize) * row;
            if !pages.copy_in_from(&mut cursor, at, &data[from..from + row]) {
                return false;
            }
        }
    }
    true
}

/// Reverse the row order of every layer in place: a `y_0_top` resource's rows are stored the
/// other way up from GL's.
fn flip_rows(data: &mut [u8], l: &Layout) {
    let row = l.row() as usize;
    let layer = l.layer() as usize;
    for d in 0..l.depth as usize {
        reverse_rows(&mut data[d * layer..(d + 1) * layer], row, l.blocks_high as usize);
    }
}

/// Reverse the order of `n` rows of `row` bytes, in place.
///
/// `data` may be longer than the image: only the first `n` rows are part of the picture and only
/// they move. The two halves meet exactly at the largest `r`, and `split_at_mut` is what makes
/// the compiler check that rather than a comment -- the low row and the high row it swaps with
/// cannot be the same borrow.
fn reverse_rows(data: &mut [u8], row: usize, n: usize) {
    for r in 0..n / 2 {
        let (a, b) = data.split_at_mut((n - 1 - r) * row);
        a[r * row..(r + 1) * row].swap_with_slice(&mut b[..row]);
    }
}

/// `vrend_swizzle_data_bgra`: swap the first and third byte of every four.
pub(super) fn swizzle_bgra(data: &mut [u8]) {
    for px in data.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
}

/// `Z24X8_UNORM` keeps its depth in the low 24 bits; GL moves a depth texture as a 32-bit unorm.
/// The two are one number at two precisions, `z * (2^32 - 1) / (2^24 - 1)` apart, and the C's
/// `vrend_scale_depth` went through a float and dropped the low byte both ways.
///
/// Going to GL, the exact value is rounded up, not to nearest: a driver may bring a 32-bit unorm
/// down to its own 24 bits by rounding, by truncating, or by shifting, and only a value at or
/// just above the exact one lands on the same depth under all three. zink on KosmicKrisp
/// truncates a 64x64 upload, and stored one step low whatever rounded down.
const Z24_MAX: u64 = 0xff_ffff;
const Z32_MAX: u64 = 0xffff_ffff;

fn z24_to_gl(data: &mut [u8]) {
    for word in data.as_chunks_mut::<4>().0 {
        let z = (u32::from_ne_bytes(*word) & 0xff_ffff) as u64;
        *word = ((z * Z32_MAX).div_ceil(Z24_MAX) as u32).to_ne_bytes();
    }
}

/// The inverse of [`z24_to_gl`], rounded to nearest: a driver keeping the depth as a float hands
/// back a hair either side of the exact value.
fn z24_from_gl(data: &mut [u8]) {
    for word in data.as_chunks_mut::<4>().0 {
        let u = u32::from_ne_bytes(*word) as u64;
        *word = (((u * Z24_MAX + Z32_MAX / 2) / Z32_MAX) as u32).to_ne_bytes();
    }
}

/// The GL target the FBO attaches, and the `x`/`y` of the box for the driver: cube faces and
/// arrays go by layer, and `y_0_top` flips the row the box starts at.
fn upload_y(res: &Resource, b: &Box3, invert: bool) -> GLint {
    if invert {
        // The C uses the base height here whatever the level; kept, because the goldens
        // were recorded through it.
        res.args.height as GLint - b.y - b.height
    } else {
        b.y
    }
}

/// The buffer a texture transfer stages its box in, kept from one transfer to the next.
///
/// A texture write gathers the box out of the pages tight, converts it in place and hands GL the
/// result; a readback is the same in reverse. The C mallocs that buffer per transfer, and so did
/// this tree. On this host a fresh buffer that size is mapped lazily, so the first pass over it
/// paid a page fault per 4 KiB on top of the copy. Kept, the pages stay mapped and the copy
/// runs at memory speed.
///
/// The kept buffer only grows, so what stays resident is the largest box staged so far, up to
/// [`Staging::KEEP`]: a box past that stages in a buffer of its own, freed at the next transfer,
/// and never pins its size on the renderer. The cap is a 4K BGRA frame, which is the largest
/// transfer a desktop makes routinely; the win is per page faulted, so a rare larger one losing
/// it costs the least.
#[derive(Default)]
pub struct Staging {
    buf: Vec<u8>,
    spill: Vec<u8>,
}

impl Staging {
    /// The largest box the kept buffer grows to, in bytes.
    pub const KEEP: usize = 32 << 20;

    /// `total` bytes to stage in. They hold whatever the last transfer left, never zeros: every
    /// caller fills the whole span before it reads any of it, a gather by row and a readback by
    /// layer, and a readback that fails partway is abandoned rather than scattered.
    fn take(&mut self, total: usize) -> &mut [u8] {
        self.spill = Vec::new();
        if total > Self::KEEP {
            self.spill = vec![0u8; total];
            return &mut self.spill;
        }
        if self.buf.len() < total {
            self.buf.resize(total, 0);
        }
        &mut self.buf[..total]
    }
}

/// Copy the box from the pages into the resource: `vrend_renderer_transfer_write_iov`.
///
/// `pages` is where the bytes come from -- the resource's own pages for a `TRANSFER3D`, another
/// resource's for a `COPY_TRANSFER3D`; `own` is the resource's own pages, which a host-side
/// buffer mirrors.
/// Tell `stream` of a transfer of `info` on `handle`, and for one to the host, the bytes it reads
/// from `source`: the span [`write`] reads, from the same offset.
pub fn record(
    stream: &crate::trace::Recorder,
    ctx: Option<ContextId>,
    handle: ResourceHandle,
    res: &Resource,
    info: &Info,
    source: Option<&Source<'_>>,
) {
    if !stream.armed() {
        return;
    }
    let b = info.region;
    let at = crate::trace::TransferBox {
        level: info.level,
        x: b.x as u32,
        y: b.y as u32,
        width: b.width as u32,
        height: b.height as u32,
        stride: info.stride,
        offset: info.offset,
    };
    let direction = match source {
        Some(_) => crate::trace::Direction::ToHost,
        None => crate::trace::Direction::FromHost,
    };
    stream.transfer(ctx, handle, direction, at);
    if let Some(source) = source {
        stream.transfer_bytes(ctx, handle, info.offset, || {
            let span = layout(res, info, source.len()).ok()?.span();
            let mut bytes = vec![0u8; usize::try_from(span).ok()?];
            source.copy_out(info.offset, &mut bytes).then_some(bytes)
        });
    }
}

/// One plane's part of a transfer of a composite decode target.
struct PlaneBox {
    plane: u32,
    /// The box's first byte in its row, and its first row.
    at: [usize; 2],
    layout: Layout,
}

/// Which plane of a composite decode target a transfer moves, and which box of it.
///
/// The guest sees the target as a resource per plane, each with its own format and extent, over one
/// allocation that holds them tight and in order. Its box is in the plane's pixels, and the plane
/// itself is said by nothing but the offset into that allocation -- so the pages have to be the
/// target's own. A copy through a staging buffer says how far into the staging buffer it is, which
/// names no plane.
fn plane_box(
    res: &Resource,
    planes: &Planes,
    own_pages: bool,
    info: &Info,
    size: u64,
) -> Result<PlaneBox, Error> {
    if !own_pages {
        return Err(Error::PlanarTexture);
    }
    let (w, h) = (res.args.width, res.args.height);
    let chroma_at = w as u64 * h as u64;
    let plane = u32::from(info.offset >= chroma_at);
    let bytes = planes.geometry(plane).ok_or(Error::Unsupported)?.bytes_per_element as u64;
    // The guest's own arithmetic, from the extent it created the target with.
    let (w, h) = if plane == 0 { (w, h) } else { (w.div_ceil(2), h.div_ceil(2)) };
    let b = &info.region;
    let within =
        |at: i32, n: i32, extent: u32| at >= 0 && n >= 0 && at as i64 + n as i64 <= extent as i64;
    let flat = info.level == 0 && b.z == 0 && b.depth == 1;
    if !flat || !within(b.x, b.width, w) || !within(b.y, b.height, h) {
        return Err(Error::BoxOutOfRange);
    }
    // An empty box moves nothing, whichever way it is empty.
    let (across, down) =
        if b.width == 0 || b.height == 0 { (0, 0) } else { (b.width as u64, b.height as u64) };
    let row = across * bytes;
    let stride = if info.stride != 0 { info.stride as u64 } else { w as u64 * bytes };
    if stride < row {
        return Err(Error::StrideShort { stride, row });
    }
    let layout = Layout {
        block: bytes,
        blocks_wide: across,
        blocks_high: down,
        depth: 1,
        stride,
        layer_stride: stride * down,
        compressed: false,
    };
    let span = if down == 0 { 0 } else { layout.span() };
    let end =
        info.offset.checked_add(span).ok_or(Error::SpanOverflows { offset: info.offset, span })?;
    if end > size {
        return Err(Error::PastPages { end, pages: size });
    }
    Ok(PlaneBox { plane, at: [b.x as usize * bytes as usize, b.y as usize], layout })
}

#[allow(clippy::too_many_arguments)]
pub fn write(
    gl: &Gl,
    bound: &mut BoundProgram,
    formats: &Table,
    staging: &mut Staging,
    res: &mut Resource,
    own: Option<&Iov<'_>>,
    pages: &Source<'_>,
    info: &Info,
) -> Result<(), Error> {
    if let Some(planes) = res.planes() {
        let own_pages = own.is_some_and(|own| own.same_pages(pages));
        let p = plane_box(res, planes, own_pages, info, pages.len())?;
        let data = staging.take(p.layout.total() as usize);
        if !gather(pages, info, &p.layout, data) {
            return Err(Error::IovOutOfRange);
        }
        // What was drawn before this from the picture there still has to read that picture.
        gl.finish();
        let (row, rows) = (p.layout.row() as usize, p.layout.blocks_high as usize);
        if !planes.surface().copy_box(p.plane, p.at, row, rows, BoxCopy::In(data)) {
            return Err(Error::Unsupported);
        }
        planes.delivered();
        return Ok(());
    }
    let b = info.region;
    if !contains_box(res, &b, info.level) {
        return Err(Error::BoxOutOfRange);
    }
    let l = layout(res, info, pages.len())?;
    match &mut res.storage {
        Storage::Guest => {
            // The guest's own pages are the storage: a transfer from them to themselves is
            // done, and one from another resource's pages is a copy between the two.
            if let Some(own) = own
                && !own.same_pages(pages)
            {
                let mut tmp = vec![0u8; b.width as usize];
                if !pages.copy_out(info.offset, &mut tmp) || !own.copy_in(b.x as u64, &tmp) {
                    return Err(Error::IovOutOfRange);
                }
            }
            Ok(())
        }
        Storage::Host(shadow) => {
            let (x, w) = (b.x as usize, b.width as usize);
            let from_own_backing = own.is_some_and(|own| own.same_pages(pages));
            let dst = shadow.bytes_mut().get_mut(x..x + w).ok_or(Error::BoxOutOfRange)?;
            if !pages.copy_out(info.offset, dst) {
                return Err(Error::IovOutOfRange);
            }
            // Where the bytes came from decides who holds the truth now. Written from the
            // resource's own backing, the pages already have them; written from anywhere else --
            // another resource's pages, or an iov the API path supplied to a resource with no
            // backing at all -- they do not, and the next attach owes them.
            if from_own_backing {
                shadow.mirrored();
            } else {
                shadow.unmirrored();
            }
            Ok(())
        }
        Storage::Buffer { name, target, .. } => {
            let (name, target) = (*name, *target);
            let (x, w) = (b.x as usize, b.width as usize);
            let mut flags = GL_MAP_INVALIDATE_RANGE_BIT;
            if !info.synchronized {
                // limina's rule: a write from the start of the buffer orphans it, so a guest
                // rewriting a buffer every frame never stalls on the frame still reading it;
                // any other unsynchronized write is a plain unsynchronized map.
                if x == 0 {
                    flags = GL_MAP_INVALIDATE_BUFFER_BIT;
                } else {
                    flags |= GL_MAP_UNSYNCHRONIZED_BIT;
                }
            }
            gl.bind_buffer(target, Some(name));
            gl.drain_errors();
            let mapped =
                gl.map_buffer_write(target, x, w, flags, |dst| pages.copy_out(info.offset, dst));
            let ok = match mapped {
                Some(ok) => ok,
                None => {
                    let mut tmp = vec![0u8; w];
                    pages.copy_out(info.offset, &mut tmp) && gl.buffer_sub_data(target, x, &tmp)
                }
            };
            let err = gl.drain_errors();
            gl.bind_buffer(target, None);
            if !ok {
                return Err(Error::IovOutOfRange);
            }
            if err != GL_NO_ERROR {
                return Err(Error::GlError(err));
            }
            Ok(())
        }
        Storage::Texture(t) => {
            if super::video::guest_planes(res.args.format) > 1 {
                return Err(Error::PlanarTexture);
            }
            let (name, target) = (t.name, t.target);
            if matches!(target, GL_TEXTURE_2D_MULTISAMPLE | GL_TEXTURE_2D_MULTISAMPLE_ARRAY) {
                return Err(Error::Unsupported);
            }
            let entry = res.entry(formats).ok_or(Error::Unsupported)?;
            let format_name = res.args.format.name();
            let l = l.as_gl(entry, b.width as u64, b.height as u64);
            let total = usize::try_from(l.total()).map_err(|_| Error::IovOutOfRange)?;
            let data = staging.take(total);
            if !gather(pages, info, &l, data) {
                return Err(Error::IovOutOfRange);
            }
            let invert = res.y_0_top();
            if invert {
                flip_rows(data, &l);
            }
            if entry.stores_bgra_as_rgba() {
                swizzle_bgra(data);
            }
            if format_name == "Z24X8_UNORM" {
                z24_to_gl(data);
            }
            let (x, y) = (b.x, upload_y(res, &b, invert));
            let (w, h, d) = (b.width, b.height, b.depth);
            gl.use_program(bound, None);
            let (origin, extent) = ([x, y, b.z], [w, h, d]);
            upload_box(gl, entry, target, name, info.level, origin, extent, l.compressed, data)?;
            // A surface-backed resource has no host copy: the upload above is queued on this
            // context's queue and the consumer -- a venus context that imported the surface --
            // submits on its own, and Metal does not order work across queues. The guest's fence
            // for this transfer signals when this returns, so this is where the upload has to
            // have landed.
            if res.surface().is_some() {
                gl.finish();
            }
            Ok(())
        }
    }
}

/// Upload `data`, laid out tight, into a box of a texture level: the per-target half of
/// `vrend_renderer_transfer_write_iov`, which the copy fallback shares. `origin` and `extent` are
/// the driver's, with `y` already in GL's orientation; a cube takes one face, named by `z`.
#[allow(clippy::too_many_arguments)]
fn upload_box(
    gl: &Gl,
    entry: &Entry,
    target: GLenum,
    name: TextureName,
    level: u32,
    [x, y, z]: [GLint; 3],
    [w, h, d]: [GLsizei; 3],
    compressed: bool,
    data: &[u8],
) -> Result<(), Error> {
    gl.bind_texture(target, Some(name));
    gl.unpack_tight();
    gl.drain_errors();
    let (glformat, gltype, ifmt) = (entry.gl.glformat, entry.gl.gltype, entry.gl.internalformat);
    let sent = match target {
        GL_TEXTURE_CUBE_MAP => {
            // One face per upload: the C refuses a cube box deeper than one face.
            if d != 1 {
                gl.bind_texture(target, None);
                return Err(Error::Unsupported);
            }
            let face = GL_TEXTURE_CUBE_MAP_POSITIVE_X + z as GLenum;
            if compressed {
                gl.compressed_tex_sub_image_2d(face, level as GLint, x, y, w, h, ifmt, data)
            } else {
                gl.tex_sub_image_2d(face, level as GLint, x, y, w, h, glformat, gltype, data)
            }
        }
        GL_TEXTURE_3D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY => {
            let lv = level as GLint;
            if compressed {
                gl.compressed_tex_sub_image_3d(target, lv, x, y, z, w, h, d, ifmt, data)
            } else {
                gl.tex_sub_image_3d(target, lv, x, y, z, w, h, d, glformat, gltype, data)
            }
        }
        GL_TEXTURE_1D => {
            let lv = level as GLint;
            if compressed {
                gl.compressed_tex_sub_image_1d(lv, x, w, ifmt, data)
            } else {
                gl.tex_sub_image_1d(lv, x, w, glformat, gltype, data)
            }
        }
        _ => {
            let lv = level as GLint;
            // A 1D array's layers are its rows.
            let (y, h) = if target == GL_TEXTURE_1D_ARRAY { (z, d) } else { (y, h) };
            if compressed {
                gl.compressed_tex_sub_image_2d(target, lv, x, y, w, h, ifmt, data)
            } else {
                gl.tex_sub_image_2d(target, lv, x, y, w, h, glformat, gltype, data)
            }
        }
    };
    let err = gl.drain_errors();
    gl.bind_texture(target, None);
    if !sent {
        return Err(Error::Unsupported);
    }
    if err != GL_NO_ERROR {
        return Err(Error::GlError(err));
    }
    Ok(())
}

/// Where a box of a resource sits in the guest's pages, settled from the resource before the copy
/// borrows anything else: the guest lays a texture out as `virgl_resource_layout` does, every
/// level tight and in order, each holding all its layers.
pub struct PagedBox {
    format: Format,
    samples: u32,
    region: Box3,
    offset: u64,
    stride: u64,
    layer_stride: u64,
}

impl PagedBox {
    pub fn locate(res: &Resource, level: u32, region: &Box3) -> Result<PagedBox, Error> {
        let desc = res.args.format.describe().ok_or(Error::Unsupported)?;
        let start = (0..level).try_fold(0u64, |at, l| Some(at + level_span(res, l)?));
        let start = start.ok_or(Error::Unsupported)?;
        let stride = desc.stride(res.width_at(level));
        let layer_stride = desc.blocks_high(res.height_at(level)) as u64 * stride;
        let offset = start
            + region.z as u64 * layer_stride
            + desc.blocks_high(region.y as u32) as u64 * stride
            + desc.blocks_wide(region.x as u32) as u64 * desc.block_bytes() as u64;
        Ok(PagedBox {
            format: res.args.format,
            samples: res.args.nr_samples,
            region: *region,
            offset,
            stride,
            layer_stride,
        })
    }
}

/// Copy a box between two textures through the guest's pages: `vrend_resource_copy_fallback` on
/// a GLES host, which has no texture read.
///
/// The guest keeps whole pages behind exactly the textures a GLES host cannot read back, so they
/// hold what the texture holds: the box is uploaded from the source's pages into the destination
/// at `origin`, as a transfer from them would be, and copied into the destination's pages at the
/// same place, so a later copy out of the destination finds it there. The C writes the
/// destination's pages at the source's box, and uploads from an offset into its buffer that only
/// a whole level would have.
#[allow(clippy::too_many_arguments)]
pub fn copy_through_pages(
    gl: &Gl,
    bound: &mut BoundProgram,
    formats: &Table,
    staging: &mut Staging,
    from: &PagedBox,
    src_pages: &Source<'_>,
    dst: &mut Resource,
    dst_pages: &Iov<'_>,
    dst_level: u32,
    [x, y, z]: [i32; 3],
) -> Result<(), Error> {
    // The C's own two refusals, as `copy_through_readback` makes them.
    if from.format != dst.args.format || from.samples > 1 || dst.args.nr_samples > 1 {
        return Err(Error::Unsupported);
    }
    let region = Box3 { x, y, z, ..from.region };
    let to = PagedBox::locate(dst, dst_level, &region)?;
    let desc = from.format.describe().ok_or(Error::Unsupported)?;
    let row = desc.stride(region.width as u32) as usize;
    let rows = desc.blocks_high(region.height as u32) as u64;
    let layers = region.depth as u64;
    if row == 0 || rows == 0 || layers == 0 {
        return Ok(());
    }
    let span = |b: &PagedBox| b.offset + (layers - 1) * b.layer_stride + (rows - 1) * b.stride;
    if span(&to) + row as u64 > dst_pages.len() {
        return Err(Error::IovOutOfRange);
    }
    let info = Info {
        level: dst_level,
        stride: u32::try_from(from.stride).map_err(|_| Error::IovOutOfRange)?,
        layer_stride: u32::try_from(from.layer_stride).map_err(|_| Error::IovOutOfRange)?,
        offset: from.offset,
        region,
        synchronized: false,
    };
    write(gl, bound, formats, staging, dst, Some(dst_pages), src_pages, &info)?;
    let mut bytes = vec![0u8; row];
    let (mut read, mut written) = (Cursor::default(), Cursor::default());
    for d in 0..layers {
        for r in 0..rows {
            let (at, to_at) = (
                from.offset + d * from.layer_stride + r * from.stride,
                to.offset + d * to.layer_stride + r * to.stride,
            );
            if !src_pages.copy_out_from(&mut read, at, &mut bytes)
                || !dst_pages.copy_in_from(&mut written, to_at, &bytes)
            {
                return Err(Error::IovOutOfRange);
            }
        }
    }
    Ok(())
}

/// Copy a box between two textures by reading the source back: `vrend_resource_copy_fallback`
/// on a desktop host, for a copy neither `glCopyImageSubData` nor a framebuffer blit can make.
///
/// The source level is read whole, the box cut out of it, and the box written at `origin` in the
/// destination -- texel coordinates, unflipped, as `glCopyImageSubData` takes them. The C cuts
/// nothing: it writes the box's size from the start of the source level, so a box not at the
/// origin copies the wrong texels. GLES has no texture read, and copies through the guest's pages
/// instead -- see [`copy_through_pages`].
#[allow(clippy::too_many_arguments)]
pub fn copy_through_readback(
    gl: &Gl,
    formats: &Table,
    src: &Resource,
    src_level: u32,
    src_box: &Box3,
    dst: &Resource,
    dst_level: u32,
    [x, y, z]: [GLint; 3],
) -> Result<(), Error> {
    // The C's own two refusals: one format read and written as another would be reinterpreted,
    // and a multisampled level has no texture read.
    if src.args.format != dst.args.format || src.args.nr_samples > 1 || dst.args.nr_samples > 1 {
        return Err(Error::Unsupported);
    }
    let Storage::Texture(t) = &dst.storage else {
        return Err(Error::Unsupported);
    };
    let entry = src.entry(formats).ok_or(Error::Unsupported)?;
    let desc = src.args.format.describe().ok_or(Error::Unsupported)?;
    let (w, h, d) = (src_box.width, src_box.height, src_box.depth);
    let (blocks_wide, blocks_high) =
        (desc.blocks_wide(w as u32) as u64, desc.blocks_high(h as u32) as u64);
    let stride = blocks_wide * desc.block_bytes() as u64;
    let l = Layout {
        block: desc.block_bytes() as u64,
        blocks_wide,
        blocks_high,
        depth: d as u64,
        stride,
        layer_stride: blocks_high * stride,
        compressed: desc.is_compressed(),
    }
    .as_gl(entry, w as u64, h as u64);
    if l.total() == 0 {
        return Ok(());
    }
    let mut data = vec![0u8; usize::try_from(l.total()).map_err(|_| Error::IovOutOfRange)?];
    read_box_whole_level(gl, entry, src, src_level, src_box, src_box.y, &l, &mut data)?;
    if t.target == GL_TEXTURE_CUBE_MAP {
        // A cube takes one face per upload.
        for (face, bytes) in data.chunks(l.layer() as usize).enumerate() {
            let at = [x, y, z + face as GLint];
            upload_box(gl, entry, t.target, t.name, dst_level, at, [w, h, 1], l.compressed, bytes)?;
        }
        return Ok(());
    }
    upload_box(gl, entry, t.target, t.name, dst_level, [x, y, z], [w, h, d], l.compressed, &data)
}

/// The framebuffer attachment a format's texture goes on: `vrend_fb_bind_texture_id`.
pub fn attachment_for(res: &Resource, formats: &Table) -> GLenum {
    let entry = res.entry(formats);
    let desc = res.args.format.describe();
    if entry.is_some_and(|e| e.is_ds()) {
        match desc.map(|d| (d.has_depth(), d.has_stencil())) {
            Some((true, true)) => GL_DEPTH_STENCIL_ATTACHMENT,
            Some((false, true)) => GL_STENCIL_ATTACHMENT,
            _ => GL_DEPTH_ATTACHMENT,
        }
    } else {
        GL_COLOR_ATTACHMENT0
    }
}

/// Why a texture could not be attached to a framebuffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Unattachable {
    /// The resource has no texture behind it.
    NotATexture,
    /// The shape needs an entry point this host lacks.
    NoFeature(Feature),
}

/// Attach `level` of a texture to the bound framebuffer at `attachment`: one `layer` of it, or
/// every layer when `None` (`vrend_fb_bind_texture_id` with a layer of -1).
pub fn attach(
    gl: &Gl,
    features: &Features,
    res: &Resource,
    attachment: GLenum,
    level: GLint,
    layer: Option<GLint>,
) -> Result<(), Unattachable> {
    let Storage::Texture(t) = &res.storage else {
        return Err(Unattachable::NotATexture);
    };
    attach_texture(gl, features, t.target, t.name, attachment, level, layer)
        .map_err(Unattachable::NoFeature)
}

/// [`attach`] for a texture named directly -- a resource's own, or a view of it. Every layer
/// of a layered texture at once needs `glFramebufferTexture`, which GLES has with geometry
/// shaders; one slice of a 3D texture needs `GL_OES_texture_3D`.
#[allow(clippy::too_many_arguments)]
pub fn attach_texture(
    gl: &Gl,
    features: &Features,
    target: GLenum,
    name: TextureName,
    attachment: GLenum,
    level: GLint,
    layer: Option<GLint>,
) -> Result<(), Feature> {
    let need = |feature: Feature| if features.has(feature) { Ok(()) } else { Err(feature) };
    let name = &name;
    match (target, layer) {
        (
            GL_TEXTURE_1D_ARRAY
            | GL_TEXTURE_2D_ARRAY
            | GL_TEXTURE_2D_MULTISAMPLE_ARRAY
            | GL_TEXTURE_CUBE_MAP_ARRAY
            | GL_TEXTURE_3D
            | GL_TEXTURE_CUBE_MAP,
            None,
        ) => {
            need(Feature::geometry_shader)?;
            gl.framebuffer_texture(attachment, Some(*name), level);
        }
        (
            GL_TEXTURE_1D_ARRAY
            | GL_TEXTURE_2D_ARRAY
            | GL_TEXTURE_2D_MULTISAMPLE_ARRAY
            | GL_TEXTURE_CUBE_MAP_ARRAY,
            Some(layer),
        ) => gl.framebuffer_texture_layer(attachment, Some(*name), level, layer),
        (GL_TEXTURE_1D, _) => gl.framebuffer_texture_1d(attachment, Some(*name), level),
        (GL_TEXTURE_3D, Some(layer)) => {
            need(Feature::texture_3d_attach)?;
            gl.framebuffer_texture_3d(attachment, Some(*name), level, layer);
        }
        (GL_TEXTURE_CUBE_MAP, Some(layer)) => gl.framebuffer_texture_2d(
            attachment,
            GL_TEXTURE_CUBE_MAP_POSITIVE_X + layer as GLenum,
            Some(*name),
            level,
        ),
        (t, _) => gl.framebuffer_texture_2d(attachment, t, Some(*name), level),
    }
    if attachment == GL_DEPTH_ATTACHMENT {
        gl.framebuffer_texture_2d(GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D, None, 0);
    }
    Ok(())
}

/// Why a surface with samples of its own could not be attached.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NotMultisampled {
    /// The host has no `GL_EXT_multisampled_render_to_texture2`, so the guest was not told it could.
    Feature(Feature),
    /// The extension renders into one 2D image -- a 2D texture, or one face of a cube -- and the
    /// guest named something else, which its own GL would not have let it ask for.
    Target,
}

/// [`attach_texture`] for a surface that asks for more samples than its texture has: the C's
/// `vrend_framebuffer_texture_2d` with a sample count. The driver renders multisampled into
/// storage it keeps to itself and resolves into the texture, which is what the guest's
/// `glFramebufferTexture2DMultisampleEXT` asked of its own driver.
#[allow(clippy::too_many_arguments)]
pub fn attach_texture_multisample(
    gl: &Gl,
    features: &Features,
    target: GLenum,
    name: TextureName,
    attachment: GLenum,
    level: GLint,
    layer: Option<GLint>,
    samples: u32,
) -> Result<(), NotMultisampled> {
    if !features.has(Feature::implicit_msaa) {
        return Err(NotMultisampled::Feature(Feature::implicit_msaa));
    }
    let textarget = match (target, layer) {
        (GL_TEXTURE_2D, _) => GL_TEXTURE_2D,
        (GL_TEXTURE_CUBE_MAP, Some(face @ 0..6)) => GL_TEXTURE_CUBE_MAP_POSITIVE_X + face as GLenum,
        _ => return Err(NotMultisampled::Target),
    };
    let samples = GLsizei::try_from(samples).map_err(|_| NotMultisampled::Target)?;
    gl.framebuffer_texture_2d_multisample(attachment, textarget, Some(name), level, samples);
    if attachment == GL_DEPTH_ATTACHMENT {
        gl.framebuffer_texture_2d(GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D, None, 0);
    }
    Ok(())
}

/// Read one layer of the box out of a texture through a framebuffer: `do_readpixels`.
#[allow(clippy::too_many_arguments)]
fn read_layer(
    gl: &Gl,
    features: &Features,
    formats: &Table,
    res: &Resource,
    level: u32,
    layer: GLint,
    x: GLint,
    y: GLint,
    w: GLsizei,
    h: GLsizei,
    dst: &mut [u8],
) -> Result<(), Error> {
    let entry = res.entry(formats).ok_or(Error::Unsupported)?;
    // A readback borrows the framebuffer binding and has to give it back. The guest is entitled
    // to transfer out of a resource between binding its framebuffer and drawing into it, and a
    // readback that left the default framebuffer bound would send that draw nowhere -- on a
    // surfaceless context the default framebuffer is not complete at all.
    let previous = gl.framebuffer_binding();
    let fb = gl.gen_framebuffer();
    gl.bind_framebuffer(GL_FRAMEBUFFER, Some(fb));
    let attachment = attachment_for(res, formats);
    let attached = attach(gl, features, res, attachment, level as GLint, Some(layer)).is_ok();
    gl.drain_errors();
    let read = attached && gl.read_pixels(x, y, w, h, entry.gl.glformat, entry.gl.gltype, dst);
    let err = gl.drain_errors();
    gl.bind_framebuffer(GL_FRAMEBUFFER, previous);
    gl.delete_framebuffer(fb);
    if !read {
        return Err(Error::Unsupported);
    }
    if err != GL_NO_ERROR {
        return Err(Error::GlError(err));
    }
    Ok(())
}

/// Read the whole of level 0 out of a 2D texture, rows in the order the resource stores them.
///
/// The readback half of `vrend_renderer_get_cursor_contents`. It differs from [`read`] in having
/// no guest pages and no box: the caller wants the image, so there is no region to validate and
/// nothing to scatter into an iov. Desktop GL reads the level with `glGetTexImage`, as the C
/// does, so a format no framebuffer can read is read too -- a compressed one as its blocks; GLES
/// reads through a framebuffer or not at all.
///
/// The flip belongs here rather than at the call site because the convention does: GL hands rows
/// back bottom-up, and a `y_0_top` resource stores them the other way up. A caller that had to
/// remember that would be a caller that can forget it.
pub fn read_whole_2d(
    gl: &Gl,
    features: &Features,
    formats: &Table,
    res: &Resource,
    dst: &mut [u8],
) -> Result<(), Error> {
    let desc = res.args.format.describe().ok_or(Error::Unsupported)?;
    let (w, h) = (res.args.width, res.args.height);
    // GL writes every row of the image, so `dst` must hold them all. Today's only caller refuses
    // anything over 128x128 before it gets here; the guard is this function's own contract
    // rather than its caller's, and a public helper should not depend on who happens to call it.
    let image = desc.size_2d(desc.stride(w), h).ok_or(Error::Unsupported)?;
    if (dst.len() as u64) < image {
        return Err(Error::Unsupported);
    }
    let stride = desc.stride(w) as usize;
    if features.api().is_gles() {
        read_layer(gl, features, formats, res, 0, 0, 0, 0, w as GLsizei, h as GLsizei, dst)?;
        // Stored as RGBA and swapped on upload, so swapped back here, as `read` does.
        if res.entry(formats).is_some_and(|e| e.stores_bgra_as_rgba()) {
            swizzle_bgra(&mut dst[..desc.blocks_high(h) as usize * stride]);
        }
    } else {
        let entry = res.entry(formats).ok_or(Error::Unsupported)?;
        let whole = Box3 { x: 0, y: 0, z: 0, width: w as i32, height: h as i32, depth: 1 };
        let blocks_high = desc.blocks_high(h) as u64;
        let l = Layout {
            block: desc.block_bytes() as u64,
            blocks_wide: desc.blocks_wide(w) as u64,
            blocks_high,
            depth: 1,
            stride: stride as u64,
            layer_stride: blocks_high * stride as u64,
            compressed: desc.is_compressed(),
        }
        .as_gl(entry, w as u64, h as u64);
        read_box_whole_level(gl, entry, res, 0, &whole, 0, &l, dst)?;
    }
    if res.y_0_top() {
        reverse_rows(dst, stride, desc.blocks_high(h) as usize);
    }
    Ok(())
}

/// Copy the box from the resource into the pages: `vrend_renderer_transfer_send_iov`.
#[allow(clippy::too_many_arguments)]
pub fn read(
    gl: &Gl,
    bound: &mut BoundProgram,
    features: &Features,
    formats: &Table,
    staging: &mut Staging,
    res: &Resource,
    own: Option<&Iov<'_>>,
    pages: &Iov<'_>,
    info: &Info,
) -> Result<(), Error> {
    if let Some(planes) = res.planes() {
        let own_pages = own.is_some_and(|own| own.same_pages(&pages.source()));
        let p = plane_box(res, planes, own_pages, info, pages.len())?;
        let data = staging.take(p.layout.total() as usize);
        // The surface is read from the CPU, and what was drawn into it has to be there.
        gl.finish();
        let (row, rows) = (p.layout.row() as usize, p.layout.blocks_high as usize);
        if !planes.surface().copy_box(p.plane, p.at, row, rows, BoxCopy::Out(data)) {
            return Err(Error::Unsupported);
        }
        let landed = scatter(pages, info, &p.layout, data);
        return landed.then_some(()).ok_or(Error::IovOutOfRange);
    }
    let b = info.region;
    if !contains_box(res, &b, info.level) {
        return Err(Error::BoxOutOfRange);
    }
    let l = layout(res, info, pages.len())?;
    match &res.storage {
        Storage::Guest => {
            if let Some(own) = own
                && !own.same_pages(&pages.source())
            {
                let mut tmp = vec![0u8; b.width as usize];
                if !own.copy_out(b.x as u64, &mut tmp) || !pages.copy_in(info.offset, &tmp) {
                    return Err(Error::IovOutOfRange);
                }
            }
            Ok(())
        }
        Storage::Host(shadow) => {
            let (x, w) = (b.x as usize, b.width as usize);
            let src = shadow.bytes().get(x..x + w).ok_or(Error::BoxOutOfRange)?;
            if !pages.copy_in(info.offset, src) {
                return Err(Error::IovOutOfRange);
            }
            Ok(())
        }
        Storage::Buffer { name, target, .. } => {
            let (x, w) = (b.x as usize, b.width as usize);
            gl.bind_buffer(*target, Some(*name));
            gl.drain_errors();
            let copied = gl.map_buffer_read(*target, x, w, |src| pages.copy_in(info.offset, src));
            let err = gl.drain_errors();
            gl.bind_buffer(*target, None);
            match copied {
                // The C reports success for a map the driver refused, with nothing written.
                // A readback that wrote nothing is a failure here.
                None => Err(Error::GlError(err)),
                Some(false) => Err(Error::IovOutOfRange),
                Some(true) => Ok(()),
            }
        }
        Storage::Texture { .. } => {
            if super::video::guest_planes(res.args.format) > 1 {
                return Err(Error::PlanarTexture);
            }
            let entry = res.entry(formats).ok_or(Error::Unsupported)?;
            let can_readpixels = entry.can_render() || entry.is_ds();
            let readonly = || -> Result<(), Error> {
                // `vrend_transfer_send_readonly`: the guest is reading its own upload back into
                // the pages it uploaded from, and nothing host-side changed the texture.
                if own.is_some_and(|own| own.same_pages(&pages.source())) {
                    Ok(())
                } else {
                    Err(Error::NotReadable)
                }
            };
            // Desktop GL reads any texture back whole, which is what the C falls back to where
            // a framebuffer cannot read it; GLES has only the framebuffer, and past it only the
            // readonly answer.
            let desktop = !features.api().is_gles();
            // GLES can neither fetch the texels of a format it does not render nor read them all
            // of some it does, but it can copy them, compressed blocks included, into a texture of
            // integers whose texel is one block, and read that. The readonly answer is the guest's
            // own pages, which hold what the texture holds only while nothing but transfers from
            // them has written it.
            let invert = res.y_0_top();
            let blocks = l.clone();
            let by_copy = |staging: &mut Staging| -> Result<(), Error> {
                let Storage::Texture(t) = &res.storage else {
                    return Err(Error::Unsupported);
                };
                if desktop || !features.has(Feature::copy_image) {
                    return readonly();
                }
                let l = &blocks;
                let total = usize::try_from(l.total()).map_err(|_| Error::IovOutOfRange)?;
                let data = staging.take(total);
                let layer = l.layer() as usize;
                let flip = invert && !l.compressed;
                let y =
                    if flip { res.height_at(info.level) as GLint - b.y - b.height } else { b.y };
                for d in 0..l.depth as usize {
                    let origin = [b.x, y, b.z + d as GLint];
                    let dst = &mut data[d * layer..(d + 1) * layer];
                    let read = read_blocks(gl, t.name, t.target, info.level, origin, &b, l, dst);
                    if let Err(e) = read {
                        eprintln!("[virglrs] readback of {}: {e}", res.args.format.name());
                        return readonly();
                    }
                }
                if entry.stores_bgra_as_rgba() {
                    swizzle_bgra(data);
                }
                if flip {
                    flip_rows(data, l);
                }
                if !scatter(pages, info, l, data) {
                    return Err(Error::IovOutOfRange);
                }
                Ok(())
            };
            if !desktop && (l.compressed || !can_readpixels) {
                return by_copy(staging);
            }
            let format_name = res.args.format.name();
            let compressed = l.compressed;
            let l = l.as_gl(entry, b.width as u64, b.height as u64);
            let total = usize::try_from(l.total()).map_err(|_| Error::IovOutOfRange)?;
            let data = staging.take(total);
            let layer = l.layer() as usize;
            let y = if invert { res.height_at(info.level) as GLint - b.y - b.height } else { b.y };
            gl.use_program(bound, None);
            let mut by_framebuffer = can_readpixels;
            for d in 0..l.depth as usize {
                if !by_framebuffer {
                    break;
                }
                let dst = &mut data[d * layer..(d + 1) * layer];
                let r = read_layer(
                    gl,
                    features,
                    formats,
                    res,
                    info.level,
                    b.z + d as GLint,
                    b.x,
                    y,
                    b.width,
                    b.height,
                    dst,
                );
                if r.is_err() {
                    if !desktop {
                        // GLES need not read a format in its own layout: two 16-bit channels are
                        // one it refuses.
                        return by_copy(staging);
                    }
                    by_framebuffer = false;
                }
            }
            if !by_framebuffer {
                // Read in the same orientation the framebuffer would have read, so the flip
                // below serves both. The C's own fallback reads from the level's origin and does
                // not flip; that agrees with this only for a whole level stored bottom-up.
                let y = if compressed { b.y } else { y };
                if let Err(e) = read_box_whole_level(gl, entry, res, info.level, &b, y, &l, data) {
                    eprintln!("[virglrs] readback of {}: {e}", format_name);
                    return readonly();
                }
            }
            if entry.stores_bgra_as_rgba() {
                swizzle_bgra(data);
            }
            if format_name == "Z24X8_UNORM" {
                z24_from_gl(data);
            }
            if invert && !compressed {
                flip_rows(data, &l);
            }
            if !scatter(pages, info, &l, data) {
                return Err(Error::IovOutOfRange);
            }
            Ok(())
        }
    }
}

/// Read one layer of a box as its blocks, laid out as `l`: copy them into a texture of the integer
/// format whose texel is one block, and read that through a framebuffer. The copy is
/// `glCopyImageSubData`, which matches two formats by block size; a block of three channels has no
/// integer format a framebuffer takes.
#[allow(clippy::too_many_arguments)]
fn read_blocks(
    gl: &Gl,
    src: TextureName,
    target: GLenum,
    level: u32,
    origin: [GLint; 3],
    b: &Box3,
    l: &Layout,
    dst: &mut [u8],
) -> Result<(), Error> {
    let internal = match l.block {
        1 => GL_R8UI,
        2 => GL_R16UI,
        4 => GL_R32UI,
        8 => GL_RG32UI,
        16 => GL_RGBA32UI,
        _ => return Err(Error::Unsupported),
    };
    let (bw, bh) = (l.blocks_wide as GLsizei, l.blocks_high as GLsizei);
    let tmp = gl.gen_texture();
    gl.bind_texture(GL_TEXTURE_2D, Some(tmp));
    gl.tex_storage_2d(GL_TEXTURE_2D, 1, internal, bw, bh);
    gl.bind_texture(GL_TEXTURE_2D, None);
    gl.drain_errors();
    gl.copy_image_sub_data(
        src,
        target,
        level as GLint,
        origin,
        tmp,
        GL_TEXTURE_2D,
        0,
        [0, 0, 0],
        [b.width, b.height, 1],
    );
    let copy_err = gl.drain_errors();
    // An integer framebuffer always reads as `GL_RGBA_INTEGER`/`GL_UNSIGNED_INT`, four words a
    // texel whatever the format holds; a block is the first bytes of them.
    let mut texels = vec![0u8; bw as usize * bh as usize * 16];
    let previous = gl.framebuffer_binding();
    let fb = gl.gen_framebuffer();
    gl.bind_framebuffer(GL_FRAMEBUFFER, Some(fb));
    gl.framebuffer_texture_2d(GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, Some(tmp), 0);
    let read = gl.read_pixels(0, 0, bw, bh, GL_RGBA_INTEGER, GL_UNSIGNED_INT, &mut texels);
    let read_err = gl.drain_errors();
    gl.bind_framebuffer(GL_FRAMEBUFFER, previous);
    gl.delete_framebuffer(fb);
    gl.delete_texture(tmp);
    if copy_err != GL_NO_ERROR {
        return Err(Error::GlError(copy_err));
    }
    if !read {
        return Err(Error::Unsupported);
    }
    if read_err != GL_NO_ERROR {
        return Err(Error::GlError(read_err));
    }
    let block = l.block as usize;
    for (r, row) in texels.chunks_exact(bw as usize * 16).enumerate() {
        let out = r * l.row() as usize;
        let to = dst.get_mut(out..out + bw as usize * block).ok_or(Error::BoxOutOfRange)?;
        for (to, texel) in to.chunks_exact_mut(block).zip(row.as_chunks::<16>().0) {
            to.copy_from_slice(&texel[..block]);
        }
    }
    Ok(())
}

/// `vrend_transfer_send_getteximage`: desktop GL reads the whole level and the box is cut out of
/// it, rows starting at `y` in GL's orientation, into `dst` laid out as `l`.
#[allow(clippy::too_many_arguments)]
fn read_box_whole_level(
    gl: &Gl,
    entry: &Entry,
    res: &Resource,
    level: u32,
    b: &Box3,
    y: GLint,
    l: &Layout,
    dst: &mut [u8],
) -> Result<(), Error> {
    let Storage::Texture(t) = &res.storage else {
        return Err(Error::Unsupported);
    };
    let desc = res.args.format.describe().ok_or(Error::Unsupported)?;
    let (w, h) = (res.width_at(level), res.height_at(level));
    // Rows and their pitch in the whole level, in the same units `l` counts the box in: blocks
    // for a compressed format, pixels of the GL triple otherwise.
    let (row, rows) = if l.compressed {
        (desc.blocks_wide(w) as u64 * l.block, desc.blocks_high(h) as u64)
    } else {
        (w as u64 * l.block, h as u64)
    };
    let (bx, by) = if l.compressed {
        (desc.blocks_wide(b.x as u32) as u64, desc.blocks_high(y as u32) as u64)
    } else {
        (b.x as u64, y as u64)
    };
    let level_layer = row * rows;
    let cube = t.target == GL_TEXTURE_CUBE_MAP;
    // A cube is read a face at a time; anything else holds every layer in the one level.
    let layers = match t.target {
        GL_TEXTURE_CUBE_MAP => 1,
        GL_TEXTURE_3D => res.depth_at(level) as u64,
        GL_TEXTURE_1D_ARRAY | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY => {
            res.args.array_size as u64
        }
        _ => 1,
    };
    let size = usize::try_from(level_layer * layers).map_err(|_| Error::IovOutOfRange)?;
    let mut whole = vec![0u8; size];
    gl.bind_texture(t.target, Some(t.name));
    let mut fetched_face = None;
    for d in 0..l.depth {
        let z = b.z as u64 + d;
        let (target, src_layer) =
            if cube { (GL_TEXTURE_CUBE_MAP_POSITIVE_X + z as GLenum, 0) } else { (t.target, z) };
        if fetched_face != Some(target) {
            gl.drain_errors();
            let ok = if l.compressed {
                gl.get_compressed_tex_image(target, level as GLint, &mut whole)
            } else {
                gl.get_tex_image(
                    target,
                    level as GLint,
                    entry.gl.glformat,
                    entry.gl.gltype,
                    &mut whole,
                )
            };
            let err = gl.drain_errors();
            if !ok {
                gl.bind_texture(t.target, None);
                return Err(Error::Unsupported);
            }
            if err != GL_NO_ERROR {
                gl.bind_texture(t.target, None);
                return Err(Error::GlError(err));
            }
            fetched_face = Some(target);
        }
        for r in 0..l.blocks_high {
            let src = (src_layer * level_layer + (by + r) * row + bx * l.block) as usize;
            let out = (d * l.layer() + r * l.row()) as usize;
            let n = l.row() as usize;
            let (Some(from), Some(to)) = (whole.get(src..src + n), dst.get_mut(out..out + n))
            else {
                gl.bind_texture(t.target, None);
                return Err(Error::BoxOutOfRange);
            };
            to.copy_from_slice(from);
        }
    }
    gl.bind_texture(t.target, None);
    Ok(())
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// One format of each block shape the table has: a byte, a 12-byte RGB triple, sixteen
    /// bytes, and 4x4 and 12x12 compressed blocks. Each is concrete, so its divisors are; a
    /// format Kani picks makes every one of them symbolic and the proof does not finish.
    const SHAPES: [u32; 5] = [64, 30, 31, 105, 292];

    fn any_box() -> Box3 {
        Box3 {
            x: kani::any(),
            y: kani::any(),
            z: kani::any(),
            width: kani::any(),
            height: kani::any(),
            depth: kani::any(),
        }
    }

    /// A transfer's box is sized before anything checks it, so sizing it must not overflow or
    /// panic for any box the wire can carry, in a format of any block shape: Kani fails the proof
    /// on either. The exact sizes are the unit tests'; asking Kani to equate the result with a
    /// second product of the same symbolic extents is a multiplier miter, and does not finish.
    #[kani::proof]
    #[kani::unwind(6)]
    fn a_box_of_any_size_is_sized_without_overflow() {
        for wire in SHAPES {
            let desc = Format::from_wire(wire).and_then(Format::describe).expect("a table format");
            let r = any_box();
            let got = tight_bytes(desc, &r);
            kani::cover!(got == 0 && r.width > 0 && r.height > 0 && r.depth > 0, "too large");
            kani::cover!(got > u32::MAX as u64, "past 32 bits");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kept buffer serves every box up to the cap from the same pages, and a box past it
    /// neither grows the kept buffer nor pins its own size past the next transfer.
    #[test]
    fn staging_keeps_one_buffer_up_to_the_cap_and_spills_past_it() {
        let mut staging = Staging::default();
        let first = staging.take(4096).as_ptr();
        assert_eq!(staging.take(64).len(), 64, "a smaller box is a prefix of the same buffer");
        assert_eq!(staging.take(64).as_ptr(), first);
        assert_eq!(staging.take(8192).len(), 8192, "a larger box grows it");
        assert_eq!(staging.buf.len(), 8192);
        let huge = Staging::KEEP + 1;
        let spilled = staging.take(huge);
        assert_eq!(spilled.len(), huge);
        assert_ne!(spilled.as_ptr(), staging.buf.as_ptr(), "not the kept buffer");
        assert_eq!(staging.buf.len(), 8192, "which did not grow for it");
        assert_eq!(staging.spill.len(), huge);
        staging.take(16);
        assert!(staging.spill.is_empty(), "and the spill is freed by the next transfer");
    }

    /// The row reversal both readback paths share.
    ///
    /// Pure index arithmetic, and the subtlest code in either path: an off-by-one here mirrors an
    /// image or drops a row silently rather than failing, so nothing downstream reports it. It is
    /// also the only part of the cursor readback reachable without a display, which is why it is
    /// pinned here rather than left to a guest to notice.
    #[test]
    fn reversing_rows_mirrors_the_image_and_nothing_else() {
        // Even count: every row moves.
        let mut even = vec![0u8, 0, 1, 1, 2, 2, 3, 3];
        reverse_rows(&mut even, 2, 4);
        assert_eq!(even, vec![3, 3, 2, 2, 1, 1, 0, 0]);

        // Odd count: the middle row stays put, and the loop must stop rather than swap it with
        // itself through two overlapping borrows.
        let mut odd = vec![0u8, 0, 1, 1, 2, 2];
        reverse_rows(&mut odd, 2, 3);
        assert_eq!(odd, vec![2, 2, 1, 1, 0, 0]);

        // Degenerate counts are no-ops, not panics: a one-row image is a legal image.
        let mut one = vec![7u8, 8];
        reverse_rows(&mut one, 2, 1);
        assert_eq!(one, vec![7, 8]);
        let mut empty: Vec<u8> = Vec::new();
        reverse_rows(&mut empty, 2, 0);
        assert!(empty.is_empty());

        // A buffer longer than the image it holds: the tail is not part of the picture. The
        // readback sizes `dst` from the format, and a guard that only checks it is big *enough*
        // admits a longer one.
        let mut tail = vec![0u8, 0, 1, 1, 9, 9];
        reverse_rows(&mut tail, 2, 2);
        assert_eq!(tail, vec![1, 1, 0, 0, 9, 9], "the row past the image is untouched");
    }

    #[test]
    fn rows_flip_within_each_layer() {
        let l = Layout {
            block: 1,
            blocks_wide: 2,
            blocks_high: 3,
            depth: 2,
            stride: 2,
            layer_stride: 6,
            compressed: false,
        };
        let mut d: Vec<u8> = (0..12).collect();
        flip_rows(&mut d, &l);
        assert_eq!(d, [4, 5, 2, 3, 0, 1, 10, 11, 8, 9, 6, 7]);
    }

    #[test]
    fn bgra_swaps_its_red_and_blue() {
        let mut px = [1u8, 2, 3, 4, 5, 6, 7, 8];
        swizzle_bgra(&mut px);
        assert_eq!(px, [3, 2, 1, 4, 7, 6, 5, 8]);
    }

    /// Every 24-bit depth survives the trip to GL's 32-bit unorm and back, whatever the guest left
    /// in the padding byte. What goes to GL is the exact unorm rounded up, so a driver bringing it
    /// to 24 bits by rounding, truncating or shifting lands on the same depth; what comes back a
    /// hair either side of the exact unorm, as from a driver keeping a float, reads as that depth.
    #[test]
    fn a_24_bit_depth_goes_to_gl_and_back_exactly() {
        for z in [0u32, 1, 0xff, 0x6c00, 0x12_3456, 0x7f_ffff, 0x80_0000, 0xff_fffe, 0xff_ffff] {
            let mut word = (0xa5 << 24 | z).to_ne_bytes();
            z24_to_gl(&mut word);
            let gl = u32::from_ne_bytes(word) as u64;
            let (z64, exact) = (z as u64, z as f64 / 0xff_ffff as f64 * 0xffff_ffffu32 as f64);
            assert_eq!(gl, exact.ceil() as u64, "{z:#x} goes to GL's unorm, rounded up");
            assert_eq!((gl * Z24_MAX + Z32_MAX / 2) / Z32_MAX, z64, "{z:#x}, rounded by GL");
            assert_eq!(gl * Z24_MAX / Z32_MAX, z64, "{z:#x}, truncated by GL");
            assert_eq!(gl >> 8, z64, "{z:#x}, shifted by GL");
            z24_from_gl(&mut word);
            assert_eq!(u32::from_ne_bytes(word), z, "{z:#x} comes back");
            let unorm = exact.round() as u32;
            for near in [unorm.saturating_sub(1), unorm, unorm.saturating_add(1)] {
                let mut from_gl = near.to_ne_bytes();
                z24_from_gl(&mut from_gl);
                assert_eq!(u32::from_ne_bytes(from_gl), z, "GL's {near:#x} reads as {z:#x}");
            }
        }
    }

    /// The planar bug the C carries, expressed as the property that makes it impossible here.
    ///
    /// vrend registers NV12 with the `GL_RGBA8/GL_RGBA/GL_UNSIGNED_BYTE` triple while gallium
    /// describes it as one byte per block, then bounds-checks the guest's pages with gallium's
    /// number and hands GL the driver's -- so GL moves four times what was checked and runs off
    /// the end of a correctly sized iov. Two descriptions of one format, and the bound taken from
    /// the wrong one.
    ///
    /// Every route a guest has into a transfer converges on `write` and `read`: TRANSFER3D,
    /// COPY_TRANSFER3D, RESOURCE_INLINE_WRITE and the C ABI's own `transfer_*_iov`. None of them
    /// bounds-checks first and then moves bytes itself, and none of them can -- the layout
    /// reconciliation and the gather are private to this module, so the only thing a fifth route
    /// could call is the pair that already gets this right.
    ///
    /// The transfer is refused outright now, by name, before any of that is reached -- a planar
    /// format has no single GL triple, so there is no reading of the request that is not garbage
    /// in one direction or the other. What follows is why the refusal is a second line of defence
    /// and not the only one: with it removed, the shape still cannot overrun.
    ///
    /// Here there is one description at the moment of use: the staging buffer is sized from
    /// `as_gl`, the same layout the driver reads, and `gather` fills it out of the guest's pages a
    /// row at a time through `copy_out`, which answers false when the pages do not hold the row.
    /// So the same transfer is refused rather than overrun, and it is refused because the buffer
    /// and the bound are one number.
    #[test]
    fn a_planar_transfer_is_refused_because_its_buffer_and_its_bound_are_one_number() {
        use crate::vrend::proto::Format;
        let wire = super::super::formats::DESCRIPTIONS
            .iter()
            .position(|d| d.is_some_and(|d| d.name == "Y8_U8V8_420_UNORM"))
            .expect("NV12 is a described format");
        let nv12 = Format::from_wire(wire as u32).unwrap();
        let desc = nv12.describe().unwrap();
        assert_eq!(desc.block_bytes(), 1, "gallium describes NV12 as one byte per block");
        assert!(
            super::super::video::guest_planes(nv12) > 1,
            "and the predicate the refusal reads says the picture is in more than one plane"
        );

        let entry = Entry {
            gl: super::super::formats::GlFormat {
                format: nv12,
                internalformat: GL_RGBA8,
                glformat: GL_RGBA,
                gltype: GL_UNSIGNED_BYTE,
                swizzle: None,
                view_class: super::super::formats::ViewClass::Bits32,
            },
            bindings: super::super::formats::Bindings {
                sampler_view: true,
                render_target: false,
                depth_stencil: false,
            },
            can_texture_storage: true,
            can_readback: false,
            can_multisample: false,
            can_target_rectangle: false,
            stores_exactly: true,
        };

        // What gallium says a tight 64x64 NV12 box spans, which is what the C bounds-checks.
        let gallium = Layout {
            block: 1,
            blocks_wide: 64,
            blocks_high: 64,
            depth: 1,
            stride: 64,
            layer_stride: 64 * 64,
            compressed: false,
        };
        assert_eq!(gallium.total(), 64 * 64);

        // What the driver actually moves, which is what this path allocates and fills.
        let driver = gallium.as_gl(&entry, 64, 64);
        assert_eq!(driver.block, 4);
        assert_eq!(driver.total(), 4 * gallium.total());

        // A guest that attached exactly the bytes gallium describes -- the shape the C reads four
        // times over -- cannot satisfy the driver's layout, and gather says so instead.
        let mut guest = vec![0xa5u8; (gallium.total()) as usize];
        let entries = [crate::abi::GuestIov {
            base: crate::abi::VmmPtr(guest.as_mut_ptr().cast()),
            len: guest.len(),
        }];
        let pages = Iov::new(&entries);
        let info = Info {
            level: 0,
            stride: 64,
            layer_stride: 64 * 64,
            offset: 0,
            region: Box3 { x: 0, y: 0, z: 0, width: 64, height: 64, depth: 1 },
            synchronized: false,
        };
        let mut by_gallium = vec![0u8; gallium.total() as usize];
        assert!(
            gather(&pages.source(), &info, &gallium, &mut by_gallium),
            "gallium's layout fits, which is why the C's bounds check passes this transfer"
        );
        let mut staging = vec![0u8; driver.total() as usize];
        assert!(
            !gather(&pages.source(), &info, &driver, &mut staging),
            "the driver's layout does not, and that is the answer the guest gets"
        );
    }

    #[test]
    fn a_span_counts_the_last_row_and_layer_tight() {
        let l = Layout {
            block: 4,
            blocks_wide: 10,
            blocks_high: 4,
            depth: 3,
            stride: 64,
            layer_stride: 1024,
            compressed: false,
        };
        assert_eq!(l.span(), 2 * 1024 + 3 * 64 + 40);
        assert_eq!(l.total(), 40 * 4 * 3);
    }

    /// A 64x48 RGBA8 texture: 256-byte rows, 48 of them.
    fn rgba_64x48() -> Resource {
        use super::super::pipe::TextureTarget;
        use super::super::resource::{Args, Bind, ResourceFlags};
        Resource::unbacked(Args {
            target: TextureTarget::Texture2d,
            format: Format::from_wire(67).expect("R8G8B8A8_UNORM"),
            bind: Bind::SAMPLER_VIEW,
            width: 64,
            height: 48,
            depth: 1,
            array_size: 1,
            last_level: 0,
            nr_samples: 0,
            flags: ResourceFlags::default(),
        })
    }

    fn whole_box(stride: u32, layer_stride: u32, offset: u64) -> Info {
        Info {
            level: 0,
            stride,
            layer_stride,
            offset,
            region: Box3 { x: 0, y: 0, z: 0, width: 64, height: 48, depth: 1 },
            synchronized: false,
        }
    }

    /// Each bound the layout checks refuses with its own error, naming the two quantities it
    /// compared, so a refused transfer in a log says which one failed and by how much.
    #[test]
    fn each_layout_bound_names_what_it_compared() {
        let res = rgba_64x48();
        let tight = 256 * 48;
        assert!(layout(&res, &whole_box(0, 0, 0), tight).is_ok(), "the tight box fits");

        assert_eq!(
            layout(&res, &whole_box(255, 0, 0), u64::MAX).err(),
            Some(Error::StrideShort { stride: 255, row: 256 })
        );
        assert_eq!(
            layout(&res, &whole_box(256, 256 * 47, 0), u64::MAX).err(),
            Some(Error::LayerStrideShort { layer_stride: 256 * 47, layer: 256 * 48 })
        );
        assert_eq!(
            layout(&res, &whole_box(0, 0, u64::MAX - 10), u64::MAX).err(),
            Some(Error::SpanOverflows { offset: u64::MAX - 10, span: tight })
        );
        assert_eq!(
            layout(&res, &whole_box(0, 0, 16), tight).err(),
            Some(Error::PastPages { end: tight + 16, pages: tight })
        );
    }

    /// The messages carry the numbers; a bare "out of range" is what this replaced.
    #[test]
    fn a_layout_refusal_prints_both_quantities() {
        let shown = Error::PastPages { end: 12304, pages: 12288 }.to_string();
        assert!(shown.contains("12304") && shown.contains("12288"), "{shown}");
        let shown = Error::StrideShort { stride: 255, row: 256 }.to_string();
        assert!(shown.contains("255") && shown.contains("256"), "{shown}");
    }
}
