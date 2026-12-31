// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! Hardware video decode: the codecs and decode targets a context owns, and the frames they
//! decode. Encoding codecs are owned here too, and are [`encoder`]'s to run.
//!
//! Safe throughout. The host decoder's calls live in [`crate::decode`] and in the [`Backend`]
//! for it -- VideoToolbox's session on macOS, VA-API on Linux; what is here is the protocol's own
//! vocabulary -- profiles, targets, the accumulate-then-decode frame -- and the copy of a decoded
//! picture into the textures the guest samples.
//!
//! **Everything a frame needs is resolved when it is named, not when it is used.** A decode
//! target holds a share of each plane's texture, taken at CREATE_VIDEO_BUFFER; a codec holds a
//! share of the target it is mid-frame on. The C holds resource *handles* and looks them up at
//! delivery, which is a lookup the guest can empty -- and it needs a file-scope table of every
//! live codec so that destroying a buffer can go and null out the pointers to it. Neither exists
//! here: a share keeps what names it alive, and a destroy is a table drop.

pub mod av1;
pub mod bitstream;
pub mod encoder;
pub mod h264;
pub mod h264_slice;
pub mod h265;
pub mod h265_slice;
pub mod pending;
#[cfg(not(va))]
mod session;
mod software;
#[cfg(va)]
mod vaapi;
pub mod vp9;

#[cfg(not(va))]
use session as backend;
#[cfg(va)]
use vaapi as backend;

use std::collections::btree_map::Entry as MapEntry;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Weak};

use super::egl::{Importer, Winsys};
use super::features::{Feature, Features};
use super::formats::GlFormat;
use super::gl::gles::{GL_TEXTURE_2D, GL_UNSIGNED_BYTE};
use super::gl::{Gl, pixel_bytes};
use super::journal::Retained;
use super::proto::{Format, VideoBuffer, VideoBufferHandle, VideoCodec, VideoCodecHandle};
use super::resource::{self, Texture};
use crate::budget::{Charge, Classic};
use crate::decode::{self, PixelFormat};
use crate::surface::Held;
use crate::threads::Threads;

/// Told about the host decoder's work, for an embedder that wants to know when the guest is
/// decoding video at all -- limina keeps the host display awake while a guest plays one.
///
/// The embedder's to give ([`Callbacks`](crate::embedder::Callbacks)): who wants to know is its
/// business, and the crate only knows when a frame went through.
pub trait DecodeObserver: Send + Sync {
    /// The host decoder was handed one unit and is done with it, whatever came of it. A refused
    /// or failed unit still counts: the guest is decoding either way. Called on the codec's
    /// decode thread, once per unit, so it must be cheap and must not block.
    fn decoded(&self);
}

/// `enum pipe_video_profile`, as virglrenderer numbers it.
///
/// The numbers are written out because virglrenderer carries its own copy of mesa's enum and the
/// two have drifted apart before -- a VP9 profile that landed on mesa's JPEG_BASELINE, so a host
/// advertising VP9 decode made the guest publish a JPEG decoder. Silent, and only visible as a
/// number. Here a drift is a diff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Profile {
    H264Baseline = 7,
    H264ConstrainedBaseline = 8,
    H264Main = 9,
    H264High = 11,
    HevcMain = 15,
    Vp9Profile0 = 24,
    Av1Main = 26,
}

impl Profile {
    /// The profile a wire number names, or `None` for one this build does not serve.
    ///
    /// Refusing here rather than carrying the number onward is the point: every profile that
    /// gets past this is one the backend has a path for, so nothing downstream needs a default
    /// arm that quietly decodes the wrong thing.
    pub fn from_wire(raw: u32) -> Option<Profile> {
        Some(match raw {
            7 => Profile::H264Baseline,
            8 => Profile::H264ConstrainedBaseline,
            9 => Profile::H264Main,
            11 => Profile::H264High,
            15 => Profile::HevcMain,
            24 => Profile::Vp9Profile0,
            26 => Profile::Av1Main,
            _ => return None,
        })
    }

    /// Which VideoToolbox codec decodes this profile.
    pub fn codec(self) -> decode::Codec {
        match self {
            Profile::H264Baseline
            | Profile::H264ConstrainedBaseline
            | Profile::H264Main
            | Profile::H264High => decode::Codec::H264,
            Profile::HevcMain => decode::Codec::Hevc,
            Profile::Vp9Profile0 => decode::Codec::Vp9,
            Profile::Av1Main => decode::Codec::Av1,
        }
    }

    /// The `max_level` this build advertises for the profile.
    ///
    /// Zero where the codec has no level worth declaring. For the two that do it is the level
    /// the serializer commits to, and it only sizes the guest's own allocations: VideoToolbox
    /// parses the real stream regardless.
    pub fn max_level(self) -> u32 {
        match self {
            // 5.2, above 4K.
            Profile::H264Baseline
            | Profile::H264ConstrainedBaseline
            | Profile::H264Main
            | Profile::H264High => 52,
            // 5.1, matching what the HEVC serializer declares.
            Profile::HevcMain => 153,
            Profile::Vp9Profile0 | Profile::Av1Main => 0,
        }
    }
}

/// `enum pipe_video_entrypoint`. Only decode is served; `fill_caps` advertises no other, so
/// anything else is a guest asking for something it was never offered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entrypoint {
    Bitstream,
    Idct,
    Mc,
    Encode,
}

impl Entrypoint {
    pub fn from_wire(raw: u32) -> Option<Entrypoint> {
        Some(match raw {
            1 => Entrypoint::Bitstream,
            2 => Entrypoint::Idct,
            3 => Entrypoint::Mc,
            4 => Entrypoint::Encode,
            _ => return None,
        })
    }
}

/// The planar layout a decode target holds, as a `virgl_formats` number.
///
/// Only the four 8-bit 4:2:0 layouts, because they are the four a CoreVideo pixel buffer can be
/// asked for. The guest picks one when it allocates the target and does not always pick what we
/// advertise as preferred, so the session is built around whatever it chose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetFormat {
    /// `VIRGL_FORMAT_NV12`: Y, then interleaved CbCr.
    Nv12,
    /// `VIRGL_FORMAT_NV21`: Y, then interleaved CrCb.
    Nv21,
    /// `VIRGL_FORMAT_IYUV`, aka I420: Y, Cb, Cr.
    Iyuv,
    /// `VIRGL_FORMAT_YV12`: Y, Cr, Cb -- I420 with the chroma planes the other way round.
    Yv12,
}

impl TargetFormat {
    pub fn from_wire(raw: u32) -> Option<TargetFormat> {
        Some(match raw {
            163 => TargetFormat::Yv12,
            165 => TargetFormat::Iyuv,
            166 => TargetFormat::Nv12,
            167 => TargetFormat::Nv21,
            _ => return None,
        })
    }

    /// The CoreVideo layout to decode into, or `None` for a target CoreVideo cannot produce.
    ///
    /// Asking VideoToolbox for the layout the target already has costs nothing, while converting
    /// afterwards costs a pass over every pixel. YV12 differs from I420 only in plane order, so
    /// it shares the planar output and swaps on delivery.
    ///
    /// NV21 has no CoreVideo layout: its chroma is swapped *within* the interleaved plane, which
    /// no output format produces and no plane reordering can repair. A guest that allocates one
    /// is refused rather than handed NV12 bytes with the colours exchanged.
    fn pixels(self) -> Option<PixelFormat> {
        Some(match self {
            TargetFormat::Nv12 => PixelFormat::BiPlanar420,
            TargetFormat::Iyuv | TargetFormat::Yv12 => PixelFormat::Planar420,
            TargetFormat::Nv21 => return None,
        })
    }

    /// Which of the picture's planes fills the target's plane `index`.
    ///
    /// The identity except for YV12, whose chroma planes are the other way round from
    /// CoreVideo's. Returning the mapping rather than swapping in place keeps the target's own
    /// plane order the thing every caller indexes by.
    fn source_plane(self, index: usize, plane_count: usize) -> usize {
        match self {
            TargetFormat::Yv12 if plane_count == 3 && index > 0 => 3 - index,
            _ => index,
        }
    }
}

/// One plane of a decode target: where the decoded plane is copied to.
///
/// Everything needed to make that copy is captured when the target is created, so delivery never
/// consults the resource table. That is not an optimisation -- the guest may free a plane's
/// resource while a frame is in flight, and a lookup at that moment finds nothing while a share
/// is always there.
pub struct Plane {
    texture: Arc<Texture>,
    /// The GL triple the texture's storage was made with. Derived from the resource's own
    /// format, never from the plane's size: an R8 luma plane and an RG8 chroma plane are the
    /// same bytes at different widths, and a guessed format uploads them silently wrong.
    gl: GlFormat,
    /// Bytes per pixel, for turning the decoder's row pitch into a row length in pixels.
    ///
    /// The resource's format and its GL triple each state one, and `Plane::new` refused this
    /// plane unless they agreed, so this is the single number both of them mean.
    block_bytes: u32,
    width: u32,
    height: u32,
}

impl Plane {
    /// `None` for a plane the delivery arithmetic cannot be written for.
    ///
    /// The pixel size is stated twice about every resource -- once by the format's own
    /// description, and once by the GL triple the upload actually reads by -- and for a great
    /// many formats the two are different numbers: a compressed format is described in blocks,
    /// and a planar one like NV12 is described in bytes while its triple names a four-byte
    /// pixel. A guest may hand any resource it likes over as a decode plane, so the pair is
    /// reconciled here, at the boundary that can see both. Where they agree there is one number
    /// and the delivery below is exact; where they disagree there is no arithmetic that is
    /// right, and the plane is refused rather than uploaded from a row length derived from the
    /// wrong one.
    pub fn new(
        texture: Arc<Texture>,
        gl: GlFormat,
        block_bytes: u32,
        width: u32,
        height: u32,
    ) -> Option<Plane> {
        (pixel_bytes(gl.glformat, gl.gltype)? == usize::try_from(block_bytes).ok()?)
            .then_some(Plane { texture, gl, block_bytes, width, height })
    }
}

/// The layout a decode target was allocated in.
///
/// A format this build cannot decode into is kept rather than refused, because creating such a
/// target is not itself a problem -- only decoding into one is, and the guest allocates targets
/// it never uses. The number is carried so the refusal, when it comes, can name it.
///
/// The two live in one value rather than as a `TargetFormat` beside the number it came from:
/// a target has one layout, and a pair could be handed on disagreeing about what it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// A layout CoreVideo can produce.
    Served(TargetFormat),
    /// A `pipe_format` number naming no layout this build decodes into.
    Unserved(u32),
}

/// Where a decoded picture's planes go.
///
/// The two shapes a guest can ask for, and they are alternatives rather than a pair: a target is
/// one or the other, so neither delivery has to ask whether the other's fields mean anything.
///
/// Which one arrives is the guest's decision, made from the capset before it allocates -- see
/// [`composite_target_backable`].
pub enum Destination {
    /// One resource per plane. Each decoded plane is uploaded into its own GL texture, which is
    /// what a plane's consumer samples.
    PerPlane(Vec<Plane>),
    /// One resource for the whole picture, its planes inside a single IOSurface. The guest
    /// sends that one resource once per plane, and each plane's pixels go into the surface
    /// plane a view of the guest's own samples -- so there is nothing to upload and no GL work
    /// on this path at all.
    Composite(Arc<Texture>),
}

/// What a decode target is to a backend that keeps storage of its own for each one.
///
/// VA-API decodes into surfaces it allocates, and a reference picture is a surface: the decode
/// thread keeps one per target and finds it by this. Not the guest's handle -- a handle is
/// re-created over a live target (see [`Video::create_buffer`]), and two targets under one name
/// would share one surface. The thread holds only a `Weak`, so a target the guest destroyed
/// shows there as an entry that no longer upgrades, and nothing on this side has to go and tell
/// it.
#[derive(Debug)]
pub struct Identity(());

/// A decode target: the picture the guest handed us to decode into.
pub struct Buffer {
    /// The create that made this target, kept so a rebuild can make it again. See [`Codec`].
    retained: Retained,
    identity: Arc<Identity>,
    pub format: Layout,
    pub width: u32,
    pub height: u32,
    destination: Destination,
}

impl Buffer {
    /// The one texture this target is, when it is a composite one.
    fn composite(&self) -> Option<&Arc<Texture>> {
        match &self.destination {
            Destination::Composite(texture) => Some(texture),
            Destination::PerPlane(_) => None,
        }
    }

    /// This picture as an encoder's source, its last decode delivered: both planes of an NV12
    /// picture, as textures to copy from. `None` for a picture in any other shape.
    ///
    /// `gl` has its active texture unit to spare.
    pub fn source(&self, gl: &Gl) -> Option<[encoder::Source; 2]> {
        if !matches!(self.format, Layout::Served(TargetFormat::Nv12)) {
            return None;
        }
        self.textures().for_each(|texture| {
            texture.settle(gl, pending::Wait::Block);
        });
        match &self.destination {
            Destination::PerPlane(planes) => {
                let [luma, chroma] = planes.as_slice() else { return None };
                // A copy between textures takes any two formats of one size, so what the bytes
                // mean has to be checked here.
                let is = |plane: &Plane, block| {
                    plane.block_bytes == block && plane.gl.gltype == GL_UNSIGNED_BYTE
                };
                (is(luma, 1) && is(chroma, 2)).then(|| {
                    [luma, chroma].map(|plane| encoder::Source {
                        name: plane.texture.name,
                        width: plane.width,
                        height: plane.height,
                    })
                })
            }
            Destination::Composite(texture) => {
                let planes = texture.planes.as_ref().expect("a composite target has planes");
                let names = planes.textures(gl);
                let plane = |i: usize| {
                    let shape = planes.geometry(i as u32).expect("both planes are there");
                    encoder::Source { name: names[i], width: shape.width, height: shape.height }
                };
                Some([plane(0), plane(1)])
            }
        }
    }

    /// Every texture a decode lands in, per-plane or composite.
    fn textures(&self) -> impl Iterator<Item = &Arc<Texture>> {
        let (per_plane, composite) = match &self.destination {
            Destination::PerPlane(planes) => (planes.as_slice(), None),
            Destination::Composite(texture) => (&[][..], Some(texture)),
        };
        per_plane.iter().map(|plane| &plane.texture).chain(composite)
    }

    /// Whether a picture decoded into this target has to be settled before END_FRAME returns,
    /// because something reads it where no barrier of ours stands. See [`HostDecoder::expect`].
    fn settles_at_end_frame(&self) -> bool {
        match &self.destination {
            // Every plane a surface: the decode thread writes them before the picture lands.
            #[cfg(target_os = "macos")]
            Destination::PerPlane(planes)
                if planes.iter().all(|plane| plane.texture.minted().is_some()) =>
            {
                false
            }
            Destination::PerPlane(planes) => planes
                .iter()
                .any(|plane| plane.texture.minted().is_some() || plane.texture.exported()),
            Destination::Composite(texture) => texture
                .planes
                .as_ref()
                .expect("a composite decode target has planes")
                .surface()
                .is_lent(),
        }
    }

    /// Deliver whatever picture is in flight into this target, waiting for it.
    fn settle(&self, gl: &Gl) {
        for texture in self.textures() {
            texture.settle(gl, pending::Wait::Block);
        }
    }
}

/// Whether a codec has reference pictures yet.
///
/// A codec starts with none, so it can decode nothing correctly before the first key frame:
/// inter frames handed to VideoToolbox against an empty reference buffer do not fail, they
/// produce quietly wrong pixels. The case that matters is a codec re-created mid-stream by a
/// snapshot restore, where the guest keeps sending inter frames and every one of them has to be
/// dropped until the stream's next key frame.
///
/// What the gate drops is a frame that predicts from a picture this codec does not have, and VP9
/// says per frame what that is. An intra-only frame predicts from nothing, and a stream may open
/// with them (fluster's `vp90-2-16-intra-only`), so it decodes, as does an inter frame whose three
/// references all name targets decoded since. The other codecs are gated on key-ness alone.
///
/// The three things the C keeps separately -- a flag, a count and a frozen target -- are one
/// value here because they only mean anything together: a drop count is noise while seeded, and
/// a freeze source outliving the wait is a picture nothing will ever copy again.
enum Gate {
    /// Reference pictures are established. Every frame decodes.
    Seeded,
    /// Waiting for a key frame. `freeze` is the picture the guest keeps seeing meanwhile.
    AwaitingKey {
        dropped: u32,
        /// The first dropped frame's target, copied into every later one.
        ///
        /// A dropped frame leaves its target holding whatever it held before, and a player
        /// presenting a pool of such targets shows pictures from before the restore, back and
        /// forth. Holding one still picture instead is the least confusing thing available.
        ///
        /// This is a share, so the guest destroying the buffer is not a dangling pointer that
        /// something has to go and clear -- which is exactly what the C's file-scope table of
        /// live codecs exists to do.
        freeze: Option<Arc<Buffer>>,
        /// The targets decoded into while waiting, by frames that predict from nothing or only
        /// from such targets. A frame predicting only from these decodes; a target destroyed
        /// since no longer upgrades, and one a later frame was dropped into is taken out.
        decoded: Vec<Weak<Identity>>,
    },
}

/// What a frame predicts from, as far as the gate is concerned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Prediction {
    /// A key frame: predicts from nothing, and re-seeds every reference.
    Reseeds,
    /// Predicts from nothing, and re-seeds only what it refreshes: a VP9 intra-only frame.
    Nothing,
    /// Predicts from the targets these handles name: a VP9 inter frame's three references.
    From([u32; 3]),
    /// Predicts from references the gate cannot name.
    Unknown,
}

impl Gate {
    /// Whether a frame decodes, updating the gate.
    ///
    /// `target` is the frame's own target, and `refs` its references resolved to the targets
    /// they name -- `None` for a handle that names none -- for a [`Prediction::From`].
    fn admits(
        &mut self,
        prediction: Prediction,
        target: &Arc<Identity>,
        refs: [Option<&Arc<Identity>>; 3],
        codec: VideoCodecHandle,
    ) -> bool {
        let Gate::AwaitingKey { dropped, decoded, .. } = self else {
            return true;
        };
        // A target counts only while it holds what was decoded into it: one a frame was later
        // dropped into holds the frozen picture instead.
        let was_decoded = |r: Option<&Arc<Identity>>| {
            r.is_some_and(|r| decoded.iter().any(|d| d.as_ptr() == Arc::as_ptr(r)))
        };
        let admitted = match prediction {
            Prediction::Reseeds => {
                if *dropped > 0 {
                    eprintln!(
                        "[virglrs] video codec {codec}: re-seeded by a key frame after dropping \
                         {dropped} inter frames"
                    );
                }
                *self = Gate::Seeded;
                return true;
            }
            Prediction::Nothing => true,
            Prediction::From(_) => refs.into_iter().all(was_decoded),
            Prediction::Unknown => false,
        };
        decoded.retain(|d| d.strong_count() > 0 && d.as_ptr() != Arc::as_ptr(target));
        if admitted {
            decoded.push(Arc::downgrade(target));
            return true;
        }
        if *dropped == 0 {
            eprintln!(
                "[virglrs] video codec {codec}: no reference pictures yet; dropping inter frames \
                 until the stream's next key frame"
            );
        }
        *dropped += 1;
        false
    }
}

/// What the descriptors so far said about the open frame.
///
/// One variant per codec because the codecs disagree about where each answer comes from -- VP9
/// reads its extent and key-ness out of the descriptor, H.264 reads key-ness out of the
/// bitstream and takes its extent from the codec -- and the three answers the rest of the frame
/// needs are asked for by name rather than each caller knowing which codec it has.
#[derive(Clone)]
enum Shape {
    /// Boxed: the descriptor is read whole, for a backend that hands every field to the driver.
    Vp9(Box<vp9::Frame>),
    /// H.264: what the backend decodes the frame from (`backend::H264Input`) -- the parameter
    /// sets the last descriptor was written into for a session, the descriptor read whole for
    /// VA-API -- and whether an IDR slice has turned up in the access unit so far.
    ///
    /// The sets are kept rather than the descriptor they came from because they *are* the
    /// session's configuration -- keeping the descriptor would leave two places holding one
    /// fact, and the one the session was built from would be the derived copy. What the sets
    /// cannot say -- field coding, slice groups -- is refused by the backend that needs them, not
    /// by one that is handed the descriptor's fields.
    H264 { input: backend::H264Input, key: bool, width: u32, height: u32 },
    /// HEVC: what the backend decodes the frame from (`backend::HevcInput`) -- the three
    /// parameter sets for a session, the descriptor read whole for VA-API. Key-ness comes from
    /// the descriptor rather than from the bitstream: `IDRPicFlag` and `RAPPicFlag` are on the
    /// wire, and H.264 has no equivalent.
    Hevc { input: backend::HevcInput, key: bool, width: u32, height: u32 },
    /// AV1: the frame's own descriptor, because the serializer writes the whole bitstream out of
    /// it, and the `av1C` box the session is configured by.
    ///
    /// Boxed: the descriptor is a kilobyte, and every open frame would otherwise carry that much
    /// whatever its codec.
    Av1 {
        desc: Box<av1::FrameDesc>,
        #[cfg_attr(va, expect(dead_code, reason = "VA-API decodes AV1 in software, sessionless"))]
        config: Vec<u8>,
        key: bool,
        width: u32,
        height: u32,
    },
}

impl Shape {
    /// Whether this frame re-seeds the reference pictures.
    fn key(&self) -> bool {
        match self {
            Shape::Vp9(frame) => frame.key(),
            Shape::H264 { key, .. } | Shape::Hevc { key, .. } | Shape::Av1 { key, .. } => *key,
        }
    }

    /// What this frame predicts from, for the gate that drops frames until there is something
    /// to predict from. VP9 says per frame, in the descriptor; the other codecs are gated on
    /// key-ness alone.
    fn prediction(&self) -> Prediction {
        match self {
            _ if self.key() => Prediction::Reseeds,
            Shape::Vp9(frame) if frame.pic_fields.intra_only() != 0 => Prediction::Nothing,
            Shape::Vp9(frame) => {
                let p = frame.pic_fields;
                let slot = |i: u32| frame.refs[i as usize];
                Prediction::From([
                    slot(p.last_ref_frame()),
                    slot(p.golden_ref_frame()),
                    slot(p.alt_ref_frame()),
                ])
            }
            Shape::H264 { .. } | Shape::Hevc { .. } | Shape::Av1 { .. } => Prediction::Unknown,
        }
    }

    /// Whether this host is known to hand back this frame's picture wrong.
    ///
    /// An AV1 super-resolution frame: VideoToolbox reconstructs it correctly -- frames that
    /// predict from it come back bit-exact -- but the picture it returns is a coded-width buffer
    /// holding roughly the rightmost coded-width columns of the upscaled image. Keyed on the
    /// stream's own flag rather than on the width that comes back, so a host whose bug changes
    /// shape is still caught.
    fn misreturned(&self) -> bool {
        matches!(self, Shape::Av1 { desc, .. } if desc.superres.is_some())
    }

    /// The extent the decoded picture is expected to come back at.
    #[cfg_attr(
        all(va, not(test)),
        expect(dead_code, reason = "VA-API reads the extent from the VP9 frame")
    )]
    fn extent(&self) -> (u32, u32) {
        match self {
            Shape::Vp9(frame) => (frame.width, frame.height),
            Shape::H264 { width, height, .. }
            | Shape::Hevc { width, height, .. }
            | Shape::Av1 { width, height, .. } => (*width, *height),
        }
    }

    /// Re-frame the accumulated access unit into what the host decoder takes.
    ///
    /// VP9 is handed over as it arrives. H.264 and HEVC arrive Annex-B -- mesa's frontend
    /// prepends a start code per slice -- and the backend says what becomes of that framing
    /// (`reframe`): VideoToolbox takes only length-prefixed NALs, VA-API takes the slices as
    /// sent. `None` is an access unit that is not Annex-B at all.
    fn access_unit(&self, bitstream: Vec<u8>) -> Option<Vec<u8>> {
        match self {
            Shape::Vp9(_) => Some(bitstream),
            Shape::H264 { .. } | Shape::Hevc { .. } => backend::reframe(bitstream),
            // AV1 never arrives here: what the guest sends is tile data, and the temporal unit
            // around it is synthesized rather than re-framed.
            Shape::Av1 { .. } => unreachable!("an AV1 unit is built by the serializer"),
        }
    }
}

/// A frame between its BEGIN_FRAME and its END_FRAME.
///
/// The target lives here rather than being looked up again at each command: BEGIN_FRAME, every
/// DECODE_BITSTREAM and END_FRAME all name it, and three lookups of one handle are three chances
/// to disagree. END_FRAME's handle is checked against this one instead.
enum Frame {
    /// No frame is open. DECODE_BITSTREAM and END_FRAME here are the guest out of sequence.
    Idle,
    Open {
        handle: VideoBufferHandle,
        target: Arc<Buffer>,
        /// The bitstream so far. The guest may split one picture across several calls, so a
        /// DECODE_BITSTREAM only accumulates; the decode itself is END_FRAME, mirroring
        /// `vaEndPicture`.
        bitstream: Bitstream,
        /// What the descriptors so far said about the frame. `None` until a DECODE_BITSTREAM
        /// produces one: an END_FRAME that arrives without one is the frame a snapshot cut in
        /// half, whose slices reached the codec that was saved -- or, for H.264, a frame whose
        /// slice headers never arrived to say which parameter set they reference.
        shape: Option<Shape>,
    },
}

impl Frame {
    /// The open frame's accumulator and shape, if it is open on that target.
    ///
    /// The target is checked here rather than at each caller: BEGIN_FRAME, every
    /// DECODE_BITSTREAM and END_FRAME all name it, and three checks of one handle are three
    /// chances to disagree.
    fn open_on(
        &mut self,
        target: VideoBufferHandle,
    ) -> Result<(&mut Bitstream, &mut Option<Shape>), Refusal> {
        let Frame::Open { handle, bitstream, shape, .. } = self else {
            return Err(Refusal::OutOfSequence("decode with no frame open"));
        };
        if *handle != target {
            return Err(Refusal::OutOfSequence("decode into a target the frame was not begun on"));
        }
        Ok((bitstream, shape))
    }
}

/// What DECODE_BITSTREAM needs of the renderer around it.
pub struct Env<'a> {
    pub gl: &'a Gl,
    /// See [`gpu_importer`].
    pub importer: Option<&'a Importer>,
    /// Where a picture that goes out now -- a held AV1 frame -- is counted until it is settled.
    pub unsettled: &'a pending::Unsettled,
    /// Where the accumulated bitstream is charged.
    pub budget: &'a Classic,
}

/// A frame's bitstream so far, and what holding it costs the ledger.
///
/// Nothing on the wire bounds it: a guest may send any number of DECODE_BITSTREAMs before the
/// END_FRAME that consumes them, each as long as the buffer it names. So the bytes are counted
/// for as long as they are held, and a length the host cannot allocate refuses the call instead
/// of aborting the worker -- the C has no accumulator to compare with, since VA-API takes each
/// buffer as it comes.
#[derive(Default)]
struct Bitstream {
    bytes: Vec<u8>,
    /// Sized to the buffer's capacity, and replaced when that grows. `None` until the first byte.
    charge: Option<Charge>,
}

impl Bitstream {
    fn append(&mut self, more: &[u8], budget: &Classic) -> Result<(), Refusal> {
        self.bytes.try_reserve(more.len()).map_err(|_| Refusal::OutOfHostMemory)?;
        self.bytes.extend_from_slice(more);
        let held = self.bytes.capacity() as u64;
        if self.charge.as_ref().is_none_or(|c| c.size() != held) {
            self.charge = Some(budget.charge("video bitstream", held));
        }
        Ok(())
    }

    /// The bytes, for the decode. The charge goes with the rest of the frame.
    fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

impl std::ops::Deref for Bitstream {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

/// What the AV1 serializer needs kept between frames.
///
/// Only AV1 has one: the other codecs hand the guest's own bitstream over and keep nothing but a
/// session.
struct Av1 {
    obu: av1::ObuState<Owed>,
    route: Route,
}

impl Av1 {
    /// An AV1 codec on a host with or without AV1 silicon.
    fn new(hardware: bool) -> Av1 {
        let route = if hardware { Route::Hardware(History::default()) } else { Route::Software };
        Av1 { obu: av1::ObuState::new(), route }
    }
}

/// Which decoder an AV1 codec's units go to.
///
/// Every unit goes through [`Route::engine`], in submission order, so the history and the choice
/// are decided in one place. Neither way out of the hardware is recoverable: a host with no AV1
/// silicon never gains any, and a stream that used super-resolution once will use it again.
enum Route {
    /// No AV1 silicon: dav1d decodes the whole stream, from the codec's first unit.
    Software,
    /// The host's decoder, with the units since the last shown key frame kept for a switch.
    Hardware(History),
    /// Switched to dav1d at a super-resolution frame.
    Switched,
}

/// How much history is kept before a switch is given up on. A stream that runs this long between
/// shown key frames is decoded on, with its super-resolution pictures withheld.
const HISTORY_BYTES: usize = 64 << 20;

/// The units since the last shown key frame.
///
/// A shown key frame refreshes every reference slot, so a decoder fed from it reaches the
/// reference state the hardware one did. A decoder started anywhere else -- mid-GOP, or on a gap
/// -- produces subtly wrong pictures while every header parses.
#[derive(Default)]
struct History {
    units: Vec<Vec<u8>>,
    bytes: usize,
    /// The cap was hit since the last shown key frame, so the history no longer reaches it.
    lost: bool,
    /// Nothing on the wire bounds a GOP, so the bytes are counted while held.
    charge: Option<Charge>,
}

impl History {
    fn record(&mut self, shape: &Shape, unit: &[u8], budget: &Classic) {
        if shape.key() {
            *self = History::default();
        }
        if self.lost {
            return;
        }
        if self.bytes + unit.len() > HISTORY_BYTES || self.units.try_reserve(1).is_err() {
            *self = History { lost: true, ..History::default() };
            return;
        }
        let mut kept = Vec::new();
        if kept.try_reserve_exact(unit.len()).is_err() {
            *self = History { lost: true, ..History::default() };
            return;
        }
        kept.extend_from_slice(unit);
        self.units.push(kept);
        self.bytes += unit.len();
        self.charge = Some(budget.charge("AV1 replay history", self.bytes as u64));
    }
}

impl Route {
    /// The engine for the next unit, which is `unit`.
    fn engine(
        &mut self,
        handle: VideoCodecHandle,
        shape: &Shape,
        unit: &[u8],
        budget: &Classic,
    ) -> Engine {
        let history = match self {
            Route::Software | Route::Switched => return Engine::Software { replay: None },
            Route::Hardware(history) => history,
        };
        history.record(shape, unit, budget);
        if !shape.misreturned() {
            return Engine::Host;
        }
        let Shape::Av1 { desc, .. } = shape else {
            unreachable!("only an AV1 frame is misreturned");
        };
        // The refusals leave the codec on the hardware, which withholds the picture rather than
        // showing it wrong.
        let refused = if desc.seq.bit_depth != 8 {
            Some(format!("the stream is {}-bit and the targets are 8-bit", desc.seq.bit_depth))
        } else if history.lost || history.units.is_empty() {
            Some("no history reaches back to a shown key frame".to_owned())
        } else {
            None
        };
        if let Some(why) = refused {
            eprintln!(
                "[virglrs] video codec {handle}: this host does not return AV1 super-resolution \
                 frames correctly, and dav1d cannot take the stream over ({why})"
            );
            return Engine::Host;
        }
        let Route::Hardware(History { mut units, .. }) = std::mem::replace(self, Route::Switched)
        else {
            unreachable!("the history was borrowed from the hardware route");
        };
        // The unit that switches is the last one recorded, and is decoded as itself.
        units.pop();
        eprintln!(
            "[virglrs] video codec {handle}: this host does not return AV1 super-resolution frames \
             correctly; decoding the stream in software from here, replaying {} unit(s)",
            units.len(),
        );
        Engine::Software { replay: Some(units) }
    }
}

/// What a held AV1 frame still owes the guest, kept by the model alongside the frame itself.
///
/// The model decides what is held and when its picture goes out, so it is the model that carries
/// this: a record kept beside it here would be a second container for one fact, and every path
/// that drops a hold would become a place to remember to clear it.
struct Owed {
    /// The shape the held frame was built from. Needed whenever the unit is emitted, whether or
    /// not its picture is collected, because it names the session the bytes are decoded by.
    shape: Shape,
    /// Where the picture goes.
    ///
    /// A share, because by the time the frame goes out the guest is several frames on and may
    /// have destroyed the buffer. `None` once the picture has gone out: a shown frame held only
    /// for its reference slot decodes to a picture nothing collects.
    target: Option<Arc<Buffer>>,
}

impl av1::Carried for Owed {
    fn picture_delivered(&mut self) {
        self.target = None;
    }
}

/// One decoder the guest created.
/// Which codec this is, and everything true of that codec alone.
///
/// One field rather than a profile beside an `Option` per codec: the AV1 serializer's state
/// exists for an AV1 codec and cannot exist for any other, which a pair of fields can only be
/// trusted to keep in step. The resolved codec profile lives here too, so the wire profile is
/// mapped once, where the codec is created, rather than re-derived and unwrapped every frame.
enum Kind {
    Vp9,
    H264(h264::H264Profile),
    /// HEVC carries the one piece of decoder state this renderer can change without the guest
    /// asking: whether a reference picture set had to be invented for it. See
    /// [`h265::RefPicSets`].
    Hevc {
        profile: h265::HevcProfile,
        ref_pic_sets: h265::RefPicSets,
    },
    /// Boxed: the serializer's saved reference state is two and a half kilobytes, and every
    /// other codec would carry it around as dead weight in the enum.
    Av1(Box<Av1>),
}

impl Kind {
    /// Which codec the host was asked for, for a message about the host.
    fn name(&self) -> &'static str {
        match self {
            Kind::Vp9 => "VP9",
            Kind::H264(_) => "H.264",
            Kind::Hevc { .. } => "HEVC",
            Kind::Av1(_) => "AV1",
        }
    }
}

pub struct Codec {
    /// The create that made this codec, kept so a rebuild can make it again.
    ///
    /// It lives on the record rather than in a map beside it: the codec's lifetime *is* the
    /// retention's, so a destroy prunes the journal by dropping this and there is no second
    /// container to fall out of step. Missing it is what a restored context sees as a decode
    /// target that does not exist.
    retained: Retained,
    kind: Kind,
    /// The extent the codec was created for, which is the fallback for a descriptor that
    /// declares none.
    width: u32,
    height: u32,
    gate: Gate,
    /// Frames that reached END_FRAME with nothing behind them, counted because one is a
    /// snapshot's half-frame and many is a stream decoding nothing at all.
    nothing_to_decode: u32,
    frame: Frame,
    /// The thread the frames are decoded on, which owns whatever the host decoder keeps between
    /// them (see [`Backend`]).
    decoder: Decoder,
}

/// What becomes of the picture a submitted unit decodes to.
///
/// Decided once, from the frame's shape and its target, by [`Delivery::of`], and handed to the
/// decoder whole. The decode itself never varies with it -- only what happens to the picture after.
#[derive(Clone, Copy)]
enum Delivery<'a> {
    /// Copied into the guest's target.
    To(&'a Arc<Buffer>),
    /// Decoded, and the picture withheld from the target it was meant for, because this host is
    /// known to return it wrong (see [`Shape::misreturned`]).
    ///
    /// The decode still happens: the host's reconstruction is right and later frames predict
    /// from it. The target is still named because the session is keyed on its layout -- keying a
    /// withheld frame on anything else would rebuild the session at the next delivered frame and
    /// take every reference picture with it.
    Withheld(&'a Arc<Buffer>),
    /// Decoded for its reference value alone: an AV1 frame re-emitted to claim its reference
    /// slot, whose picture went out a submission earlier into a target the guest may since have
    /// recycled.
    Nowhere,
}

impl<'a> Delivery<'a> {
    /// Only the host's decoder returns a picture wrongly: dav1d's is the frame.
    fn of(shape: &Shape, target: Option<&'a Arc<Buffer>>, engine: &Engine) -> Delivery<'a> {
        match target {
            None => Delivery::Nowhere,
            Some(buffer) if shape.misreturned() && matches!(engine, Engine::Host) => {
                Delivery::Withheld(buffer)
            }
            Some(buffer) => Delivery::To(buffer),
        }
    }

    /// The target whose layout the session is keyed on, delivered into or not.
    fn target(self) -> Option<&'a Arc<Buffer>> {
        match self {
            Delivery::To(buffer) | Delivery::Withheld(buffer) => Some(buffer),
            Delivery::Nowhere => None,
        }
    }
}

/// The step that reaches the host decoder: decode one unit, and do with its picture what the
/// delivery says.
///
/// A trait so that what drives it -- which units go out, in what order, and where each picture
/// goes -- can be exercised without a decoder. AV1 needs silicon most hosts do not have, and the
/// serializer's hold is exactly the kind of ordering a test has to pin rather than trust.
trait Submit {
    fn decode(
        &mut self,
        handle: VideoCodecHandle,
        shape: &Shape,
        unit: &[u8],
        delivery: Delivery<'_>,
        engine: Engine,
    ) -> Result<(), Refusal>;

    /// Decode one unit on `engine` and put the picture it produced where it belongs.
    ///
    /// `target` is `None` for a unit decoded for its reference value alone.
    fn submit(
        &mut self,
        handle: VideoCodecHandle,
        shape: &Shape,
        unit: &[u8],
        target: Option<&Arc<Buffer>>,
        engine: Engine,
    ) -> Result<(), Refusal> {
        let delivery = Delivery::of(shape, target, &engine);
        self.decode(handle, shape, unit, delivery, engine)
    }
}

/// Which decoder a unit goes to.
///
/// Chosen on the render thread, by [`Route`], because what the target is told depends on it: a
/// picture the host's decoder returns wrongly is withheld, and the same frame from dav1d is
/// delivered.
#[derive(Debug, PartialEq)]
enum Engine {
    Host,
    /// dav1d. `replay` is `Some` on the unit that switches a codec to it mid-stream, carrying the
    /// units it has to be brought up to date with.
    Software {
        replay: Option<Vec<Vec<u8>>>,
    },
}

/// The half of a decode that differs by host decoder: what one unit carries to the decode
/// thread, and what that thread keeps between units to turn it into a picture.
///
/// Everything else -- the frame, the gate, the queue, the delivery into the guest's targets -- is
/// the protocol's and is shared. One backend is compiled per build, so this is a contract the
/// build is checked against rather than a choice made at run time.
trait Backend: Default {
    /// One submission, built on the render thread and decoded on the codec's own thread.
    type Unit: Send + 'static;

    /// The unit for one submission. `pixels` is the layout the target wants, or `None` for a
    /// unit with no target.
    fn unit(
        lookup: &Lookup<'_>,
        shape: &Shape,
        bytes: &[u8],
        delivery: Delivery<'_>,
        pixels: Option<PixelFormat>,
    ) -> Self::Unit;

    /// Decode one unit, on the decode thread. `None` is a frame with no picture to deliver:
    /// refused, failed, or decoded only for what later frames predict from. Whichever it was has
    /// been said by the time this returns.
    fn decode(
        &mut self,
        handle: VideoCodecHandle,
        unit: &Self::Unit,
        phases: &mut pending::Phases,
    ) -> Option<decode::Picture>;
}

/// A decoded picture, from the host's decoder or from dav1d.
pub enum Picture {
    Host(decode::Picture),
    Software(software::Picture),
}

impl Picture {
    /// Map the picture's planes for reading. `None` if the host's decoder refuses the lock.
    pub fn lock(&self) -> Option<Locked<'_>> {
        match self {
            Picture::Host(picture) => picture.lock().map(Locked::Host),
            Picture::Software(picture) => Some(Locked::Software(picture)),
        }
    }

    /// Plane `index` as an image the GPU can copy from, for a host picture that has one.
    #[cfg(va)]
    pub fn image(&self, index: usize) -> Option<decode::ImagedPlane<'_>> {
        match self {
            Picture::Host(picture) => picture.image(index),
            Picture::Software(_) => None,
        }
    }
}

/// A picture whose planes are readable for as long as this value lives.
pub enum Locked<'a> {
    Host(decode::Locked<'a>),
    Software(&'a software::Picture),
}

impl Locked<'_> {
    pub fn plane_count(&self) -> usize {
        match self {
            Locked::Host(locked) => locked.plane_count(),
            Locked::Software(picture) => picture.plane_count(),
        }
    }

    /// One plane, or `None` past the end.
    pub fn plane(&self, index: usize) -> Option<decode::Plane<'_>> {
        match self {
            Locked::Host(locked) => locked.plane(index),
            Locked::Software(picture) => picture.plane(index),
        }
    }
}

/// What an H.264 frame's backend input is built from: the descriptor, raw and read, and the
/// frame's slices so far.
struct H264Source<'a> {
    #[cfg_attr(not(va), expect(dead_code, reason = "only VA-API reads the descriptor whole"))]
    descriptor: &'a [u8],
    desc: h264::PictureDesc,
    #[cfg_attr(va, expect(dead_code, reason = "VA-API reads the slices when it decodes"))]
    accumulated: &'a [u8],
    #[cfg_attr(va, expect(dead_code, reason = "VA-API is handed the descriptor's fields"))]
    extent: (u32, u32),
    #[cfg_attr(va, expect(dead_code, reason = "VA-API is handed the descriptor's fields"))]
    profile: h264::H264Profile,
}

/// What an HEVC frame's backend input is built from: the descriptor, raw and read, and the
/// frame's slices so far.
struct HevcSource<'a> {
    #[cfg_attr(not(va), expect(dead_code, reason = "only VA-API reads the descriptor whole"))]
    descriptor: &'a [u8],
    desc: h265::PictureDesc,
    #[cfg_attr(va, expect(dead_code, reason = "VA-API reads the slices when it decodes"))]
    accumulated: &'a [u8],
    /// See [`h265::RefPicSets`].
    #[cfg_attr(va, expect(dead_code, reason = "VA-API is handed the resolved sets"))]
    ref_pic_sets: &'a mut h265::RefPicSets,
    #[cfg_attr(va, expect(dead_code, reason = "VA-API is handed the descriptor's extent"))]
    extent: (u32, u32),
    #[cfg_attr(va, expect(dead_code, reason = "VA-API serves the one profile advertised"))]
    profile: h265::HevcProfile,
}

/// What building a unit may look up on the render thread.
struct Lookup<'a> {
    /// Which codec the host was asked for, for a message about the host.
    #[cfg_attr(va, expect(dead_code, reason = "only the session backend names the codec"))]
    name: &'static str,
    /// The context's targets, which a backend that is handed the reference list resolves the
    /// descriptor's handles against -- here, on the render thread, where the one table of them
    /// is.
    #[cfg_attr(not(va), expect(dead_code, reason = "only VA-API is handed the reference list"))]
    buffers: &'a Buffers,
    /// See [`gpu_importer`].
    #[cfg_attr(not(va), expect(dead_code, reason = "only VA-API pictures are imported"))]
    importer: Option<&'a Importer>,
}

/// How a decoded picture can reach a target's planes on the GPU, or `None` where it cannot and
/// is copied through memory instead.
///
/// The decode thread images its surfaces through the importer, and delivery copies each plane
/// with `glCopyImageSubData` from a texture over the image. So all three have to be there: dma-buf
/// import on the display, EGL images as texture storage, and the copy.
pub fn gpu_importer(winsys: &Winsys, features: &Features) -> Option<Importer> {
    (features.has(Feature::copy_image) && features.has(Feature::egl_image))
        .then(|| winsys.importer())
        .flatten()
}

/// How many decodes a codec may have queued ahead of the render thread.
///
/// Enough that a burst -- AV1's held frame going out beside the next one, a player that submits a
/// few frames ahead -- never makes END_FRAME wait, and few enough that the decoder's pool is not
/// drained by pictures nothing has read yet. A full queue blocks the render thread, which is
/// exactly what every decode did before there was a queue: the worst case is the old one.
const QUEUE_DEPTH: usize = 4;

/// A codec's decode thread and the queue into it.
///
/// The thread owns the backend's decoder state -- a VideoToolbox session, or a VA-API context
/// and its surfaces -- and is its only user, so the reference pictures inside it are never
/// contended and every
/// frame reaches it in the order the guest submitted them -- which is what the reference
/// pictures need. What stays on the render thread is everything that evolves in submit order and
/// that the guest's own commands read: parsing, the frame-drop gate, the AV1 serializer.
#[derive(Default)]
struct Decoder {
    /// Started on the first decode. A codec the guest creates and never decodes with -- gst-va
    /// makes one per profile at registration -- costs no thread.
    worker: Option<Worker>,
    /// The newest job sent. The queue is first in, first out, so this having landed means every
    /// job before it has too: it is the only one a fence needs to wait on.
    newest: Option<Arc<pending::Landing>>,
}

struct Worker {
    jobs: std::sync::mpsc::SyncSender<Job>,
    thread: std::thread::JoinHandle<()>,
}

impl Decoder {
    /// Start the decode thread, if this is the first decode.
    ///
    /// Before anything is told a picture is coming: a target waiting on a decode that was never
    /// sent would be waited for, and never land.
    fn start(
        &mut self,
        unsettled: &pending::Unsettled,
        threads: &Threads,
        observer: Option<&Arc<dyn DecodeObserver>>,
    ) -> std::io::Result<()> {
        if self.worker.is_some() {
            return Ok(());
        }
        let (jobs, queue) = std::sync::mpsc::sync_channel(QUEUE_DEPTH);
        let times = unsettled.clone();
        let observer = observer.cloned();
        let thread = threads.start("virglrs-decode".into(), move || {
            decode_thread::<backend::Host>(queue, &times, observer.as_deref())
        })?;
        self.worker = Some(Worker { jobs, thread });
        Ok(())
    }

    /// Blocks while the codec's queue is full, which [`pending::enqueue`] counts.
    fn send(&mut self, job: Job, unsettled: &pending::Unsettled) {
        let worker = self.worker.as_ref().expect("a decode is sent to a thread already started");
        self.newest = Some(Arc::clone(&job.landing));
        pending::enqueue(&worker.jobs, job, unsettled);
    }

    /// The newest decode, if it has not landed yet.
    fn in_flight(&self) -> Option<Arc<pending::Landing>> {
        self.newest.as_ref().filter(|landing| !landing.is_landed()).cloned()
    }
}

impl Drop for Decoder {
    /// Every queued decode runs to the end before the codec goes, so no thread outlives what it
    /// writes into, and a picture the guest already asked for still lands. This blocks the render
    /// thread for as long as the queue takes, which is at most what those decodes would have cost
    /// it synchronously.
    fn drop(&mut self) {
        if let Some(Worker { jobs, thread }) = self.worker.take() {
            drop(jobs);
            thread.join().expect("a decode thread never panics: panics abort");
        }
    }
}

/// One unit for the decode thread. Generic over the unit only so a test can drive the thread
/// with a backend of its own.
struct Job<U = <backend::Host as Backend>::Unit> {
    codec: VideoCodecHandle,
    /// What the decoder is handed.
    unit: Work<U>,
    write: Write,
    landing: Arc<pending::Landing>,
    /// When the render thread sent it, for the time it spent queued.
    sent: std::time::Instant,
}

/// Which decoder a unit is for, and what it is handed.
enum Work<U> {
    /// The host's decoder, in the backend's own terms.
    Host(U),
    /// dav1d. See [`Engine::Software`].
    Software(SoftwareUnit),
}

/// An AV1 temporal unit for dav1d.
struct SoftwareUnit {
    bytes: Vec<u8>,
    /// The units since the last shown key frame, which bring a decoder started mid-stream up to
    /// the reference state the hardware one reached. `Some` only on the unit that switches.
    replay: Option<Vec<Vec<u8>>>,
    /// The layout the target wants, or `None` for a unit with no target.
    pixels: Option<PixelFormat>,
}

/// What a codec's decode thread keeps for dav1d.
#[derive(Default)]
enum Software {
    /// No unit has asked for it.
    #[default]
    Idle,
    Running(software::Decoder),
    /// It could not be started. A stream that needs it decodes nothing from here: starting it
    /// later, mid-stream, would decode subtly wrong pictures while every header parses.
    Failed,
}

impl Software {
    fn decode(&mut self, handle: VideoCodecHandle, unit: &SoftwareUnit) -> Option<Picture> {
        if matches!(self, Software::Idle) || unit.replay.is_some() {
            *self = Software::start(handle, unit.replay.as_deref().unwrap_or_default());
        }
        let Software::Running(decoder) = self else {
            return None;
        };
        let decoded = match decoder.decode(&unit.bytes) {
            Ok(Some(decoded)) => decoded,
            // A unit with no picture to show for it: decoded for later frames to predict from.
            Ok(None) => return None,
            Err(why) => {
                eprintln!("[virglrs] video codec {handle}: dav1d decoded no picture ({why})");
                return None;
            }
        };
        let pixels = unit.pixels?;
        match software::Picture::new(&decoded, pixels) {
            Ok(picture) => Some(Picture::Software(picture)),
            Err(why) => {
                eprintln!(
                    "[virglrs] video codec {handle}: dav1d decoded {why}, which no decode target \
                     takes; the target keeps what it held"
                );
                None
            }
        }
    }

    /// Open dav1d and feed it `replay`, whose pictures were delivered already.
    fn start(handle: VideoCodecHandle, replay: &[Vec<u8>]) -> Software {
        let mut decoder = match software::Decoder::open() {
            Ok(decoder) => decoder,
            Err(why) => {
                eprintln!("[virglrs] video codec {handle}: dav1d would not open ({why})");
                return Software::Failed;
            }
        };
        for (index, unit) in replay.iter().enumerate() {
            if let Err(why) = decoder.decode(unit) {
                eprintln!(
                    "[virglrs] video codec {handle}: dav1d could not replay unit {index} of {} \
                     ({why}); the stream decodes nothing from here",
                    replay.len(),
                );
                return Software::Failed;
            }
        }
        Software::Running(decoder)
    }
}

/// What the decode thread does with the picture.
enum Write {
    /// Nothing: no target, or one whose picture is withheld.
    Nothing,
    /// Hand it back, for per-plane targets to upload as each plane's texture settles. Uploads
    /// need a GL context, which this thread does not have.
    Keep,
    /// Write each plane into the surface of that plane's own resource: a per-plane target whose
    /// every plane is a surface, which needs no GL either. Done here, before the picture lands,
    /// because a fence waits for the landing and the surfaces have readers no GL barrier
    /// reaches (another driver importing them); an upload left to the render thread would make
    /// END_FRAME wait for it instead.
    #[cfg(target_os = "macos")]
    PlaneSurfaces { planes: Vec<PlaneWrite>, layout: TargetFormat },
    /// Write it into a composite target's surface planes, which needs no GL at all.
    Planes {
        surface: Arc<dyn Held>,
        /// Each plane's tight extent, read on the render thread where the target's planes are.
        geometry: Vec<Option<resource::PlaneGeometry>>,
        layout: TargetFormat,
    },
}

fn decode_thread<B: Backend>(
    queue: std::sync::mpsc::Receiver<Job<B::Unit>>,
    times: &pending::Unsettled,
    observer: Option<&dyn DecodeObserver>,
) {
    let mut host = B::default();
    let mut software = Software::default();
    for job in queue {
        let mut phases = pending::Phases { queued: job.sent.elapsed(), ..Default::default() };
        let outcome = decode_one(&mut host, &mut software, &job, &mut phases);
        job.landing.land(outcome);
        times.record_decode(phases);
        if let Some(observer) = observer {
            observer.decoded();
        }
    }
}

/// Stores how long its scope took on drop, so every return out of a timed phase is timed.
struct Timed<'a>(std::time::Instant, &'a mut Option<std::time::Duration>);

impl Drop for Timed<'_> {
    fn drop(&mut self) {
        *self.1 = Some(self.0.elapsed());
    }
}

/// Decode one unit on the decode thread. Every failure is the frame's and not the stream's: it
/// is logged, the target keeps what it held, and the next frame decodes as usual.
fn decode_one<B: Backend>(
    host: &mut B,
    software: &mut Software,
    job: &Job<B::Unit>,
    phases: &mut pending::Phases,
) -> pending::Outcome {
    let handle = job.codec;
    let picture = match &job.unit {
        Work::Host(unit) => host.decode(handle, unit, phases).map(Picture::Host),
        Work::Software(unit) => {
            let _timed = Timed(std::time::Instant::now(), &mut phases.session);
            software.decode(handle, unit)
        }
    };
    let Some(picture) = picture else {
        return pending::Outcome::Nothing;
    };
    match &job.write {
        Write::Nothing => pending::Outcome::Nothing,
        Write::Keep => pending::Outcome::Picture(picture),
        #[cfg(target_os = "macos")]
        Write::PlaneSurfaces { planes, layout } => {
            let began = std::time::Instant::now();
            let _timed = Timed(began, &mut phases.write);
            let Some(locked) = picture.lock() else {
                eprintln!(
                    "[virglrs] video codec {handle}: the decoded picture could not be mapped"
                );
                return pending::Outcome::Nothing;
            };
            if write_plane_surfaces(planes, *layout, &locked) > 0 {
                pending::Outcome::Written
            } else {
                pending::Outcome::Nothing
            }
        }
        Write::Planes { surface, geometry, layout } => {
            let began = std::time::Instant::now();
            let _timed = Timed(began, &mut phases.write);
            let Some(locked) = picture.lock() else {
                eprintln!(
                    "[virglrs] video codec {handle}: the decoded picture could not be mapped"
                );
                return pending::Outcome::Nothing;
            };
            if write_planes(surface.surface(), geometry, *layout, &locked) > 0 {
                pending::Outcome::Written
            } else {
                pending::Outcome::Nothing
            }
        }
    }
}

/// Copy a decoded picture into the planes of a composite target's surface, returning how many
/// planes were written.
///
/// Nothing is uploaded and no GL context is touched: the guest samples these planes through views
/// of its own, so the surface is where the pixels belong and the only place they go.
///
/// Each plane's row length is the surface plane's own tight extent -- read back from the surface,
/// which is what was actually allocated, and not from the target's separately stated width and
/// height. Widening it to either pitch in sight, the decoder's or the kernel's, writes padding
/// into the picture and shears it.
fn write_planes(
    surface: &crate::surface::Surface,
    geometry: &[Option<resource::PlaneGeometry>],
    layout: TargetFormat,
    picture: &Locked<'_>,
) -> usize {
    let count = picture.plane_count().min(geometry.len());
    let mut written = 0;
    for (index, geometry) in geometry.iter().enumerate().take(count) {
        let Some(source) = picture.plane(layout.source_plane(index, count)) else {
            continue;
        };
        let Some(geometry) = geometry else {
            continue;
        };
        // Clamp to what the SOURCE holds, as the per-plane path does and for the same reason: the
        // plane is the aligned allocation while the decoded picture holds exactly its own rows,
        // so copying the plane's extent reads past the mapping.
        let rows = geometry.height.min(source.height);
        let row_bytes = geometry.row_bytes().min(source.pitch);
        if surface.write_plane(index as u32, source.bytes, source.pitch, rows, row_bytes) {
            written += 1;
        } else {
            // A refusal is the surface declining to lock -- the arithmetic here is clamped to both
            // sides and cannot be the cause -- and it shows as a target holding the previous frame.
            eprintln!(
                "[virglrs] video: plane {index} of a composite target would not take a picture; \
                 the frame keeps whatever was there"
            );
        }
    }
    written
}

/// One plane of a per-plane target whose storage is a surface: where its picture plane goes, and
/// the arithmetic [`pending`]'s GL upload clamps it by.
#[cfg(target_os = "macos")]
pub struct PlaneWrite {
    surface: Arc<dyn Held>,
    index: usize,
    block_bytes: u32,
    width: u32,
    height: u32,
}

/// Copy a decoded picture into the surfaces of a per-plane target, returning how many planes
/// were written. The clamps are the GL upload's: the target plane's extent, the source plane's
/// rows, and as many pixels as the decoder's pitch holds.
#[cfg(target_os = "macos")]
fn write_plane_surfaces(
    planes: &[PlaneWrite],
    layout: TargetFormat,
    picture: &Locked<'_>,
) -> usize {
    let count = picture.plane_count();
    let mut written = 0;
    for plane in planes {
        // A target with more planes than the picture is the guest's choice of layout: the planes
        // past the picture's are left alone, as the upload leaves them.
        if plane.index >= count {
            continue;
        }
        let Some(source) = picture.plane(layout.source_plane(plane.index, count)) else {
            continue;
        };
        let row_pixels = source.pitch as u32 / plane.block_bytes;
        let w = plane.width.min(row_pixels);
        let h = plane.height.min(source.height);
        let row_bytes = (w * plane.block_bytes) as usize;
        if plane.surface.surface().write_rows(source.bytes, source.pitch, h, row_bytes) {
            written += 1;
        } else {
            eprintln!(
                "[virglrs] video: plane {} of a decode target would not take a picture; the \
                 frame keeps whatever was there",
                plane.index
            );
        }
    }
    written
}

/// What a submission at END_FRAME needs from around the codec: the renderer's GL and its count of
/// unsettled pictures, and the context's targets.
#[derive(Clone, Copy)]
struct Around<'a> {
    gl: &'a Gl,
    unsettled: &'a pending::Unsettled,
    buffers: &'a Buffers,
    importer: Option<&'a Importer>,
    /// Where an AV1 codec's replay history is charged.
    budget: &'a Classic,
}

/// The host's decoder, as the render thread sees it: a codec's decode thread, and what a job
/// needs from this side before it can go.
struct HostDecoder<'a> {
    gl: &'a Gl,
    /// The context's targets, for a backend that resolves the descriptor's reference handles.
    buffers: &'a Buffers,
    importer: Option<&'a Importer>,
    decoder: &'a mut Decoder,
    /// Which codec the host was asked for, for a message about the host.
    codec: &'static str,
    unsettled: &'a pending::Unsettled,
    /// Where its decode thread comes from.
    threads: &'a Threads,
    /// Who that thread tells of its decodes.
    observer: Option<&'a Arc<dyn DecodeObserver>>,
}

impl Submit for HostDecoder<'_> {
    fn decode(
        &mut self,
        handle: VideoCodecHandle,
        shape: &Shape,
        unit: &[u8],
        delivery: Delivery<'_>,
        engine: Engine,
    ) -> Result<(), Refusal> {
        let unserved = || Refusal::Unsupported("no CoreVideo layout for that decode target");
        let destination = match delivery.target() {
            Some(buffer) => {
                let Layout::Served(layout) = buffer.format else {
                    return Err(unserved());
                };
                Some((layout, layout.pixels().ok_or_else(unserved)?))
            }
            None => None,
        };
        if let Err(why) = self.decoder.start(self.unsettled, self.threads, self.observer) {
            eprintln!("[virglrs] video codec {handle}: {why}");
            return Err(Refusal::HostRefusedFrame);
        }
        let landing = pending::Landing::new();
        // Only a delivered picture is waited for. A withheld one leaves its target as it was,
        // and a unit decoded for its reference value has no target at all.
        let (write, synchronous) = match (delivery, destination) {
            (Delivery::To(buffer), Some((layout, _))) => {
                let (write, synchronous) = self.expect(buffer, layout, &landing);
                (write, synchronous.then_some(buffer))
            }
            _ => (Write::Nothing, None),
        };
        let pixels = destination.map(|(_, pixels)| pixels);
        let work = match engine {
            Engine::Host => Work::Host(backend::Host::unit(
                &Lookup { name: self.codec, buffers: self.buffers, importer: self.importer },
                shape,
                unit,
                delivery,
                pixels,
            )),
            Engine::Software { replay } => {
                Work::Software(SoftwareUnit { bytes: unit.to_vec(), replay, pixels })
            }
        };
        self.decoder.send(
            Job { codec: handle, unit: work, write, landing, sent: std::time::Instant::now() },
            self.unsettled,
        );
        if let Some(buffer) = synchronous {
            buffer.settle(self.gl);
        }
        Ok(())
    }
}

impl HostDecoder<'_> {
    /// Mark the target's textures with the picture about to be decoded into them, and say what
    /// the decode thread is to do with it.
    ///
    /// The second half says the target is to be settled before END_FRAME returns, because its
    /// picture must not land asynchronously. Two kinds of target are read somewhere no barrier of
    /// ours stands:
    ///
    /// - a composite surface lent to a venus context, which reads it on a Vulkan queue (see
    ///   [`crate::surface::Surface::mark_lent`]);
    /// - a per-plane target only some of whose plane textures have a surface of their own, which
    ///   another driver can import, and whose picture reaches them by an upload on this thread --
    ///   a fence waits for the decode to land, not for that upload.
    ///
    /// A per-plane target whose planes are *all* surfaces -- every video buffer's planes are, on a
    /// host GL that takes R8 and RG8 surfaces -- is neither: the decode thread writes its picture
    /// into the surfaces before it lands ([`Write::PlaneSurfaces`]), so it stays asynchronous.
    ///
    /// The composite case is decided at END_FRAME, so a lend that happens later leaves the
    /// decode already queued to land on its own. Asynchronous decode widens that window from the
    /// END_FRAME itself to the decode's length; the lend is not ordered against END_FRAME on the
    /// control queue either way, and closing it is the venus side's (the design's phase 3).
    fn expect(
        &self,
        buffer: &Buffer,
        layout: TargetFormat,
        landing: &Arc<pending::Landing>,
    ) -> (Write, bool) {
        let pending = |recipe| pending::Pending::new(Arc::clone(landing), recipe, self.unsettled);
        match &buffer.destination {
            #[cfg(target_os = "macos")]
            Destination::PerPlane(planes)
                if planes.iter().all(|plane| plane.texture.minted().is_some()) =>
            {
                // Every plane a surface: the decode thread writes them and the picture lands
                // whole, so nothing is left for a read to settle and END_FRAME need not wait.
                let mut writes = Vec::with_capacity(planes.len());
                for (index, plane) in planes.iter().enumerate() {
                    let upload = pending::PlaneUpload {
                        index,
                        layout,
                        gl: plane.gl,
                        block_bytes: plane.block_bytes,
                        width: plane.width,
                        height: plane.height,
                    };
                    plane.texture.expect_decode(self.gl, pending(pending::Recipe::Plane(upload)));
                    writes.push(PlaneWrite {
                        surface: plane.texture.minted().expect("checked above").held(),
                        index,
                        block_bytes: plane.block_bytes,
                        width: plane.width,
                        height: plane.height,
                    });
                }
                (Write::PlaneSurfaces { planes: writes, layout }, buffer.settles_at_end_frame())
            }
            Destination::PerPlane(planes) => {
                for (index, plane) in planes.iter().enumerate() {
                    let upload = pending::PlaneUpload {
                        index,
                        layout,
                        gl: plane.gl,
                        block_bytes: plane.block_bytes,
                        width: plane.width,
                        height: plane.height,
                    };
                    plane.texture.expect_decode(self.gl, pending(pending::Recipe::Plane(upload)));
                }
                (Write::Keep, buffer.settles_at_end_frame())
            }
            Destination::Composite(texture) => {
                // A composite target without planes cannot be built -- `create_buffer` refuses it
                // -- so reaching this with none is a host bug and not a guest one.
                let planes = texture.planes.as_ref().expect("a composite decode target has planes");
                let geometry = (0..planes.count()).map(|index| planes.geometry(index)).collect();
                texture.expect_decode(self.gl, pending(pending::Recipe::Composite));
                let write = Write::Planes { surface: planes.held(), geometry, layout };
                (write, buffer.settles_at_end_frame())
            }
        }
    }
}

impl Av1 {
    /// Advance onto a frame's descriptor: submit the frame the serializer was holding, and
    /// return the shape of the frame the descriptor describes.
    ///
    /// Nothing the guest sends is a bitstream: VA-API hands over a parsed frame header and the
    /// tile data, and the whole temporal unit around it is written from the descriptor. The
    /// descriptor is also what settles the *previous* frame's reference slot -- which slot the
    /// guest chose is visible only in the next frame's `ref[]` -- so a held frame goes out here,
    /// whatever the frame after it turns out to be.
    fn advance(
        &mut self,
        host: &mut impl Submit,
        handle: VideoCodecHandle,
        descriptor: &[u8],
        fallback: (u32, u32),
        budget: &Classic,
    ) -> Result<Shape, Refusal> {
        let desc = match av1::FrameDesc::read(descriptor) {
            Ok(desc) => desc,
            Err(why) => {
                eprintln!("[virglrs] video codec {handle}: AV1 frame refused ({why})");
                return Err(Refusal::HostRefusedFrame);
            }
        };
        // A super-resolution frame is not refused here, and neither is anything else about its
        // descriptor: it still settles the held frame's slot, and it still has to be decoded
        // for the frames that predict from it. Only its picture is withheld -- see
        // `Shape::misreturned`, which travels with the frame into a hold as well.
        let config = match av1::SeqParams::read(descriptor).and_then(|seq| seq.av1c()) {
            Ok(config) => config,
            Err(why) => {
                eprintln!("[virglrs] video codec {handle}: no AV1 configuration record ({why})");
                return Err(Refusal::HostRefusedFrame);
            }
        };

        // The held frame first, under its own shape: decode order is preserved, and it is this
        // descriptor's reference map that makes its refresh exact. A host failure on it loses
        // that frame only: this descriptor's frame is a different one, and returning here would
        // leave it without a shape, so END_FRAME would drop it too.
        if let Some((unit, owed)) = self.obu.flush_held(&desc) {
            let engine = self.route.engine(handle, &owed.shape, &unit.bytes, budget);
            if let Err(why) =
                host.submit(handle, &owed.shape, &unit.bytes, owed.target.as_ref(), engine)
            {
                eprintln!(
                    "[virglrs] video codec {handle}: the held AV1 frame was not decoded ({why:?}); \
                     its target keeps what it held, and the next frame goes on"
                );
            }
        }

        let (fallback_width, fallback_height) = fallback;
        let width = if desc.frame_width == 0 { fallback_width } else { desc.frame_width.into() };
        let height =
            if desc.frame_height == 0 { fallback_height } else { desc.frame_height.into() };
        Ok(Shape::Av1 { key: desc.starts_dpb(), desc: Box::new(desc), config, width, height })
    }

    /// END_FRAME for AV1: build the frame's temporal unit, or hold it.
    fn end(
        &mut self,
        host: &mut impl Submit,
        handle: VideoCodecHandle,
        shape: &Shape,
        tiles: &[u8],
        buffer: Arc<Buffer>,
        budget: &Classic,
    ) -> Result<(), Refusal> {
        let Shape::Av1 { desc, .. } = shape else {
            unreachable!("an AV1 codec's frames carry an AV1 shape");
        };
        let owed = Owed { shape: shape.clone(), target: Some(Arc::clone(&buffer)) };
        match self.obu.build_temporal_unit(desc, tiles, owed) {
            // Nothing emitted: the serializer is holding this frame until the next descriptor
            // says which slot the guest stored it in. Its target is held with it.
            Ok(None) => Ok(()),
            Ok(Some(bytes)) => {
                let engine = self.route.engine(handle, shape, &bytes, budget);
                host.submit(handle, shape, &bytes, Some(&buffer), engine)
            }
            // A frame was built while one was still held: two temporal units would reach the
            // decoder as one sample and lose a picture, which is what the hold exists to
            // prevent. It cannot happen -- every descriptor flushes first -- but a broken model
            // must not become a lost picture.
            Err(av1::StillHolding) => {
                eprintln!("[virglrs] video codec {handle}: an AV1 frame is still held");
                Err(Refusal::HostRefusedFrame)
            }
        }
    }
}

impl Codec {
    /// The host's decoder for this codec's frames.
    fn host<'a>(&'a mut self, around: Around<'a>) -> HostDecoder<'a> {
        let Around { gl, unsettled, buffers, importer, budget } = around;
        let codec = self.kind.name();
        HostDecoder {
            gl,
            buffers,
            importer,
            decoder: &mut self.decoder,
            codec,
            unsettled,
            threads: budget.threads(),
            observer: budget.callbacks().decode_observer.as_ref(),
        }
    }

    /// DECODE_BITSTREAM for AV1. See [`Av1::advance`].
    fn decode_av1(
        &mut self,
        env: &Env<'_>,
        buffers: &Buffers,
        handle: VideoCodecHandle,
        target: VideoBufferHandle,
        descriptor: &[u8],
        bitstream: &[u8],
    ) -> Result<(), Refusal> {
        let Codec { kind: Kind::Av1(av1), decoder, frame, width, height, .. } = self else {
            unreachable!("only an AV1 codec decodes an AV1 frame");
        };
        let mut host = HostDecoder {
            gl: env.gl,
            buffers,
            importer: env.importer,
            decoder,
            codec: "AV1",
            unsettled: env.unsettled,
            threads: env.budget.threads(),
            observer: env.budget.callbacks().decode_observer.as_ref(),
        };
        let next = av1.advance(&mut host, handle, descriptor, (*width, *height), env.budget)?;
        let (accumulated, shape) = frame.open_on(target)?;
        accumulated.append(bitstream, env.budget)?;
        *shape = Some(next);
        Ok(())
    }

    /// END_FRAME for AV1. See [`Av1::end`].
    fn end_av1_frame(
        &mut self,
        around: Around<'_>,
        handle: VideoCodecHandle,
        shape: &Shape,
        tiles: &[u8],
        buffer: Arc<Buffer>,
    ) -> Result<(), Refusal> {
        let Codec { kind: Kind::Av1(av1), decoder, .. } = self else {
            unreachable!("only an AV1 codec ends an AV1 frame");
        };
        let Around { gl, unsettled, buffers, importer, budget } = around;
        let mut host = HostDecoder {
            gl,
            buffers,
            importer,
            decoder,
            codec: "AV1",
            unsettled,
            threads: budget.threads(),
            observer: budget.callbacks().decode_observer.as_ref(),
        };
        av1.end(&mut host, handle, shape, tiles, buffer, budget)
    }
}

/// Why a video command could not be served.
///
/// Distinct from the renderer's `Fault` so this module owes nothing to the command decoder; the
/// caller maps it. Every variant is a guest error: a host that cannot decode a frame it agreed
/// to reports [`Refusal::HostRefusedFrame`], which the caller logs rather than faults.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Refusal {
    /// A profile, entrypoint or format this build does not serve.
    Unsupported(&'static str),
    /// An extent of zero, or a codec handle already in use for something else.
    Malformed(&'static str),
    /// A codec or buffer handle this context never created.
    ///
    /// The C reports success for these and logs, because the protocol has no way to say "your
    /// codec is gone". It is refused here because reporting success for work not done is how a
    /// snapshot restore that lost every codec came to spend 905 decodes writing nothing while
    /// the guest showed green -- and the only witness was a log line nobody was reading.
    NoSuchObject(&'static str),
    /// DECODE_BITSTREAM or END_FRAME with no frame open, or END_FRAME naming a different target
    /// than the frame was begun on.
    OutOfSequence(&'static str),
    /// The host would not decode a frame it accepted the bytes of. Not the guest's fault, and
    /// not fatal to the context: the frame is lost and the stream continues.
    HostRefusedFrame,
    /// The host could not allocate what the guest sent for one frame.
    OutOfHostMemory,
}

impl core::fmt::Display for Refusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Refusal::Unsupported(what)
            | Refusal::Malformed(what)
            | Refusal::NoSuchObject(what)
            | Refusal::OutOfSequence(what) => f.write_str(what),
            Refusal::HostRefusedFrame => f.write_str("the host would not decode the frame"),
            Refusal::OutOfHostMemory => {
                f.write_str("the host could not allocate the frame's bitstream")
            }
        }
    }
}

/// How much of a picture descriptor is read: the longest prefix any served codec asks for.
///
/// One length for every codec rather than one per profile, because the read happens where the
/// guest's resource is -- before the codec is looked up -- and a length that has to be paired
/// with a profile is a pair. Every `read` below is total over a shorter blob, so a codec handed
/// the union's full extent takes only its own prefix out of it.
///
/// The prefixes are short because the hardware parses the real bitstream: what the descriptor is
/// consulted for is only what the *container* has to declare before the bytes can be handed over.
pub const DESCRIPTOR_BYTES: usize = {
    let mut most = vp9::DESCRIPTOR_BYTES;
    if h264::DESCRIPTOR_BYTES > most {
        most = h264::DESCRIPTOR_BYTES;
    }
    if h265::DESCRIPTOR_BYTES > most {
        most = h265::DESCRIPTOR_BYTES;
    }
    if av1::DESCRIPTOR_BYTES > most {
        most = av1::DESCRIPTOR_BYTES;
    }
    most
};

// A leg that forgets to widen the read gets a short descriptor and reads its own fields as
// zeros -- so the build fails instead.
const _: () = {
    assert!(DESCRIPTOR_BYTES >= vp9::DESCRIPTOR_BYTES);
    assert!(DESCRIPTOR_BYTES >= h264::DESCRIPTOR_BYTES);
    assert!(DESCRIPTOR_BYTES >= h265::DESCRIPTOR_BYTES);
    assert!(DESCRIPTOR_BYTES >= av1::DESCRIPTOR_BYTES);
};

/// How many planes a guest lays a format out in when it hands the whole picture over as one
/// resource: two for the interleaved-chroma layouts, three for the fully planar ones, and one
/// for everything that is not a planar YUV layout at all.
pub fn guest_planes(format: Format) -> u32 {
    match TargetFormat::from_wire(format.wire()) {
        Some(TargetFormat::Nv12 | TargetFormat::Nv21) => 2,
        Some(TargetFormat::Iyuv | TargetFormat::Yv12) => 3,
        None => 1,
    }
}

/// Whether this build can back a composite planar decode target -- one resource holding every
/// plane -- in `format` on this host.
///
/// NV12 and nothing else. The surface behind a composite target is a two-plane 4:2:0 IOSurface,
/// which is the layout NV12 already is: NV21 is the same two planes with the chroma pair
/// exchanged *within* the plane, which no CoreVideo output produces and no plane ordering
/// repairs, and I420 and YV12 are three planes, which this surface is not. Each of those stays
/// on the per-plane shape, where the guest allocates a resource per plane and the delivery path
/// reorders and converts as it must.
///
/// The host's own answer is the other half: without an IOSurface-to-image entry point nothing
/// can be minted, and a build that says yes here would refuse at create. So the two conditions
/// are asked as one question, and [`resource::mint_planes`] and the capset ask it here rather
/// than each keeping half.
///
/// The capset has to say so rather than leave it to a refusal at create, because **the sampler
/// bitmask is the guest's permission to take the shape**. By the time the host is asked, the
/// kernel has already handed the guest its handle, so a refusal never reaches it: it attaches
/// backing and builds plane views on a resource that does not exist, and its context is poisoned
/// for the rest of its life. A format advertised here that create then refuses is not a
/// degraded guest, it is a dead one.
pub fn composite_target_backable(features: &Features, format: Format) -> bool {
    features.adopts_iosurfaces()
        && matches!(TargetFormat::from_wire(format.wire()), Some(TargetFormat::Nv12))
}

/// The profiles this host advertises decode for, in the order the capset lists them.
///
/// Two conditions, and both are necessary. The host must have a decoder, and this build must
/// have the leg: a profile advertised without a decode path is a guest choosing hardware decode
/// and having its context poisoned by the first frame, which is strictly worse for it than never
/// having been offered the choice. So the list grows as the legs land, and the capset and the
/// handler read it from here rather than each keeping their own idea of what is served.
///
/// AV1 is always offered: a host without the silicon decodes it with dav1d. That is slower than
/// the guest's own dav1d by nothing but the copy into its target, and it keeps the stream on the
/// host, where an embedder can see that a guest is playing video.
pub fn advertised(support: Option<&decode::Support>) -> Vec<Profile> {
    let Some(support) = support else {
        return Vec::new();
    };
    // The order is the capset's, and it is the C's: VP9, then H.264 narrowest profile first,
    // then AV1, then HEVC.
    //
    // Only the H.264 profiles the serializer can write a parameter set for are offered. High
    // covers Baseline and Main streams too -- a decoder for High decodes both -- and offering
    // High10/422/444 would promise bit depths and chroma formats it refuses.
    [
        Profile::Vp9Profile0,
        Profile::H264ConstrainedBaseline,
        Profile::H264Baseline,
        Profile::H264Main,
        Profile::H264High,
        Profile::Av1Main,
        Profile::HevcMain,
    ]
    .into_iter()
    .filter(|profile| *profile == Profile::Av1Main || support.decodes(profile.codec()))
    .collect()
}

/// A codec handle this context never created, or has destroyed.
const NO_SUCH_CODEC: Refusal = Refusal::NoSuchObject("no such video codec");

/// A context's decode targets, by the guest's handle.
type Buffers = BTreeMap<VideoBufferHandle, Arc<Buffer>>;

/// What a codec was created to do. One handle space and so one table, whichever it is.
enum Role {
    Decodes(Box<Codec>),
    Encodes {
        /// As [`Codec`]'s.
        retained: Retained,
        codec: encoder::Codec,
    },
}

impl Role {
    fn retained(&self) -> &Retained {
        match self {
            Role::Decodes(codec) => &codec.retained,
            Role::Encodes { retained, .. } => retained,
        }
    }
}

/// The codecs and decode targets one context owns.
#[derive(Default)]
pub struct Video {
    codecs: BTreeMap<VideoCodecHandle, Role>,
    /// Shared because a codec mid-frame holds the target it is decoding into, and a frozen
    /// target outlives the guest's own reference to it.
    buffers: Buffers,
    /// Formats already named in an unserved-layout message.
    ///
    /// The message is about the format, not the buffer, so it is worth saying once however many
    /// targets the guest allocates. A seated desktop allocates hundreds it never decodes into --
    /// a GNOME session playing one hardware-decoded VP9 stream said it 2880 times across 580
    /// handles and 10 formats, none of which had anything to do with the stream that played.
    said: BTreeSet<u32>,
}

impl Video {
    /// CREATE_VIDEO_CODEC. Re-creating a live handle is a no-op, as it is in the C.
    ///
    /// `encodes` is whether an encoding codec may be made: whether the guest was offered one.
    pub fn create_codec(
        &mut self,
        at: Retained,
        codec: &VideoCodec,
        support: Option<&decode::Support>,
        encodes: bool,
    ) -> Result<(), Refusal> {
        let (handle, width, height) = (codec.handle, codec.width, codec.height);
        let MapEntry::Vacant(slot) = self.codecs.entry(handle) else {
            return Ok(());
        };
        let Some(profile) = Profile::from_wire(codec.profile) else {
            let profile = codec.profile;
            eprintln!("[virglrs] video codec {handle}: profile {profile} is not served");
            return Err(Refusal::Unsupported("a video profile this build does not serve"));
        };
        match Entrypoint::from_wire(codec.entrypoint) {
            Some(Entrypoint::Bitstream) => {}
            Some(Entrypoint::Encode) if encodes => {
                if width == 0 || height == 0 {
                    return Err(Refusal::Malformed("a video codec with no extent"));
                }
                let codec = encoder::Codec::new(profile, (width, height))
                    .ok_or(Refusal::Unsupported("H.264 is the only codec encoded"))?;
                slot.insert(Role::Encodes { retained: at, codec });
                return Ok(());
            }
            // A guest that was offered no encoder is asking for something it was never told of.
            _ => return Err(Refusal::Unsupported("video decode is the only entrypoint served")),
        }
        if width == 0 || height == 0 {
            return Err(Refusal::Malformed("a video codec with no extent"));
        }
        // The advertisement is what the guest chose this profile from, so a profile that is not
        // in it is a guest ignoring the capset rather than a host that changed its mind.
        if !advertised(support).contains(&profile) {
            eprintln!("[virglrs] video codec {handle}: {profile:?} is not advertised by this host");
            return Err(Refusal::Unsupported("that profile is not advertised"));
        }
        let kind = match profile {
            Profile::Vp9Profile0 => Kind::Vp9,
            Profile::Av1Main => {
                let hardware = support.is_some_and(|support| support.decodes(decode::Codec::Av1));
                if !hardware {
                    eprintln!(
                        "[virglrs] video codec {handle}: no AV1 silicon on this host; decoding \
                         in software"
                    );
                }
                Kind::Av1(Box::new(Av1::new(hardware)))
            }
            _ => match (h264::H264Profile::of(profile), h265::HevcProfile::of(profile)) {
                (Some(h264), _) => Kind::H264(h264),
                (_, Some(hevc)) => {
                    Kind::Hevc { profile: hevc, ref_pic_sets: h265::RefPicSets::default() }
                }
                // `advertised` is built from the same set, so a profile that got this far and
                // names no codec is this build disagreeing with itself.
                _ => unreachable!("{profile:?} is advertised and names no codec"),
            },
        };
        slot.insert(Role::Decodes(Box::new(Codec {
            retained: at,
            kind,
            width,
            height,
            // Nothing has been decoded, so there are no reference pictures.
            gate: Gate::AwaitingKey { dropped: 0, freeze: None, decoded: Vec::new() },
            nothing_to_decode: 0,
            frame: Frame::Idle,
            decoder: Decoder::default(),
        })));
        Ok(())
    }

    /// DESTROY_VIDEO_CODEC. Destroying a handle that is not there is not an error: the guest is
    /// allowed to tear down what it never built.
    pub fn destroy_codec(&mut self, handle: VideoCodecHandle) {
        self.codecs.remove(&handle);
    }

    /// CREATE_VIDEO_BUFFER. The planes are already resolved to shares by the caller, which is
    /// the only place that can reach the resource table.
    ///
    /// A handle that is already in use is *replaced*, where the C keeps what it has. The guest
    /// does re-create a live handle over different plane resources -- the VP9 corpus does it nine
    /// times -- and keeping the old planes means the host writes pictures into resources the
    /// guest stopped believing were the target. It has not bitten yet only because the one
    /// buffer that does it is never decoded into.
    pub fn create_buffer(
        &mut self,
        at: Retained,
        target: &VideoBuffer,
        destination: Destination,
    ) -> Result<(), Refusal> {
        let (handle, format, width, height) =
            (target.handle, target.format, target.width, target.height);
        // Not refused: the C takes any format here and only asks for a CoreVideo layout when a
        // frame is decoded into the target, and a guest that allocates a target it never decodes
        // into must not lose its context over it.
        let layout = match TargetFormat::from_wire(format) {
            Some(served) => Layout::Served(served),
            None => {
                if self.said.insert(format) {
                    eprintln!(
                        "[virglrs] video: format {format} names no layout this build decodes \
                         into; decoding into a buffer of this format will be refused"
                    );
                }
                Layout::Unserved(format)
            }
        };
        if width == 0 || height == 0 {
            return Err(Refusal::Malformed("a decode target with no extent"));
        }
        match &destination {
            Destination::PerPlane(planes) if planes.is_empty() => {
                return Err(Refusal::Malformed("a decode target with no planes"));
            }
            Destination::Composite(texture) if texture.planes.is_none() => {
                return Err(Refusal::Malformed("a composite decode target with no planes"));
            }
            _ => {}
        }
        self.buffers.insert(
            handle,
            Arc::new(Buffer {
                retained: at,
                identity: Arc::new(Identity(())),
                format: layout,
                width,
                height,
                destination,
            }),
        );
        Ok(())
    }

    /// The creates a rebuild has to replay to hand this context back its codecs and targets.
    ///
    /// Reached through the records themselves, so what is retained is exactly what is live: a
    /// destroyed codec has already taken its create with it.
    pub fn retained(&self) -> impl Iterator<Item = &Retained> {
        self.codecs
            .values()
            .map(Role::retained)
            .chain(self.buffers.values().map(|buffer| &buffer.retained))
    }

    /// The composite targets whose base texture is behind their planes.
    ///
    /// Asked rather than pushed. The state is on the resource, where delivery recorded it and
    /// where the sampler-view path reads the same field -- so this walks and answers, and does
    /// not keep a second list that could disagree with it. A target nothing samples whole never
    /// appears here, and neither does one already in step.
    ///
    /// The caller runs the pass: it needs the blitter, which is a layer up.
    pub fn owed_fills(&self) -> Vec<Arc<Texture>> {
        self.owing().cloned().collect()
    }

    /// Whether [`Video::owed_fills`] would name anything.
    ///
    /// Asked once per command, where the answer is almost always no and a workload with no video
    /// has nothing to walk. It is the same walk, not a flag beside it, so it cannot fall out of
    /// step with what `owed_fills` goes on to return.
    pub fn owes_fill(&self) -> bool {
        self.owing().next().is_some()
    }

    fn owing(&self) -> impl Iterator<Item = &Arc<Texture>> {
        self.buffers
            .values()
            .filter_map(|buffer| buffer.composite())
            .filter(|texture| texture.planes.as_ref().is_some_and(resource::Planes::needs_fill))
    }

    /// DESTROY_VIDEO_BUFFER.
    ///
    /// Only the guest's own reference goes away. A codec mid-frame on this target, or frozen on
    /// it, holds a share and keeps it alive until it lets go -- which is the whole reason the C
    /// needs a file-scope registry of live codecs to walk here.
    pub fn destroy_buffer(&mut self, handle: VideoBufferHandle) {
        self.buffers.remove(&handle);
    }

    /// BEGIN_FRAME: open a frame on a codec, against a target.
    pub fn begin_frame(
        &mut self,
        codec: VideoCodecHandle,
        target: VideoBufferHandle,
    ) -> Result<(), Refusal> {
        let buffer = Arc::clone(
            self.buffers.get(&target).ok_or(Refusal::NoSuchObject("no such decode target"))?,
        );
        let codec = match self.codecs.get_mut(&codec).ok_or(NO_SUCH_CODEC)? {
            Role::Decodes(codec) => codec,
            // An encoded frame is the whole of its ENCODE_BITSTREAM, so there is nothing to open.
            Role::Encodes { .. } => return Ok(()),
        };
        codec.frame = Frame::Open {
            handle: target,
            target: buffer,
            bitstream: Bitstream::default(),
            shape: None,
        };
        Ok(())
    }

    /// DECODE_BITSTREAM: accumulate one part of the open frame's picture.
    ///
    /// The bitstream arrives as a slice, not as a resource handle and a length: the two are
    /// reconciled by the caller, which is the only layer that knows how much of that resource
    /// the guest actually attached.
    pub fn decode_bitstream(
        &mut self,
        env: &Env<'_>,
        codec: VideoCodecHandle,
        target: VideoBufferHandle,
        descriptor: &[u8],
        bitstream: &[u8],
    ) -> Result<(), Refusal> {
        let handle = codec;
        let Video { codecs, buffers, .. } = self;
        let Role::Decodes(codec) = codecs.get_mut(&handle).ok_or(NO_SUCH_CODEC)? else {
            return Err(Refusal::Unsupported("a decode on a codec created to encode"));
        };
        let (width, height) = (codec.width, codec.height);
        // AV1 is the odd one and takes the whole call: its descriptor settles the *previous*
        // frame's reference slot, so a frame the serializer is holding goes out here rather than
        // at END_FRAME -- and a stream may display a hidden frame just one decode later, which
        // leaves no margin.
        if matches!(codec.kind, Kind::Av1(_)) {
            return codec.decode_av1(env, buffers, handle, target, descriptor, bitstream);
        }

        let (accumulated, shape) = codec.frame.open_on(target)?;
        // Accumulated first: H.264 reads the shape back out of the slice headers, so the answer
        // depends on the bytes this very call carried.
        accumulated.append(bitstream, env.budget)?;

        match &mut codec.kind {
            Kind::Vp9 => {
                *shape = Some(Shape::Vp9(Box::new(vp9::Frame::read(descriptor, width, height))));
            }
            Kind::H264(h264_profile) => {
                let source = H264Source {
                    descriptor,
                    desc: h264::PictureDesc::read(descriptor),
                    accumulated,
                    extent: (width, height),
                    profile: *h264_profile,
                };
                let input = match backend::h264_input(source) {
                    Ok(Some(input)) => input,
                    // Nothing to describe the frame with yet: this call carried only a fragment.
                    Ok(None) => return Ok(()),
                    // One bad frame is not one bad context, and the next may be served again.
                    Err(why) => {
                        eprintln!("[virglrs] video codec {handle}: H.264 frame refused ({why})");
                        return Err(Refusal::HostRefusedFrame);
                    }
                };
                // Sticky across the calls that make up one access unit: an IDR seen in an earlier
                // fragment is still an IDR in this frame.
                let key = shape.as_ref().is_some_and(Shape::key) || h264::has_idr(accumulated);
                *shape = Some(Shape::H264 { input, key, width, height });
            }
            Kind::Hevc { profile: hevc_profile, ref_pic_sets } => {
                let desc = h265::PictureDesc::read(descriptor);
                let key = shape.as_ref().is_some_and(Shape::key) || desc.key;
                let source = HevcSource {
                    descriptor,
                    desc,
                    accumulated,
                    ref_pic_sets,
                    extent: (width, height),
                    profile: *hevc_profile,
                };
                let input = match backend::hevc_input(source) {
                    Ok(Some(input)) => input,
                    // Nothing to describe the frame with yet: this call carried only a fragment.
                    Ok(None) => return Ok(()),
                    Err(why) => {
                        eprintln!("[virglrs] video codec {handle}: HEVC frame refused ({why})");
                        return Err(Refusal::HostRefusedFrame);
                    }
                };
                *shape = Some(Shape::Hevc { input, key, width, height });
            }
            // Returned above, before the frame was even reached: an AV1 descriptor settles the
            // previous frame, so it cannot wait for the accumulation this match feeds.
            Kind::Av1(_) => unreachable!("AV1 takes the whole call"),
        }
        Ok(())
    }

    /// Whether a picture decoded into target `handle` would be settled before END_FRAME returns,
    /// or `None` for a target this video does not have.
    #[cfg(test)]
    pub fn settles_at_end_frame(&self, handle: VideoBufferHandle) -> Option<bool> {
        self.buffers.get(&handle).map(|b| b.settles_at_end_frame())
    }

    /// The decodes this context has in flight, one per codec: a codec's decodes land in order,
    /// so its newest having landed means all of them have. A fence created now waits for these.
    pub fn in_flight(&self) -> impl Iterator<Item = Arc<pending::Landing>> + '_ {
        self.codecs.values().filter_map(|codec| match codec {
            Role::Decodes(codec) => codec.decoder.in_flight(),
            Role::Encodes { .. } => None,
        })
    }

    /// Deliver every picture that has already landed in one of this video's targets.
    ///
    /// A landed picture still holds the decoder's buffer it came in, and those come from a pool
    /// VideoToolbox sizes for the stream: a target the guest decodes into and never reads would
    /// keep one pinned until the pool ran dry and the decoder stalled on it. Called at every
    /// END_FRAME, which is the rate the pool drains at, and never waits -- a picture still in
    /// flight is the next END_FRAME's.
    fn deliver_landed(&self, gl: &Gl) {
        for texture in self.buffers.values().flat_map(|buffer| buffer.textures()) {
            texture.settle(gl, pending::Wait::IfLanded);
        }
    }

    /// The codec under `handle` when it is there to encode, and the buffer under `source`.
    pub fn to_encode(
        &mut self,
        handle: VideoCodecHandle,
        source: VideoBufferHandle,
    ) -> Result<(&mut encoder::Codec, &Buffer), Refusal> {
        let Role::Encodes { codec, .. } = self.codecs.get_mut(&handle).ok_or(NO_SUCH_CODEC)? else {
            return Err(Refusal::Unsupported("an encode on a codec created to decode"));
        };
        let source =
            self.buffers.get(&source).ok_or(Refusal::NoSuchObject("no such video buffer"))?;
        Ok((codec, source))
    }

    /// Whether `handle` is a codec created to encode.
    pub fn encodes(&self, handle: VideoCodecHandle) -> bool {
        matches!(self.codecs.get(&handle), Some(Role::Encodes { .. }))
    }
}

impl Video {
    /// END_FRAME: decode the accumulated picture and copy it into the target.
    ///
    /// This is where the frame happens. Everything before it only accumulated.
    #[expect(clippy::too_many_arguments, reason = "END_FRAME reaches most of the renderer")]
    pub fn end_frame(
        &mut self,
        gl: &Gl,
        features: &Features,
        unsettled: &pending::Unsettled,
        importer: Option<&Importer>,
        budget: &Classic,
        handle: VideoCodecHandle,
        target: VideoBufferHandle,
    ) -> Result<(), Refusal> {
        self.deliver_landed(gl);
        let Video { codecs, buffers, .. } = self;
        let codec = match codecs.get_mut(&handle).ok_or(NO_SUCH_CODEC)? {
            Role::Decodes(codec) => codec,
            Role::Encodes { .. } => return Ok(()),
        };
        let Frame::Open { handle: began_on, target: buffer, bitstream, shape } =
            std::mem::replace(&mut codec.frame, Frame::Idle)
        else {
            return Err(Refusal::OutOfSequence("end of a frame that was never begun"));
        };
        if began_on != target {
            return Err(Refusal::OutOfSequence("end of a frame on a different target"));
        }

        // No bitstream is the frame a snapshot cut in half: its slices reached the codec that
        // was saved and its END_FRAME reached the one that was restored. Nothing to decode, and
        // the same stale target as a dropped frame's.
        //
        // Exactly one of those is expected per restore, so this says so rather than returning in
        // silence. A frame skipped here never reaches the gate, which means a key frame arriving
        // this way cannot re-seed the codec -- so a stream that keeps taking this path decodes
        // nothing, forever, while every per-frame command reports success.
        // Read before the move below, so the message can say which of the two it was.
        let why = if shape.is_none() { "no descriptor" } else { "no bitstream" };
        let (Some(shape), false) = (shape, bitstream.is_empty()) else {
            if codec.nothing_to_decode == 0 {
                eprintln!(
                    "[virglrs] video codec {handle}: END_FRAME with nothing to decode ({why}); \
                     the target keeps what it held"
                );
            }
            codec.nothing_to_decode += 1;
            codec.gate.freeze(&buffer, gl, features, handle);
            return Ok(());
        };
        let prediction = shape.prediction();
        let named = |handle: u32| {
            (handle != 0)
                .then(|| buffers.get(&VideoBufferHandle(handle)))
                .flatten()
                .map(|buffer| &buffer.identity)
        };
        let refs = match prediction {
            Prediction::From(handles) => handles.map(named),
            Prediction::Reseeds | Prediction::Nothing | Prediction::Unknown => [None; 3],
        };
        if !codec.gate.admits(prediction, &buffer.identity, refs, handle) {
            codec.gate.freeze(&buffer, gl, features, handle);
            return Ok(());
        }

        // AV1's unit is synthesized from the descriptor rather than re-framed from what the
        // guest sent, and may be held rather than submitted at all.
        if let Shape::Av1 { .. } = shape {
            let around = Around { gl, unsettled, buffers, importer, budget };
            return codec.end_av1_frame(around, handle, &shape, &bitstream, buffer);
        }
        let Some(unit) = shape.access_unit(bitstream.into_bytes()) else {
            eprintln!("[virglrs] video codec {handle}: the access unit is not Annex-B framed");
            return Err(Refusal::HostRefusedFrame);
        };
        let around = Around { gl, unsettled, buffers, importer, budget };
        codec.host(around).submit(handle, &shape, &unit, Some(&buffer), Engine::Host)
    }
}

impl Gate {
    /// Make a dropped frame's target show the picture the guest last saw.
    ///
    /// The first target dropped while waiting becomes the frozen picture; every later one is
    /// given a copy of it. Nothing to do once seeded.
    fn freeze(
        &mut self,
        target: &Arc<Buffer>,
        gl: &Gl,
        features: &Features,
        codec: VideoCodecHandle,
    ) {
        let Gate::AwaitingKey { freeze, dropped, .. } = self else {
            return;
        };
        match freeze {
            None => *freeze = Some(Arc::clone(target)),
            // Already the picture: a target dropped twice holds it from the first time.
            Some(source) if Arc::ptr_eq(source, target) => {}
            Some(source) => {
                if !source.replicate_into(target, gl, features) && *dropped == 2 {
                    // Once, on the second drop -- the first copy there is to make. A pair that
                    // cannot be copied now cannot be copied at frame rate either.
                    eprintln!(
                        "[virglrs] video codec {codec}: the frozen picture cannot be copied into                          this target; dropped frames will show whatever their targets held"
                    );
                }
            }
        }
    }
}

impl Buffer {
    /// Copy this target's picture into another target, everywhere a decoded picture would land.
    ///
    /// The route is the one delivery takes, per shape: a composite target's pixels live in its
    /// surface planes and are copied surface to surface with no GL at all, and a per-plane
    /// target's live in a texture each and are copied between textures. Two targets of different
    /// shapes have no copy that is right, and neither does a host without `GL_copy_image`.
    ///
    /// The guest's own storage is deliberately not written. It is the dmabuf-export path, which
    /// the decode itself does not feed either -- see [`Video::end_frame`] -- so writing it here
    /// would make a dropped frame more thorough than a decoded one.
    fn replicate_into(&self, to: &Buffer, gl: &Gl, features: &Features) -> bool {
        // Both sides settled first: the copy reads this target's picture, and a decode still in
        // flight into the other would land on top of the copy after it.
        self.settle(gl);
        to.settle(gl);
        match (&self.destination, &to.destination) {
            (Destination::Composite(from), Destination::Composite(into)) => {
                let (Some(from), Some(into)) = (from.planes.as_ref(), into.planes.as_ref()) else {
                    return false;
                };
                let (source, destination) = (from.surface(), into.surface());
                let count = source.plane_count().min(destination.plane_count());
                let mut copied = 0;
                for plane in 0..count {
                    if destination.copy_plane_from(source, plane) {
                        copied += 1;
                    }
                }
                // The base texture a composite view samples is now behind these planes, exactly
                // as it is after a decode. The conversion pass is the caller's to run.
                if copied > 0 {
                    into.delivered();
                }
                copied > 0
            }
            (Destination::PerPlane(from), Destination::PerPlane(into)) => {
                if !features.has(Feature::copy_image) {
                    return false;
                }
                let mut copied = 0;
                for (source, destination) in from.iter().zip(into) {
                    let w = source.width.min(destination.width);
                    let h = source.height.min(destination.height);
                    // Two planes of different formats are a copy `glCopyImageSubData` refuses,
                    // and it refuses by setting an error nobody here reads. Skipped instead, the
                    // way the composite leg skips a plane the surfaces disagree about.
                    if w == 0
                        || h == 0
                        || source.gl != destination.gl
                        || source.texture.name == destination.texture.name
                    {
                        continue;
                    }
                    gl.copy_image_sub_data(
                        source.texture.name,
                        GL_TEXTURE_2D,
                        0,
                        [0, 0, 0],
                        destination.texture.name,
                        GL_TEXTURE_2D,
                        0,
                        [0, 0, 0],
                        [w as i32, h as i32, 1],
                    );
                    copied += 1;
                }
                copied > 0
            }
            // One target per plane and one for the whole picture are different pictures in
            // different places; there is no copy between them that is right.
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame's bitstream is in the ledger for as long as it is held, at what it holds, and
    /// leaves it with the frame. Nothing on the wire bounds how much a guest sends before the
    /// END_FRAME, so the ledger is the one place that growth shows.
    #[test]
    fn a_frames_bitstream_is_charged_for_as_long_as_it_is_held() {
        let budget = crate::budget::Budget::with_cap(None, false);
        let classic = Classic::open(&budget);
        let mut bitstream = Bitstream::default();
        bitstream.append(&[1; 1000], &classic).expect("a small part is allocated");
        bitstream.append(&[2; 3000], &classic).expect("and a second");
        assert_eq!(bitstream.len(), 4000, "both parts are held, in order");
        assert_eq!((bitstream[999], bitstream[1000]), (1, 2));
        assert_eq!(
            budget.classic(),
            bitstream.bytes.capacity() as u64,
            "the ledger holds what the accumulator holds"
        );
        drop(bitstream);
        assert_eq!(budget.classic(), 0, "and lets it go with the frame");
    }

    /// Every format a guest could hand over as a decode plane, against whether the delivery
    /// arithmetic can be written for it.
    ///
    /// A plane is any texture the guest names, and for most formats the two statements of a
    /// pixel's size -- gallium's description and the GL triple the upload reads by -- are
    /// different numbers. `Plane::new` refuses those, and that refusal is what makes the fit
    /// assertion in `deliver` a statement about this function's own arithmetic rather than about
    /// the guest's choice of resource. Both sides of the rule are walked here, so a table row
    /// added on either side of it fails in this test rather than in a decode.
    #[test]
    fn a_decode_plane_is_refused_unless_its_two_pixel_sizes_agree() {
        let (mut agreed, mut refused) = (0, 0);
        for group in super::super::formats::GL_GROUPS {
            for row in group.formats {
                let Some(described) = row.format.describe() else {
                    continue;
                };
                let texture =
                    Arc::new(Texture::unbacked(super::super::gl::TextureName::unbacked(1)));
                let plane = Plane::new(texture, *row, described.block_bytes(), 64, 64);
                let same = pixel_bytes(row.glformat, row.gltype)
                    == usize::try_from(described.block_bytes()).ok();
                assert_eq!(plane.is_some(), same, "{}", described.name);
                match plane {
                    Some(plane) => {
                        assert_eq!(
                            plane.block_bytes,
                            described.block_bytes(),
                            "{}",
                            described.name
                        );
                        agreed += 1;
                    }
                    None => {
                        // Nothing compressed survives: it is described in blocks and uploaded in
                        // pixels, and no row length reconciles the two.
                        refused += 1;
                    }
                }
            }
        }
        // Both sides are reached: this is not a walk over an empty table, and the refusal is not
        // unreachable.
        assert!(agreed > 50 && refused > 50, "{agreed} agreed, {refused} refused");
    }

    /// The two halves of the composite-target promise have to move together. A format that
    /// reports more than one plane is one the capset offers only if this build can back it, so
    /// making one backable without the path behind it is what this test is here to catch.
    #[test]
    fn no_planar_layout_is_offered_before_it_can_be_backed() {
        // A host that adopts no surfaces backs nothing, whatever the format -- the capset asks
        // one question and this is the half that is not about the layout. Where nothing can mint
        // storage every host is this one, so it is the half that carries the test there.
        let bare = Features::probe(crate::vrend::features::Api::Gles(300), []);
        for raw in [163, 165, 166, 167] {
            let format = Format::from_wire(raw).expect("a planar format is on the wire");
            assert!(guest_planes(format) > 1, "format {raw} is planar");
            assert!(!composite_target_backable(&bare, format), "no surface, no composite target");
        }

        // The other half needs a host that *can* adopt one, and only Darwin has surfaces to
        // adopt -- `adopts_iosurfaces` answers no elsewhere before any extension is consulted.
        #[cfg(target_os = "macos")]
        {
            let host = Features::probe(
                crate::vrend::features::Api::Gles(300),
                ["GL_OES_EGL_image".to_string()],
            );
            assert!(host.adopts_iosurfaces(), "the surface entry point is what backing needs");
            for raw in [163, 165, 166, 167] {
                let format = Format::from_wire(raw).expect("a planar format is on the wire");
                // Backable exactly where the surface's own layout is the format's. The surface
                // is two 4:2:0 planes; the other three layouts are not that, and offering one
                // would hand the guest a shape create then refuses.
                let backable = composite_target_backable(&host, format);
                assert_eq!(backable, raw == 166, "format {raw}");
                assert_eq!(
                    backable,
                    TargetFormat::from_wire(raw).is_some_and(|t| t.pixels().is_some())
                        && guest_planes(format) == 2,
                    "format {raw} is offered as a composite target without a picture to fill it"
                );
            }
        }

        // Everything else is one plane, and so is offered on its own merits.
        for raw in [1, 64, 65, 134, 314] {
            let format = Format::from_wire(raw).expect("on the wire");
            assert_eq!(guest_planes(format), 1, "format {raw}");
        }
    }

    /// A profile is advertised only where the silicon and the leg agree -- AV1 always, since
    /// dav1d decodes it where the silicon does not -- and a host that was never asked for video
    /// advertises nothing at all.
    ///
    /// Written against the rule rather than against a list, because the list is a function of
    /// the silicon under the test and a machine without VP9 or H.264 is not a failing build.
    #[test]
    fn nothing_is_advertised_without_a_probe() {
        assert!(advertised(None).is_empty());
        let support = crate::decode::Support::probe();
        let list = advertised(Some(&support));

        for profile in [Profile::Vp9Profile0, Profile::H264Main, Profile::HevcMain] {
            assert_eq!(list.contains(&profile), support.decodes(profile.codec()));
        }
        assert!(list.contains(&Profile::Av1Main));
    }

    /// A codec with no references yet decodes what predicts from nothing -- a key frame, or a
    /// VP9 intra-only frame -- and a VP9 inter frame whose three references are all targets
    /// decoded into since. Anything else is dropped, and a target dropped into stops counting.
    #[test]
    fn the_gate_admits_what_predicts_only_from_decoded_targets() {
        let codec = VideoCodecHandle(1);
        let mut gate = Gate::AwaitingKey { dropped: 0, freeze: None, decoded: Vec::new() };
        let [a, b, c] = std::array::from_fn(|_| Arc::new(Identity(())));
        let from = Prediction::From([1, 2, 3]);

        // Nothing decoded: an inter frame and an unnamed one are dropped.
        assert!(!gate.admits(from, &a, [Some(&a), Some(&a), Some(&a)], codec));
        assert!(!gate.admits(Prediction::Unknown, &a, [None; 3], codec));
        // An intra-only frame into `a` decodes, and then one predicting only from `a` does.
        assert!(gate.admits(Prediction::Nothing, &a, [None; 3], codec));
        assert!(gate.admits(from, &b, [Some(&a), Some(&a), Some(&a)], codec));
        assert!(gate.admits(from, &c, [Some(&a), Some(&b), Some(&b)], codec));
        // A reference naming no target, or one never decoded into, is not one to predict from.
        assert!(!gate.admits(from, &c, [Some(&a), None, Some(&b)], codec));
        let never = Arc::new(Identity(()));
        assert!(!gate.admits(from, &b, [Some(&never), Some(&a), Some(&a)], codec));
        // That drop was into `b`, which now holds the frozen picture rather than a decoded one.
        assert!(!gate.admits(from, &c, [Some(&a), Some(&b), Some(&a)], codec));
        assert!(matches!(gate, Gate::AwaitingKey { dropped: 5, .. }));

        // A destroyed target's entry goes at the next frame, rather than accumulating for as
        // long as the codec waits.
        drop(a);
        assert!(gate.admits(Prediction::Nothing, &c, [None; 3], codec));
        let Gate::AwaitingKey { decoded, .. } = &gate else { panic!("still waiting") };
        assert_eq!(decoded.len(), 1, "only `c` is left");

        // A key frame seeds everything, and every frame decodes from then on.
        assert!(gate.admits(Prediction::Reseeds, &b, [None; 3], codec));
        assert!(matches!(gate, Gate::Seeded));
        assert!(gate.admits(Prediction::Unknown, &b, [None; 3], codec));
    }

    /// A VP9 frame says what it predicts from: a key frame re-seeds, an intra-only frame
    /// predicts from nothing, and an inter frame from the three slots its fields index.
    #[test]
    fn a_vp9_frame_names_its_references() {
        let mut inter = vp9::test_frame(false, 64, 64);
        inter.refs = [10, 11, 12, 13, 14, 15, 16, 17];
        // last 2, golden 5, alt 7.
        inter.pic_fields = vp9::PicFields(inter.pic_fields.0 | (2 << 19) | (5 << 23) | (7 << 27));
        assert_eq!(
            Shape::Vp9(Box::new(inter.clone())).prediction(),
            Prediction::From([12, 15, 17])
        );

        let mut intra = inter;
        intra.pic_fields = vp9::PicFields(intra.pic_fields.0 | (1 << 5));
        assert_eq!(intra.pic_fields.intra_only(), 1, "bit 5 is intra_only");
        assert_eq!(Shape::Vp9(Box::new(intra)).prediction(), Prediction::Nothing);

        let key = vp9::test_frame(true, 64, 64);
        assert_eq!(Shape::Vp9(Box::new(key)).prediction(), Prediction::Reseeds);
    }

    /// A frame's shape answers for its own codec: VP9 is handed on as it arrived, H.264 is
    /// re-framed, and each reports its own extent and key-ness.
    #[test]
    fn a_shape_answers_for_its_own_codec() {
        let vp9 = Shape::Vp9(Box::new(vp9::test_frame(true, 320, 240)));
        assert!(vp9.key());
        assert_eq!(vp9.extent(), (320, 240));
        assert_eq!(vp9.access_unit(vec![1, 2, 3]), Some(vec![1, 2, 3]));

        #[cfg(not(va))]
        let input = h264::ParameterSets { sps: vec![0x67, 0x42], pps: vec![0x68, 0xce] };
        #[cfg(va)]
        let input = Arc::new(h264_slice::Picture {
            desc: h264::PictureDesc::read(&[]),
            decoding: h264_slice::Decoding::read(&[]),
        });
        let h264 = Shape::H264 { input, key: false, width: 176, height: 144 };
        assert!(!h264.key());
        assert_eq!(h264.extent(), (176, 144));
        // Annex-B in, AVCC out for VideoToolbox: one four-byte length in place of the start
        // code. VA-API takes the slices as they were sent.
        let reframed =
            if cfg!(va) { vec![0, 0, 0, 1, 0x65, 0xaa] } else { vec![0, 0, 0, 2, 0x65, 0xaa] };
        assert_eq!(h264.access_unit(vec![0, 0, 0, 1, 0x65, 0xaa]), Some(reframed));
        // Not Annex-B at all: nothing to guess at, and the caller refuses the frame.
        assert_eq!(h264.access_unit(vec![0x65, 0xaa]), None);

        // HEVC re-frames the same way, and reports key-ness the descriptor gave it.
        #[cfg(not(va))]
        let input = h265::ParameterSets { vps: vec![0x40], sps: vec![0x42], pps: vec![0x44] };
        #[cfg(va)]
        let input = Arc::new(h265_slice::Picture {
            desc: h265::PictureDesc::read(&[]),
            decoding: h265_slice::Decoding::read(&[], &h265::PictureDesc::read(&[])),
        });
        let hevc = Shape::Hevc { input, key: true, width: 1280, height: 720 };
        assert!(hevc.key());
        assert_eq!(hevc.extent(), (1280, 720));
        let reframed = if cfg!(va) {
            vec![0, 0, 1, 0x26, 0x01, 0xaf]
        } else {
            vec![0, 0, 0, 3, 0x26, 0x01, 0xaf]
        };
        assert_eq!(hevc.access_unit(vec![0, 0, 1, 0x26, 0x01, 0xaf]), Some(reframed));

        // AV1's configuration is an av1C box, and its extent comes from the descriptor the
        // serializer writes the whole unit out of.
        let blob = av1::test_descriptor(640, 360);
        let desc = av1::FrameDesc::read(&blob).expect("a Main frame");
        let av1 = Shape::Av1 {
            key: desc.starts_dpb(),
            desc: Box::new(desc),
            config: av1::SeqParams::read(&blob)
                .and_then(|seq| seq.av1c())
                .expect("a Main sequence header"),
            width: 640,
            height: 360,
        };
        assert!(!av1.key());
        assert_eq!(av1.extent(), (640, 360));
        // What an av1C box is called belongs to the platform's decoder -- VideoToolbox names a
        // variant, and a host with no decoder has nothing to name -- so only the naming is gated.
        // Everything above is the reshaping, which is every host's.
        #[cfg(target_os = "macos")]
        assert!(matches!(av1.configuration(), crate::decode::Configuration::Av1c(_)));
    }

    /// A host decoder that refuses every unit, for driving the decode thread without one.
    #[derive(Default)]
    struct Refuses;

    impl Backend for Refuses {
        type Unit = ();

        fn unit(
            _lookup: &Lookup<'_>,
            _shape: &Shape,
            _bytes: &[u8],
            _delivery: Delivery<'_>,
            _pixels: Option<PixelFormat>,
        ) {
        }

        fn decode(
            &mut self,
            _handle: VideoCodecHandle,
            _unit: &(),
            _phases: &mut pending::Phases,
        ) -> Option<decode::Picture> {
            None
        }
    }

    /// Counts what it is told.
    #[derive(Default)]
    struct Tally(std::sync::atomic::AtomicUsize);

    impl DecodeObserver for Tally {
        fn decoded(&self) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Every unit the decode thread runs is reported, refused ones included -- a guest whose
    /// frames the host cannot decode is still a guest playing video -- and each one still lands.
    #[test]
    fn the_decode_thread_reports_every_unit_it_runs() {
        let (jobs, queue) = std::sync::mpsc::sync_channel(QUEUE_DEPTH);
        let landings: Vec<_> = (0..3).map(|_| pending::Landing::new()).collect();
        for landing in &landings {
            jobs.send(Job {
                codec: VideoCodecHandle(1),
                unit: Work::Host(()),
                write: Write::Nothing,
                landing: Arc::clone(landing),
                sent: std::time::Instant::now(),
            })
            .expect("the queue has room for three");
        }
        drop(jobs);

        let tally = Tally::default();
        decode_thread::<Refuses>(queue, &pending::Unsettled::default(), Some(&tally));
        assert_eq!(tally.0.load(std::sync::atomic::Ordering::Relaxed), 3, "one report per unit");
        assert!(landings.iter().all(|l| l.is_landed()), "and every unit still landed");
    }

    /// With no observer the thread runs as before.
    #[test]
    fn the_decode_thread_runs_without_an_observer() {
        let (jobs, queue) = std::sync::mpsc::sync_channel(QUEUE_DEPTH);
        let landing = pending::Landing::new();
        jobs.send(Job {
            codec: VideoCodecHandle(1),
            unit: Work::Host(()),
            write: Write::Nothing,
            landing: Arc::clone(&landing),
            sent: std::time::Instant::now(),
        })
        .expect("the queue has room");
        drop(jobs);
        decode_thread::<Refuses>(queue, &pending::Unsettled::default(), None);
        assert!(landing.is_landed());
    }

    /// Where a fake decoder was told a unit's picture goes.
    #[derive(Debug, PartialEq)]
    enum Went {
        To(*const Buffer),
        Withheld(*const Buffer),
        Nowhere,
    }

    /// A decoder that decodes nothing and records what it was handed, in order.
    #[derive(Default)]
    struct Recorder {
        units: Vec<(Vec<u8>, Went, Engine)>,
        /// Refuse the next unit as a host decoder failing it would, and record nothing.
        refuse_next: bool,
    }

    impl Submit for Recorder {
        fn decode(
            &mut self,
            _handle: VideoCodecHandle,
            _shape: &Shape,
            unit: &[u8],
            delivery: Delivery<'_>,
            engine: Engine,
        ) -> Result<(), Refusal> {
            if std::mem::take(&mut self.refuse_next) {
                return Err(Refusal::HostRefusedFrame);
            }
            let went = match delivery {
                Delivery::To(buffer) => Went::To(Arc::as_ptr(buffer)),
                Delivery::Withheld(buffer) => Went::Withheld(Arc::as_ptr(buffer)),
                Delivery::Nowhere => Went::Nowhere,
            };
            self.units.push((unit.to_vec(), went, engine));
            Ok(())
        }
    }

    const AV1_CODEC: VideoCodecHandle = VideoCodecHandle(3);

    /// A codec with no thread to decode on refuses the frame before anything waits for it.
    #[test]
    fn a_codec_there_is_no_thread_for_has_nothing_in_flight() {
        let mut decoder = Decoder::default();
        let none = Threads::for_test(0);
        decoder.start(&pending::Unsettled::default(), &none, None).expect_err("no thread");
        assert!(decoder.worker.is_none() && decoder.in_flight().is_none());
        decoder
            .start(&pending::Unsettled::default(), &Threads::for_test(1), None)
            .expect("a thread");
        assert!(decoder.worker.is_some());
    }

    fn test_budget() -> Classic {
        Classic::open(&crate::budget::Budget::with_cap(None, false))
    }

    /// A decode target nothing is ever delivered into: the recorder only compares identities.
    fn av1_target() -> Arc<Buffer> {
        Arc::new(Buffer {
            retained: Retained::new(crate::vrend::journal::Seq::default(), &[]),
            identity: Arc::new(Identity(())),
            format: Layout::Unserved(0),
            width: 640,
            height: 360,
            destination: Destination::PerPlane(Vec::new()),
        })
    }

    /// One AV1 frame, descriptor to END_FRAME.
    fn av1_frame(
        av1: &mut Av1,
        host: &mut Recorder,
        descriptor: &[u8],
        into: &Arc<Buffer>,
    ) -> Result<(), Refusal> {
        let budget = test_budget();
        let shape = av1.advance(host, AV1_CODEC, descriptor, (640, 360), &budget)?;
        av1.end(host, AV1_CODEC, &shape, &[0xa5; 16], Arc::clone(into), &budget)
    }

    /// A test frame's descriptor, in an 8-bit stream or a 10-bit one.
    fn av1_desc(key: bool, show: bool, superres: bool, map: [u32; 8], ten_bit: bool) -> Vec<u8> {
        let mut blob = av1::test_frame(key, show, superres, map);
        if ten_bit {
            av1::test_ten_bit(&mut blob);
        }
        blob
    }

    /// Fill all eight reference slots with live, distinct pictures -- a shown key frame and seven
    /// shown inter frames, each stored by the guest in a slot of its own -- so that the next frame
    /// meets the wall and is held. Returns the guest's reference map as that frame sees it.
    fn av1_to_the_wall(av1: &mut Av1, host: &mut Recorder, ten_bit: bool) -> [u32; 8] {
        let into = av1_target();
        av1_frame(av1, host, &av1_desc(true, true, false, [0; 8], ten_bit), &into)
            .expect("a key frame");
        for k in 1..8u32 {
            let map = std::array::from_fn(|i| (i as u32 + 1).min(k));
            av1_frame(av1, host, &av1_desc(false, true, false, map, ten_bit), &into)
                .expect("an inter frame");
        }
        assert_eq!(host.units.len(), 8, "every frame so far went out at once");
        std::array::from_fn(|i| i as u32 + 1)
    }

    /// The units a recorder saw, from `from` on, as dav1d would be handed them to catch up.
    fn replay_of(host: &Recorder, from: usize, to: usize) -> Engine {
        Engine::Software {
            replay: Some(host.units[from..to].iter().map(|u| u.0.clone()).collect()),
        }
    }

    /// A super-resolution frame on a host with AV1 silicon switches the stream to dav1d, which
    /// is first fed every unit since the shown key frame, and its picture is delivered.
    ///
    /// The host's reconstruction of such a frame is right and its picture wrong, so only dav1d
    /// can deliver it; and a dav1d started on the frame itself, without the units before it,
    /// would predict from nothing.
    #[test]
    fn a_superres_frame_switches_the_stream_to_software() {
        let mut av1 = Av1::new(true);
        let mut host = Recorder::default();
        let map = av1_to_the_wall(&mut av1, &mut host, false);
        assert!(host.units.iter().all(|u| u.2 == Engine::Host), "the hardware decodes until then");

        // A hidden frame at the wall is held for the next descriptor to settle its slot.
        let held = av1_target();
        av1_frame(&mut av1, &mut host, &av1::test_frame(false, false, false, map), &held)
            .expect("a hidden inter frame");
        assert_eq!(host.units.len(), 8, "the hidden frame is held, not submitted");

        // The guest stored it over its oldest picture; the next frame is super-resolution. The
        // held frame goes out ahead of it, on the hardware.
        let mut map = map;
        map[0] = 9;
        let sr = av1_target();
        av1_frame(&mut av1, &mut host, &av1::test_frame(false, true, true, map), &sr)
            .expect("a super-resolution frame");
        assert_eq!(host.units.len(), 10);
        assert_eq!(host.units[8].1, Went::To(Arc::as_ptr(&held)), "the held frame delivers");
        assert_eq!(host.units[8].2, Engine::Host, "from the hardware");
        assert_eq!(host.units[9].1, Went::To(Arc::as_ptr(&sr)), "and so does this one");
        assert_eq!(host.units[9].2, replay_of(&host, 0, 9), "from dav1d, caught up from the key");

        // Everything after it stays in software, slot claims included.
        map[1] = 10;
        av1_frame(&mut av1, &mut host, &av1::test_frame(false, true, false, map), &av1_target())
            .expect("the frame after it");
        assert_eq!(host.units[10].1, Went::Nowhere, "the slot claim delivers nothing");
        assert!(host.units[10..].iter().all(|u| u.2 == Engine::Software { replay: None }));
    }

    /// A host failure decoding the held frame loses that frame and nothing else: the frame whose
    /// descriptor flushed it still gets its shape and goes out at END_FRAME.
    #[test]
    fn a_held_frame_the_host_refuses_does_not_drop_the_next_frame() {
        let mut av1 = Av1::new(true);
        let mut host = Recorder::default();
        let mut map = av1_to_the_wall(&mut av1, &mut host, false);

        let held = av1_target();
        av1_frame(&mut av1, &mut host, &av1::test_frame(false, false, false, map), &held)
            .expect("a hidden inter frame");
        assert_eq!(host.units.len(), 8, "the hidden frame is held, not submitted");

        map[0] = 9;
        let next = av1_target();
        host.refuse_next = true;
        av1_frame(&mut av1, &mut host, &av1::test_frame(false, true, false, map), &next)
            .expect("the frame after a refused held frame is still decoded");
        assert!(!host.refuse_next, "the held frame was the one refused");
        assert_eq!(host.units.len(), 9, "only the incoming frame reached the decoder");
        assert_eq!(host.units[8].1, Went::To(Arc::as_ptr(&next)), "and it delivers");
    }

    /// A held super-resolution frame switches the stream when it goes out, a descriptor later.
    #[test]
    fn a_held_superres_frame_switches_when_it_goes_out() {
        let mut av1 = Av1::new(true);
        let mut host = Recorder::default();
        let mut map = av1_to_the_wall(&mut av1, &mut host, false);

        let held = av1_target();
        av1_frame(&mut av1, &mut host, &av1::test_frame(false, false, true, map), &held)
            .expect("a hidden super-resolution frame");
        assert_eq!(host.units.len(), 8, "the hidden frame is held, not submitted");

        map[0] = 9;
        let next = av1_target();
        av1_frame(&mut av1, &mut host, &av1::test_frame(false, true, false, map), &next)
            .expect("the frame after it");
        assert_eq!(host.units.len(), 10);
        assert_eq!(host.units[8].1, Went::To(Arc::as_ptr(&held)), "held, then delivered");
        assert_eq!(host.units[8].2, replay_of(&host, 0, 8));
        assert_eq!(host.units[9].1, Went::To(Arc::as_ptr(&next)), "the next frame delivers");
        assert_eq!(host.units[9].2, Engine::Software { replay: None });
    }

    /// Where dav1d cannot take the stream over, a super-resolution frame is still decoded on the
    /// hardware, and only its picture is withheld.
    ///
    /// The host reconstructs such a frame correctly and returns its picture wrong, so skipping
    /// the submit corrupts every later frame predicting from it. And the frame the serializer is
    /// holding is flushed by the *next* descriptor whatever that frame is: refusing there drops a
    /// frame that was never super-resolution at all.
    #[test]
    fn a_superres_frame_dav1d_cannot_take_is_decoded_and_only_its_delivery_withheld() {
        // A 10-bit stream, which no target takes from dav1d.
        let mut av1 = Av1::new(true);
        let mut host = Recorder::default();
        let map = av1_to_the_wall(&mut av1, &mut host, true);

        let held = av1_target();
        av1_frame(&mut av1, &mut host, &av1_desc(false, false, false, map, true), &held)
            .expect("a hidden inter frame");
        let mut map = map;
        map[0] = 9;
        let sr = av1_target();
        av1_frame(&mut av1, &mut host, &av1_desc(false, true, true, map, true), &sr)
            .expect("a super-resolution frame");
        assert_eq!(host.units.len(), 10, "the super-resolution frame is submitted");
        assert_eq!(host.units[8].1, Went::To(Arc::as_ptr(&held)), "the held frame delivers");
        assert_eq!(host.units[9].1, Went::Withheld(Arc::as_ptr(&sr)), "and its picture withheld");

        // It went out at the wall, shown, so a copy claiming its slot follows once the guest
        // stores it. That copy is decoded for its reference alone, super-resolution or not.
        map[1] = 10;
        av1_frame(&mut av1, &mut host, &av1_desc(false, true, false, map, true), &av1_target())
            .expect("the frame after it");
        assert_eq!(host.units[10].1, Went::Nowhere, "the slot claim delivers nothing");
        assert!(host.units.iter().all(|u| u.2 == Engine::Host), "and nothing left the hardware");
    }

    /// A history that no longer reaches a shown key frame cannot start dav1d either.
    #[test]
    fn a_superres_frame_past_a_lost_history_is_withheld() {
        let mut av1 = Av1::new(true);
        let mut host = Recorder::default();
        let mut map = av1_to_the_wall(&mut av1, &mut host, false);
        let Route::Hardware(history) = &mut av1.route else {
            panic!("a host with the silicon starts on it");
        };
        *history = History { lost: true, ..History::default() };

        map[0] = 9;
        let sr = av1_target();
        av1_frame(&mut av1, &mut host, &av1::test_frame(false, true, true, map), &sr)
            .expect("a super-resolution frame");
        assert_eq!(host.units[8].1, Went::Withheld(Arc::as_ptr(&sr)));
        assert_eq!(host.units[8].2, Engine::Host);
    }

    /// The history drops itself at the cap, and a shown key frame starts it again.
    #[test]
    fn the_replay_history_is_lost_at_its_cap_and_found_at_a_key_frame() {
        let budget = test_budget();
        let key = av1_shape(true);
        let inter = av1_shape(false);
        let mut history = History::default();
        history.record(&key, &[1; 16], &budget);
        history.record(&inter, &vec![2; HISTORY_BYTES], &budget);
        assert!(history.lost && history.units.is_empty(), "over the cap, nothing is kept");
        history.record(&inter, &[3; 16], &budget);
        assert!(history.lost, "and an inter frame cannot bring it back");
        history.record(&key, &[4; 16], &budget);
        assert!(!history.lost && history.units == [vec![4; 16]], "a shown key frame does");
    }

    /// The shape of a shown frame, key or inter.
    fn av1_shape(key: bool) -> Shape {
        let blob = av1::test_frame(key, true, false, [0; 8]);
        let desc = av1::FrameDesc::read(&blob).expect("a Main frame");
        Shape::Av1 {
            key: desc.starts_dpb(),
            desc: Box::new(desc),
            config: Vec::new(),
            width: 640,
            height: 360,
        }
    }

    /// On a host with no AV1 silicon every unit goes to dav1d from the first, with nothing to
    /// replay, and a super-resolution picture is delivered like any other.
    #[test]
    fn without_av1_silicon_every_unit_is_decoded_in_software() {
        let mut av1 = Av1::new(false);
        let mut host = Recorder::default();
        let mut map = av1_to_the_wall(&mut av1, &mut host, false);
        map[0] = 9;
        let sr = av1_target();
        av1_frame(&mut av1, &mut host, &av1::test_frame(false, true, true, map), &sr)
            .expect("a super-resolution frame");
        assert_eq!(host.units[8].1, Went::To(Arc::as_ptr(&sr)));
        assert!(host.units.iter().all(|u| u.2 == Engine::Software { replay: None }));
    }

    /// The decode thread runs a software unit through dav1d, lands its picture for the target,
    /// and reports it like any other -- which is what lets an embedder see AV1 playing on a host
    /// with no AV1 silicon.
    #[test]
    fn the_decode_thread_decodes_and_reports_software_units() {
        let stream = include_bytes!("testdata/testsrc-64x48.ivf");
        let mut rest = &stream[32..];
        let mut units = Vec::new();
        while rest.len() >= 12 {
            let len = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
            units.push(rest[12..12 + len].to_vec());
            rest = &rest[12 + len..];
        }
        let (jobs, queue) = std::sync::mpsc::sync_channel(units.len());
        let landings: Vec<_> = units.iter().map(|_| pending::Landing::new()).collect();
        for (bytes, landing) in units.into_iter().zip(&landings) {
            let unit = SoftwareUnit { bytes, replay: None, pixels: Some(PixelFormat::Planar420) };
            jobs.send(Job {
                codec: VideoCodecHandle(1),
                unit: Work::Software(unit),
                write: Write::Keep,
                landing: Arc::clone(landing),
                sent: std::time::Instant::now(),
            })
            .expect("the queue has room for every unit");
        }
        drop(jobs);

        let tally = Tally::default();
        decode_thread::<Refuses>(queue, &pending::Unsettled::default(), Some(&tally));
        assert_eq!(tally.0.load(std::sync::atomic::Ordering::Relaxed), 4, "one report per unit");
        for landing in &landings {
            assert!(
                landing.picture_landed(|picture| matches!(picture, Picture::Software(p)
                    if p.plane(0).is_some_and(|y| (y.width, y.height) == (64, 48)))),
                "every unit lands a 64x48 picture from dav1d"
            );
        }
    }

    /// A per-plane target whose planes are all surfaces gets its picture from the decode thread,
    /// written into each plane's surface before the picture lands -- so nothing is left for the
    /// render thread, and a reader of the surfaces that waited for the landing sees the frame.
    #[test]
    #[cfg(target_os = "macos")]
    fn the_decode_thread_writes_a_per_plane_target_into_its_surfaces() {
        use crate::surface::{PixelFormat as SurfaceFormat, Surface};
        let stream = include_bytes!("testdata/testsrc-64x48.ivf");
        let rest = &stream[32..];
        let len = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
        let key = rest[12..12 + len].to_vec();
        let job = |codec, write, landing: &Arc<pending::Landing>| Job {
            codec: VideoCodecHandle(codec),
            unit: Work::Software(SoftwareUnit {
                bytes: key.clone(),
                replay: None,
                pixels: Some(PixelFormat::Planar420),
            }),
            write,
            landing: Arc::clone(landing),
            sent: std::time::Instant::now(),
        };
        let extents = [(64, 48), (32, 24), (32, 24)];
        let surfaces: Vec<Arc<Surface>> = extents
            .iter()
            .map(|&(w, h)| {
                Arc::new(Surface::plain(w, h, SurfaceFormat::R8, None).expect("a plane surface"))
            })
            .collect();
        let planes = surfaces
            .iter()
            .zip(extents)
            .enumerate()
            .map(|(index, (s, (width, height)))| PlaneWrite {
                surface: Arc::clone(s) as Arc<dyn Held>,
                index,
                block_bytes: 1,
                width,
                height,
            })
            .collect();
        let (kept, written) = (pending::Landing::new(), pending::Landing::new());
        let (jobs, queue) = std::sync::mpsc::sync_channel(2);
        jobs.send(job(1, Write::Keep, &kept)).expect("room");
        jobs.send(job(2, Write::PlaneSurfaces { planes, layout: TargetFormat::Iyuv }, &written))
            .expect("room");
        drop(jobs);
        decode_thread::<Refuses>(queue, &pending::Unsettled::default(), None);

        assert!(written.written(), "the picture went into the surfaces on the decode thread");
        for (index, (surface, (w, h))) in surfaces.iter().zip(extents).enumerate() {
            let mut rows = vec![0u8; (w * h) as usize];
            assert_eq!(surface.read_rows(&mut rows, w as usize, h), h, "plane {index}: every row");
            assert!(
                kept.picture_landed(|picture| {
                    let locked = picture.lock().expect("a software picture maps");
                    let plane = locked.plane(index).expect("the picture has the plane");
                    (0..h).all(|y| {
                        plane.row(y).is_some_and(|row| {
                            row[..w as usize] == rows[(y * w) as usize..((y + 1) * w) as usize]
                        })
                    })
                }),
                "plane {index} holds the picture's plane"
            );
        }
    }

    /// A codec the guest created has to survive into the journal, and stop existing when it is
    /// destroyed.
    ///
    /// This is the regression a restored context died on: the creates were retained nowhere, so
    /// a rebuilt context was asked to begin a frame on a decode target it had never been given,
    /// poisoned itself, and never told the guest -- which went on submitting into a surface pool
    /// the host had stopped writing.
    #[test]
    #[cfg(target_os = "macos")]
    fn a_video_create_is_retained_until_its_destroy() {
        let support = decode::Support::probe();
        assert!(support.decodes(decode::Codec::H264), "the host decodes H.264 in hardware");

        let mut video = Video::default();
        let wire = [0xc0u32, 0xffee];
        let codec = VideoCodec {
            handle: VideoCodecHandle(9),
            profile: Profile::H264Main as u32,
            // Bitstream decode, the only entrypoint served.
            entrypoint: 1,
            chroma_format: 0,
            level: 0,
            width: 640,
            height: 480,
            max_references: None,
        };
        video
            .create_codec(
                Retained::new(crate::vrend::journal::Seq::default(), &wire),
                &codec,
                Some(&support),
                false,
            )
            .expect("an advertised profile at a sane extent");

        let kept: Vec<&[u32]> =
            video.retained().flat_map(|at| at.chunks.iter().map(Vec::as_slice)).collect();
        assert_eq!(kept, vec![&wire[..]], "the create is what a rebuild replays");

        // And the retention is the record's, not a map beside it: the destroy takes it along
        // with no second container to remember to prune.
        video.destroy_codec(VideoCodecHandle(9));
        assert_eq!(video.retained().count(), 0, "a destroyed codec retains nothing");
    }
}
