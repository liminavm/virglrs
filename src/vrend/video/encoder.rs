// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! Hardware video encode: what a guest asks for, and the thread that gets it coded.
//!
//! The encoder itself is the embedder's ([`Encoders`]). A host encoder is shared by the whole
//! machine and can take it down, so which one runs, where, under what limits and with which
//! settings is a policy this crate has no part in. What is here is the protocol's half: reading and
//! checking the guest's request, taking the frame as it was when the guest asked, waiting for it to
//! be drawn, and handing back coded bytes or a failure.
//!
//! **The source is copied when the command runs.** The guest's driver waits for nothing before it
//! draws into a surface it has just asked to have encoded, so the frame has to be taken then. The
//! copy is made by the GPU, after everything drawn before it and before everything drawn after,
//! which no wait taken later could promise. It also lets go of the guest's resources: nothing an
//! encode reads can be freed under it.
//!
//! **The guest's memory is written by the render thread.** The encode thread leaves its answer in a
//! [`Landing`], and the context that asked writes it into the guest's pages, before any fence that
//! covers it retires. That thread is the one that sees a resource go, so a buffer the guest has
//! freed is one the answer is never written to.
//!
//! **Every frame is answered.** A fence waits for the landing, so an encoder that says nothing would
//! hold the guest's desktop still: [`Encoder::encode`] has to return, whatever became of the frame.

use std::mem::ManuallyDrop;
use std::num::NonZeroU32;
use std::sync::mpsc::{Receiver, SendError, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use super::bitstream::NalUnits;
use super::{Profile, h264};
use crate::budget::Classic;
use crate::surface::Surface;
use crate::vrend::egl::{self, ThreadDisplay, Version, Winsys};
use crate::vrend::features::{Feature, Features};
use crate::vrend::gl::gles::{GL_NO_ERROR, GL_TEXTURE_2D};
use crate::vrend::gl::{Fence, Gl, TextureName};
use crate::vrend::resource::{self, Planes};
use crate::vrend::waiter::wait_out;

// ---- what the embedder gives ----

/// Where encoders come from: the embedder's side of hardware encoding.
///
/// Given in [`Callbacks`](crate::embedder::Callbacks). Without one, or with one that offers
/// nothing, a guest is told of no encoder and every command that wants one is refused.
pub trait Encoders: Send + Sync {
    /// What can be encoded, or `None` for nothing. Asked once, as the renderer comes up, and only
    /// where the answer is what the guest is told: it is not told again.
    fn offer(&self) -> Option<Offer>;

    /// Start encoding one stream. Called on the encode thread, and again for the same guest codec
    /// whenever its stream changes shape or its encoder was lost. May refuse, and must not take
    /// long to: the frame that needed it fails, and the next one asks again.
    fn open(&self, stream: &Stream) -> Result<Box<dyn Encoder>, Unavailable>;
}

/// One stream's encoder. Dropping it ends the stream.
pub trait Encoder: Send {
    /// Encode one frame, and return its access unit: Annex B, with the parameter sets in front of
    /// an IDR.
    ///
    /// **Has to return in bounded time, whatever the encoder does**: a guest's fences wait for it.
    /// After [`Lost::Stream`] this encoder is dropped, and the picture's surface is never used
    /// again, since whoever stopped answering may still be reading it.
    fn encode(&mut self, picture: &Picture<'_>) -> Result<Vec<u8>, Lost>;
}

/// The largest picture that will be taken, for H.264: the one codec there is a path for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Offer {
    pub max_width: u32,
    pub max_height: u32,
}

/// What stays the same for the whole of a stream.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Stream {
    pub profile: h264::H264Profile,
    /// The picture's extent, cropped to what is shown. Both even, and within the [`Offer`].
    pub width: u32,
    pub height: u32,
}

/// What the guest asked the stream to cost. A target and nothing more: how it is met is the
/// embedder's to choose.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rate {
    pub bits_per_second: NonZeroU32,
    /// Frames per second, as a fraction.
    pub frames: (NonZeroU32, NonZeroU32),
}

/// One frame to encode.
pub struct Picture<'a> {
    /// The frame: a two-plane 4:2:0 surface, limited range, of the stream's extent. Nothing writes
    /// it until [`Encoder::encode`] returns.
    pub surface: &'a Surface,
    /// Whether the access unit has to be an IDR. One that is not is a failed frame.
    pub key: bool,
    pub rate: Rate,
    /// The most bytes the guest has room for. An access unit past it is a failed frame, never a
    /// shortened one.
    pub room: usize,
}

/// Why no encoder could be opened. For the log.
#[derive(Clone, Debug)]
pub struct Unavailable(pub String);

/// What a frame that was not encoded took with it. The reason is for the log.
#[derive(Clone, Debug)]
pub enum Lost {
    /// This frame. The encoder goes on, from an IDR.
    Frame(String),
    /// The encoder with it. The next frame asks for another.
    Stream(String),
}

// ---- what the guest asks ----

/// `virgl_h264_enc_picture_desc`'s length, and the most of a descriptor an encode reads.
pub const DESCRIPTOR_BYTES: usize = 2556;

/// `struct virgl_video_encode_feedback`: a status byte, three reserved, and the coded size.
pub const FEEDBACK_BYTES: usize = 8;

/// The most an encoded frame is given room for, however large the guest's buffer is: two raw
/// frames' worth of the largest picture any [`Offer`] makes sense of.
const MOST_ROOM: usize = 32 << 20;

/// One frame as the guest described it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Request {
    pub stream: Stream,
    /// Where in the surface the picture starts, in luma samples: what is cropped off the left and
    /// the top. Even both ways, as the extent is.
    pub origin: (u32, u32),
    pub key: bool,
    pub rate: Rate,
}

/// Why a frame the protocol allows is not one this build encodes. The frame fails and the context
/// lives: a program asking for more than it was offered is told so in its feedback.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Unserved {
    ShortDescriptor,
    /// `picture_type` is a B frame, a skipped frame or no type at all.
    PictureType(u8),
    /// `rate_ctrl_method` is constant QP or a mode never offered.
    RateControl(u8),
    NoBitrate,
    NoFrameRate,
    Crop,
    OddExtent,
    TooLarge,
}

impl std::fmt::Display for Unserved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Unserved::ShortDescriptor => f.write_str("its descriptor is cut short"),
            Unserved::PictureType(t) => write!(f, "picture type {t} is not served"),
            Unserved::RateControl(m) => write!(f, "rate control method {m} is not served"),
            Unserved::NoBitrate => f.write_str("no target bitrate"),
            Unserved::NoFrameRate => f.write_str("no frame rate"),
            Unserved::Crop => f.write_str("the crop leaves no picture"),
            Unserved::OddExtent => f.write_str("a 4:2:0 picture has even sides"),
            Unserved::TooLarge => f.write_str("larger than the encoder takes"),
        }
    }
}

impl Request {
    /// Read the fields of `virgl_h264_enc_picture_desc` that are honoured, for a frame of `codec`.
    ///
    /// Only these. A program directs every detail of a picture through VA-API -- references,
    /// slices, motion search -- and the host's encoder makes those choices itself, so they are not
    /// even read. The offsets are the C struct's.
    pub fn read(desc: &[u8], codec: &Codec, offer: &Offer) -> Result<Request, Unserved> {
        const CROPPING: usize = 268; // then left, right, top, bottom
        const RATE: usize = 324; // rate_ctrl[0], the only temporal layer there is
        const PICTURE_TYPE: usize = 2548;
        if desc.len() < DESCRIPTOR_BYTES {
            return Err(Unserved::ShortDescriptor);
        }
        let u32_at = |at: usize| {
            u32::from_le_bytes(desc[at..at + 4].try_into().expect("a slice of four bytes"))
        };
        // `enum pipe_h2645_enc_picture_type`. An I frame that is not an IDR cannot be asked of an
        // encoder that offers only "a key frame", and an IDR is one.
        let key = match desc[PICTURE_TYPE] {
            0 => false,
            2 | 3 => true,
            other => return Err(Unserved::PictureType(other)),
        };
        // `enum pipe_h2645_enc_rate_control_method`: constant and variable bitrate, with and
        // without frame skipping. Both are a target to an encoder that is given one.
        match desc[RATE + 60] {
            1..=4 => {}
            other => return Err(Unserved::RateControl(other)),
        }
        let bits_per_second = NonZeroU32::new(u32_at(RATE)).ok_or(Unserved::NoBitrate)?;
        let frames = NonZeroU32::new(u32_at(RATE + 8))
            .zip(NonZeroU32::new(u32_at(RATE + 12)))
            .ok_or(Unserved::NoFrameRate)?;
        let (origin, (width, height)) = if u32_at(CROPPING) == 0 {
            ((0, 0), codec.extent)
        } else {
            // 7.4.2.1.1: in units of two luma samples each way, for 4:2:0 progressive. Where the
            // picture starts, and how much of it there is.
            let cropped = |extent: u32, before: usize, after: usize| {
                let before = u32_at(CROPPING + before).checked_mul(2)?;
                let after = u32_at(CROPPING + after).checked_mul(2)?;
                let left = extent.checked_sub(before.checked_add(after)?)?;
                (left > 0).then_some((before, left))
            };
            let (x, width) = cropped(codec.extent.0, 4, 8).ok_or(Unserved::Crop)?;
            let (y, height) = cropped(codec.extent.1, 12, 16).ok_or(Unserved::Crop)?;
            ((x, y), (width, height))
        };
        if width % 2 != 0 || height % 2 != 0 {
            return Err(Unserved::OddExtent);
        }
        if width > offer.max_width || height > offer.max_height {
            return Err(Unserved::TooLarge);
        }
        Ok(Request {
            stream: Stream { profile: codec.profile, width, height },
            origin,
            key,
            rate: Rate { bits_per_second, frames },
        })
    }
}

/// The feedback a frame ends with: `virgl_video_encode_feedback`, for an access unit of `coded`
/// bytes or for a failure, which always says size zero.
pub fn feedback(coded: Option<u32>) -> [u8; FEEDBACK_BYTES] {
    /// `VIRGL_VIDEO_ENCODE_STAT_SUCCESS` and `_FAILURE`.
    const SUCCESS: u8 = 2;
    const FAILURE: u8 = 3;
    let mut out = [0; FEEDBACK_BYTES];
    out[0] = if coded.is_some() { SUCCESS } else { FAILURE };
    out[4..].copy_from_slice(&coded.unwrap_or(0).to_le_bytes());
    out
}

// ---- the answer ----

/// One frame's answer, shared by the encode thread that gives it, the fence waiter that waits for
/// it and the render thread that writes it into guest memory.
pub struct Landing {
    stage: Mutex<Stage>,
    landed: Condvar,
}

enum Stage {
    InFlight,
    /// The access unit, or `None` for a frame that failed. Emptied by the one who delivers it.
    Landed(Option<Vec<u8>>),
}

impl Landing {
    fn new() -> Arc<Landing> {
        Arc::new(Landing { stage: Mutex::new(Stage::InFlight), landed: Condvar::new() })
    }

    /// The answer to a frame that never went anywhere. It takes its turn like any other, so that
    /// answers reach the guest in the order it asked.
    pub fn failed() -> Arc<Landing> {
        let landing = Landing::new();
        landing.land(None);
        landing
    }

    fn land(&self, coded: Option<Vec<u8>>) {
        *self.lock() = Stage::Landed(coded);
        self.landed.notify_all();
    }

    pub fn is_landed(&self) -> bool {
        matches!(*self.lock(), Stage::Landed(_))
    }

    /// Block until the frame is answered. Consumes nothing.
    pub fn wait(&self) {
        let mut stage = self.lock();
        while matches!(*stage, Stage::InFlight) {
            stage = self.landed.wait(stage).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// The access unit of a frame that has landed, for the one delivery it gets.
    pub fn take(&self) -> Option<Vec<u8>> {
        match &mut *self.lock() {
            Stage::InFlight => unreachable!("only a landed frame is delivered"),
            Stage::Landed(coded) => coded.take(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Stage> {
        // Whole at every moment, so a panic under the lock takes nothing from whoever is next.
        self.stage.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A frame's answer, while it is owed. Dropped without one it is a failure, whatever dropped it: a
/// panic may unwind here, since that is the embedder's profile to choose, and a fence that waits for
/// a frame nobody has any more would hold the guest for good.
struct Owed(Arc<Landing>);

impl Owed {
    fn land(self, coded: Option<Vec<u8>>) {
        self.0.land(coded);
    }
}

impl Drop for Owed {
    fn drop(&mut self) {
        if !self.0.is_landed() {
            self.0.land(None);
        }
    }
}

// ---- the codec ----

/// An encoding codec the guest created.
pub struct Codec {
    profile: h264::H264Profile,
    /// The extent it was created with, which is the picture's rounded up to whole macroblocks.
    extent: (u32, u32),
    /// Its stream on the encode thread, from the first frame on: a guest that only looks at what
    /// there is -- GStreamer makes a codec per profile as it registers -- opens no encoder.
    stream: Option<Lease>,
    /// Frames refused or failed in a row, so that a run of them is one message and not sixty a
    /// second.
    refused: u32,
}

impl Codec {
    /// `None` for a profile that has no encoder here.
    pub fn new(profile: Profile, extent: (u32, u32)) -> Option<Codec> {
        let profile = h264::H264Profile::of(profile)?;
        Some(Codec { profile, extent, stream: None, refused: 0 })
    }

    /// Whether to say why a frame was refused: the first of a run is said, and the rest are the
    /// same thing again.
    pub fn refuse(&mut self) -> bool {
        self.refused = self.refused.saturating_add(1);
        self.refused == 1
    }

    pub fn accept(&mut self) {
        self.refused = 0;
    }
}

/// One stream's place on the encode thread. The thread keeps the encoder; dropping this ends it.
struct Lease {
    key: StreamKey,
    jobs: Sender<Message>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        // Refused only once the thread is gone, and it closed every stream as it went.
        let _gone = self.jobs.send(Message::Close(self.key));
    }
}

/// A stream by a name of this side's own: a guest's codec handle is used again.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct StreamKey(u64);

// ---- the service ----

/// How many frames may be waiting for the encoder. A program that keeps several in flight never
/// reaches it; past it the render thread waits for the oldest, as it does for a codec's decodes.
const QUEUE_DEPTH: usize = 4;

/// How many refused frames one context may have waiting for their turn to be told so. They take no
/// place in the queue, so nothing else holds back a guest that sends them behind a slow one. Past
/// this a frame fails out of its turn, which a program that waits for its frames never sees.
pub const MOST_OWED: usize = 64;

/// Two planes of GL textures and the surface they are cut from: where a frame is copied to, and
/// what the encoder reads.
struct Staging {
    planes: Planes,
    extent: (u32, u32),
}

/// The copies between uses, and the places in the queue. Shared by the two threads.
#[derive(Default)]
struct Shared {
    idle: Mutex<Vec<Staging>>,
    queued: Mutex<usize>,
    room: Condvar,
}

impl Shared {
    fn idle(&self) -> MutexGuard<'_, Vec<Staging>> {
        self.idle.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Take a place in the queue, waiting for one if there is none.
    fn place(self: &Arc<Self>) -> Place {
        let mut queued = self.queued.lock().unwrap_or_else(PoisonError::into_inner);
        while *queued >= QUEUE_DEPTH {
            queued = self.room.wait(queued).unwrap_or_else(PoisonError::into_inner);
        }
        *queued += 1;
        Place(Arc::clone(self))
    }
}

/// One frame's place in the queue, given back when dropped.
struct Place(Arc<Shared>);

impl Drop for Place {
    fn drop(&mut self) {
        *self.0.queued.lock().unwrap_or_else(PoisonError::into_inner) -= 1;
        self.0.room.notify_one();
    }
}

struct Job {
    key: StreamKey,
    request: Request,
    source: Staging,
    /// Signalled once the copy has been made. `None` where the driver gave no sync and the copy
    /// was finished instead.
    drawn: Option<Drawn>,
    room: usize,
    landing: Owed,
    place: Place,
}

/// A copy's fence, on its way to the thread that spends it. A [`Fence`] dropped unspent panics, which
/// under a panic is an abort; the jobs a dying thread leaves are dropped by it, and with no context to
/// spend theirs in. Those few are leaked, once, since no thread comes after.
struct Drawn(ManuallyDrop<Fence>);

impl Drawn {
    fn into_fence(self) -> Fence {
        ManuallyDrop::into_inner(self.0)
    }
}

enum Message {
    Encode(Box<Job>),
    Close(StreamKey),
    Stop,
}

/// The renderer's encode thread, what it is given to work with, and what the guest is offered.
///
/// One thread for every stream: there is one encoder in the machine, and the streams would only
/// wait for each other inside it.
pub struct Service {
    encoders: Arc<dyn Encoders>,
    offer: Offer,
    shared: Arc<Shared>,
    /// Started by the first frame.
    thread: Option<Thread>,
    streams: u64,
}

/// Why a frame fails once the encode thread has.
const GONE: &str = "the encode thread is gone, and no more video is encoded";

struct Thread {
    jobs: Sender<Message>,
    handle: std::thread::JoinHandle<()>,
}

/// What a frame needs from the renderer to be taken: the GL that copies it, and where a context
/// for the encode thread comes from.
#[derive(Clone, Copy)]
pub struct Around<'a> {
    pub gl: &'a Gl,
    pub winsys: &'a Winsys,
    pub version: Version,
    /// The context every other shares with.
    pub share: &'a egl::Context,
    pub budget: &'a Classic,
}

/// One plane of a frame to encode: a texture, and as much of it as is picture.
#[derive(Clone, Copy)]
pub struct Source {
    pub name: TextureName,
    pub width: u32,
    pub height: u32,
}

impl Service {
    /// The service over what the embedder gave, or `None` where there is nothing to offer: no
    /// encoder, or a host GL that cannot put a frame where an encoder can read it. The guest is
    /// offered what this can serve and nothing it could only refuse.
    pub fn new(encoders: Option<&Arc<dyn Encoders>>, features: &Features) -> Option<Service> {
        let encoders = encoders?;
        // The surface a frame is copied into is a composite target's, so one is there exactly when
        // the other is.
        if !features.adopts_iosurfaces() || !features.has(Feature::copy_image) {
            eprintln!(
                "[virglrs] vrend: this host's GL cannot give a video encoder its frames; none is \
                 offered"
            );
            return None;
        }
        // Last, so that being asked means being passed on to the guest.
        let offer = encoders.offer()?;
        eprintln!(
            "[virglrs] vrend: video encode H.264, up to {}x{}",
            offer.max_width, offer.max_height
        );
        Some(Service {
            encoders: Arc::clone(encoders),
            offer,
            shared: Arc::default(),
            thread: None,
            streams: 0,
        })
    }

    pub fn offer(&self) -> &Offer {
        &self.offer
    }

    /// Take one frame: copy it as it stands and queue the copy. The answer lands in what this
    /// returns; the error is why there is nothing to wait for.
    ///
    /// The caller has the context that draws the frame current, with a texture unit to spare
    /// active, so that the copy falls between what that context drew before and what it draws next.
    pub fn encode(
        &mut self,
        around: Around<'_>,
        codec: &mut Codec,
        request: Request,
        source: [Source; 2],
        room: usize,
    ) -> Result<Arc<Landing>, String> {
        let (width, height) = (request.stream.width, request.stream.height);
        let (x, y) = request.origin;
        // Where the picture is in each plane, and its extent there. Chroma has half of both.
        let wants = [([x, y], [width, height]), ([x / 2, y / 2], [width / 2, height / 2])];
        let short = |have: &Source, ([x, y], [w, h]): ([u32; 2], [u32; 2])| {
            // The request holds each sum to the codec's extent.
            have.width < x + w || have.height < y + h
        };
        if source.iter().zip(wants).any(|(have, want)| short(have, want)) {
            return Err(format!(
                "a {width}x{height} picture at {x},{y} out of a {}x{} surface",
                source[0].width, source[0].height
            ));
        }
        let jobs = self.start(around)?;
        // Before the copy is chosen: a place being given back is what puts one in the idle list.
        let place = self.shared.place();
        let staging = self.staging(around, (width, height))?;
        let gl = around.gl;
        gl.drain_errors();
        let copies = source.into_iter().zip(staging.planes.textures(gl)).zip(wants);
        for ((from, to), (at, extent)) in copies {
            let ([x, y], [w, h]) = (at.map(|v| v as i32), extent.map(|v| v as i32));
            gl.copy_image_sub_data(
                from.name,
                GL_TEXTURE_2D,
                0,
                [x, y, 0],
                to,
                GL_TEXTURE_2D,
                0,
                [0; 3],
                [w, h, 1],
            );
        }
        let error = gl.drain_errors();
        if error != GL_NO_ERROR {
            self.shared.idle().push(staging);
            return Err(format!("the driver would not copy the frame (GL error {error:#x})"));
        }
        let drawn = gl.fence();
        if drawn.is_none() {
            gl.finish();
        }
        let key = match &codec.stream {
            Some(lease) => lease.key,
            None => {
                self.streams += 1;
                let key = StreamKey(self.streams);
                codec.stream = Some(Lease { key, jobs: jobs.clone() });
                key
            }
        };
        let landing = Landing::new();
        let job = Job {
            key,
            request,
            source: staging,
            drawn: drawn.map(|fence| Drawn(ManuallyDrop::new(fence))),
            room: room.min(MOST_ROOM),
            landing: Owed(Arc::clone(&landing)),
            place,
        };
        if let Err(SendError(back)) = jobs.send(Message::Encode(Box::new(job))) {
            if let Message::Encode(job) = back {
                self.shared.idle().push(job.source);
                job.drawn.into_iter().for_each(|drawn| gl.fence_delete(drawn.into_fence()));
            }
            return Err(GONE.into());
        }
        Ok(landing)
    }

    /// The way into the encode thread, which the first frame starts. One that ended is not started
    /// again: only a panic ends it, and nothing says the next frame would do better.
    fn start(&mut self, around: Around<'_>) -> Result<Sender<Message>, String> {
        if let Some(thread) = &self.thread {
            if thread.handle.is_finished() {
                return Err(GONE.into());
            }
            return Ok(thread.jobs.clone());
        }
        let Around { gl, winsys, version, share, budget, .. } = around;
        let display = winsys
            .thread_display()
            .ok_or("the embedder's GL contexts cannot be used on another thread")?;
        let context = winsys
            .create_context(version, Some(share))
            .map_err(|e| format!("no GL context for the encode thread ({e})"))?;
        let gl = Gl::new(winsys.procs(), gl.api());
        let (jobs, queue) = std::sync::mpsc::channel();
        let (encoders, shared) = (Arc::clone(&self.encoders), Arc::clone(&self.shared));
        let handle = budget
            .threads()
            .start("virglrs-encode".into(), move || {
                run(&queue, &*encoders, &shared, &display, &context, &gl);
            })
            .map_err(|e| format!("no encode thread ({e})"))?;
        self.thread = Some(Thread { jobs: jobs.clone(), handle });
        Ok(jobs)
    }

    /// A surface to copy a frame of `extent` into: one that has been given back, or a new one.
    fn staging(&self, around: Around<'_>, extent: (u32, u32)) -> Result<Staging, String> {
        let mut idle = self.shared.idle();
        if let Some(at) = idle.iter().position(|s| s.extent == extent) {
            return Ok(idle.swap_remove(at));
        }
        // What is left is of a size this stream does not have, and streams are few: it goes.
        for old in idle.drain(..) {
            old.discard(around.gl);
        }
        drop(idle);
        let Around { winsys, budget, .. } = around;
        let planes = resource::staging_planes(winsys, budget, extent)
            .ok_or("no surface to copy the frame into")?;
        Ok(Staging { planes, extent })
    }
}

impl Drop for Service {
    /// Every frame queued is answered before this returns, so that no fence is left waiting.
    fn drop(&mut self) {
        if let Some(Thread { jobs, handle }) = self.thread.take() {
            // Neither is there to hear of a thread that panicked. It answered every frame it had
            // as it went, and said itself what was wrong.
            let _gone = jobs.send(Message::Stop);
            let _panicked = handle.join();
        }
    }
}

impl Staging {
    /// Let the surface and its textures go. Whatever else holds the surface keeps it.
    fn discard(self, gl: &Gl) {
        for name in self.planes.into_textures().into_iter().flatten() {
            gl.delete_texture(name);
        }
    }
}

// ---- the encode thread ----

fn run(
    queue: &Receiver<Message>,
    encoders: &dyn Encoders,
    shared: &Shared,
    display: &ThreadDisplay,
    context: &egl::Context,
    gl: &Gl,
) {
    // Returning lets the queue go, and every frame in it fails, as those to come do.
    if let Err(e) = display.make_current(context) {
        eprintln!("[virglrs] video encode: the encode thread has no GL ({e}); nothing is encoded");
        return;
    }
    let _current = Current(display);
    let mut streams: crate::Map<StreamKey, Running> = crate::Map::default();
    let clear = |shared: &Shared| {
        let idle = std::mem::take(&mut *shared.idle());
        idle.into_iter().for_each(|s| s.discard(gl));
    };
    while let Ok(message) = queue.recv() {
        match message {
            Message::Encode(job) => {
                let Job { key, request, source, drawn, room, landing, place } = *job;
                if let Some(drawn) = drawn.map(Drawn::into_fence) {
                    wait_out(gl, &drawn);
                    gl.fence_delete(drawn);
                }
                let picture = Picture {
                    surface: source.planes.surface(),
                    key: request.key,
                    rate: request.rate,
                    room,
                };
                let running = streams.entry(key).or_insert_with(|| Running::new(request.stream));
                let ran = running.encode(encoders, &request.stream, picture);
                match ran.reads {
                    Reads::Done => shared.idle().push(source),
                    Reads::Perhaps => source.discard(gl),
                }
                // The place before the answer: a guest woken by the answer finds room for the next.
                drop(place);
                landing.land(ran.coded);
            }
            Message::Close(key) => {
                streams.remove(&key);
                if streams.is_empty() {
                    clear(shared);
                }
            }
            Message::Stop => break,
        }
    }
    drop(streams);
    clear(shared);
}

/// The encode thread's context being current, until this is dropped, by a panic too.
struct Current<'a>(&'a ThreadDisplay);

impl Drop for Current<'_> {
    fn drop(&mut self) {
        if let Err(e) = self.0.release_current() {
            eprintln!("[virglrs] video encode: the encode thread's context was not let go ({e})");
        }
    }
}

/// One stream on the encode thread.
struct Running {
    stream: Stream,
    encoder: Option<Box<dyn Encoder>>,
    /// Whether the next access unit has to be an IDR whatever the guest asks for: at the start,
    /// where a restored guest goes on asking for frames that predict from ones this encoder never
    /// saw, and after any frame the guest did not get, which the encoder has predicted from and the
    /// guest's stream does not hold.
    owes_key: bool,
    failing: bool,
}

/// Whether somebody may still be reading a frame's surface.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Reads {
    Done,
    Perhaps,
}

struct Ran {
    coded: Option<Vec<u8>>,
    reads: Reads,
}

impl Running {
    fn new(stream: Stream) -> Running {
        Running { stream, encoder: None, owes_key: true, failing: false }
    }

    /// Encode one frame of `stream`, starting an encoder if there is none for it.
    fn encode(&mut self, encoders: &dyn Encoders, stream: &Stream, picture: Picture<'_>) -> Ran {
        let (outcome, reads) = self.attempt(encoders, stream, picture);
        self.owes_key = outcome.is_err();
        match outcome {
            Ok(coded) => {
                if std::mem::take(&mut self.failing) {
                    eprintln!("[virglrs] video encode: frames are being encoded again");
                }
                Ran { coded: Some(coded), reads }
            }
            Err(why) => {
                if !std::mem::replace(&mut self.failing, true) {
                    eprintln!("[virglrs] video encode: a frame was not encoded: {why}");
                }
                Ran { coded: None, reads }
            }
        }
    }

    fn attempt(
        &mut self,
        encoders: &dyn Encoders,
        stream: &Stream,
        mut picture: Picture<'_>,
    ) -> (Result<Vec<u8>, String>, Reads) {
        if self.stream != *stream {
            // Before the next is asked for: there may be room for one only.
            self.encoder = None;
            self.stream = *stream;
            self.owes_key = true;
        }
        let encoder = match &mut self.encoder {
            Some(encoder) => encoder,
            none => match encoders.open(stream) {
                Ok(encoder) => none.insert(encoder),
                Err(Unavailable(why)) => return (Err(format!("no encoder: {why}")), Reads::Done),
            },
        };
        picture.key |= self.owes_key;
        match encoder.encode(&picture) {
            Ok(coded) => (acceptable(coded, &picture), Reads::Done),
            Err(Lost::Frame(why)) => (Err(why), Reads::Done),
            Err(Lost::Stream(why)) => {
                self.encoder = None;
                self.owes_key = true;
                (Err(why), Reads::Perhaps)
            }
        }
    }
}

/// Hold an access unit to what was asked for. What the encoder says of it is not enough: a guest
/// that is told a frame is a key frame seeks to it.
fn acceptable(coded: Vec<u8>, picture: &Picture<'_>) -> Result<Vec<u8>, String> {
    if coded.len() > picture.room {
        return Err(format!("{} bytes, for a buffer of {}", coded.len(), picture.room));
    }
    let Some(units) = NalUnits::new(&coded) else {
        return Err("the encoder's output is not framed as Annex B".into());
    };
    let kinds: Vec<u8> = units.map(|nal| nal.unit[0] & 0x1f).collect();
    let (sps, pps, idr) = (kinds.contains(&7), kinds.contains(&8), kinds.contains(&5));
    if !idr && !kinds.contains(&1) {
        return Err("the encoder's output has no picture in it".into());
    }
    if picture.key && !idr {
        return Err("an IDR was asked for and another frame came back".into());
    }
    if idr && !(sps && pps) {
        return Err("an IDR came back without its parameter sets".into());
    }
    Ok(coded)
}

#[cfg(test)]
mod tests;
