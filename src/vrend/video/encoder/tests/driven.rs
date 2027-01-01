// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! Frames driven through an encoder that answers from a script: one stream on its own, and then the
//! whole path from the wire to the guest's pages.

use std::sync::mpsc;
use std::time::Duration;

use super::*;
use crate::metal::PlanarFormat;

/// An access unit of these NAL types, padded to `len` bytes with a byte that is `fill`.
fn unit(kinds: &[u8], len: usize, fill: u8) -> Vec<u8> {
    let mut out = Vec::new();
    for kind in kinds {
        out.extend_from_slice(&[0, 0, 0, 1, 0x60 | kind]);
    }
    out.resize(len.max(out.len()), fill);
    out
}

fn idr(len: usize, fill: u8) -> Vec<u8> {
    unit(&[7, 8, 5], len, fill)
}

fn delta(len: usize, fill: u8) -> Vec<u8> {
    unit(&[1], len, fill)
}

// ---- one stream ----

/// What the encoder was asked, as it was asked it.
#[derive(Clone, PartialEq, Eq, Debug)]
enum Said {
    Opened(u32, u32),
    /// A frame, whether as a key frame, and one byte of each of its planes.
    Frame {
        key: bool,
        luma: u8,
        chroma: u8,
    },
    Closed,
}

/// Encoders that answer from a script, and say what they were asked.
struct Script {
    /// Each frame waits for its answer here, so a test decides how long a frame takes.
    answers: Mutex<Receiver<Result<Vec<u8>, Lost>>>,
    said: Sender<Said>,
    offer: Option<Offer>,
}

/// The test's end of a [`Script`].
struct Prompter {
    answer: Sender<Result<Vec<u8>, Lost>>,
    said: Receiver<Said>,
}

fn script(offer: Option<Offer>) -> (Encoding, Prompter) {
    let (answer, answers) = mpsc::channel();
    let (say, said) = mpsc::channel();
    let script = Script { answers: Mutex::new(answers), said: say, offer };
    (Encoding(Arc::new(script)), Prompter { answer, said })
}

impl Prompter {
    fn will(&self, answer: Result<Vec<u8>, Lost>) {
        self.answer.send(answer).expect("the script is alive");
    }

    /// The next thing the encoder was asked.
    fn hears(&self) -> Said {
        self.said.recv_timeout(Duration::from_secs(20)).expect("the encoder was asked")
    }
}

/// The loss that has the encoder panic instead of reporting one.
const PANIC: &str = "the script says to panic";

struct Encoding(Arc<Script>);

impl Encoders for Encoding {
    fn offer(&self) -> Option<Offer> {
        self.0.offer
    }

    fn open(&self, stream: &Stream) -> Result<Box<dyn Encoder>, Unavailable> {
        let _ = self.0.said.send(Said::Opened(stream.width, stream.height));
        Ok(Box::new(Playing(Arc::clone(&self.0))))
    }
}

struct Playing(Arc<Script>);

impl Encoder for Playing {
    fn encode(&mut self, picture: &Picture<'_>) -> Result<Vec<u8>, Lost> {
        // The name is all an encoder has to tell the samples' range by.
        assert_eq!(picture.surface.planar_format(), Some(PlanarFormat::BiPlanar420Video));
        let first = |plane| picture.surface.read_plane_row(plane, 0).expect("a plane")[0];
        let said = Said::Frame { key: picture.key, luma: first(0), chroma: first(1) };
        let _ = self.0.said.send(said);
        let answer = self.0.answers.lock().expect("one frame at a time").recv();
        // A test that ended, or failed, answers nothing more and must not hang on its teardown.
        let answer = answer.unwrap_or_else(|_| Err(Lost::Stream("the test is over".into())));
        if matches!(&answer, Err(Lost::Frame(why)) if why == PANIC) {
            panic!("{PANIC}");
        }
        answer
    }
}

impl Drop for Playing {
    fn drop(&mut self) {
        let _ = self.0.said.send(Said::Closed);
    }
}

/// One stream driven as the encode thread drives it, without the thread.
struct Alone {
    encoding: Encoding,
    prompter: Prompter,
    running: Running,
    surface: Surface,
}

impl Alone {
    fn new() -> Alone {
        let (encoding, prompter) = script(Some(OFFER));
        let surface = Surface::planar(64, 32, PlanarFormat::BiPlanar420Video, None)
            .expect("a two-plane surface");
        Alone { encoding, prompter, running: Running::new(Alone::stream(64)), surface }
    }

    fn stream(width: u32) -> Stream {
        Stream { profile: h264::H264Profile::Main, width, height: 32 }
    }

    /// One frame of a stream `width` wide, that the encoder answers with `answer`.
    fn frame(&mut self, width: u32, key: bool, answer: Result<Vec<u8>, Lost>) -> Ran {
        self.prompter.will(answer);
        let picture = Picture { surface: &self.surface, key, rate: rate(), room: 256 };
        self.running.encode(&self.encoding, &Alone::stream(width), picture)
    }

    /// Whether the last frame was asked for as a key frame, past whatever came before it.
    fn asked_for_key(&self) -> bool {
        loop {
            if let Said::Frame { key, .. } = self.prompter.hears() {
                return key;
            }
        }
    }
}

/// The encoder has nothing to predict the first frame from, whatever the guest asks for -- which
/// after a restore is a P frame. The same goes for the one after any frame the guest did not get.
#[test]
fn a_stream_starts_with_an_idr_and_starts_again_after_a_lost_frame() {
    let mut s = Alone::new();
    assert_eq!(s.frame(64, false, Ok(idr(64, 1))).coded, Some(idr(64, 1)));
    assert!(s.asked_for_key(), "the first");
    assert_eq!(s.frame(64, false, Ok(delta(64, 2))).coded, Some(delta(64, 2)));
    assert!(!s.asked_for_key(), "the second is what the guest asked for");

    let lost = s.frame(64, false, Err(Lost::Frame("dropped".into())));
    assert_eq!(lost.coded, None);
    assert_eq!(lost.reads, Reads::Done, "the encoder is done with the surface");
    assert!(!s.asked_for_key());
    assert!(s.frame(64, false, Ok(idr(64, 3))).coded.is_some());
    assert!(s.asked_for_key(), "the one after a loss");
}

/// What the encoder returns is held to what it was asked for, and a frame it fails that way is
/// lost like any other.
#[test]
fn an_access_unit_that_is_not_what_was_asked_for_is_a_failed_frame() {
    let mut s = Alone::new();
    assert!(s.frame(64, true, Ok(idr(256, 1))).coded.is_some(), "exactly the room there is");
    let bad = [
        ("one byte past the room", idr(257, 1)),
        ("a P frame for an IDR", delta(64, 1)),
        ("an IDR without its PPS", unit(&[7, 5], 64, 1)),
        ("no picture", unit(&[7, 8], 64, 1)),
        ("not Annex B", vec![1; 64]),
        ("nothing", Vec::new()),
    ];
    for (what, bytes) in bad {
        assert_eq!(s.frame(64, true, Ok(bytes)).coded, None, "{what}");
    }
    assert!(s.frame(64, false, Ok(idr(64, 1))).coded.is_some(), "and the next is encoded");
}

/// An encoder that is lost takes the surface it was reading with it, and the next frame gets
/// another encoder, from an IDR.
#[test]
fn a_lost_encoder_is_replaced_and_its_surface_is_not_used_again() {
    let mut s = Alone::new();
    assert!(s.frame(64, true, Ok(idr(64, 1))).coded.is_some());
    let lost = s.frame(64, false, Err(Lost::Stream("no answer".into())));
    assert_eq!((lost.coded, lost.reads), (None, Reads::Perhaps));
    assert_eq!(s.prompter.hears(), Said::Opened(64, 32));
    assert!(s.asked_for_key());
    assert!(!s.asked_for_key());
    assert_eq!(s.prompter.hears(), Said::Closed);
    assert!(s.frame(64, false, Ok(idr(64, 2))).coded.is_some());
    assert_eq!(s.prompter.hears(), Said::Opened(64, 32));
    assert!(s.asked_for_key());
}

/// There may be room for one encoder only, so the old one goes before the new one is asked for.
#[test]
fn a_stream_that_changes_shape_closes_its_encoder_before_it_opens_another() {
    let mut s = Alone::new();
    assert!(s.frame(64, true, Ok(idr(64, 1))).coded.is_some());
    assert!(s.frame(32, false, Ok(idr(64, 1))).coded.is_some());
    let heard: Vec<Said> = (0..5).map(|_| s.prompter.hears()).collect();
    assert!(matches!(
        heard[..],
        [
            Said::Opened(64, 32),
            Said::Frame { key: true, .. },
            Said::Closed,
            Said::Opened(32, 32),
            Said::Frame { key: true, .. },
        ]
    ));
}

// ---- the whole path, from the wire to the guest's pages ----

mod guest {
    use super::*;
    use crate::abi::{GuestIov, VmmPtr};
    use crate::config::{CapsetId, Config};
    use crate::embedder::Embedder;
    use crate::fence::FenceSink;
    use crate::ids::{ClientFenceId, ContextId, FenceId, ResourceHandle, RingIdx};
    use crate::renderer::{Capset, Renderer};
    use crate::venus::context::Submitted;
    use crate::vrend::encode::encode;
    use crate::vrend::pipe::{TextureTarget, TransferDirection};
    use crate::vrend::proto::{
        Box3, Command, Format, Object, ObjectHandle, Surface, Transfer, VideoBuffer,
        VideoBufferHandle, VideoCodec, VideoCodecHandle,
    };
    use crate::vrend::resource::{Args as ClassicArgs, Bind, ResourceFlags};

    const W: u32 = 64;
    const H: u32 = 32;
    const LUMA: u32 = 1;
    const CHROMA: u32 = 2;
    const DESCRIPTOR: u32 = 3;
    const FEEDBACK: u32 = 4;
    const CODED: u32 = 5;
    /// The coded buffer's size. Its pages run past it, as a guest kernel's do.
    const ROOM: u32 = 1000;
    const PAGE: usize = 4096;
    const VERTEX_BUFFER: Bind = Bind(1 << 4);

    struct Fences(Sender<u64>);

    impl FenceSink for Fences {
        fn context_fence(&mut self, _: ContextId, _: RingIdx, fence: FenceId) {
            let _ = self.0.send(fence.0);
        }
        fn present_fence(&mut self, _: FenceId) {}
        fn global_fence(&mut self, fence: ClientFenceId) {
            let _ = self.0.send(u64::from(fence.0));
        }
    }

    /// A guest with one context, one NV12 picture, one encoding codec and the buffers a frame
    /// needs, over a renderer whose encoder is a [`Script`].
    struct Guest {
        // Before `r`: a test that fails with a frame unanswered lets the encoder go by dropping
        // this, and the renderer waits for the encoder as it goes.
        prompter: Prompter,
        r: Renderer,
        retired: Receiver<u64>,
        pages: Vec<(u32, Box<[u8; PAGE]>)>,
    }

    fn ctx() -> ContextId {
        ContextId::new(1).expect("not zero")
    }

    fn handle(n: u32) -> ResourceHandle {
        ResourceHandle::new(n).expect("not zero")
    }

    fn format(name: &str) -> Format {
        (0..1024)
            .filter_map(Format::from_wire)
            .find(|f| f.describe().is_some_and(|d| d.name == name))
            .unwrap_or_else(|| panic!("no format {name}"))
    }

    fn codec(entrypoint: u32) -> Command<'static> {
        Command::CreateVideoCodec(VideoCodec {
            handle: VideoCodecHandle(1),
            profile: 9,
            entrypoint,
            chroma_format: 1,
            level: 41,
            width: W,
            height: H,
            max_references: Some(1),
        })
    }

    fn frame(source: u32, coded: u32, feedback: u32) -> Command<'static> {
        Command::EncodeBitstream {
            codec: VideoCodecHandle(1),
            source: VideoBufferHandle(source),
            destination: handle(coded),
            descriptor: handle(DESCRIPTOR),
            feedback: handle(feedback),
        }
    }

    impl Guest {
        /// A renderer and a context, with nothing made in it yet.
        fn bare(offer: Option<Offer>) -> Guest {
            let (encoding, prompter) = script(offer);
            let (tx, retired) = mpsc::channel();
            let mut embedder = Embedder::new(Box::new(Fences(tx)));
            embedder.callbacks.encoders = Some(Arc::new(encoding));
            let mut r = Renderer::new(embedder, Config { vrend: true, ..Config::default() })
                .expect("vrend comes up");
            r.context_create(ctx(), CapsetId::Virgl2, "va".into()).expect("a context");
            Guest { r, prompter, retired, pages: Vec::new() }
        }

        /// One that has the resources of a frame, and no codec.
        fn furnished(offer: Option<Offer>) -> Guest {
            let mut g = Guest::bare(offer);
            let texture = Bind(Bind::SAMPLER_VIEW.0 | Bind::RENDER_TARGET.0);
            g.resource(LUMA, TextureTarget::Texture2d, "R8_UNORM", texture, (W, H));
            g.resource(CHROMA, TextureTarget::Texture2d, "R8G8_UNORM", texture, (W / 2, H / 2));
            g.buffer(DESCRIPTOR, Bind::CUSTOM, DESCRIPTOR_BYTES as u32);
            g.buffer(FEEDBACK, Bind::CUSTOM, FEEDBACK_BYTES as u32);
            g.buffer(CODED, VERTEX_BUFFER, ROOM);
            g
        }

        fn new() -> Guest {
            let mut g = Guest::furnished(Some(OFFER));
            assert!(g.run(&[codec(4), g.picture()]), "a codec and a picture");
            g.asks_for(3);
            g
        }

        fn resource(
            &mut self,
            n: u32,
            target: TextureTarget,
            format_name: &str,
            bind: Bind,
            extent: (u32, u32),
        ) {
            self.resource_with(n, target, format_name, bind, extent, ResourceFlags::default());
        }

        fn resource_with(
            &mut self,
            n: u32,
            target: TextureTarget,
            format_name: &str,
            bind: Bind,
            (width, height): (u32, u32),
            flags: ResourceFlags,
        ) {
            let mut page = Box::new([0u8; PAGE]);
            let iov = vec![GuestIov { base: VmmPtr(page.as_mut_ptr().cast()), len: PAGE }];
            let args = ClassicArgs {
                target,
                format: format(format_name),
                bind,
                width,
                height,
                depth: 1,
                array_size: 1,
                last_level: 0,
                nr_samples: 0,
                flags,
            };
            self.r.resource_create(handle(n), args, iov).expect("a resource");
            self.r.ctx_attach_resource(ctx(), handle(n));
            self.pages.push((n, page));
        }

        fn buffer(&mut self, n: u32, bind: Bind, size: u32) {
            self.resource(n, TextureTarget::Buffer, "R8_UNORM", bind, (size, 1));
        }

        fn picture(&self) -> Command<'static> {
            Command::CreateVideoBuffer(VideoBuffer {
                handle: VideoBufferHandle(1),
                format: format("Y8_U8V8_420_UNORM").wire(),
                width: W,
                height: H,
                planes: vec![handle(LUMA), handle(CHROMA)],
            })
        }

        fn page(&mut self, n: u32) -> &mut [u8; PAGE] {
            &mut self.pages.iter_mut().rfind(|(it, _)| *it == n).expect("its pages").1
        }

        /// Run a batch. Whether the context survived it.
        fn run(&mut self, commands: &[Command]) -> bool {
            let mut wire = Vec::new();
            commands.iter().for_each(|command| encode(command, &mut wire));
            let wire: Vec<u8> = wire.iter().flat_map(|d| d.to_le_bytes()).collect();
            matches!(self.r.submit_cmd(ctx(), &wire), Ok(Submitted::Done))
        }

        /// Write the descriptor of the frames to come.
        fn asks_for(&mut self, picture_type: u8) {
            let desc = descriptor(picture_type);
            self.page(DESCRIPTOR)[..desc.len()].copy_from_slice(&desc);
        }

        fn transfer(n: u32, (w, h): (u32, u32), direction: TransferDirection) -> Command<'static> {
            let region = Box3 { x: 0, y: 0, z: 0, width: w as i32, height: h as i32, depth: 1 };
            Command::Transfer3d {
                transfer: Transfer {
                    resource: handle(n),
                    level: 0,
                    usage: 0,
                    stride: 0,
                    layer_stride: 0,
                    region,
                },
                offset: 0,
                direction,
            }
        }

        /// Fill the picture's planes with one byte each.
        fn paint(&mut self, luma: u8, chroma: u8) {
            self.page(LUMA).fill(luma);
            self.page(CHROMA).fill(chroma);
            let up = TransferDirection::ToHost;
            assert!(self.run(&[
                Guest::transfer(LUMA, (W, H), up),
                Guest::transfer(CHROMA, (W / 2, H / 2), up),
            ]));
        }

        /// What mesa sends for a frame: the three commands, in one batch.
        fn encodes(&mut self) -> bool {
            let (codec, target) = (VideoCodecHandle(1), VideoBufferHandle(1));
            self.page(FEEDBACK)[..FEEDBACK_BYTES].fill(0);
            self.run(&[
                Command::BeginFrame { codec, target },
                frame(1, CODED, FEEDBACK),
                Command::EndFrame { codec, target },
            ])
        }

        fn fence(&mut self, id: u64) {
            self.r.context_create_fence(ctx(), RingIdx(0), FenceId(id)).expect("the context");
        }

        /// Serve the renderer as a VMM that watches its descriptor does, until `id` retires.
        fn waits_for(&mut self, id: u64) {
            for _ in 0..2000 {
                self.r.poll();
                match self.retired.recv_timeout(Duration::from_millis(10)) {
                    Ok(got) => return assert_eq!(got, id),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(e) => panic!("the renderer is gone: {e}"),
                }
            }
            panic!("fence {id} never retired");
        }

        fn feedback(&mut self) -> [u8; FEEDBACK_BYTES] {
            self.page(FEEDBACK)[..FEEDBACK_BYTES].try_into().expect("eight bytes")
        }

        fn encoder_bit(&self) -> bool {
            let Some(Capset::Virgl2(caps)) = self.r.capset(CapsetId::Virgl2) else {
                panic!("vrend has caps");
            };
            caps.capability_bits_v2 & crate::vrend::caps::VIDEO_ENCODE_H264 != 0
        }
    }

    /// The frame the encoder reads is the one drawn, and the guest has the bytes and their size
    /// when the fence behind the frame retires -- and not before, however long the encoder takes.
    #[test]
    fn a_frames_bytes_and_feedback_are_in_the_guests_pages_before_its_fence_retires() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        let _bell = g.r.poll_descriptor().expect("a dup").expect("a waiter");
        g.page(CODED).fill(0xee);
        g.paint(0x51, 0xa2);
        assert!(g.encodes());
        g.fence(7);
        assert_eq!(g.prompter.hears(), Said::Opened(W, H));
        assert_eq!(g.prompter.hears(), Said::Frame { key: true, luma: 0x51, chroma: 0xa2 });
        for _ in 0..20 {
            g.r.poll();
            let early = g.retired.recv_timeout(Duration::from_millis(10));
            assert!(early.is_err(), "the fence retired with the frame still being encoded");
        }
        assert_eq!(g.feedback(), [0; 8], "nothing is said of it yet");

        let coded = idr(700, 0x33);
        g.prompter.will(Ok(coded.clone()));
        g.waits_for(7);
        assert_eq!(g.feedback(), feedback(Some(700)));
        assert_eq!(g.page(CODED)[..700], coded);
        assert!(g.page(CODED)[700..].iter().all(|b| *b == 0xee), "and nothing past them");

        // The host's own copy of the buffer agrees, for a guest that reads it back.
        g.page(CODED).fill(0);
        assert!(g.run(&[Guest::transfer(CODED, (ROOM, 1), TransferDirection::FromHost)]));
        assert_eq!(g.page(CODED)[..700], coded);
    }

    /// A VMM that never took the poll descriptor is served by waiting where the fence is taken.
    #[test]
    fn a_frame_is_answered_before_its_fence_for_a_vmm_that_never_polls() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        g.prompter.will(Ok(idr(100, 1)));
        assert!(g.encodes());
        g.fence(7);
        assert_eq!(g.retired.recv_timeout(Duration::from_secs(20)), Ok(7));
        assert_eq!(g.feedback(), feedback(Some(100)));
    }

    /// A buffer the guest may map is an immutable store, which not every write reaches.
    #[test]
    fn the_hosts_copy_of_a_mappable_buffer_has_the_frame_too() {
        let _display = crate::vrend::one_display_at_a_time();
        const MAPPABLE: u32 = 6;
        let flags = ResourceFlags(ResourceFlags::MAP_PERSISTENT.0 | ResourceFlags::MAP_COHERENT.0);
        let mut g = Guest::new();
        let buffer = TextureTarget::Buffer;
        g.resource_with(MAPPABLE, buffer, "R8_UNORM", VERTEX_BUFFER, (ROOM, 1), flags);
        let coded = idr(700, 0x33);
        g.prompter.will(Ok(coded.clone()));
        assert!(g.run(&[frame(1, MAPPABLE, FEEDBACK)]));
        g.fence(1);
        g.waits_for(1);
        assert_eq!(g.feedback(), feedback(Some(700)));
        assert_eq!(g.page(MAPPABLE)[..700], coded);
        g.page(MAPPABLE).fill(0);
        assert!(g.run(&[Guest::transfer(MAPPABLE, (ROOM, 1), TransferDirection::FromHost)]));
        assert_eq!(g.page(MAPPABLE)[..700], coded, "and the host's copy agrees");
    }

    /// A picture cropped on its left and top starts there. Every sample of a plane's first rows
    /// differs from those around it, so one read says where the copy began.
    #[test]
    fn a_cropped_picture_starts_where_the_crop_says() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        let luma = |x: u32, y: u32| (x + 3 * y) as u8;
        let chroma = |x: u32, y: u32| (0x80 + x + 5 * y) as u8;
        for (y, x) in (0..H).flat_map(|y| (0..W).map(move |x| (y, x))) {
            g.page(LUMA)[(y * W + x) as usize] = luma(x, y);
        }
        for (y, x) in (0..H / 2).flat_map(|y| (0..W / 2).map(move |x| (y, x))) {
            let at = ((y * W / 2 + x) * 2) as usize;
            g.page(CHROMA)[at..at + 2].fill(chroma(x, y));
        }
        let up = TransferDirection::ToHost;
        assert!(g.run(&[
            Guest::transfer(LUMA, (W, H), up),
            Guest::transfer(CHROMA, (W / 2, H / 2), up),
        ]));
        // Eight samples off the left, two off the right, four rows off the top and six off the
        // bottom.
        for (at, v) in [(268, 1), (272, 4), (276, 1), (280, 2), (284, 3)] {
            put(g.page(DESCRIPTOR), at, v);
        }
        g.prompter.will(Ok(idr(64, 0)));
        assert!(g.encodes());
        assert_eq!(g.prompter.hears(), Said::Opened(W - 10, H - 10));
        let said = Said::Frame { key: true, luma: luma(8, 4), chroma: chroma(4, 2) };
        assert_eq!(g.prompter.hears(), said);
        g.fence(1);
        g.waits_for(1);
        assert_eq!(g.feedback(), feedback(Some(64)));
    }

    /// Refused frames take no place in the encoder's queue, so a guest can send them without end
    /// behind one that is slow. They fail in their turn up to a number, and at once past it.
    #[test]
    fn refused_frames_do_not_pile_up_behind_a_slow_one() {
        let _display = crate::vrend::one_display_at_a_time();
        const REFUSED: u32 = 6;
        let mut g = Guest::new();
        let _bell = g.r.poll_descriptor().expect("a dup").expect("a waiter");
        assert!(g.encodes(), "the slow one");
        g.buffer(REFUSED, Bind::CUSTOM, FEEDBACK_BYTES as u32);
        g.asks_for(1);
        for _ in 1..MOST_OWED {
            assert!(g.run(&[frame(1, CODED, REFUSED)]));
        }
        assert_eq!(g.page(REFUSED)[..FEEDBACK_BYTES], [0; FEEDBACK_BYTES], "behind the slow one");
        assert!(g.run(&[frame(1, CODED, REFUSED)]));
        assert_eq!(g.page(REFUSED)[..FEEDBACK_BYTES], feedback(None), "there is no more room");
        assert_eq!(g.feedback(), [0; FEEDBACK_BYTES], "which is nothing to the slow one");

        let other = ContextId::new(2).expect("not zero");
        g.r.context_create(other, CapsetId::Virgl2, "other".into()).expect("a context");
        g.r.context_create_fence(other, RingIdx(0), FenceId(8)).expect("the other context");
        g.waits_for(8);

        g.prompter.will(Ok(idr(64, 0)));
        g.fence(1);
        g.waits_for(1);
        assert_eq!(g.feedback(), feedback(Some(64)));
    }

    /// An embedder that unwinds has only the encode thread end. No fence is left waiting for it, for
    /// the frame it had or for those behind, and the renderer goes on and goes as it would.
    #[test]
    fn a_panic_on_the_encode_thread_fails_every_frame_and_holds_no_fence() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        let _bell = g.r.poll_descriptor().expect("a dup").expect("a waiter");
        for _ in 0..3 {
            assert!(g.encodes());
        }
        g.fence(1);
        g.prompter.will(Err(Lost::Frame(PANIC.into())));
        g.waits_for(1);
        assert_eq!(g.feedback(), feedback(None));
        for id in 2..4 + QUEUE_DEPTH as u64 {
            assert!(g.encodes(), "the context lives");
            g.fence(id);
            g.waits_for(id);
            assert_eq!(g.feedback(), feedback(None));
        }
        drop(g);
    }

    /// A program draws its next frame into the same surface without waiting for the encoder.
    #[test]
    fn a_picture_changed_after_the_command_is_encoded_as_it_was() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        g.paint(0x11, 0x22);
        assert!(g.encodes());
        g.paint(0x77, 0x88);
        assert!(g.encodes());
        assert_eq!(g.prompter.hears(), Said::Opened(W, H));
        assert_eq!(g.prompter.hears(), Said::Frame { key: true, luma: 0x11, chroma: 0x22 });
        g.prompter.will(Ok(idr(64, 0)));
        assert_eq!(g.prompter.hears(), Said::Frame { key: true, luma: 0x77, chroma: 0x88 });
        g.prompter.will(Ok(idr(64, 0)));
        g.fence(1);
        g.waits_for(1);
    }

    /// The other shape of a picture: one resource over one surface with both planes in it, which is
    /// what a guest makes where the host takes the format whole. A transfer writes its surface from
    /// the CPU, so the copy has to have been made by then.
    #[test]
    fn a_picture_that_is_one_two_plane_resource_is_encoded_as_it_was() {
        let _display = crate::vrend::one_display_at_a_time();
        const WHOLE: u32 = 6;
        let mut g = Guest::new();
        let texture = Bind(Bind::SAMPLER_VIEW.0 | Bind::RENDER_TARGET.0);
        let nv12 = "Y8_U8V8_420_UNORM";
        g.resource(WHOLE, TextureTarget::Texture2d, nv12, texture, (W, H));
        assert!(g.run(&[Command::CreateVideoBuffer(VideoBuffer {
            handle: VideoBufferHandle(2),
            format: format(nv12).wire(),
            width: W,
            height: H,
            planes: vec![handle(WHOLE), handle(WHOLE)],
        })]));
        let paint = |g: &mut Guest, luma: u8, chroma: u8| {
            let split = (W * H) as usize;
            g.page(WHOLE)[..split].fill(luma);
            g.page(WHOLE)[split..].fill(chroma);
            let up = TransferDirection::ToHost;
            let Command::Transfer3d { transfer, direction, .. } =
                Guest::transfer(WHOLE, (W / 2, H / 2), up)
            else {
                unreachable!()
            };
            assert!(g.run(&[
                Guest::transfer(WHOLE, (W, H), up),
                Command::Transfer3d { transfer, offset: W * H, direction },
            ]));
        };
        paint(&mut g, 0x11, 0x22);
        assert!(g.run(&[frame(2, CODED, FEEDBACK)]));
        paint(&mut g, 0x77, 0x88);
        assert_eq!(g.prompter.hears(), Said::Opened(W, H));
        assert_eq!(g.prompter.hears(), Said::Frame { key: true, luma: 0x11, chroma: 0x22 });
        g.prompter.will(Ok(idr(64, 0)));
        g.fence(1);
        g.waits_for(1);
        assert_eq!(g.feedback(), feedback(Some(64)));
    }

    /// The same picture when the guest's GPU drew it: a VA-API scaler or colour converter renders
    /// into each plane through a surface in that plane's own format, as a screen recorder does for
    /// every frame.
    #[test]
    fn a_two_plane_picture_drawn_plane_by_plane_is_encoded_and_read_back_as_drawn() {
        let _display = crate::vrend::one_display_at_a_time();
        const WHOLE: u32 = 6;
        let mut g = Guest::new();
        let texture = Bind(Bind::SAMPLER_VIEW.0 | Bind::RENDER_TARGET.0);
        let nv12 = "Y8_U8V8_420_UNORM";
        g.resource(WHOLE, TextureTarget::Texture2d, nv12, texture, (W, H));
        assert!(g.run(&[Command::CreateVideoBuffer(VideoBuffer {
            handle: VideoBufferHandle(2),
            format: format(nv12).wire(),
            width: W,
            height: H,
            planes: vec![handle(WHOLE), handle(WHOLE)],
        })]));
        let object = |n| ObjectHandle::new(n).expect("not zero");
        let surface = |n, name| Command::CreateObject {
            handle: object(n),
            object: Object::Surface(Surface {
                resource: handle(WHOLE),
                format: format(name),
                first_element_or_level: 0,
                last_element_or_layers: 0,
                samples: 0,
            }),
        };
        let clear = |n, red: u8, green: u8| {
            let unit = |byte: u8| (f32::from(byte) / 255.0).to_bits();
            [
                Command::SetFramebufferState { zsurf: None, cbufs: vec![Some(object(n))] },
                Command::Clear {
                    buffers: 1 << 2,
                    color: [unit(red), unit(green), 0, 0],
                    depth: 0.0,
                    stencil: 0,
                },
            ]
        };
        assert!(g.run(&[surface(1, "R8_UNORM"), surface(2, "R8G8_UNORM")]), "a surface a plane");
        assert!(g.run(&clear(1, 0x31, 0)));
        assert!(g.run(&clear(2, 0x42, 0x53)));
        assert!(g.run(&[frame(2, CODED, FEEDBACK)]));
        assert_eq!(g.prompter.hears(), Said::Opened(W, H));
        assert_eq!(g.prompter.hears(), Said::Frame { key: true, luma: 0x31, chroma: 0x42 });
        g.prompter.will(Ok(idr(64, 0)));
        g.fence(1);
        g.waits_for(1);

        let (luma, chroma) = ((W * H) as usize, (W * H / 2) as usize);
        let down = TransferDirection::FromHost;
        let Command::Transfer3d { transfer, direction, .. } =
            Guest::transfer(WHOLE, (W / 2, H / 2), down)
        else {
            unreachable!()
        };
        assert!(g.run(&[
            Guest::transfer(WHOLE, (W, H), down),
            Command::Transfer3d { transfer, offset: W * H, direction },
        ]));
        let page = g.page(WHOLE);
        assert!(page[..luma].iter().all(|b| *b == 0x31), "the luma plane");
        assert!(
            page[luma..luma + chroma].as_chunks::<2>().0.iter().all(|p| *p == [0x42, 0x53]),
            "the chroma plane"
        );
    }

    #[test]
    fn a_failed_frame_says_so_and_the_next_starts_with_an_idr() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        g.asks_for(0);
        let answers = [
            Ok(idr(64, 0)),
            Err(Lost::Frame("no".into())),
            // One byte more than the buffer: nothing of it may reach the guest.
            Ok(idr(ROOM as usize + 1, 0xbb)),
            Ok(idr(ROOM as usize, 0xcc)),
            Ok(delta(64, 0)),
        ];
        let expected = [Some(64), None, None, Some(ROOM), Some(64)];
        let keys = [true, false, true, true, false];
        g.prompter.said.try_iter().count();
        for (i, answer) in answers.into_iter().enumerate() {
            g.page(CODED).fill(0xee);
            g.prompter.will(answer);
            assert!(g.encodes(), "a failed frame costs nobody the context");
            g.fence(i as u64);
            g.waits_for(i as u64);
            assert_eq!(g.feedback(), feedback(expected[i]), "frame {i}");
            let written = g.page(CODED).iter().filter(|b| **b != 0xee).count();
            assert_eq!(written, expected[i].unwrap_or(0) as usize, "frame {i}");
            let key = loop {
                if let Said::Frame { key, .. } = g.prompter.hears() {
                    break key;
                }
            };
            assert_eq!(key, keys[i], "frame {i}");
        }
    }

    /// A frame that asks for what is not served fails, and says so in its turn.
    #[test]
    fn a_frame_that_is_not_served_fails_and_the_context_goes_on() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        g.asks_for(1);
        assert!(g.encodes());
        g.fence(1);
        g.waits_for(1);
        assert_eq!(g.feedback(), feedback(None));
        assert!(g.prompter.said.try_recv().is_err(), "the encoder never heard of it");
        g.asks_for(3);
        g.prompter.will(Ok(idr(64, 0)));
        assert!(g.encodes());
        g.fence(2);
        g.waits_for(2);
        assert_eq!(g.feedback(), feedback(Some(64)));
    }

    /// The guest frees the buffers of a frame in flight and its kernel gives their handles to
    /// others. Those are not the ones the answer is for.
    #[test]
    fn an_answer_is_not_written_to_a_resource_that_took_the_handle() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        assert!(g.encodes());
        for (n, bind, size) in
            [(CODED, VERTEX_BUFFER, ROOM), (FEEDBACK, Bind::CUSTOM, FEEDBACK_BYTES as u32)]
        {
            g.r.resource_unref(handle(n));
            g.page(n).fill(0xaa);
            g.buffer(n, bind, size);
            g.page(n).fill(0xbb);
        }
        g.prompter.will(Ok(idr(64, 0)));
        g.fence(1);
        g.waits_for(1);
        for n in [CODED, FEEDBACK] {
            let pages = g.pages.iter().filter(|(it, _)| *it == n);
            let kept: Vec<bool> =
                pages.zip([0xaa, 0xbb]).map(|((_, p), v)| p.iter().all(|b| *b == v)).collect();
            assert_eq!(kept, [true, true], "resource {n}, the old one and the new");
        }
    }

    /// The picture's own resources may go too: what the encoder reads is a copy.
    #[test]
    fn a_frame_outlives_its_picture_and_its_codec() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        g.paint(0x11, 0x22);
        assert!(g.encodes());
        assert!(g.run(&[
            Command::DestroyVideoBuffer(VideoBufferHandle(1)),
            Command::DestroyVideoCodec(VideoCodecHandle(1)),
        ]));
        g.r.resource_unref(handle(LUMA));
        g.r.resource_unref(handle(CHROMA));
        assert_eq!(g.prompter.hears(), Said::Opened(W, H));
        assert_eq!(g.prompter.hears(), Said::Frame { key: true, luma: 0x11, chroma: 0x22 });
        g.prompter.will(Ok(idr(64, 0)));
        assert_eq!(g.prompter.hears(), Said::Closed, "after its last frame");
        g.fence(1);
        g.waits_for(1);
        assert_eq!(g.feedback(), feedback(Some(64)));
    }

    /// More frames than the queue holds, in order, each answered with its own bytes.
    #[test]
    fn frames_past_the_queues_depth_are_all_encoded_in_order() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        const FRAMES: u8 = 3 * QUEUE_DEPTH as u8;
        for i in 0..FRAMES {
            g.prompter.will(Ok(idr(64 + usize::from(i), i)));
        }
        for i in 0..FRAMES {
            g.paint(i, 0x80 + i);
            assert!(g.encodes());
        }
        g.fence(1);
        g.waits_for(1);
        assert_eq!(g.prompter.hears(), Said::Opened(W, H));
        for i in 0..FRAMES {
            let said = Said::Frame { key: true, luma: i, chroma: 0x80 + i };
            assert_eq!(g.prompter.hears(), said);
        }
        assert_eq!(g.feedback(), feedback(Some(64 + u32::from(FRAMES) - 1)));
        assert_eq!(g.page(CODED)[..15], idr(15, 0)[..15]);
        assert_eq!(g.page(CODED)[20], FRAMES - 1, "the last frame's bytes stand");
    }

    /// The renderer goes with a frame still in the encoder, and with a fence behind it.
    #[test]
    fn a_renderer_dropped_mid_frame_answers_its_fence() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        let _bell = g.r.poll_descriptor().expect("a dup").expect("a waiter");
        assert!(g.encodes());
        g.fence(9);
        g.prompter.hears();
        let Guest { r, prompter, retired, pages } = g;
        let gone = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            drop(prompter);
        });
        drop(r);
        assert_eq!(retired.recv_timeout(Duration::from_secs(20)), Ok(9));
        gone.join().expect("the prompter's thread");
        drop(pages);
    }

    /// A snapshot is taken of memory: what the encoder owes has to be in it, fence or no fence.
    #[test]
    fn settling_for_a_snapshot_writes_the_frames_in_flight() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        g.prompter.will(Ok(idr(300, 0x44)));
        assert!(g.encodes());
        g.r.settle_video();
        assert_eq!(g.feedback(), feedback(Some(300)));
        assert_eq!(g.page(CODED)[..300], idr(300, 0x44));
    }

    /// `g`'s context in a new renderer, rebuilt from its journal over the same resources.
    fn restored(mut g: Guest, offer: Option<Offer>) -> Guest {
        let journal = g.r.journal_export(ctx()).expect("a classic context journals");
        drop(g);
        let mut to = Guest::furnished(offer);
        to.r.replay_begin(ctx()).expect("rebuilding");
        to.r.journal_restore(ctx(), &journal).expect("the journal reads");
        to.r.replay_upto(ctx(), u64::MAX).expect("the context is here");
        assert_eq!(to.r.replay_end(ctx()).expect("the context is here"), 0, "nothing is lost");
        to
    }

    /// The guest goes on asking for P frames after a resume. The encoder is a new one.
    #[test]
    fn the_first_frame_after_a_restore_is_an_idr() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        g.prompter.will(Ok(idr(64, 0)));
        assert!(g.encodes());
        g.r.settle_video();
        let mut g = restored(g, Some(OFFER));
        g.asks_for(0);
        g.paint(0x12, 0x34);
        g.prompter.will(Ok(idr(64, 0)));
        assert!(g.encodes(), "the codec is there");
        g.fence(1);
        g.waits_for(1);
        assert_eq!(g.prompter.hears(), Said::Opened(W, H));
        assert_eq!(g.prompter.hears(), Said::Frame { key: true, luma: 0x12, chroma: 0x34 });
        assert_eq!(g.feedback(), feedback(Some(64)));
    }

    /// The setting was switched off between the suspend and the resume. The guest still has its
    /// codec, and its frames fail instead of its context.
    #[test]
    fn a_codec_restored_where_there_is_no_encoder_fails_its_frames() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = restored(Guest::new(), None);
        g.asks_for(0);
        assert!(g.encodes(), "the context lives");
        g.fence(1);
        g.waits_for(1);
        assert_eq!(g.feedback(), feedback(None));
        assert!(!g.run(&[Command::CreateVideoCodec(VideoCodec {
            handle: VideoCodecHandle(2),
            profile: 9,
            entrypoint: 4,
            chroma_format: 1,
            level: 41,
            width: W,
            height: H,
            max_references: None,
        })]));
    }

    /// The bit is there with an encoder and only with one, and nothing else about the caps moves.
    #[test]
    fn an_encoder_is_advertised_only_where_there_is_one() {
        let _display = crate::vrend::one_display_at_a_time();
        let caps = |g: &Guest| g.r.capset(CapsetId::Virgl2).expect("caps").as_bytes().to_vec();
        let offered = Guest::bare(Some(OFFER));
        assert!(offered.encoder_bit());
        let with = caps(&offered);
        drop(offered);
        let refused = Guest::bare(None);
        assert!(!refused.encoder_bit());
        let without = caps(&refused);
        drop(refused);
        let r = Renderer::new(
            Embedder::new(Box::new(Fences(mpsc::channel().0))),
            Config { vrend: true, ..Config::default() },
        )
        .expect("vrend comes up");
        let plain = r.capset(CapsetId::Virgl2).expect("caps").as_bytes().to_vec();
        assert_eq!(plain, without, "an embedder with nothing to offer changes nothing");
        assert_eq!(plain.len(), with.len());
        let differ: u32 = plain.iter().zip(&with).map(|(a, b)| (a ^ b).count_ones()).sum();
        assert_eq!(differ, 1, "one bit");
    }

    /// Without an encoder the commands are refused as they are where there is none to ask.
    #[test]
    fn a_guest_that_was_offered_no_encoder_gets_none() {
        let _display = crate::vrend::one_display_at_a_time();
        assert!(!Guest::furnished(None).run(&[codec(4)]), "no codec");
        assert!(!Guest::furnished(None).run(&[frame(1, CODED, FEEDBACK)]), "and no frame");
    }

    /// What is wrong with the command, rather than with the frame, costs the context: there is no
    /// buffer to say it in, or no codec to say it of.
    #[test]
    fn a_malformed_encode_poisons_its_context_and_nothing_else() {
        let _display = crate::vrend::one_display_at_a_time();
        const SMALL: u32 = 6;
        const UNATTACHED: u32 = 7;
        type Break = (&'static str, fn(&mut Guest) -> bool);
        let broken: [Break; 9] = [
            ("no such picture", |g| g.run(&[frame(9, CODED, FEEDBACK)])),
            ("no such coded buffer", |g| g.run(&[frame(1, 99, FEEDBACK)])),
            ("no such feedback buffer", |g| g.run(&[frame(1, CODED, 99)])),
            ("one buffer for both", |g| g.run(&[frame(1, CODED, CODED)])),
            ("a texture to write into", |g| g.run(&[frame(1, LUMA, FEEDBACK)])),
            ("feedback cut short", |g| {
                g.buffer(SMALL, Bind::CUSTOM, FEEDBACK_BYTES as u32 - 1);
                g.run(&[frame(1, CODED, SMALL)])
            }),
            ("another context's buffer", |g| {
                g.buffer(UNATTACHED, VERTEX_BUFFER, ROOM);
                g.r.ctx_detach_resource(ctx(), handle(UNATTACHED));
                g.run(&[frame(1, UNATTACHED, FEEDBACK)])
            }),
            ("a codec that decodes HEVC", |g| {
                let Command::CreateVideoCodec(mut hevc) = codec(4) else { unreachable!() };
                hevc.handle = VideoCodecHandle(2);
                hevc.profile = 15;
                g.run(&[Command::CreateVideoCodec(hevc)])
            }),
            ("a codec with no extent", |g| {
                let Command::CreateVideoCodec(mut flat) = codec(4) else { unreachable!() };
                flat.handle = VideoCodecHandle(2);
                flat.height = 0;
                g.run(&[Command::CreateVideoCodec(flat)])
            }),
        ];
        for (what, run) in broken {
            let mut g = Guest::new();
            assert!(!run(&mut g), "{what}");
            assert!(g.r.context_poisoned(ctx()), "{what}");
            let other = ContextId::new(2).expect("not zero");
            g.r.context_create(other, CapsetId::Virgl2, "other".into()).expect("a context");
            assert!(!g.r.context_poisoned(other), "{what}: the renderer goes on");
        }
    }

    /// A coded buffer whose pages stop short of its size gets what fits it or a failure, never a
    /// part of a frame.
    #[test]
    fn a_frame_past_the_attached_pages_is_a_failure() {
        let _display = crate::vrend::one_display_at_a_time();
        let mut g = Guest::new();
        const WIDE: u32 = 8;
        g.buffer(WIDE, VERTEX_BUFFER, 3 * PAGE as u32);
        g.prompter.will(Ok(idr(PAGE + 1, 1)));
        assert!(g.run(&[frame(1, WIDE, FEEDBACK)]));
        g.fence(1);
        g.waits_for(1);
        assert_eq!(g.feedback(), feedback(None));
        assert!(g.page(WIDE).iter().all(|b| *b == 0), "nothing of it is written");
    }
}
