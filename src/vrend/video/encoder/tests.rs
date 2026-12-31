// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

use super::*;

/// What needs a frame to encode, and so a two-plane surface, which is minted on macOS only.
#[cfg(target_os = "macos")]
mod driven;

const OFFER: Offer = Offer { max_width: 3840, max_height: 2160 };

/// A descriptor as mesa's virgl driver fills one for a program that asks for constant bitrate.
fn descriptor(picture_type: u8) -> Vec<u8> {
    let mut desc = vec![0u8; DESCRIPTOR_BYTES];
    let mut put = |at: usize, v: u32| desc[at..at + 4].copy_from_slice(&v.to_le_bytes());
    put(324, 4_000_000);
    put(328, 6_000_000);
    put(332, 30);
    put(336, 1);
    desc[384] = 3;
    desc[2548] = picture_type;
    desc
}

fn put(desc: &mut [u8], at: usize, v: u32) {
    desc[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn codec(width: u32, height: u32) -> Codec {
    Codec::new(Profile::H264Main, (width, height)).expect("H.264 is encoded")
}

fn rate() -> Rate {
    let n = |v| NonZeroU32::new(v).expect("not zero");
    Rate { bits_per_second: n(4_000_000), frames: (n(30), n(1)) }
}

// ---- the descriptor ----

/// The offsets read are the C struct's: measured with `offsetof` over `virgl_video_hw.h`.
#[test]
fn a_descriptor_is_read_for_its_picture_its_rate_and_its_crop() {
    let mut desc = descriptor(3);
    let read = Request::read(&desc, &codec(1920, 1088), &OFFER).expect("an ordinary frame");
    assert!(read.key);
    assert_eq!(read.rate, rate());
    assert_eq!((read.stream.width, read.stream.height), (1920, 1088));
    assert_eq!(read.stream.profile, h264::H264Profile::Main);

    // 1080 rows out of 68 macroblocks: four pairs of rows off the bottom.
    put(&mut desc, 268, 1);
    put(&mut desc, 284, 4);
    let read = Request::read(&desc, &codec(1920, 1088), &OFFER).expect("a cropped frame");
    assert_eq!((read.stream.width, read.stream.height), (1920, 1080));

    assert_eq!(read.origin, (0, 0));

    // And off the other sides, which moves where the picture starts.
    put(&mut desc, 272, 3);
    put(&mut desc, 276, 5);
    put(&mut desc, 280, 2);
    let read = Request::read(&desc, &codec(1920, 1088), &OFFER).expect("cropped on every side");
    assert_eq!(read.origin, (6, 4));
    assert_eq!((read.stream.width, read.stream.height), (1904, 1076));

    let read = Request::read(&descriptor(0), &codec(64, 64), &OFFER).expect("a P frame");
    assert!(!read.key);
    let read = Request::read(&descriptor(2), &codec(64, 64), &OFFER).expect("an I frame");
    assert!(read.key, "an I frame is served as an IDR");
}

#[test]
fn a_descriptor_that_asks_for_what_is_not_offered_is_refused_by_name() {
    let read = |change: &dyn Fn(&mut Vec<u8>)| {
        let mut desc = descriptor(0);
        change(&mut desc);
        Request::read(&desc, &codec(640, 480), &OFFER)
    };
    assert!(read(&|_| ()).is_ok(), "the premise");
    assert_eq!(read(&|d| d.truncate(DESCRIPTOR_BYTES - 1)), Err(Unserved::ShortDescriptor));
    assert_eq!(read(&|d| d[2548] = 1), Err(Unserved::PictureType(1)), "a B frame");
    assert_eq!(read(&|d| d[2548] = 4), Err(Unserved::PictureType(4)), "a skipped frame");
    assert_eq!(read(&|d| d[384] = 0), Err(Unserved::RateControl(0)), "constant QP");
    assert_eq!(read(&|d| d[384] = 5), Err(Unserved::RateControl(5)));
    assert_eq!(read(&|d| put(d, 324, 0)), Err(Unserved::NoBitrate));
    assert_eq!(read(&|d| put(d, 332, 0)), Err(Unserved::NoFrameRate));
    assert_eq!(read(&|d| put(d, 336, 0)), Err(Unserved::NoFrameRate));
    let crop = |at: usize, v: u32| {
        read(&|d| {
            put(d, 268, 1);
            put(d, at, v);
        })
    };
    assert_eq!(crop(272, 320), Err(Unserved::Crop), "nothing left of the width");
    assert_eq!(crop(284, 240), Err(Unserved::Crop), "nothing left of the height");
    assert_eq!(crop(272, u32::MAX), Err(Unserved::Crop), "a crop that overflows");

    let sized = |w, h| Request::read(&descriptor(0), &codec(w, h), &OFFER);
    assert_eq!(sized(641, 480), Err(Unserved::OddExtent));
    assert_eq!(sized(3856, 2160), Err(Unserved::TooLarge));
    assert_eq!(sized(3840, 2176), Err(Unserved::TooLarge));
    assert!(sized(3840, 2160).is_ok());
}

// ---- the answer ----

/// A fence waits for the landing and for nothing else, so a frame that is dropped anywhere on its
/// way -- in the queue of a thread that is gone, or under a panic -- has to have been answered.
#[test]
fn a_frame_dropped_on_its_way_has_failed() {
    let landing = Landing::new();
    drop(Owed(Arc::clone(&landing)));
    assert!(landing.is_landed());
    assert_eq!(landing.take(), None);

    let (jobs, queue) = std::sync::mpsc::channel();
    let waiting: Vec<_> = (0..3).map(|_| Landing::new()).collect();
    for landing in &waiting {
        jobs.send(Owed(Arc::clone(landing))).expect("the queue is there");
    }
    let thread = std::thread::spawn(move || {
        let _taken: Owed = queue.recv().expect("three were sent");
        panic!("the encode thread's own fault");
    });
    waiting.iter().for_each(|landing| landing.wait());
    assert!(thread.join().is_err());

    let landing = Landing::new();
    Owed(Arc::clone(&landing)).land(Some(vec![7]));
    assert_eq!(landing.take(), Some(vec![7]), "an answer given stands");
}

/// A panic under the landing's lock is nobody else's.
#[test]
fn a_poisoned_landing_is_still_answered_and_read() {
    let landing = Landing::new();
    let holder = Arc::clone(&landing);
    let held = std::thread::spawn(move || {
        let _held = holder.stage.lock();
        panic!("with the lock held");
    });
    assert!(held.join().is_err());
    landing.land(None);
    landing.wait();
    assert!(landing.is_landed());
}

#[test]
fn feedback_says_a_size_only_with_success() {
    assert_eq!(feedback(Some(0x0102_0304)), [2, 0, 0, 0, 4, 3, 2, 1]);
    assert_eq!(feedback(None), [3, 0, 0, 0, 0, 0, 0, 0]);
}
