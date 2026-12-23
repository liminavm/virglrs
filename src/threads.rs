// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! The threads a guest has this process run, and the limit on them.
//!
//! A venus ring is a thread, and so are a queue's fences, a context's presents and a codec's
//! decodes. A guest makes as many of each as it likes, and the host starts only so many for one
//! process: past that every start fails, the VMM's own among them. So what a guest asks for is
//! counted here and refused well before the host would, and a refusal, like the host's own, is an
//! answer its caller has to give the guest -- never a panic, which would end the whole VM.
//!
//! The renderer's own threads, of which there are a fixed few, are started without this.

use std::io::{Error, ErrorKind};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::JoinHandle;

/// How many of them there may be. macOS gives a process 2048 on the smallest Macs and more on the
/// others, and a desktop session with a browser open has some dozens of rings.
const MOST: usize = 1024;

/// The right to start one. One limit however many clones there are.
#[derive(Clone)]
pub struct Threads {
    running: Arc<AtomicUsize>,
    most: usize,
}

impl Default for Threads {
    fn default() -> Threads {
        Threads::up_to(MOST)
    }
}

/// One thread's place under the limit, given back when the thread is done, or was not started.
struct Place(Arc<AtomicUsize>);

impl Drop for Place {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Threads {
    fn up_to(most: usize) -> Threads {
        Threads { running: Arc::default(), most }
    }

    /// A limit of its own, for a test that wants to reach it.
    #[cfg(test)]
    pub fn for_test(most: usize) -> Threads {
        Threads::up_to(most)
    }

    /// Start a thread for the guest, or say why there is none.
    pub fn start<T: Send + 'static>(
        &self,
        name: String,
        run: impl FnOnce() -> T + Send + 'static,
    ) -> std::io::Result<JoinHandle<T>> {
        let place = self.place().ok_or_else(|| {
            Error::new(
                ErrorKind::QuotaExceeded,
                format!("the guest already has {} threads running here", self.most),
            )
        })?;
        std::thread::Builder::new().name(name).spawn(move || {
            let _place = place;
            run()
        })
    }

    fn place(&self) -> Option<Place> {
        let before = self.running.fetch_add(1, Ordering::Relaxed);
        let place = Place(Arc::clone(&self.running));
        (before < self.most).then_some(place)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Past the limit a start is refused, whoever asks, and a thread that is done makes room.
    #[test]
    fn a_thread_past_the_limit_is_refused_until_another_is_done() {
        let threads = Threads::for_test(2);
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let first = threads.start("first".into(), move || wait.recv()).expect("the first");
        let second = threads.clone().start("second".into(), || ()).expect("the second");
        second.join().unwrap();
        let (end, held) = std::sync::mpsc::channel::<()>();
        let third = threads.start("third".into(), move || held.recv()).expect("the second is done");
        let refused = threads.clone().start("fourth".into(), || ()).expect_err("two are running");
        assert_eq!(refused.kind(), ErrorKind::QuotaExceeded);
        go.send(()).unwrap();
        first.join().unwrap().unwrap();
        threads.start("fourth".into(), || ()).expect("the first is done").join().unwrap();
        end.send(()).unwrap();
        third.join().unwrap().unwrap();
    }
}
