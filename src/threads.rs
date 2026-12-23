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
//! A context has a limit of its own below that one, so that one process that asks for more than it
//! could use does not leave the compositor without a thread for its next ring.
//!
//! The renderer's own threads, of which there are a fixed few, are started without this.

use std::io::{Error, ErrorKind};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::JoinHandle;

/// How many of them there may be. macOS gives a process 2048 on the smallest Macs and more on the
/// others, and a desktop session with a browser open has some dozens of rings.
const MOST: usize = 1024;

/// How many of those one context may have.
const EACH: usize = 256;

/// The right to start one. One limit however many clones there are.
#[derive(Clone)]
pub struct Threads {
    running: Arc<AtomicUsize>,
    most: usize,
    /// The limit this one is a share of.
    whole: Option<Arc<Threads>>,
}

impl Default for Threads {
    fn default() -> Threads {
        Threads::up_to(MOST)
    }
}

/// One thread's place under the limit, and under the one that is a share of, given back when the
/// thread is done, or was not started.
#[derive(Debug)]
struct Place(
    Arc<AtomicUsize>,
    #[expect(dead_code, reason = "held for its drop")] Option<Box<Place>>,
);

impl Drop for Place {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Threads {
    fn up_to(most: usize) -> Threads {
        Threads { running: Arc::default(), most, whole: None }
    }

    /// One context's share: at most [`EACH`], and no more than there are for everyone.
    pub fn share(&self) -> Threads {
        Threads {
            most: EACH.min(self.most),
            whole: Some(Arc::new(self.clone())),
            ..Threads::up_to(0)
        }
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
        let place = self.place().map_err(|most| {
            Error::new(
                ErrorKind::QuotaExceeded,
                format!("the guest already has {most} threads running here"),
            )
        })?;
        std::thread::Builder::new().name(name).spawn(move || {
            let _place = place;
            run()
        })
    }

    /// A place, or the limit that has none left.
    fn place(&self) -> Result<Place, usize> {
        let whole = self.whole.as_ref().map(|w| w.place()).transpose()?.map(Box::new);
        let before = self.running.fetch_add(1, Ordering::Relaxed);
        let place = Place(Arc::clone(&self.running), whole);
        if before < self.most { Ok(place) } else { Err(self.most) }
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

    /// One context at its limit leaves room for the next, and gives back what it had of both.
    #[test]
    fn one_context_cannot_have_them_all() {
        let all = Threads::for_test(EACH + 1);
        let (greedy, other) = (all.share(), all.share());
        let places: Vec<Place> = (0..EACH).map(|_| greedy.place().expect("room")).collect();
        assert_eq!(greedy.place().err(), Some(EACH));
        let last = other.place().expect("the other has room");
        assert_eq!(other.place().err(), Some(EACH + 1), "and then nobody has");
        drop((places, last));
        assert_eq!(all.running.load(Ordering::Relaxed), 0);
        assert_eq!(greedy.running.load(Ordering::Relaxed), 0);
    }
}
