// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! How much fenced GL work one classic context has queued ahead of the GPU, and a bound on it.
//!
//! **Nothing else bounds it.** A classic fence is answered by taking a sync and handing it to the
//! [waiter](super::waiter), so the thread that runs guest batches never waits for the GPU. That is
//! the point of the waiter, and it holds as long as the GPU keeps up. When it does not -- a WebGL
//! page whose frames cost the GPU more than a frame's time -- the guest is told nothing, keeps
//! submitting, and the host driver queues every batch: host zink throttles only at thousands of
//! batches, and KosmicKrisp keeps a command allocator alive for each render pass until its command
//! buffer completes. Measured on wildbrush.vercel.app: ~2000 Metal command buffers in flight, a
//! 22 GB worker, the host swapping, and the virtio-gpu worker blocked for 31 s at a stretch.
//!
//! So each context counts the fences it has in the waiter's queue, and a batch for a context that
//! is at the limit waits for the oldest of them first. The wait is on the thread that runs every
//! context's batches, so it stalls them all -- but only for as long as the GPU takes to retire one
//! fence of the runaway context, instead of for as long as it takes to drain everything that
//! context was allowed to queue. The guest-side alternative, capping each client's unsignalled
//! fences in the guest kernel, would stall only the client, but only on a guest running our kernel.
//!
//! **Why a count of fences and not of GL work.** A fence is the only unit both sides can see: the
//! guest asks for one per execbuffer that touches a buffer, and the waiter knows when its work has
//! run. A context that never asks for a fence is not bounded by this, and has never been the
//! problem -- nothing it submitted could be waited for by anything, the guest included.
//!
//! **The wait is woken by more than its own fences.** The waiter also stops for this very thread:
//! it holds a fence whose parked query only the render thread can answer
//! ([`Pump`](super::waiter::Pump)), and every fence queued behind that one keeps its ticket. So a
//! wait here ends for either reason, a [`Bell`] both sides ring, and its caller answers what is
//! asked and waits again.
//!
//! **The wait gives up.** A sync that never signals would otherwise hang every context behind a
//! context that is itself hung. After `patience` the batch runs anyway and the caller is told, so
//! a stuck GPU degrades to the old unbounded behaviour rather than to a frozen worker.

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// What a held render thread sleeps on: rung when a ticket comes back, and when the waiter asks
/// for something only the render thread can do.
///
/// It counts rings, so one made between looking at the state and going to sleep is not missed.
#[derive(Clone, Default)]
pub struct Bell(Arc<(Mutex<u64>, Condvar)>);

impl Bell {
    /// Wake whoever is waiting, to look again.
    pub fn ring(&self) {
        *self.0.0.lock().expect("the bell is never held across a panic") += 1;
        self.0.1.notify_all();
    }

    /// How many rings there have been, to read before looking at what they are about.
    fn heard(&self) -> u64 {
        *self.0.0.lock().expect("the bell is never held across a panic")
    }

    /// Sleep until a ring after the first `heard`, for at most `patience`.
    fn wait_past(&self, heard: u64, patience: Duration) {
        let rings = self.0.0.lock().expect("the bell is never held across a panic");
        let _ = self
            .0
            .1
            .wait_timeout_while(rings, patience, |rings| *rings == heard)
            .expect("the bell is never held across a panic");
    }
}

struct Inner {
    /// Fences of this context the waiter holds and has not yet seen signal.
    queued: Mutex<usize>,
    bell: Bell,
}

/// One context's count of fences in flight. Cloned into whoever needs to wait on it.
#[derive(Clone)]
pub struct Gate(Arc<Inner>);

/// One fence's place in its context's count, given back when dropped.
///
/// Owned by the waiter's job, so the count cannot outlive or undercount what it describes: the job
/// is dropped exactly once, whether its fence retires, the waiter drains at teardown, or the job
/// is thrown away.
pub struct Ticket(Arc<Inner>);

/// What [`Gate::wait_below`] did.
#[derive(Debug, PartialEq, Eq)]
pub enum Waited {
    /// The context was under the limit.
    No,
    /// It was at the limit, for this long, until a fence retired.
    For(Duration),
    /// It was still at the limit when patience ran out, and the caller goes ahead regardless.
    GaveUp(Duration),
}

impl Gate {
    /// A context's count, which rings `bell` as it falls.
    pub fn new(bell: Bell) -> Gate {
        Gate(Arc::new(Inner { queued: Mutex::new(0), bell }))
    }

    /// Count one more fence in flight.
    pub fn ticket(&self) -> Ticket {
        *self.0.queued.lock().expect("the in-flight count is never held across a panic") += 1;
        Ticket(Arc::clone(&self.0))
    }

    /// How many fences are in flight now.
    pub fn queued(&self) -> usize {
        *self.0.queued.lock().expect("the in-flight count is never held across a panic")
    }

    /// Block while `limit` or more fences are in flight, for at most `patience`.
    ///
    /// `answer` is run before every sleep, and does whatever the waiter is asking of this thread;
    /// the fences counted here may be queued behind the one it is asking for.
    pub fn wait_below(&self, limit: usize, patience: Duration, mut answer: impl FnMut()) -> Waited {
        if self.queued() < limit {
            return Waited::No;
        }
        let began = Instant::now();
        loop {
            // Before looking at either: a ring after this cuts the sleep below short.
            let heard = self.0.bell.heard();
            answer();
            if self.queued() < limit {
                return Waited::For(began.elapsed());
            }
            let left = patience.saturating_sub(began.elapsed());
            if left.is_zero() {
                return Waited::GaveUp(began.elapsed());
            }
            self.0.bell.wait_past(heard, left);
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        {
            let mut queued =
                self.0.queued.lock().expect("the in-flight count is never held across a panic");
            *queued =
                queued.checked_sub(1).expect("a ticket is given back once, after it was taken");
        }
        self.0.bell.ring();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LONG: Duration = Duration::from_secs(10);

    #[test]
    fn under_the_limit_does_not_wait() {
        let gate = Gate::new(Bell::default());
        let _one = gate.ticket();
        assert_eq!(gate.wait_below(2, LONG, || ()), Waited::No);
    }

    #[test]
    fn a_ticket_given_back_counts_down() {
        let gate = Gate::new(Bell::default());
        let one = gate.ticket();
        let two = gate.ticket();
        assert_eq!(gate.queued(), 2);
        drop(one);
        drop(two);
        assert_eq!(gate.queued(), 0);
    }

    /// At the limit, the wait lasts exactly until a ticket is given back on another thread -- which
    /// is where the waiter gives them back.
    #[test]
    fn at_the_limit_waits_for_a_ticket_to_come_back() {
        let gate = Gate::new(Bell::default());
        let held = vec![gate.ticket(), gate.ticket()];
        let hold = Duration::from_millis(200);
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(hold);
            drop(held);
        });
        match gate.wait_below(2, LONG, || ()) {
            Waited::For(d) => {
                assert!(d >= hold / 2, "returned after {d:?}, before any ticket came back");
                assert!(d < LONG / 2, "slept {d:?}, through the ticket coming back");
            }
            other => panic!("expected to wait for the release, got {other:?}"),
        }
        releaser.join().expect("the releasing thread");
        assert_eq!(gate.queued(), 0);
    }

    /// What the waiter asks for while the caller sleeps is answered then, not after patience: the
    /// ticket the caller wants may only come back once it is.
    #[test]
    fn a_ring_wakes_the_wait_to_answer() {
        let bell = Bell::default();
        let gate = Gate::new(bell.clone());
        let mut held = Some(gate.ticket());
        let asked = Arc::new(Mutex::new(false));
        let asker = std::thread::spawn({
            let asked = Arc::clone(&asked);
            move || {
                std::thread::sleep(Duration::from_millis(100));
                *asked.lock().unwrap() = true;
                bell.ring();
            }
        });
        let waited = gate.wait_below(1, LONG, || {
            if *asked.lock().unwrap() {
                held.take();
            }
        });
        assert!(matches!(waited, Waited::For(_)), "answered while it waited: {waited:?}");
        asker.join().expect("the asking thread");
    }

    /// A fence that never retires must not hang the caller.
    #[test]
    fn gives_up_when_nothing_comes_back() {
        let gate = Gate::new(Bell::default());
        let _stuck = gate.ticket();
        match gate.wait_below(1, Duration::from_millis(100), || ()) {
            Waited::GaveUp(d) => assert!(d >= Duration::from_millis(100)),
            other => panic!("expected to give up, got {other:?}"),
        }
    }
}
