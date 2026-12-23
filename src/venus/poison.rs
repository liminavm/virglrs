// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! A context that will run nothing more, and telling its guest so.
//!
//! The guest learns it from one place: the status word of the ring it is waiting on. A context is
//! poisoned as a whole, by whichever of its streams went wrong, so every ring it has says so --
//! told on that stream's ring alone, a thread waiting on another would wait for ever for work
//! this side has already refused.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use super::ring::RingControl;
use super::ring_thread::STATUS_FATAL;

/// One context's poison: shared, one flag with many keys, never a copy per holder.
#[derive(Default)]
pub struct Poison {
    set: AtomicBool,
    /// Every ring the context has made that still stands.
    rings: Mutex<Vec<Weak<RingControl>>>,
}

impl Poison {
    pub fn is_set(&self) -> bool {
        self.set.load(Ordering::Acquire)
    }

    /// Poison the context, and tell the guest on every ring.
    ///
    /// It waits for nothing a caller could be holding: the lock is a leaf, held for a word written
    /// to each ring. A ring's thread can call it, which has no lock it may block on.
    pub fn set(&self) {
        self.set.store(true, Ordering::Release);
        for ring in self.rings.lock().expect("the poison lock is a leaf").iter() {
            if let Some(ring) = ring.upgrade() {
                ring.set_bits(STATUS_FATAL);
            }
        }
    }

    /// The flag alone, for a decoder to set in the middle of a batch. The batch ends in
    /// [`Poison::set`], which is what tells the rings.
    pub fn mid_batch(&self) -> &AtomicBool {
        &self.set
    }

    /// Tell this ring too, from now on.
    pub fn watch(&self, ring: &Arc<RingControl>) {
        let mut rings = self.rings.lock().expect("the poison lock is a leaf");
        rings.retain(|r| r.strong_count() > 0);
        rings.push(Arc::downgrade(ring));
        // Under the lock, so a poison either finds the ring in the list or is found here.
        if self.is_set() {
            ring.set_bits(STATUS_FATAL);
        }
    }
}
