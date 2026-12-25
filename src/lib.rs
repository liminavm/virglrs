// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! virglrs -- the Rust virglrenderer.
//!
//! The design is `docs/design.md`; the test floor is `harness/README.md`. limina's libkrun compiles
//! the crate in and calls [`renderer::Renderer`]. It also builds as a `cdylib` with the C ABI of
//! `libvirglrenderer.1.dylib` (`ffi.rs`), which the harness drives beside the C and QEMU loads.
//!
//! It serves both of the C's renderers: venus, Vulkan passed through to the host's driver
//! ([`venus`]), and vrend, a guest's GL run on the host's ([`vrend`]), with video decoding. On Linux
//! it also serves native contexts ([`drm`]).
//!
//! `unsafe` lives in the modules `CLAUDE.md` names and nowhere else, and the build says so: it is
//! denied here and allowed only at those modules' declarations. A module that starts needing it is
//! a module whose types are wrong, and the error is where that conversation starts.

#![deny(unsafe_code)]

/// The prefix every refusal is printed under, whichever renderer refused.
///
/// A poisoned context is this renderer's one fatal outcome: the guest's client keeps running,
/// nothing crashes, and the only trace is a line on stderr. That makes the line an interface,
/// and it has to be greppable by exactly one needle -- vrend and venus each used to poison in
/// their own words, so a harness checking for one spelling read the other's fatal as silence,
/// and a compositor's dead context sat in a passing test's diagnostics for days.
///
/// Whatever follows this prefix, a line carrying it means work was refused and the context it
/// names is finished. Do not print it for anything a guest can recover from.
pub const REFUSED: &str = "[virglrs] refused:";

/// A lookup table keyed by a handle, hashed rather than ordered.
///
/// These are the tables the command path walks -- a resource handle, an object handle, a
/// sub-context id -- and they are looked up several times per guest command. A `BTreeMap` answers
/// each one with a tree descent and a chain of key comparisons; measured under a live desktop
/// (15 000-fish aquarium, GNOME, vkmark) `BTreeMap` operations were **23.9%** of all time spent
/// processing guest GL commands, against 14% for the GL driver those commands exist to drive. The
/// C reaches for `_mesa_hash_table` for exactly these tables, and the choice of container is the
/// whole difference.
///
/// `FxHasher` and not the default: these keys are small integers, and SipHash's DoS resistance
/// buys nothing for a table whose keys never leave this process. Nothing outside the renderer
/// chooses them, so there is no adversary to be resistant to.
///
/// **Use this only where iteration order cannot be observed.** A `BTreeMap` here was also an
/// implicit sort, and two places leaned on it: the snapshot journal (which now sorts by `Seq`
/// explicitly in `vrend::journal::order`, as it always should have) and sub-context teardown
/// (which names its reverse-id order at the site). A table that must be walked in key order keeps
/// its `BTreeMap`, and says why.
pub type Map<K, V> = rustc_hash::FxHashMap<K, V>;

#[allow(unsafe_code)]
pub mod abi;
pub mod budget;
pub mod config;
#[cfg(target_os = "macos")]
#[path = "videotoolbox.rs"]
#[allow(unsafe_code)]
pub mod decode;
#[cfg(va)]
#[path = "vaapi.rs"]
pub mod decode;
#[cfg(not(any(target_os = "macos", va)))]
#[path = "decode_unbacked.rs"]
pub mod decode;
#[cfg(not(target_os = "macos"))]
#[allow(unsafe_code)]
pub mod dmabuf;
pub mod drm;
pub mod embedder;
pub mod fence;
#[allow(unsafe_code)]
pub mod ffi;
#[cfg(not(target_os = "macos"))]
#[allow(unsafe_code)]
pub mod gbm;
#[allow(unsafe_code)]
pub mod guest_mem;
pub mod ids;
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub mod metal;
pub mod renderer;
pub mod snapshot;
pub mod stats;
pub mod surface;
pub mod threads;
pub mod trace;
pub mod venus;
pub mod vrend;
#[allow(unsafe_code)]
pub mod vulkan;
