// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! What the program around the renderer gives it, handed over once as one value.
//!
//! A renderer knows when a fence retired, when a surface was minted and when a picture was
//! decoded, and not who wants to know. Those answers are the embedder's, and they arrive in
//! [`Renderer::new`](crate::renderer::Renderer::new) rather than through setters: what has to be
//! there before the first surface or the first decode cannot then be installed too late, and two
//! renderers in one process do not answer to each other's embedder.

use std::sync::Arc;

use crate::fence::FenceSink;
use crate::vrend::egl::GlContexts;
use crate::vrend::video::DecodeObserver;
use crate::vrend::video::encoder::Encoders;

/// Everything a renderer asks of the program it runs in.
pub struct Embedder {
    /// Who is told that a fence retired.
    pub fences: Box<dyn FenceSink>,
    /// Where vrend's GL contexts come from. `None` is the renderer's own surfaceless display,
    /// which is what a host with no GL of its own wants; an embedder that draws the scanout
    /// itself passes its factory, so that the names it is handed are names in its own share
    /// group. See [`GlContexts`].
    pub contexts: Option<Box<dyn GlContexts>>,
    pub callbacks: Callbacks,
}

impl Embedder {
    /// One that takes the fences, and wants and lends nothing else.
    pub fn new(fences: Box<dyn FenceSink>) -> Embedder {
        Embedder { fences, contexts: None, callbacks: Callbacks::default() }
    }
}

/// The callbacks an embedder may leave out, each with an answer for when it does.
///
/// Apart from [`Embedder`] so that a layer between the two, which brings the fence sink itself,
/// can carry the rest through without knowing what is in it.
#[derive(Clone, Default)]
pub struct Callbacks {
    /// Who minted surfaces are handed to. Without one they are minted global: see
    /// [`Publisher`](crate::metal::Publisher).
    #[cfg(target_os = "macos")]
    pub publisher: Option<Arc<dyn crate::metal::Publisher>>,
    /// The GPU that copies an embedder's own surface to present it. Without one such a surface
    /// gets no copy, and the embedder presents the surface itself.
    #[cfg(target_os = "macos")]
    pub copier: Option<Arc<dyn crate::venus::present_copy::Copier>>,
    /// Who is told that the host decoder ran.
    pub decode_observer: Option<Arc<dyn DecodeObserver>>,
    /// Where a guest's video encodes go. Without one, or with one that offers nothing, no guest is
    /// told of an encoder and none is served.
    pub encoders: Option<Arc<dyn Encoders>>,
}

/// Which callbacks are there, which is all there is to say about a trait object.
impl std::fmt::Debug for Callbacks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Callbacks");
        #[cfg(target_os = "macos")]
        s.field("publisher", &self.publisher.is_some()).field("copier", &self.copier.is_some());
        s.field("decode_observer", &self.decode_observer.is_some())
            .field("encoders", &self.encoders.is_some())
            .finish()
    }
}
