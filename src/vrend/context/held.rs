// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! The buffers and images a sub-context has bound, written as the commands that bind them.
//!
//! A rebuild needs these as they stand, and the sub-context already holds them for its draws. The
//! last commands that set them would be a second copy, one that says what was sent rather than
//! what is held, and a copy to keep on nearly every draw.

use super::*;
use crate::vrend::proto::{ShaderBuffer, ShaderImage};

/// `m` as a set writes it: every slot from 0 up to the highest one held, the empty ones as `None`.
fn table<T: Copy>(m: &BTreeMap<u32, T>, mut there: impl FnMut(&T) -> bool) -> Vec<Option<T>> {
    let n = m.keys().next_back().map_or(0, |s| s + 1);
    (0..n).map(|s| m.get(&s).copied().filter(|v| there(v))).collect()
}

fn buffers(slots: Vec<Option<Ssbo>>) -> Vec<ShaderBuffer> {
    slots
        .into_iter()
        .map(|b| match b {
            Some(b) => {
                ShaderBuffer { offset: b.offset, length: b.length, resource: Some(b.resource) }
            }
            None => ShaderBuffer { offset: 0, length: 0, resource: None },
        })
        .collect()
}

impl ImageView {
    /// The image as a guest names it. A buffer's range is the one the host's texel limit left of
    /// what the guest asked for, and what was asked for past it was never bound.
    fn wire(&self) -> ShaderImage {
        let (layer_offset, level_size) = match self.span {
            ImageSpan::Bytes { offset, size } => (offset, size),
            ImageSpan::Layers { level, first, last } => (first | (last << 16), level),
        };
        ShaderImage {
            format: self.format,
            access: self.access,
            layer_offset,
            level_size,
            resource: self.resource,
        }
    }
}

impl SubContext {
    /// The commands that bind what this sub-context holds, in a fresh one; empty when it holds
    /// nothing. A slot whose resource `there` does not answer for is left empty: the guest freed
    /// it, and naming it would cost the slots beside it.
    ///
    /// They name resources and no objects, so they have no place of their own among the creates.
    pub(super) fn held(&self, mut there: impl FnMut(ResourceHandle) -> bool) -> Vec<u32> {
        let mut wire = Vec::new();
        let mut say = |cmd: Command<'_>| encode::encode(&cmd, &mut wire);
        if !self.vbos.is_empty() {
            let vbos = self
                .vbos
                .iter()
                .map(|b| VertexBuffer { resource: b.resource.filter(|r| there(*r)), ..*b });
            say(Command::SetVertexBuffers(vbos.collect()));
        }
        if let Some(ib) = self.ib.filter(|ib| there(ib.resource)) {
            say(Command::SetIndexBuffer(Some(ib)));
        }
        for i in 0..ShaderStage::COUNT {
            let stage = ShaderStage::from_wire(i as u32).expect("an index below the count");
            for (index, u) in &self.ubos[i] {
                if there(u.resource) {
                    say(Command::SetUniformBuffer {
                        stage,
                        index: *index,
                        offset: u.offset,
                        length: u.length,
                        resource: Some(u.resource),
                    });
                }
            }
            let ssbos = table(&self.ssbos[i], |b| there(b.resource));
            if !ssbos.is_empty() {
                let buffers = buffers(ssbos);
                say(Command::SetShaderBuffers { stage, start_slot: 0, buffers });
            }
            let images = table(&self.images[i], |v| there(v.resource));
            if !images.is_empty() {
                let images = images.iter().map(|v| v.map(|v| v.wire())).collect();
                say(Command::SetShaderImages { stage, start_slot: 0, images });
            }
        }
        let abos = table(&self.abos, |b| there(b.resource));
        if !abos.is_empty() {
            say(Command::SetAtomicBuffers { start_slot: 0, buffers: buffers(abos) });
        }
        wire
    }
}
