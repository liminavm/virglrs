// SPDX-License-Identifier: MIT
// Copyright © 2026 Gustavo Noronha Silva

//! Which descriptor updates a set's contents still come from.
//!
//! A guest may rewrite a descriptor set for as long as the set lives, and each rewrite replaces
//! what was there. Kept as commands that described the set, every update would stay in the journal
//! until the set went: a renderer that recycles its sets instead of resetting their pool grew the
//! host and every snapshot by a frame's worth of updates per frame, for ever.
//!
//! So each descriptor knows the update that last wrote it, and an update is kept while it is that
//! for some descriptor. The commands themselves are kept as sent, and replay in the order they
//! ran, so an update kept for one descriptor may write others again: whatever wrote those later is
//! kept too, and replays later.
//!
//! **A copy reads.** What it puts in the set it writes is what the set it reads held at that
//! moment, so the updates that content came from are kept for as long as the copy is, even once
//! the guest has written over them. A guest that copied back and forth between two sets for ever
//! would keep them all; none is known to.

use std::collections::{BTreeMap, BTreeSet};

use super::journal::{Entry, Live, Seq};
use super::objects::ObjectKey;

/// A run of descriptors in one binding of one set: `len` of them, from element `first`. Bytes, for
/// an inline uniform block. Never past the end of the binding: what runs on into the next one is
/// another run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Run {
    pub set: ObjectKey,
    pub binding: u32,
    pub first: u32,
    pub len: u32,
}

/// What one `vkUpdateDescriptorSets` did: every write, and then every copy in turn, as the
/// descriptors it read and the ones it wrote.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Update {
    pub writes: Vec<Run>,
    pub copies: Vec<(Vec<Run>, Vec<Run>)>,
}

struct Kept {
    entry: Entry,
    /// How many runs of descriptors this was the last to write.
    holds: usize,
    /// The updates this one copied from the results of.
    needs: BTreeSet<Seq>,
    /// How many kept updates have this one in their `needs`.
    needed: usize,
}

/// Every update some descriptor's contents still come from.
#[derive(Default)]
pub(super) struct Updates {
    kept: BTreeMap<Seq, Kept>,
    /// Per binding, runs that do not overlap, by where each starts: where it ends, and which
    /// update wrote it last.
    last: BTreeMap<(ObjectKey, u32), BTreeMap<u32, (u32, Seq)>>,
}

impl Updates {
    pub fn len(&self) -> usize {
        self.kept.len()
    }

    /// The commands kept, in the order they ran.
    pub fn entries(&self) -> impl Iterator<Item = &Entry> {
        self.kept.values().map(|k| &k.entry)
    }

    /// Keep `entry`, which did `update`, and drop every update it leaves nothing of.
    pub fn add(&mut self, entry: Entry, update: &Update) {
        let by = entry.seq;
        self.kept.insert(by, Kept { entry, holds: 0, needs: BTreeSet::new(), needed: 0 });
        // Looked at once the whole command is in: a copy may read what the same command goes on
        // to write over.
        let mut touched = vec![by];
        for run in &update.writes {
            self.write(run, by, &mut touched);
        }
        for (from, to) in &update.copies {
            let sources: BTreeSet<Seq> = from.iter().flat_map(|run| self.writers(run)).collect();
            for source in sources {
                // A descriptor of this command's own comes with the command.
                if source != by && self.update(by).needs.insert(source) {
                    self.update(source).needed += 1;
                }
            }
            for run in to {
                self.write(run, by, &mut touched);
            }
        }
        self.drop_unused(touched);
    }

    /// Drop what is kept only for sets that are gone. A key that has stopped resolving never
    /// resolves again, so nothing dropped here could have been wanted later.
    pub fn compact(&mut self, live: &dyn Live) {
        let mut touched = Vec::new();
        let gone: Vec<(ObjectKey, u32)> =
            self.last.keys().filter(|(set, _)| !live.holds(*set)).copied().collect();
        for binding in gone {
            for (_, by) in self.last.remove(&binding).into_iter().flat_map(BTreeMap::into_values) {
                self.update(by).holds -= 1;
                touched.push(by);
            }
        }
        self.drop_unused(touched);
    }

    /// The updates the contents of a live set come from: what [`Updates::compact`] would leave.
    pub fn standing(&self, live: &dyn Live) -> BTreeSet<Seq> {
        let mut queue: Vec<Seq> = self
            .last
            .iter()
            .filter(|((set, _), _)| live.holds(*set))
            .flat_map(|(_, runs)| runs.values().map(|(_, by)| *by))
            .collect();
        let mut standing = BTreeSet::new();
        while let Some(seq) = queue.pop() {
            if standing.insert(seq) {
                queue.extend(&self.kept[&seq].needs);
            }
        }
        standing
    }

    fn update(&mut self, seq: Seq) -> &mut Kept {
        self.kept
            .get_mut(&seq)
            .expect("an update that wrote a descriptor last, or fed one, is kept")
    }

    /// The updates that last wrote any descriptor of `run`.
    fn writers(&self, run: &Run) -> Vec<Seq> {
        let Some(runs) = self.last.get(&(run.set, run.binding)) else {
            return Vec::new();
        };
        overlapping(runs, run).into_iter().map(|(_, _, by)| by).collect()
    }

    /// Make `by` the last to have written `run`, noting in `touched` who that takes it from.
    fn write(&mut self, run: &Run, by: Seq, touched: &mut Vec<Seq>) {
        if run.len == 0 {
            return;
        }
        let (first, end) = (run.first, run.first + run.len);
        let runs = self.last.entry((run.set, run.binding)).or_default();
        let old = overlapping(runs, run);
        for &(start, _, _) in &old {
            runs.remove(&start);
        }
        // What is left of a run on either side is still its writer's.
        let mut left = Vec::new();
        for &(start, stop, was) in &old {
            if start < first {
                runs.insert(start, (first, was));
                left.push(was);
            }
            if stop > end {
                runs.insert(end, (stop, was));
                left.push(was);
            }
        }
        runs.insert(first, (end, by));
        for was in left {
            self.update(was).holds += 1;
        }
        for (_, _, was) in old {
            self.update(was).holds -= 1;
            touched.push(was);
        }
        self.update(by).holds += 1;
    }

    /// Drop each of `suspects` that nothing holds any more, and then whatever only it needed.
    fn drop_unused(&mut self, mut suspects: Vec<Seq>) {
        while let Some(seq) = suspects.pop() {
            if self.kept.get(&seq).is_some_and(|k| k.holds == 0 && k.needed == 0) {
                let dropped = self.kept.remove(&seq).expect("looked up just above");
                for source in dropped.needs {
                    self.update(source).needed -= 1;
                    suspects.push(source);
                }
            }
        }
    }
}

/// The runs that share a descriptor with `run`, as where each starts, where it ends and who wrote
/// it. They do not overlap each other, so walking back from the last that starts before `run` ends
/// finds them all by the first that ends before it starts.
fn overlapping(runs: &BTreeMap<u32, (u32, Seq)>, run: &Run) -> Vec<(u32, u32, Seq)> {
    runs.range(..run.first + run.len)
        .rev()
        .take_while(|(_, (end, _))| *end > run.first)
        .map(|(start, (end, by))| (*start, *end, *by))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SETS: usize = 3;
    const SLOTS: usize = 8;

    /// Every set's descriptors, as who last wrote each: the update, and which of its descriptors.
    type World = [[Option<(u64, u32)>; SLOTS]; SETS];

    struct LiveSets(Vec<ObjectKey>);
    impl Live for LiveSets {
        fn holds(&self, key: ObjectKey) -> bool {
            self.0.contains(&key)
        }

        fn importable(&self, _: crate::ids::ResourceHandle) -> bool {
            true
        }
    }

    /// What a driver does with the update of `seq`.
    fn run(world: &mut World, sets: &[ObjectKey], seq: u64, update: &Update) {
        let at = |r: &Run| {
            let set = sets.iter().position(|k| *k == r.set).expect("a set of ours");
            (r.first..r.first + r.len).map(move |i| (set, i as usize))
        };
        let mut n = 0;
        for w in &update.writes {
            for (set, i) in at(w) {
                world[set][i] = Some((seq, n));
                n += 1;
            }
        }
        for (from, to) in &update.copies {
            let read: Vec<_> = from.iter().flat_map(at).map(|(set, i)| world[set][i]).collect();
            for ((set, i), value) in to.iter().flat_map(at).zip(read) {
                world[set][i] = value;
            }
        }
    }

    /// Replaying the updates kept leaves every live set holding what replaying all of them would,
    /// whatever was written over what, and compacted along the way or not. And no more are kept
    /// than there are descriptors, until something is copied.
    #[test]
    fn the_updates_kept_leave_the_sets_as_all_of_them_would() {
        let mut table = super::super::objects::Table::new();
        let sets: Vec<ObjectKey> = (1..=SETS as u64)
            .map(|i| {
                let id = super::super::cs::ObjectId(i);
                let ty = super::super::proto::types::VkObjectType::VK_OBJECT_TYPE_DESCRIPTOR_SET;
                let host = super::super::cs::HostHandle::forged(i + 100);
                table.add(id, ty, host, None).expect("add");
                table.key_of(id).expect("just added")
            })
            .collect();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut roll = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 33) as usize % n
        };
        for round in 0..400 {
            let copies = round % 2 == 1;
            let mut updates = Updates::default();
            let mut sent = Vec::new();
            let live = LiveSets(sets[..1 + roll(SETS)].to_vec());
            for seq in 1..=60u64 {
                // Some of the sets go a quarter of the way in, and nothing names them after that.
                let there = if seq < 16 { SETS } else { live.0.len() };
                let mut some = |set: usize, len: usize| Run {
                    set: sets[set],
                    binding: 0,
                    first: roll(SLOTS + 1 - len) as u32,
                    len: len as u32,
                };
                let mut update = Update::default();
                if copies && seq % 3 == 0 {
                    let len = 1 + (seq as usize + round) % 4;
                    let (from, to) = (seq as usize % there, (seq as usize + round) % there);
                    update.copies.push((vec![some(from, len)], vec![some(to, len)]));
                    // A second copy, which may read what the first wrote or write what it read.
                    update.copies.push((vec![some(to, 1)], vec![some(from, 1)]));
                }
                if !copies || seq % 3 != 0 || round % 5 == 0 {
                    let len = 1 + (seq as usize * 7 + round) % SLOTS;
                    update.writes.push(some((seq as usize * 5 + round) % there, len));
                }
                updates.add(Entry::for_test(Seq(seq)), &update);
                sent.push((seq, update));
                if seq % 16 == 0 && round % 4 < 2 {
                    updates.compact(&live);
                }
                if !copies {
                    assert!(updates.len() <= SETS * SLOTS, "{} kept", updates.len());
                }
            }
            let (mut all, mut kept) = (World::default(), World::default());
            let standing = updates.standing(&live);
            for (seq, update) in &sent {
                run(&mut all, &sets, *seq, update);
                if standing.contains(&Seq(*seq)) {
                    run(&mut kept, &sets, *seq, update);
                }
            }
            for (i, set) in sets.iter().enumerate() {
                if live.holds(*set) {
                    assert_eq!(kept[i], all[i], "round {round}, set {i}");
                }
            }
        }
    }
}
