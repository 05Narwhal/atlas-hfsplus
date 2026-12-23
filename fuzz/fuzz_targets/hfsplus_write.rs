// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Fuzzes the HFS+ and HFSX writable mount (`mount_writable`,
//! `FileSystemWrite`) on an in-memory volume, journaled or not.
//!
//! The input is a script. The first byte holds flags: bit 0 damages the image
//! (three position and value triples follow the flags: two position bytes and
//! one value byte each; the position picks a spot in the volume header, the
//! catalog, the journal, or anywhere, by bits 2 and 3) before it is mounted;
//! bit 1 makes the volume journaled; bit 4 makes it HFSX with binary names
//! (otherwise names fold case, as on HFS+). Then operations, one opcode byte
//! each (modulo 9): create a folder, create a file, create a file and cancel
//! it, check a name, create a file whose reader ends early, close, rename or
//! move an item, remove an item, overwrite a file (complete, cancelled, or
//! with a reader that ends early). Parents, items, names and sizes come from
//! the bytes after the opcode.
//!
//! Flag bit 5 starts from a volume with three hard links to one file (chained
//! as a Mac does with bit 6), and the script renames and removes names
//! (`rename_name`, `remove_name`). There is no model: nothing may panic, and
//! on an undamaged volume every file still listed reads the shared content.
//!
//! On an undamaged image the writer must do what a model says (duplicates
//! refused by the volume's own name comparison, a folder moved into itself
//! refused, a folder with items not removed, everything else done, or
//! `NoSpace`), and after `close` the checker must be clean, a read-only mount
//! must list every item the model has under its name, every file must read
//! back byte for byte, the journal must be empty, and the volume must mount
//! writable again. On a damaged image the mount must refuse or work; nothing
//! is checked but that nothing panics (and that whatever the writer accepted
//! does not make it panic later).

#![no_main]

use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::sync::{Arc, OnceLock};

use atlas_fs_core::error::Error;
use atlas_fs_core::fs::{
    DirBatch, DirProgress, FileSystem, FileSystemWrite, JournalState, NewTimes, NodeId, Stream,
    Timestamp,
};
use atlas_fs_core::io::block::{BlockTarget, MemSource, MemTarget};
use atlas_fs_core::repair::{RepairJournal, Saved};
use atlas_hfsplus::check::check;
use atlas_hfsplus::mount;
use atlas_hfsplus::test_blank::{Blank, BlankJournal, blank};
use atlas_hfsplus::test_links::linked;
use atlas_hfsplus::write::{WriteOptions, mount_writable};
use libfuzzer_sys::fuzz_target;

const MAX_OPS: usize = 120;
const MAX_FILE: usize = 70_000;
const ROOT: NodeId = NodeId(2);

/// The four base volumes: index bit 0 journaled, bit 1 HFSX with binary names.
fn base(index: usize) -> &'static Vec<u8> {
    static BASES: OnceLock<[Vec<u8>; 4]> = OnceLock::new();
    &BASES.get_or_init(|| {
        let make = |journaled: bool, binary: bool| {
            blank(&Blank {
                hfsx: binary.then_some(0xBC),
                journal: journaled.then(BlankJournal::default),
                ..Blank::default()
            })
        };
        [
            make(false, false),
            make(true, false),
            make(false, true),
            make(true, true),
        ]
    })[index & 3]
}

struct Cur<'a> {
    data: &'a [u8],
    at: usize,
}

impl Cur<'_> {
    fn u8(&mut self) -> u8 {
        let b = self.data.get(self.at).copied().unwrap_or(0);
        self.at = self.at.saturating_add(1);
        b
    }

    fn done(&self) -> bool {
        self.at >= self.data.len()
    }
}

/// A name from a small alphabet with near-duplicates (case, accents), mostly
/// short, now and then 255 or 256 characters long.
fn name_from(cur: &mut Cur<'_>) -> String {
    const ALPHA: [char; 10] = ['a', 'A', 'b', 'B', 'z', 'é', 'É', ' ', '_', '.'];
    let b = cur.u8();
    let len = match b {
        0xF0..=0xF3 => 255,
        0xF4..=0xF7 => 256,
        _ => 1 + usize::from(b % 5),
    };
    if len > 5 {
        // One letter repeated: valid at 255 units, invalid at 256.
        return "a".repeat(len);
    }
    (0..len)
        .map(|_| ALPHA[usize::from(cur.u8()) % ALPHA.len()])
        .collect()
}

/// Whether the writer must accept `name` (it is the display name; the model
/// only uses the alphabet above): not empty, not `.` or `..`, at most 255 UTF-16
/// units once decomposed (`é` is two).
fn valid(name: &str) -> bool {
    if name.is_empty() || name == "." || name == ".." {
        return false;
    }
    let units: usize = name
        .chars()
        .map(|c| if matches!(c, 'é' | 'É') { 2 } else { 1 })
        .sum();
    units <= 255
}

type Key = (u64, String);

/// The key a name has in its folder: folded on HFS+, as given on HFSX
/// binary.
fn key_of(binary: bool, parent: u64, name: &str) -> Key {
    let name = if binary {
        name.to_owned()
    } else {
        name.to_lowercase()
    };
    (parent, name)
}

fn content(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed))
        .collect()
}

fn opts() -> WriteOptions {
    WriteOptions {
        utc_offset_secs: 0,
        now: Arc::new(|| Timestamp::from_unix(1_700_000_000, 0)),
        repair: None,
    }
}

/// Takes every repair.
#[derive(Debug)]
struct Keep;

impl RepairJournal for Keep {
    fn save(&self, _: &str, _: &[Saved]) -> Result<(), Error> {
        Ok(())
    }
    fn note(&self, _: &str, _: &str) {}
}

/// Flips two bytes of the allocation bitmap, so there is something to repair.
fn upset_bitmap(image: &mut [u8], cur: &mut Cur<'_>) {
    let word = |at: usize, image: &[u8]| {
        image
            .get(at..at + 4)
            .map_or(0, |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize)
    };
    let start = word(1024 + 40, image).saturating_mul(word(1024 + 128, image));
    for _ in 0..2 {
        let at = start.saturating_add(usize::from(cur.u8()));
        let mask = cur.u8();
        if let Some(b) = image.get_mut(at) {
            *b ^= mask;
        }
    }
}

fn list_names(fs: &dyn FileSystem, dir: NodeId) -> Vec<(String, NodeId)> {
    let mut out = Vec::new();
    let Ok(mut stream) = fs.read_dir(dir) else {
        return out;
    };
    let mut batch = DirBatch::new();
    for _ in 0..100_000 {
        batch.clear();
        let Ok(progress) = stream.next_batch(&mut batch, 64) else {
            break;
        };
        out.extend(batch.iter().map(|e| (e.name.to_owned(), e.node)));
        if progress == DirProgress::Done {
            break;
        }
    }
    out
}

/// One item of the model.
struct Entry {
    id: NodeId,
    parent: NodeId,
    name: String,
    /// `Some` for a file: its content.
    data: Option<Vec<u8>>,
}

impl Entry {
    fn is_dir(&self) -> bool {
        self.data.is_none()
    }
}

/// The model of the volume: its items and the names in use.
struct Model {
    binary: bool,
    entries: Vec<Entry>,
    taken: BTreeMap<Key, NodeId>,
}

impl Model {
    fn key(&self, parent: NodeId, name: &str) -> Key {
        key_of(self.binary, parent.0, name)
    }

    fn folders(&self) -> Vec<NodeId> {
        std::iter::once(ROOT)
            .chain(self.entries.iter().filter(|e| e.is_dir()).map(|e| e.id))
            .collect()
    }

    fn position(&self, id: NodeId) -> Option<usize> {
        self.entries.iter().position(|e| e.id == id)
    }

    /// Whether `dest` is `moving` or lies inside it.
    fn inside(&self, moving: NodeId, dest: NodeId) -> bool {
        let mut cur = dest;
        for _ in 0..=self.entries.len() {
            if cur == moving {
                return true;
            }
            if cur == ROOT {
                return false;
            }
            match self.position(cur) {
                Some(at) => cur = self.entries[at].parent,
                None => return false,
            }
        }
        true
    }

    fn has_children(&self, id: NodeId) -> bool {
        self.entries.iter().any(|e| e.parent == id)
    }

    fn add(&mut self, id: NodeId, parent: NodeId, name: String, data: Option<Vec<u8>>) {
        let key = self.key(parent, &name);
        self.taken.insert(key, id);
        self.entries.push(Entry {
            id,
            parent,
            name,
            data,
        });
    }
}

/// Where a damage position lands: the volume header and the start of the
/// image, the catalog and bitmap, the journal info block and the journal's
/// first sectors, or anywhere.
fn damage_at(image: &[u8], selector: u8, pos: usize) -> usize {
    let be = |at: usize| {
        image
            .get(at..at + 4)
            .map_or(0, |b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize)
    };
    let block = |fork: usize| be(1024 + fork + 16) * 4096;
    let len = image.len().max(1);
    let spot = match selector & 3 {
        0 => 1024 + pos % 512,
        1 => block(272) + pos % 8192,
        2 => {
            let jib = be(1024 + 12) * 4096;
            if pos % 2 == 0 {
                jib + (pos / 2) % 64
            } else {
                jib + 4096 + (pos / 2) % 600
            }
        }
        _ => pos,
    };
    spot % len
}

/// The linked volumes: index bit 0 journaled, bit 1 binary names, bit 2
/// chained.
fn linked_base(index: usize) -> &'static Vec<u8> {
    static BASES: [OnceLock<Vec<u8>>; 8] = [const { OnceLock::new() }; 8];
    BASES[index & 7].get_or_init(|| {
        let spec = Blank {
            hfsx: (index & 2 != 0).then_some(0xBC),
            journal: (index & 1 != 0).then(BlankJournal::default),
            ..Blank::default()
        };
        linked(&spec, index & 4 != 0).image
    })
}

/// Every name in the top folder and the folders in it, as (folder, name, node).
fn names(fs: &dyn FileSystem) -> Vec<(NodeId, String, NodeId)> {
    let mut out: Vec<(NodeId, String, NodeId)> = list_names(fs, ROOT)
        .into_iter()
        .map(|(name, node)| (ROOT, name, node))
        .collect();
    for at in 0..out.len() {
        let folder = out[at].2;
        let inside = list_names(fs, folder);
        out.extend(inside.into_iter().map(|(name, node)| (folder, name, node)));
    }
    out
}

fn linked_script(cur: &mut Cur<'_>, target: &Arc<MemTarget>, damaged: bool) {
    let Ok(fs) = mount_writable(target.clone(), opts()) else {
        return;
    };
    for _ in 0..MAX_OPS {
        if cur.done() {
            break;
        }
        let op = cur.u8() % 6;
        let listed = names(&fs);
        if listed.is_empty() {
            break;
        }
        let (parent, name, node) = listed[usize::from(cur.u8()) % listed.len()].clone();
        let other = listed[usize::from(cur.u8()) % listed.len()].2;
        let new_name = name_from(cur);
        // Refusals are fine; only the state they leave is judged.
        let _ = match op {
            0 => fs.remove_name(parent, &name),
            1 => fs.rename_name(parent, &name, ROOT, &new_name),
            2 => fs.rename_name(parent, &name, other, &new_name),
            3 => fs.remove(node),
            4 => fs.rename(node, ROOT, &new_name),
            _ => fs.create_dir(ROOT, &new_name, &NewTimes::default()).map(|_| ()),
        };
    }
    let closed = fs.close();
    let Ok(ro) = mount(Arc::new(MemSource::new(target.snapshot()))) else {
        assert!(damaged, "the volume no longer mounts");
        return;
    };
    for (_, name, node) in names(&ro) {
        let Ok(source) = ro.open(node, Stream::Data) else {
            continue;
        };
        if !damaged {
            let mut back = vec![0u8; source.len() as usize];
            source.read_at(0, &mut back).expect("read");
            assert_eq!(back, b"shared data", "{name:?} lost its content");
        }
    }
    if !damaged {
        closed.expect("close");
        let report = check(Arc::new(MemSource::new(target.snapshot())));
        assert!(report.is_clean(), "the checker found problems:\n{report}");
    }
}

fuzz_target!(|input: &[u8]| {
    let mut cur = Cur {
        data: input,
        at: 0,
    };
    let flags = cur.u8();
    let damaged = flags & 1 != 0;
    let journaled = flags & 2 != 0;
    let binary = flags & 0x10 != 0;
    let with_links = flags & 0x20 != 0;
    let repairing = flags & 0x80 != 0;
    let index = usize::from(journaled) | (usize::from(binary) << 1);
    let mut image = if with_links {
        linked_base(index | (usize::from(flags & 0x40 != 0) << 2)).clone()
    } else {
        base(index).clone()
    };
    if damaged {
        for _ in 0..3 {
            let pos = usize::from(cur.u8()) | (usize::from(cur.u8()) << 8);
            let value = cur.u8();
            let at = damage_at(&image, (flags >> 2) & 3, pos);
            if let Some(b) = image.get_mut(at) {
                *b = value;
            }
        }
    }
    let target = Arc::new(MemTarget::new(image));
    if with_links {
        linked_script(&mut cur, &target, damaged);
        return;
    }
    let mut options = opts();
    let mut seeded = None;
    if repairing {
        // A file, so that there are blocks a fault can mark free.
        if let Ok(fs) = mount_writable(target.clone(), opts()) {
            let data = content(9000, 7);
            seeded = fs
                .create_file(
                    ROOT,
                    "seedfile",
                    &mut &data[..],
                    data.len() as u64,
                    &NewTimes::default(),
                    &mut |_| ControlFlow::Continue(()),
                )
                .ok()
                .map(|id| (id, data));
            let _ = fs.close();
        }
        // The same volume with a fault of the space map, and a journal for the repair.
        let mut upset = target.snapshot();
        upset_bitmap(&mut upset, &mut cur);
        let _ = target.write_at(0, &upset);
        options = options.with_repair(Arc::new(Keep));
    }
    let Ok(fs) = mount_writable(target.clone(), options) else {
        return;
    };

    let mut model = Model {
        binary,
        entries: Vec::new(),
        taken: BTreeMap::new(),
    };

    if let Some((id, data)) = seeded {
        model.add(id, ROOT, "seedfile".to_owned(), Some(data));
    }
    // The repair runs inside the first write: one that always happens.
    if repairing && let Ok(id) = fs.create_dir(ROOT, "repaired", &NewTimes::default()) {
        model.add(id, ROOT, "repaired".to_owned(), None);
    } else if repairing {
        assert!(damaged, "the first write after a repair failed");
        return;
    }

    for _ in 0..MAX_OPS {
        if cur.done() {
            break;
        }
        let op = cur.u8() % 9;
        let folders = model.folders();
        let parent = folders[usize::from(cur.u8()) % folders.len()];
        let name = name_from(&mut cur);
        let key = model.key(parent, &name);
        let ok_name = valid(&name);
        let duplicate = model.taken.contains_key(&key);
        match op {
            0 => match fs.create_dir(parent, &name, &NewTimes::default()) {
                Ok(id) => {
                    if !damaged {
                        assert!(ok_name && !duplicate, "created {name:?} against the model");
                    }
                    model.add(id, parent, name, None);
                }
                Err(Error::AlreadyExists { .. }) => assert!(damaged || duplicate),
                Err(Error::InvalidName { .. }) => assert!(damaged || !ok_name),
                Err(_) => {}
            },
            1 | 2 | 4 => {
                let len = (usize::from(cur.u8()) << 8 | usize::from(cur.u8())) % MAX_FILE;
                let cancel = op == 2;
                let data = content(len, cur.u8());
                let short = op == 4 && data.len() >= 2;
                let mut reader: &[u8] = if short {
                    &data[..data.len() / 2]
                } else {
                    &data
                };
                let result = fs.create_file(
                    parent,
                    &name,
                    &mut reader,
                    data.len() as u64,
                    &NewTimes::default(),
                    &mut |_| {
                        if cancel {
                            ControlFlow::Break(())
                        } else {
                            ControlFlow::Continue(())
                        }
                    },
                );
                match result {
                    Ok(id) => {
                        if !damaged {
                            assert!(
                                ok_name && !duplicate && !short,
                                "created {name:?} against the model"
                            );
                        }
                        model.add(id, parent, name, Some(data));
                    }
                    Err(Error::AlreadyExists { .. }) => assert!(damaged || duplicate),
                    Err(Error::InvalidName { .. }) => assert!(damaged || !ok_name),
                    Err(_) => {}
                }
            }
            3 => {
                let _ = fs.check_name(parent, &name);
            }
            5 => {
                let _ = fs.close();
            }
            6 => {
                // Rename or move an item to `name` in `parent`.
                if model.entries.is_empty() {
                    continue;
                }
                let at = usize::from(cur.u8()) % model.entries.len();
                let (id, is_dir, old_key) = {
                    let e = &model.entries[at];
                    (e.id, e.is_dir(), model.key(e.parent, &e.name))
                };
                let holder = model.taken.get(&key).copied();
                let result = fs.rename(id, parent, &name);
                if damaged {
                    continue;
                }
                match result {
                    Ok(()) => {
                        assert!(ok_name, "renamed to {name:?}, which is not valid");
                        assert!(
                            !(is_dir && model.inside(id, parent)),
                            "moved a folder into itself"
                        );
                        assert!(
                            holder.is_none() || holder == Some(id),
                            "renamed onto the existing {name:?}"
                        );
                        model.taken.remove(&old_key);
                        model.taken.insert(key, id);
                        let e = &mut model.entries[at];
                        e.parent = parent;
                        e.name = name;
                    }
                    Err(Error::InvalidName { .. }) => assert!(!ok_name),
                    Err(Error::ReadOnly { .. }) => {
                        assert!(ok_name && is_dir && model.inside(id, parent));
                    }
                    Err(Error::AlreadyExists { .. }) => {
                        assert!(holder.is_some() && holder != Some(id));
                    }
                    Err(Error::NoSpace { .. }) => {}
                    Err(e) => panic!("rename: {e}"),
                }
            }
            7 => {
                if model.entries.is_empty() {
                    continue;
                }
                let at = usize::from(cur.u8()) % model.entries.len();
                let id = model.entries[at].id;
                let result = fs.remove(id);
                if damaged {
                    continue;
                }
                match result {
                    Ok(()) => {
                        assert!(!model.has_children(id), "removed a folder with items");
                        let e = model.entries.remove(at);
                        let key = model.key(e.parent, &e.name);
                        model.taken.remove(&key);
                    }
                    Err(Error::NotEmpty) => assert!(model.has_children(id)),
                    Err(Error::NoSpace { .. }) => {}
                    Err(e) => panic!("remove: {e}"),
                }
            }
            _ => {
                // Overwrite a file: complete, cancelled, or cut short.
                let files: Vec<usize> = model
                    .entries
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| !e.is_dir())
                    .map(|(i, _)| i)
                    .collect();
                if files.is_empty() {
                    continue;
                }
                let at = files[usize::from(cur.u8()) % files.len()];
                let id = model.entries[at].id;
                let len = (usize::from(cur.u8()) << 8 | usize::from(cur.u8())) % MAX_FILE;
                let mode = cur.u8() % 4;
                let data = content(len, cur.u8());
                let short = mode == 2 && data.len() >= 2;
                let mut reader: &[u8] = if short {
                    &data[..data.len() / 2]
                } else {
                    &data
                };
                let result = fs.overwrite(
                    id,
                    &mut reader,
                    data.len() as u64,
                    &NewTimes::default(),
                    &mut |_| {
                        if mode == 1 {
                            ControlFlow::Break(())
                        } else {
                            ControlFlow::Continue(())
                        }
                    },
                );
                if damaged {
                    continue;
                }
                match result {
                    Ok(()) => {
                        // A cancelled write with no data to write is complete
                        // before `progress` is ever called.
                        assert!(!short, "an overwrite from a short reader succeeded");
                        model.entries[at].data = Some(data);
                    }
                    Err(Error::Cancelled | Error::Io { .. } | Error::NoSpace { .. }) => {}
                    Err(e) => panic!("overwrite: {e}"),
                }
            }
        }
    }

    let closed = fs.close();
    if damaged {
        // Whatever happened, the volume still answers without panicking, and
        // a read-only mount of what is on disk now does not panic either.
        let _ = list_names(&fs, ROOT);
        if let Ok(ro) = mount(Arc::new(MemSource::new(target.snapshot()))) {
            let _ = list_names(&ro, ro.root());
        }
        return;
    }
    closed.expect("close");
    let image = target.snapshot();
    let report = check(Arc::new(MemSource::new(image.clone())));
    assert!(report.is_clean(), "the checker found problems:\n{report}");

    let ro = mount(Arc::new(MemSource::new(image.clone()))).expect("read-only mount");
    // Every commit leaves the journal empty: nothing is replayed.
    assert_eq!(*ro.journal(), JournalState::Clean, "the journal is not empty");
    let mut listings: BTreeMap<u64, Vec<(String, NodeId)>> = BTreeMap::new();
    for e in &model.entries {
        let listing = listings
            .entry(e.parent.0)
            .or_insert_with(|| list_names(&ro, e.parent));
        assert!(
            listing.contains(&(e.name.clone(), e.id)),
            "{:?} is not listed under its name",
            e.name
        );
        assert_eq!(
            ro.lookup(e.parent, &e.name).expect("lookup"),
            Some(e.id),
            "{:?}",
            e.name
        );
        if let Some(data) = &e.data {
            let source = ro.open(e.id, Stream::Data).expect("open");
            let mut back = vec![0u8; source.len() as usize];
            source.read_at(0, &mut back).expect("read");
            assert_eq!(&back, data, "{:?} reads back differently", e.name);
        }
    }
    // Nothing else is listed.
    for (parent, listing) in &listings {
        let want = model
            .entries
            .iter()
            .filter(|e| e.parent.0 == *parent)
            .count();
        assert_eq!(listing.len(), want, "folder {parent} lists other items");
    }
    // Folders with no item in the model list nothing.
    for folder in model.folders() {
        if !model.has_children(folder) {
            assert!(
                list_names(&ro, folder).is_empty(),
                "folder {} lists items",
                folder.0
            );
        }
    }
    assert!(
        mount_writable(Arc::new(MemTarget::new(image)), opts()).is_ok(),
        "a closed volume mounts writable again"
    );
});
