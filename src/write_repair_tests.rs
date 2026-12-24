// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Repair inside a write ([`crate::write`]): what is put right, when, and what is left alone.

use std::sync::{Arc, Mutex};

use atlas_fs_core::error::{Error, Result};
use atlas_fs_core::fs::{FileSystem, FileSystemWrite, NewTimes, Stream};
use atlas_fs_core::io::block::{BlockSource, BlockTarget, MemSource, MemTarget};
use atlas_fs_core::repair::{RepairJournal, Saved};

use crate::check::{Survey, check, survey, survey_whole};
use crate::test_blank::{Blank, BlankJournal, blank, get32, put32};
use crate::write::{HfsPlusWrite, mount_writable};
use crate::write_tests::{
    ROOT, assert_clean, bitmap_of, bytes_of, dir, file, header_of, list, opts, read_all,
};

#[derive(Debug, Default)]
struct Kept {
    saved: Mutex<Vec<Saved>>,
    notes: Mutex<Vec<String>>,
    fail: bool,
}

impl RepairJournal for Kept {
    fn save(&self, _: &str, saved: &[Saved]) -> Result<()> {
        if self.fail {
            return Err(Error::ReadOnly {
                reason: "no room".into(),
            });
        }
        self.saved.lock().unwrap().extend_from_slice(saved);
        Ok(())
    }

    fn note(&self, _: &str, line: &str) {
        self.notes.lock().unwrap().push(line.to_owned());
    }
}

impl Kept {
    fn notes(&self) -> String {
        self.notes.lock().unwrap().join("\n")
    }
}

const FILE: usize = 40_000;

/// A volume with one file, and the blocks that file holds.
fn volume(journaled: bool) -> (Vec<u8>, Vec<usize>) {
    let empty = blank(&Blank {
        journal: journaled.then(BlankJournal::default),
        ..Blank::default()
    });
    let target = Arc::new(MemTarget::new(empty.clone()));
    let fs = mount_writable(target.clone(), opts()).unwrap();
    file(&fs, ROOT, "keep", &bytes_of(FILE, 3));
    fs.close().unwrap();
    let image = target.snapshot();
    let held = bitmap_of(&empty)
        .iter()
        .zip(bitmap_of(&image))
        .enumerate()
        .filter(|(_, (was, is))| !**was && *is)
        .map(|(block, _)| block)
        .collect();
    (image, held)
}

/// Flips the bitmap bits of `blocks`; with `count` the header's free count follows.
fn flip(image: &mut [u8], blocks: &[usize], count: bool) {
    let h = header_of(image);
    let at = h.allocation_file.extents[0].start_block as usize * h.block_size as usize;
    let mut free = get32(image, 1024 + 48);
    for &b in blocks {
        let mask = 0x80u8 >> (b % 8);
        image[at + b / 8] ^= mask;
        if image[at + b / 8] & mask == 0 {
            free += 1;
        } else {
            free -= 1;
        }
    }
    if count {
        put32(image, 1024 + 48, free);
    }
}

fn free_blocks(image: &[u8], n: usize) -> Vec<usize> {
    let used = bitmap_of(image);
    (used.len() / 2..used.len())
        .filter(|&b| !used[b])
        .take(n)
        .collect()
}

fn repairing(image: Vec<u8>, journal: &Arc<Kept>) -> (Arc<MemTarget>, HfsPlusWrite) {
    let target = Arc::new(MemTarget::new(image));
    let fs = mount_writable(target.clone(), opts().with_repair(journal.clone())).unwrap();
    (target, fs)
}

fn keep_reads_back(fs: &HfsPlusWrite) {
    assert_eq!(read_all(fs, list(fs, ROOT)["keep"].0), bytes_of(FILE, 3));
}

#[test]
fn lost_blocks_and_a_stale_count_are_put_right_by_the_first_write() {
    for journaled in [false, true] {
        let (mut image, _) = volume(journaled);
        let lost = free_blocks(&image, 5);
        flip(&mut image, &lost, false);
        let journal = Arc::new(Kept::default());
        let (target, fs) = repairing(image.clone(), &journal);
        assert_eq!(target.snapshot(), image, "the mount wrote something");
        assert!(journal.notes().is_empty() && journal.saved.lock().unwrap().is_empty());

        dir(&fs, ROOT, "new");
        keep_reads_back(&fs);
        fs.close().unwrap();
        assert_clean(&target.snapshot());
        let used = bitmap_of(&target.snapshot());
        assert!(lost.iter().all(|&b| !used[b]), "journaled {journaled}");
        assert!(
            journal.notes().contains("freed 5 blocks"),
            "{}",
            journal.notes()
        );
        let saved = journal.saved.lock().unwrap();
        assert!(saved.len() >= 2);
        for s in saved.iter() {
            let at = s.offset as usize;
            assert_eq!(
                s.bytes,
                image[at..at + s.bytes.len()],
                "kept after a change"
            );
        }
    }
}

#[test]
fn blocks_of_a_file_marked_free_are_marked_used_before_a_write_can_take_them() {
    for journaled in [false, true] {
        let (mut image, held) = volume(journaled);
        flip(&mut image, &held, true);
        let journal = Arc::new(Kept::default());
        let (target, fs) = repairing(image, &journal);
        // Without the repair this would be written over `keep`.
        file(&fs, ROOT, "big", &bytes_of(600_000, 9));
        keep_reads_back(&fs);
        fs.close().unwrap();
        assert_clean(&target.snapshot());
        assert!(
            journal.notes().contains("marked free"),
            "{}",
            journal.notes()
        );
    }
}

#[test]
fn other_damage_stops_the_repair_and_refuses_a_volume_that_could_lose_data() {
    let (mut image, held) = volume(false);
    // The header's file count is wrong: something this does not repair.
    put32(&mut image, 1024 + 32, 7);
    let lost = free_blocks(&image, 3);
    let mut leaked = image.clone();
    flip(&mut leaked, &lost, true);
    let journal = Arc::new(Kept::default());
    let (target, fs) = repairing(leaked, &journal);
    dir(&fs, ROOT, "new");
    fs.close().unwrap();
    let used = bitmap_of(&target.snapshot());
    assert!(lost.iter().all(|&b| used[b]), "freed on a damaged volume");
    assert!(journal.saved.lock().unwrap().is_empty());
    assert!(journal.notes().contains("skipped"), "{}", journal.notes());

    flip(&mut image, &held, true);
    let target = Arc::new(MemTarget::new(image.clone()));
    let result = mount_writable(target.clone(), opts().with_repair(journal));
    assert!(matches!(result, Err(Error::ReadOnly { .. })));
    assert_eq!(target.snapshot(), image);
}

#[test]
fn without_the_old_bytes_kept_nothing_is_repaired() {
    let (image, held) = volume(false);
    let journal = Arc::new(Kept {
        fail: true,
        ..Kept::default()
    });

    let lost = free_blocks(&image, 3);
    let mut leaked = image.clone();
    flip(&mut leaked, &lost, true);
    let (target, fs) = repairing(leaked, &journal);
    dir(&fs, ROOT, "new");
    fs.close().unwrap();
    let used = bitmap_of(&target.snapshot());
    assert!(lost.iter().all(|&b| used[b]));
    assert!(journal.notes().contains("could not be kept"));

    // Blocks in use marked free: going on could overwrite the file, so nothing is written.
    let mut under = image;
    flip(&mut under, &held, true);
    let (target, fs) = repairing(under.clone(), &journal);
    for name in ["a", "b"] {
        let result = fs.create_dir(ROOT, name, &NewTimes::default());
        assert!(matches!(result, Err(Error::ReadOnly { .. })), "{result:?}");
    }
    fs.close().unwrap();
    assert_eq!(target.snapshot(), under);
}

#[test]
fn more_stretches_marked_free_than_the_repair_takes_refuse_the_volume() {
    let target = Arc::new(MemTarget::new(blank(&Blank {
        block_size: 512,
        total_blocks: 20_000,
        ..Blank::default()
    })));
    let fs = mount_writable(target.clone(), opts()).unwrap();
    let before = bitmap_of(&target.snapshot());
    file(&fs, ROOT, "big", &bytes_of(9_000 * 512, 5));
    fs.close().unwrap();
    let mut image = target.snapshot();
    // Every other block of the file marked free: more than 4096 stretches.
    let holes: Vec<usize> = before
        .iter()
        .zip(bitmap_of(&image))
        .enumerate()
        .filter(|(_, (was, is))| !**was && *is)
        .map(|(block, _)| block)
        .step_by(2)
        .collect();
    assert!(holes.len() > 4096);
    flip(&mut image, &holes, true);
    let target = Arc::new(MemTarget::new(image.clone()));
    let result = mount_writable(
        target.clone(),
        opts().with_repair(Arc::new(Kept::default())),
    );
    assert!(matches!(result, Err(Error::ReadOnly { .. })));
    assert_eq!(target.snapshot(), image);
}

#[test]
fn without_a_journal_the_map_is_left_as_it_is() {
    let (mut image, _) = volume(false);
    let lost = free_blocks(&image, 3);
    flip(&mut image, &lost, true);
    let target = Arc::new(MemTarget::new(image));
    let fs = mount_writable(target.clone(), opts()).unwrap();
    dir(&fs, ROOT, "new");
    fs.close().unwrap();
    let used = bitmap_of(&target.snapshot());
    assert!(lost.iter().all(|&b| used[b]));
}

/// A target that keeps every write, in order.
struct Log {
    inner: MemTarget,
    writes: Mutex<Vec<(u64, Vec<u8>)>>,
}

impl BlockSource for Log {
    fn len(&self) -> u64 {
        self.inner.len()
    }
    fn sector_size(&self) -> u32 {
        self.inner.sector_size()
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.inner.read_at(offset, buf)
    }
}

impl BlockTarget for Log {
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<()> {
        self.writes.lock().unwrap().push((offset, buf.to_vec()));
        self.inner.write_at(offset, buf)
    }
    fn flush(&self) -> Result<()> {
        self.inner.flush()
    }
}

/// Every image a power cut could leave while the repair and the first write run.
fn cuts(image: &[u8]) -> Vec<Vec<u8>> {
    let log = Arc::new(Log {
        inner: MemTarget::new(image.to_vec()),
        writes: Mutex::new(Vec::new()),
    });
    let journal = Arc::new(Kept::default());
    let fs = mount_writable(log.clone(), opts().with_repair(journal)).unwrap();
    dir(&fs, ROOT, "new");
    fs.close().unwrap();
    let mut now = image.to_vec();
    let mut out = Vec::new();
    for (at, bytes) in log.writes.lock().unwrap().iter() {
        let at = *at as usize;
        now[at..at + bytes.len()].copy_from_slice(bytes);
        out.push(now.clone());
    }
    out
}

/// A volume with both faults at once: a file's blocks free and other blocks lost.
fn both_faults(journaled: bool) -> Vec<u8> {
    let (mut image, held) = volume(journaled);
    let lost = free_blocks(&image, 4);
    flip(&mut image, &held, true);
    flip(&mut image, &lost, false);
    image
}

/// A journaled cut is judged by our reader, which replays the journal; `fsck.hfsplus` does
/// not.
#[test]
fn a_cut_during_a_journaled_repair_keeps_every_file() {
    for (i, cut) in cuts(&both_faults(true)).into_iter().enumerate() {
        let read = crate::mount(Arc::new(MemSource::new(cut))).unwrap();
        let listed = list(&read, ROOT);
        assert_eq!(
            read_all(&read, listed["keep"].0),
            bytes_of(FILE, 3),
            "cut {i}"
        );
    }
}

#[test]
fn a_cut_during_the_repair_never_frees_a_block_a_file_holds() {
    let image = both_faults(false);
    for (i, cut) in cuts(&image).into_iter().enumerate() {
        let found = survey(Arc::new(MemSource::new(cut.clone())));
        // The file's blocks may still be free only while the bitmap is not yet written,
        // and then nothing else may have been written over them.
        let read = crate::mount(Arc::new(MemSource::new(cut.clone()))).unwrap();
        let keep = list(&read, ROOT)["keep"].0;
        assert_eq!(read_all(&read, keep), bytes_of(FILE, 3), "cut {i}");
        if found.faults.missing.is_empty() {
            continue;
        }
        let report = check(Arc::new(MemSource::new(cut.clone())));
        assert!(
            !report.problems.iter().any(|p| p.contains("is used by")),
            "cut {i}: {report}"
        );
        assert!(header_of(&cut).file_count == 1, "cut {i}");
    }
}

/// What the writer does with a survey (`write_repair::plan`).
fn decision(s: &Survey) -> String {
    let under_marked = !s.faults.missing.is_empty();
    if s.broken {
        "refused: broken".to_owned()
    } else if s.faults.missing_cut_short || (under_marked && s.damage.is_some()) {
        "refused: under-marked".to_owned()
    } else if s.faults.is_empty() || s.damage.is_some() {
        "written as before".to_owned()
    } else {
        format!("repair {:?}", s.faults)
    }
}

/// Y5 N5d: the narrow pass a writer makes first decides as the whole check
/// does, on thousands of damaged volumes.
#[test]
fn the_narrow_pass_decides_as_the_whole_check_does() {
    let empty = blank(&Blank::default());
    let target = Arc::new(MemTarget::new(empty));
    let fs = mount_writable(target.clone(), opts()).unwrap();
    for d in 0..3 {
        let folder = dir(&fs, ROOT, &format!("folder {d}"));
        for i in 0..20 {
            file(&fs, folder, &format!("file {i}"), &bytes_of(i * 700, 9));
        }
    }
    fs.close().unwrap();
    let image = target.snapshot();
    // What the check reads: the header and what it holds of the three files.
    let header = header_of(&image);
    let block = header.block_size as usize;
    let mut meaningful: Vec<usize> = (1024..1536).collect();
    for fork in [
        &header.catalog_file,
        &header.extents_file,
        &header.allocation_file,
    ] {
        for e in fork.extents.iter().take_while(|e| e.block_count != 0) {
            let start = e.start_block as usize * block;
            let end = start + e.block_count as usize * block;
            meaningful.extend((start..end).filter(|&i| image[i] != 0));
        }
    }
    // Two files that share blocks: one file's first extent written over another's.
    let shared = {
        let extent_of = |len: usize| {
            let read = crate::mount(Arc::new(MemSource::new(image.clone()))).unwrap();
            let folder = list(&read, ROOT)["folder 0"].0;
            let node = list(&read, folder)[&format!("file {len}")].0;
            let extents = read.extents(node, Stream::Data).unwrap();
            let at = extents[0].offset / u64::try_from(block).unwrap();
            let blocks = (len * 700).div_ceil(block);
            let mut bytes = u32::try_from(at).unwrap().to_be_bytes().to_vec();
            bytes.extend(u32::try_from(blocks).unwrap().to_be_bytes());
            bytes
        };
        let (mine, theirs) = (extent_of(10), extent_of(11));
        let at = image
            .windows(mine.len())
            .position(|w| w == mine)
            .expect("the first file's extent");
        let mut bytes = image.clone();
        bytes[at..at + 8].copy_from_slice(&theirs);
        bytes
    };
    let whole = survey_whole(Arc::new(MemSource::new(shared.clone())));
    assert_eq!(decision(&whole), "refused: broken", "{:?}", whole.damage);
    let narrow = survey(Arc::new(MemSource::new(shared)));
    assert_eq!(decision(&narrow), decision(&whole));
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        usize::try_from(state % u64::try_from(below).unwrap()).unwrap()
    };
    let mut seen = std::collections::BTreeMap::new();
    for round in 0..600 {
        let mut bytes = image.clone();
        if round % 4 == 0 {
            let at = next(header_of(&image).total_blocks as usize);
            flip(&mut bytes, &[at], next(2) == 0);
        }
        for _ in 0..next(3) {
            let at = meaningful[next(meaningful.len())];
            bytes[at] ^= 1 << next(8);
        }
        let narrow = survey(Arc::new(MemSource::new(bytes.clone())));
        let whole = survey_whole(Arc::new(MemSource::new(bytes)));
        let want = decision(&whole);
        assert_eq!(decision(&narrow), want, "round {round}: {:?}", whole.damage);
        let kind = want.split(' ').next().unwrap().to_owned();
        *seen.entry(kind).or_insert(0) += 1;
    }
    // Every way was taken.
    assert_eq!(seen.len(), 3, "{seen:?}");
}

/// Writes the faulty, cut and repaired volumes to `ATLAS_REPAIR_OUT` for `fsck.hfsplus`.
#[test]
#[ignore = "writes images for the outside checker"]
fn repair_images_for_fsck() {
    let Ok(out) = std::env::var("ATLAS_REPAIR_OUT") else {
        return;
    };
    let out = std::path::PathBuf::from(out);
    std::fs::create_dir_all(&out).unwrap();
    let image = both_faults(false);
    std::fs::write(out.join("faulty.img"), &image).unwrap();
    for (i, cut) in cuts(&image).into_iter().enumerate() {
        std::fs::write(out.join(format!("cut-{i:02}.img")), cut).unwrap();
    }
}

/// Repairs, with one new folder, every `*.img` in `ATLAS_REPAIR_IN` in place.
#[test]
#[ignore = "repairs volumes another system made"]
#[allow(clippy::print_stdout)]
fn repair_volumes_in_a_folder() {
    let Ok(folder) = std::env::var("ATLAS_REPAIR_IN") else {
        return;
    };
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "img") {
            continue;
        }
        let journal = Arc::new(Kept::default());
        let (target, fs) = repairing(std::fs::read(&path).unwrap(), &journal);
        dir(&fs, ROOT, "made by the repair run");
        fs.close().unwrap();
        std::fs::write(&path, target.snapshot()).unwrap();
        println!("{}: {}", path.display(), journal.notes());
    }
}
