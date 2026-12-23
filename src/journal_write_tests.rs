// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tests of the journal writer ([`crate::journal_write`]) and of writing to a
//! journaled volume: the transaction against our own reader's replay (both
//! byte orders, a transaction that wraps the ring, more blocks than one block
//! list holds, `jhdr_size` 4096 with the 512-byte header write), crash cuts
//! of whole operations (every prefix of the writes, torn writes, and any
//! subset of the writes between two flushes), the refusals, the stale-journal
//! reset, every operation on a journaled volume, and (ignored, needs WSL with
//! `hfsprogs`) the outside checker.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use atlas_fs_core::error::{Error, Result};
use atlas_fs_core::fs::{
    FileSystem, FileSystemWrite, JournalState, NewTimes, NodeId, NodeKind, Stream,
};
use atlas_fs_core::io::block::{BlockSource, BlockTarget, MemSource, MemTarget};

use crate::check::check;
use crate::journal::{self, Header};
use crate::journal_write::{JournalWriter, Recorder};
use crate::test_blank::{Blank, BlankJournal, blank, get32, put32};
use crate::test_volume::{MIN_JOURNAL, TestBlock, TestJournal, TestList};
use crate::volume_header::{VolumeHeader, read_header};
use crate::write::{HfsPlusWrite, mount_writable};
use crate::write_tests::{
    ROOT, assert_clean, base_image, bitmap_of, bytes_of, dir, file, fragment, harness, header_of,
    list, opts, proceed, read_all, refusal, wsl,
};

// ---------------------------------------------------------------------
// The transaction against the reader's replay.
// ---------------------------------------------------------------------

const DEV: usize = 2 << 20;
const BASE: u64 = 1 << 20;
const JSIZE: u64 = MIN_JOURNAL;

type Writes = Vec<(u64, Vec<u8>)>;

fn device(jhdr: i32, blhdr: i32, little_endian: bool, start: i64) -> Arc<MemTarget> {
    let mut image: Vec<u8> = (0..DEV).map(|i| (i % 251) as u8).collect();
    TestJournal {
        little_endian,
        jhdr_size: jhdr,
        blhdr_size: blhdr,
        start,
        ..TestJournal::new(JSIZE)
    }
    .write(&mut image, BASE as usize);
    Arc::new(MemTarget::new(image))
}

fn writer(target: &Arc<MemTarget>) -> JournalWriter {
    let source: Arc<dyn BlockSource> = target.clone();
    JournalWriter::open_region(&source, BASE, JSIZE, true).expect("journal writer")
}

fn apply(image: &mut [u8], writes: &Writes) {
    for (offset, bytes) in writes {
        let at = *offset as usize;
        image[at..at + bytes.len()].copy_from_slice(bytes);
    }
}

/// `image` with the journal's bytes zeroed: what is left is the volume.
fn outside_journal(mut image: Vec<u8>) -> Vec<u8> {
    image[BASE as usize..(BASE + JSIZE) as usize].fill(0);
    image
}

fn few() -> Writes {
    vec![
        // The volume header: 512 bytes at 1024.
        (1024, vec![0xA1; 512]),
        (12_288, vec![0xB2; 4096]),
        // Inside the one before: the later write wins.
        (12_288 + 100, vec![0xC3; 50]),
        // Unaligned at both ends, across blocks.
        (9 * 4096 + 1, vec![0xD4; 7000]),
        (200_000, vec![0xE5; 3]),
        // Next to the first one.
        (1024 + 512, vec![0xF6; 512]),
    ]
}

/// Writes none of which is in the same or the next journal block as another:
/// 300 for 512-byte blocks (more entries than one block list of 4096 bytes
/// holds, 254), 40 for 4096-byte ones (a 512-byte block list holds 30).
fn many(jhdr: i32) -> Writes {
    if jhdr == 512 {
        (0..300u64)
            .map(|i| (i * 1024, vec![(i % 250) as u8 + 1; 64]))
            .collect()
    } else {
        (0..40u64)
            .map(|i| (i * 8192, vec![(i % 250) as u8 + 1; 64]))
            .collect()
    }
}

fn on_disk_header(target: &MemTarget) -> Header {
    let mut raw = [0u8; 48];
    target.read_at(BASE, &mut raw).unwrap();
    Header::parse(&raw, JSIZE).expect("journal header")
}

/// Runs one transaction in steps and checks the disk after each: after the
/// journal steps the replay gives the writes and the volume is untouched,
/// after the last step the volume is the writes and the journal is empty.
/// Returns `end` before and after.
fn one_transaction(
    target: &Arc<MemTarget>,
    w: &mut JournalWriter,
    writes: &Writes,
    little_endian: bool,
) -> (u64, u64) {
    let original = target.snapshot();
    let mut expected = original.clone();
    apply(&mut expected, writes);
    let before = w.header();
    let txn = w.plan(&**target, writes).unwrap();
    // Steps 1 and 2.
    w.write_journal(&**target, &txn).unwrap();
    let mid = target.snapshot();
    assert_eq!(
        outside_journal(mid.clone()),
        outside_journal(original),
        "blocks reached their homes before step 3"
    );
    let opened = journal::replay_region(Arc::new(MemSource::new(mid)), BASE, JSIZE).unwrap();
    assert_eq!(
        opened.state,
        JournalState::Replayed {
            transactions: 1,
            stopped_early: false
        }
    );
    let mut replayed = vec![0u8; DEV];
    opened.device.read_at(0, &mut replayed).unwrap();
    assert!(
        outside_journal(replayed) == outside_journal(expected.clone()),
        "the replay is not the writes"
    );
    let header = on_disk_header(target);
    assert_eq!(header.start, before.end);
    assert_eq!(header.end, txn.new_end());
    assert!(header.checksum_ok);
    assert_eq!(
        header.order == journal::Order::Little,
        little_endian,
        "byte order changed"
    );
    // Steps 3 and 4.
    w.write_home(&**target, &txn).unwrap();
    let done = target.snapshot();
    assert!(
        outside_journal(done.clone()) == outside_journal(expected),
        "the volume is not the writes"
    );
    let opened = journal::replay_region(Arc::new(MemSource::new(done)), BASE, JSIZE).unwrap();
    assert_eq!(opened.state, JournalState::Clean);
    let header = on_disk_header(target);
    assert_eq!((header.start, header.end), (txn.new_end(), txn.new_end()));
    assert_eq!(
        header.sequence_num,
        before.sequence_num.max(1).wrapping_add(1)
    );
    assert!(header.checksum_ok);
    (before.end, txn.new_end())
}

/// Four transactions in a row on one journal starting at `start`.
fn chain(little_endian: bool, jhdr: i32, start: i64) -> Vec<(u64, u64)> {
    let blhdr = if jhdr == 4096 { 512 } else { 4096 };
    let target = device(jhdr, blhdr, little_endian, start);
    let mut w = writer(&target);
    let mut ends = Vec::new();
    for writes in [few(), many(jhdr), few(), many(jhdr)] {
        ends.push(one_transaction(&target, &mut w, &writes, little_endian));
    }
    ends
}

#[test]
fn a_transaction_replays_to_exactly_its_writes_in_both_byte_orders_and_block_sizes() {
    for little_endian in [false, true] {
        for jhdr in [512, 4096] {
            chain(little_endian, jhdr, i64::from(jhdr));
        }
    }
}

#[test]
fn a_transaction_that_wraps_the_ring_replays() {
    for little_endian in [false, true] {
        for jhdr in [512, 4096] {
            // 8 KiB before the ring's end: the first transaction runs over it.
            let ends = chain(little_endian, jhdr, JSIZE as i64 - 8192);
            assert!(
                ends.iter().any(|&(before, after)| after < before),
                "no transaction wrapped (jhdr {jhdr}): {ends:?}"
            );
        }
    }
    // The block list header itself wraps: it starts 512 bytes before the end.
    let ends = chain(false, 512, JSIZE as i64 - 512);
    assert!(ends[0].1 < ends[0].0);
}

#[test]
fn more_blocks_than_one_block_list_holds_make_several_lists() {
    let target = device(512, 4096, false, 512);
    let mut w = writer(&target);
    let writes = many(512);
    let txn = w.plan(&*target, &writes).unwrap();
    // 300 blocks of 512 bytes, none adjacent: 254 to a list.
    assert_eq!(txn.block_count(), 300);
    assert_eq!(txn.new_end(), 512 + 2 * 4096 + 300 * 512);
    w.write_journal(&*target, &txn).unwrap();
    let opened =
        journal::replay_region(Arc::new(MemSource::new(target.snapshot())), BASE, JSIZE).unwrap();
    // One transaction (one list is marked as its start), two lists.
    assert_eq!(
        opened.state,
        JournalState::Replayed {
            transactions: 1,
            stopped_early: false
        }
    );
}

#[test]
fn nothing_to_write_is_an_empty_transaction_that_leaves_the_journal_empty() {
    let target = device(512, 4096, false, 512);
    let mut w = writer(&target);
    let txn = w.plan(&*target, &[]).unwrap();
    assert_eq!(txn.new_end(), 512);
    w.apply(&*target, &txn).unwrap();
    assert_eq!(on_disk_header(&target).start, on_disk_header(&target).end);
}

#[test]
fn a_transaction_that_does_not_fit_fails_before_any_write() {
    // lap = 262,144 - 512; a list header (4096) and the 32-byte tail come off.
    for (len, fits) in [(257_024usize, true), (257_536, false), (900_000, false)] {
        let target = device(512, 4096, false, 512);
        let before = target.snapshot();
        let mut w = writer(&target);
        let writes = vec![(0u64, vec![7u8; len])];
        match w.plan(&*target, &writes) {
            Ok(txn) => {
                assert!(fits, "{len} bytes fit");
                w.apply(&*target, &txn).unwrap();
                let mut want = before.clone();
                apply(&mut want, &writes);
                assert!(outside_journal(target.snapshot()) == outside_journal(want));
            }
            Err(Error::NoSpace { what, needed, free }) => {
                assert!(!fits, "{len} bytes do not fit");
                assert_eq!(what, "journal too small");
                assert!(needed > free);
                assert!(target.snapshot() == before, "something was written");
            }
            Err(e) => panic!("{e}"),
        }
    }
}

#[test]
fn hostile_writes_are_errors_not_panics() {
    let target = device(512, 4096, false, 512);
    let w = writer(&target);
    for writes in [
        vec![(DEV as u64 - 10, vec![1u8; 100])],
        vec![(u64::MAX - 5, vec![1u8; 10])],
        vec![(u64::MAX, vec![1u8; 1])],
        vec![(DEV as u64, vec![1u8; 1])],
    ] {
        assert!(
            matches!(w.plan(&*target, &writes), Err(Error::OutOfBounds { .. })),
            "{writes:?}"
        );
    }
    // Empty writes are skipped.
    assert!(w.plan(&*target, &[(5, Vec::new())]).is_ok());
}

#[test]
fn a_journal_the_writer_cannot_use_is_refused_with_a_reason() {
    let refused = |j: TestJournal, region: u64| -> String {
        let mut image = vec![0u8; DEV];
        j.write(&mut image, BASE as usize);
        let source: Arc<dyn BlockSource> = Arc::new(MemSource::new(image));
        match JournalWriter::open_region(&source, BASE, region, true) {
            Err(Error::ReadOnly { reason }) => reason.into_owned(),
            Err(e) => panic!("{e}"),
            Ok(_) => panic!("the journal was accepted"),
        }
    };
    let base = || TestJournal {
        start: 512,
        ..TestJournal::new(JSIZE)
    };
    assert!(
        refused(
            TestJournal {
                magic: 0x1234_5678,
                ..base()
            },
            JSIZE
        )
        .contains("journal header is damaged")
    );
    assert!(
        refused(
            TestJournal {
                magic: crate::test_volume::JNL_OLD_MAGIC,
                ..base()
            },
            JSIZE
        )
        .contains("old header format")
    );
    // A size that is not a multiple of 512 (the region is a bit larger).
    assert!(
        refused(
            TestJournal {
                size: JSIZE as i64 + 100,
                ..base()
            },
            JSIZE + 512
        )
        .contains("multiple of 512")
    );
    for blhdr in [4100, 32, 64] {
        let reason = refused(
            TestJournal {
                blhdr_size: blhdr,
                ..base()
            },
            JSIZE,
        );
        assert!(
            reason.contains("multiple of 512") || reason.contains("no room"),
            "{blhdr}: {reason}"
        );
    }
    // A block list header longer than the ring is the header's own error.
    assert!(
        refused(
            TestJournal {
                blhdr_size: 1 << 20,
                ..base()
            },
            JSIZE
        )
        .contains("journal header is damaged")
    );
    assert!(refused(base(), 20).contains("too small"));
    // A region past the device.
    let source: Arc<dyn BlockSource> = Arc::new(MemSource::new(vec![0u8; 100]));
    assert!(JournalWriter::open_region(&source, 90, JSIZE, true).is_err());
}

#[test]
fn a_stale_journal_is_reset_to_empty() {
    // A journal with a transaction in it, last mounted by someone else.
    let mut image: Vec<u8> = vec![0u8; DEV];
    TestJournal {
        lists: vec![TestList::first(1, vec![TestBlock::new(4, vec![0x77; 512])])],
        ..TestJournal::new(JSIZE)
    }
    .write(&mut image, BASE as usize);
    let target = Arc::new(MemTarget::new(image));
    let source: Arc<dyn BlockSource> = target.clone();
    let mut w = JournalWriter::open_region(&source, BASE, JSIZE, false).unwrap();
    assert!(w.needs_reset());
    assert!(!w.is_live());
    // A live journal with a transaction is not stale: the mount refuses it,
    // and the writer refuses to plan on it.
    let live = JournalWriter::open_region(&source, BASE, JSIZE, true).unwrap();
    assert!(!live.needs_reset());
    assert!(matches!(
        live.plan(&*target, &[(0, vec![1])]),
        Err(Error::ReadOnly { .. })
    ));
    w.reset(&*target).unwrap();
    assert!(!w.needs_reset());
    let header = on_disk_header(&target);
    assert_eq!((header.start, header.end), (512, 512));
    assert!(header.checksum_ok);
    let opened =
        journal::replay_region(Arc::new(MemSource::new(target.snapshot())), BASE, JSIZE).unwrap();
    assert_eq!(opened.state, JournalState::Clean);
}

// ---------------------------------------------------------------------
// Journaled volumes.
// ---------------------------------------------------------------------

const CONFIGS: [BlankJournal; 4] = [
    BlankJournal {
        size: MIN_JOURNAL,
        jhdr_size: 512,
        blhdr_size: 4096,
        little_endian: false,
    },
    BlankJournal {
        size: MIN_JOURNAL,
        jhdr_size: 512,
        blhdr_size: 4096,
        little_endian: true,
    },
    BlankJournal {
        size: 1 << 20,
        jhdr_size: 4096,
        blhdr_size: 1024,
        little_endian: false,
    },
    BlankJournal {
        size: 1 << 20,
        jhdr_size: 4096,
        blhdr_size: 4096,
        little_endian: true,
    },
];

fn jvolume(journal: BlankJournal, hfsx: Option<u8>) -> Vec<u8> {
    blank(&Blank {
        hfsx,
        journal: Some(journal),
        ..Blank::default()
    })
}

/// `(device byte of the journal, its size)` of a journaled volume image.
fn journal_at(image: &[u8]) -> (usize, u64) {
    let h = header_of(image);
    let jib = h.journal_info_block as usize * h.block_size as usize;
    let offset = u64::from_be_bytes(image[jib + 36..jib + 44].try_into().unwrap());
    let size = u64::from_be_bytes(image[jib + 44..jib + 52].try_into().unwrap());
    (offset as usize, size)
}

fn journal_header(image: &[u8]) -> Header {
    let (at, size) = journal_at(image);
    Header::parse(image[at..at + 48].try_into().unwrap(), size).expect("journal header")
}

fn assert_journal_empty(image: &[u8]) {
    let h = journal_header(image);
    assert_eq!(h.start, h.end, "the journal is not empty");
    assert!(h.checksum_ok);
}

fn mount_j(image: Vec<u8>) -> (Arc<MemTarget>, HfsPlusWrite) {
    let target = Arc::new(MemTarget::new(image));
    let fs = mount_writable(target.clone(), opts()).expect("mount_writable");
    (target, fs)
}

#[test]
fn a_journaled_blank_volume_is_clean_and_mounts_writable() {
    for config in CONFIGS {
        for hfsx in [None, Some(0xCF)] {
            let image = jvolume(config, hfsx);
            assert_clean(&image);
            let (_, fs) = mount_j(image);
            assert!(!fs.is_dirty());
        }
    }
}

/// One dump of a volume: path to `None` for a folder, `Some(content)` for a
/// file.
type Dump = BTreeMap<String, Option<Vec<u8>>>;

fn dump(fs: &dyn FileSystem) -> Dump {
    fn walk(fs: &dyn FileSystem, dir: NodeId, prefix: &str, out: &mut Dump) {
        for (name, (node, kind, _)) in list(fs, dir) {
            let path = format!("{prefix}{name}");
            if kind == NodeKind::Directory {
                out.insert(path.clone(), None);
                walk(fs, node, &format!("{path}/"), out);
            } else {
                out.insert(path, Some(read_all(fs, node)));
            }
        }
    }
    let mut out = Dump::new();
    walk(fs, fs.root(), "", &mut out);
    out
}

/// The operations of the tests (nine commits and a `close`), each followed by
/// `hook`; the volume ends with a folder `B` and a file `big` of 20,000
/// bytes.
fn script(fs: &HfsPlusWrite, mut hook: impl FnMut(&HfsPlusWrite)) {
    let a = dir(fs, ROOT, "A");
    hook(fs);
    let f1 = file(fs, a, "f1", &bytes_of(5000, 1));
    hook(fs);
    let big = file(fs, ROOT, "big", &bytes_of(70_000, 2));
    hook(fs);
    fs.rename(f1, ROOT, "g").unwrap();
    hook(fs);
    let b = dir(fs, ROOT, "B");
    hook(fs);
    fs.rename(a, b, "A2").unwrap();
    hook(fs);
    let again = bytes_of(20_000, 3);
    fs.overwrite(
        big,
        &mut &again[..],
        again.len() as u64,
        &NewTimes::default(),
        &mut proceed(),
    )
    .unwrap();
    hook(fs);
    fs.remove(f1).unwrap();
    hook(fs);
    fs.remove(a).unwrap();
    hook(fs);
    fs.close().unwrap();
    hook(fs);
}

fn script_result() -> Dump {
    let mut d = Dump::new();
    d.insert("B".to_owned(), None);
    d.insert("big".to_owned(), Some(bytes_of(20_000, 3)));
    d
}

#[test]
fn every_operation_on_a_journaled_volume_leaves_an_empty_journal_and_a_clean_volume() {
    for config in CONFIGS {
        for hfsx in [None, Some(0xCF), Some(0xBC)] {
            let (target, fs) = mount_j(jvolume(config, hfsx));
            let mut calls = 0;
            script(&fs, |fs| {
                calls += 1;
                let image = target.snapshot();
                assert_journal_empty(&image);
                let h = header_of(&image);
                assert_eq!(h.last_mounted_version, 0x4846_534A, "HFSJ");
                // Bit 8 is clear after an operation, set after `close` (the
                // tenth call).
                assert_eq!(fs.is_dirty(), calls < 10, "{calls}");
                assert_eq!(h.attributes & 0x100 != 0, calls >= 10, "{calls}");
                assert!(h.attributes & 0x2000 != 0, "still journaled");
            });
            let image = target.snapshot();
            assert_clean(&image);
            assert_journal_empty(&image);
            assert_eq!(dump(&fs), script_result());
            let ro = crate::mount(Arc::new(MemSource::new(image.clone()))).unwrap();
            assert_eq!(*ro.journal(), JournalState::Clean);
            assert_eq!(dump(&ro), script_result());
            // The sequence number started at 1 and moved on once per
            // transaction (nine).
            assert_eq!(journal_header(&image).sequence_num, 10, "{config:?}");
            // The closed volume mounts writable again.
            assert!(mount_writable(Arc::new(MemTarget::new(image)), opts()).is_ok());
        }
    }
}

#[test]
fn a_file_of_more_than_eight_extents_and_a_full_remove_through_the_journal() {
    for config in [CONFIGS[0], CONFIGS[2]] {
        let (target, fs) = mount_j(jvolume(config, None));
        fragment(&fs, &target, 60);
        let data = bytes_of(20 * 4096 - 17, 5);
        let node = file(&fs, ROOT, "fragmented", &data);
        assert_eq!(fs.extents(node, Stream::Data).unwrap().len(), 20);
        let wide = bytes_of(30 * 4096 - 3, 6);
        fs.overwrite(
            node,
            &mut &wide[..],
            wide.len() as u64,
            &NewTimes::default(),
            &mut proceed(),
        )
        .unwrap();
        assert_eq!(read_all(&fs, node), wide);
        let second = file(&fs, ROOT, "second", &bytes_of(10 * 4096, 7));
        fs.remove(second).unwrap();
        fs.close().unwrap();
        let image = target.snapshot();
        assert_clean(&image);
        assert_journal_empty(&image);
        let free = bitmap_of(&image).iter().filter(|used| !**used).count();
        assert_eq!(u32::try_from(free).unwrap(), header_of(&image).free_blocks);
        let ro = crate::mount(Arc::new(MemSource::new(image))).unwrap();
        let again = ro.lookup(ROOT, "fragmented").unwrap().unwrap();
        assert_eq!(read_all(&ro, again), wide);
    }
}

#[test]
fn a_transaction_the_journal_cannot_hold_writes_nothing_and_does_not_fail_the_writer() {
    let (target, fs) = mount_j(jvolume(CONFIGS[0], None));
    dir(&fs, ROOT, "first");
    let before = target.snapshot();
    fs.limit_journal_room(Some(1000));
    let err = fs
        .create_dir(ROOT, "second", &NewTimes::default())
        .unwrap_err();
    assert!(
        matches!(
            err,
            Error::NoSpace {
                what: "journal too small",
                ..
            }
        ),
        "{err}"
    );
    assert!(target.snapshot() == before, "the failed operation wrote");
    // Not a failed writer: with room again the same operation works.
    fs.limit_journal_room(None);
    dir(&fs, ROOT, "second");
    fs.close().unwrap();
    let image = target.snapshot();
    assert_clean(&image);
    let ro = crate::mount(Arc::new(MemSource::new(image))).unwrap();
    assert!(ro.lookup(ROOT, "second").unwrap().is_some());
    // The very first operation failing leaves only the header changed (the
    // dirty bit goes first).
    let (target, fs) = mount_j(jvolume(CONFIGS[0], None));
    let before = target.snapshot();
    fs.limit_journal_room(Some(1000));
    assert!(fs.create_dir(ROOT, "x", &NewTimes::default()).is_err());
    let after = target.snapshot();
    let outside = (0..before.len())
        .filter(|&i| before[i] != after[i] && !(1024..1536).contains(&i))
        .count();
    assert_eq!(outside, 0, "bytes outside the header changed");
}

// ---------------------------------------------------------------------
// Crash cuts.
// ---------------------------------------------------------------------

#[derive(Clone)]
enum Event {
    Write(u64, Vec<u8>),
    Flush,
}

/// A target that logs every write and flush, so a crash at any point can be
/// rebuilt from the base image.
struct LogTarget {
    inner: MemTarget,
    log: Mutex<Vec<Event>>,
}

impl LogTarget {
    fn new(image: Vec<u8>) -> Self {
        Self {
            inner: MemTarget::new(image),
            log: Mutex::new(Vec::new()),
        }
    }

    fn events(&self) -> usize {
        self.log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    fn take_log(&self) -> Vec<Event> {
        std::mem::take(&mut *self.log.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl BlockSource for LogTarget {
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

impl BlockTarget for LogTarget {
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<()> {
        self.inner.write_at(offset, buf)?;
        self.log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Event::Write(offset, buf.to_vec()));
        Ok(())
    }

    fn flush(&self) -> Result<()> {
        self.inner.flush()?;
        self.log
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(Event::Flush);
        Ok(())
    }
}

fn put_bytes(image: &mut [u8], offset: u64, bytes: &[u8]) {
    let at = offset as usize;
    image[at..at + bytes.len()].copy_from_slice(bytes);
}

/// The states a crash image may be in, as (index of the state, its dump).
type Allowed<'a> = Vec<(usize, &'a Dump)>;

/// What a crash image must be: mounts (replaying), lists as one of `allowed`,
/// passes our checker on the replayed view, and is refused by the writable
/// mount exactly when a journal replay is pending. Returns the index of the
/// state it is.
fn verify(image: &[u8], allowed: &Allowed<'_>, what: &str) -> usize {
    let source: Arc<dyn BlockSource> = Arc::new(MemSource::new(image.to_vec()));
    let header = read_header(&*source).unwrap_or_else(|e| panic!("{what}: header: {e}"));
    let opened = journal::open(Arc::clone(&source), 0, &header).unwrap();
    let pending = match &opened.state {
        JournalState::Clean => false,
        JournalState::Replayed {
            stopped_early: false,
            ..
        } => true,
        other => panic!("{what}: journal state {other:?}"),
    };
    let ro = crate::mount(Arc::clone(&source)).unwrap_or_else(|e| panic!("{what}: mount: {e}"));
    let seen = dump(&ro);
    let found = allowed
        .iter()
        .find(|(_, d)| **d == seen)
        .map(|(i, _)| *i)
        .unwrap_or_else(|| {
            panic!(
                "{what}: lists as neither the state before nor after: {:?}",
                seen.keys()
            )
        });
    let report = check(opened.device);
    // A crash image is dirty (bit 8 clear), which the checker reports.
    assert!(
        report
            .problems
            .iter()
            .all(|p| p.contains("not cleanly unmounted")),
        "{what}: check on the replayed view:\n{report}"
    );
    let target = Arc::new(MemTarget::new(image.to_vec()));
    let mounted = mount_writable(target.clone(), opts());
    assert_eq!(target.snapshot(), image, "{what}: the mount wrote");
    match (pending, mounted) {
        (true, Err(Error::ReadOnly { reason })) => {
            assert!(reason.contains("needs replaying"), "{what}: {reason}");
        }
        (false, Ok(_)) => {}
        (p, r) => panic!("{what}: replay pending {p}, mount {:?}", r.map(|_| ())),
    }
    found
}

/// Subsets of `n` writes to try: all of them when few, else the single
/// writes, their complements, the halves, the evens, the odds and some
/// pseudo-random ones.
fn subsets(n: usize) -> Vec<Vec<bool>> {
    let mut out: Vec<Vec<bool>> = Vec::new();
    if n <= 6 {
        for mask in 0..(1u32 << n) {
            out.push((0..n).map(|i| (mask >> i) & 1 == 1).collect());
        }
        return out;
    }
    for i in 0..n {
        out.push((0..n).map(|j| j == i).collect());
        out.push((0..n).map(|j| j != i).collect());
    }
    out.push((0..n).map(|j| j < n / 2).collect());
    out.push((0..n).map(|j| j >= n / 2).collect());
    out.push((0..n).map(|j| j % 2 == 0).collect());
    out.push((0..n).map(|j| j % 2 == 1).collect());
    let mut x: u32 = 0x9E37_79B9;
    for _ in 0..12 {
        out.push(
            (0..n)
                .map(|_| {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (x >> 16) & 1 == 1
                })
                .collect(),
        );
    }
    out
}

/// Runs the script on `base`, then rebuilds every crash image from the log
/// and verifies it. Returns how many images it checked.
fn crash_cuts(base: Vec<u8>, with_subsets: bool) -> usize {
    let target = Arc::new(LogTarget::new(base.clone()));
    let fs = mount_writable(target.clone(), opts()).unwrap();
    // states[i] = (events after operation i, volume after it); state 0 is
    // the volume before any operation.
    let mut states: Vec<(usize, Dump)> = vec![(0, dump(&fs))];
    script(&fs, |fs| states.push((target.events(), dump(fs))));
    drop(fs);
    assert_eq!(states.last().map(|s| &s.1), Some(&script_result()));
    let log = target.take_log();
    assert_eq!(states.last().map(|s| s.0), Some(log.len()));

    // After exactly the events of operation `i` the volume is state `i`; in
    // the middle of operation `i` it is state `i - 1` or `i`.
    let at = |e: usize| -> Allowed<'_> {
        if let Some(i) = states.iter().position(|s| s.0 == e) {
            return vec![(i, &states[i].1)];
        }
        let i = states
            .iter()
            .position(|s| s.0 > e)
            .unwrap_or(states.len() - 1)
            .max(1);
        vec![(i - 1, &states[i - 1].1), (i, &states[i].1)]
    };
    let between = |lo: usize, hi: usize| -> Allowed<'_> {
        let mut out = at(lo);
        for item in at(hi) {
            if !out.iter().any(|(i, _)| *i == item.0) {
                out.push(item);
            }
        }
        out
    };

    let mut checked = 0usize;
    // Every prefix of the events, and each big write torn at half.
    let mut running = base.clone();
    let mut last = 0usize;
    for e in 0..=log.len() {
        let state = verify(&running, &at(e), &format!("prefix of {e} events"));
        assert!(state >= last, "the state went back at event {e}");
        last = state;
        checked += 1;
        if let Some(Event::Write(offset, bytes)) = log.get(e) {
            if bytes.len() > 512 {
                // Torn: the first whole sectors of the first half.
                let half = bytes.len() / 2 / 512 * 512;
                let mut torn = running.clone();
                put_bytes(&mut torn, *offset, &bytes[..half]);
                verify(
                    &torn,
                    &between(e, e + 1),
                    &format!("write {e} torn after {half} bytes"),
                );
                checked += 1;
            }
            put_bytes(&mut running, *offset, bytes);
        }
    }
    assert!(
        running[..] == target.inner.snapshot()[..],
        "the log is not the target"
    );

    if with_subsets {
        // Between two flushes a disk may apply the writes in any order, and
        // lose any of them in a crash.
        let mut prefix = base.clone();
        let mut from = 0usize;
        while from < log.len() {
            // The window: the writes up to the next flush.
            let to = log[from..]
                .iter()
                .position(|e| matches!(e, Event::Flush))
                .map_or(log.len(), |p| from + p);
            let window: Vec<(u64, &Vec<u8>)> = log[from..to]
                .iter()
                .filter_map(|e| match e {
                    Event::Write(o, b) => Some((*o, b)),
                    Event::Flush => None,
                })
                .collect();
            if window.len() > 1 {
                let want = between(from, to);
                for (n, subset) in subsets(window.len()).into_iter().enumerate() {
                    let mut image = prefix.clone();
                    // Odd subsets are applied backwards.
                    let order: Vec<usize> = if n % 2 == 1 {
                        (0..window.len()).rev().collect()
                    } else {
                        (0..window.len()).collect()
                    };
                    for i in order {
                        if subset[i] {
                            put_bytes(&mut image, window[i].0, window[i].1);
                        }
                    }
                    verify(
                        &image,
                        &want,
                        &format!("window at {from}, subset {subset:?}"),
                    );
                    checked += 1;
                }
            }
            for (o, b) in &window {
                put_bytes(&mut prefix, *o, b);
            }
            from = to + 1;
        }
    }
    checked
}

#[test]
fn a_crash_at_any_write_leaves_the_state_before_or_after_an_operation() {
    let mut total = 0;
    for (i, config) in CONFIGS.iter().enumerate() {
        // The subset windows on two configurations: they are the slow part.
        total += crash_cuts(jvolume(*config, None), i % 2 == 0);
    }
    total += crash_cuts(jvolume(CONFIGS[0], Some(0xCF)), false);
    assert!(total > 100, "{total} images");
}

// ---------------------------------------------------------------------
// Refusals and the stale journal.
// ---------------------------------------------------------------------

fn edit_journal(image: &mut [u8], f: impl FnOnce(&mut [u8], usize, u64)) {
    let (at, size) = journal_at(image);
    f(image, at, size);
}

fn jib_at(image: &[u8]) -> usize {
    let h = header_of(image);
    h.journal_info_block as usize * h.block_size as usize
}

/// Edits the volume header and its alternate copy.
fn set_vh(image: &mut [u8], f: impl Fn(&mut [u8])) {
    let end = image.len();
    for at in [1024, end - 1024] {
        f(&mut image[at..at + 512]);
    }
}

#[test]
fn the_journal_refusals_say_why_and_write_nothing() {
    let base = jvolume(CONFIGS[0], None);
    let with_txn = |good: bool| {
        let mut image = base.clone();
        edit_journal(&mut image, |image, at, size| {
            let list = TestList::first(1, vec![TestBlock::new(1, vec![0x55; 512])]);
            let list = if good { list } else { list.bad() };
            TestJournal {
                lists: vec![list],
                ..TestJournal::new(size)
            }
            .write(image, at);
        });
        image
    };
    // A journal with a transaction in it: macOS replays it, we do not write.
    assert!(refusal(with_txn(true)).contains("needs replaying"));
    assert!(refusal(with_txn(false)).contains("needs replaying"));

    let jib = jib_at(&base);
    let flags = |value: u32| {
        let mut image = base.clone();
        put32(&mut image, jib, value);
        image
    };
    assert!(refusal(flags(2)).contains("another device"));
    assert!(refusal(flags(0)).contains("another device"));
    assert!(refusal(flags(1 | 2)).contains("another device"));

    let mut image = base.clone();
    edit_journal(&mut image, |image, at, _| image[at..at + 4].fill(0));
    assert!(refusal(image).contains("journal header is damaged"));

    let mut image = base.clone();
    edit_journal(&mut image, |image, at, _| {
        image[at..at + 4].copy_from_slice(&crate::test_volume::JNL_OLD_MAGIC.to_be_bytes());
    });
    assert!(refusal(image).contains("old header format"));

    // The journal outside the volume, and the info block outside it.
    let mut image = base.clone();
    let len = image.len() as u64;
    image[jib + 36..jib + 44].copy_from_slice(&(len - 4096).to_be_bytes());
    assert!(refusal(image).contains("outside the volume"));
    let mut image = base.clone();
    set_vh(&mut image, |vh| put32(vh, 12, 100_000));
    assert!(refusal(image).contains("journal info block lies outside"));
    let mut image = base.clone();
    set_vh(&mut image, |vh| put32(vh, 12, 0));
    assert!(refusal(image).contains("journal info block"));

    // Bit 8 clear: fine for a live, empty journal (an interrupted mount),
    // refused when the journal is stale (a non-journaling mount crashed).
    let mut dirty = base.clone();
    set_vh(&mut dirty, |vh| {
        let a = get32(vh, 4);
        put32(vh, 4, a & !0x100);
    });
    let (target, fs) = mount_j(dirty.clone());
    dir(&fs, ROOT, "after an interrupted mount");
    fs.close().unwrap();
    assert_clean(&target.snapshot());
    assert!(header_of(&target.snapshot()).attributes & 0x100 != 0);
    let mut stale_dirty = dirty;
    set_vh(&mut stale_dirty, |vh| put32(vh, 8, 0x4154_4C53));
    assert!(refusal(stale_dirty).contains("cleanly"));
}

#[test]
fn a_journal_never_initialised_gets_its_header_with_the_first_change() {
    for config in [CONFIGS[0], CONFIGS[2]] {
        let mut base = jvolume(config, None);
        let (at, size) = journal_at(&base);
        base[at..at + size as usize].fill(0);
        let jib = jib_at(&base);
        put32(&mut base, jib, 1 | 4);

        // Mounting and closing write nothing.
        let (target, fs) = mount_j(base.clone());
        fs.close().unwrap();
        assert_eq!(target.snapshot(), base);

        let (target, fs) = mount_j(base);
        file(&fs, ROOT, "first", b"journaled from the start");
        fs.close().unwrap();
        let image = target.snapshot();
        assert_eq!(get32(&image, jib), 1, "the flag is cleared");
        assert_eq!(header_of(&image).last_mounted_version, 0x4846_534A);
        assert_journal_empty(&image);
        assert_clean(&image);

        // And it is an ordinary journal from then on.
        let (target, fs) = mount_j(image);
        dir(&fs, ROOT, "second");
        fs.close().unwrap();
        assert_clean(&target.snapshot());
    }
}

#[test]
fn a_cut_while_a_new_journal_is_initialised_leaves_the_state_before_or_after() {
    let mut base = jvolume(CONFIGS[0], None);
    let (at, size) = journal_at(&base);
    base[at..at + size as usize].fill(0);
    let jib = jib_at(&base);
    put32(&mut base, jib, 1 | 4);
    let listing =
        |image: &[u8]| dump(&crate::mount(Arc::new(MemSource::new(image.to_vec()))).unwrap());
    let before = listing(&base);

    let target = Arc::new(LogTarget::new(base.clone()));
    let fs = mount_writable(target.clone(), opts()).unwrap();
    file(&fs, ROOT, "first", b"journaled from the start");
    let after = listing(&target.inner.snapshot());
    fs.close().unwrap();

    let allowed: Allowed<'_> = vec![(0, &before), (1, &after)];
    let mut image = base;
    let mut states = Vec::new();
    for (i, event) in target.take_log().into_iter().enumerate() {
        if let Event::Write(offset, bytes) = event {
            put_bytes(&mut image, offset, &bytes);
            states.push(verify(&image, &allowed, &format!("after event {i}")));
        }
    }
    assert!(
        states.contains(&0) && states.last() == Some(&1),
        "{states:?}"
    );
}

#[test]
fn a_stale_journal_is_emptied_before_hfsj_is_written() {
    for config in [CONFIGS[0], CONFIGS[2]] {
        let mut image = jvolume(config, None);
        let h = header_of(&image);
        // A transaction that would wreck the catalog's first node if replayed.
        let catalog_node =
            u64::from(h.catalog_file.extents[0].start_block) * u64::from(h.block_size);
        let jhdr = u64::from(config.jhdr_size);
        edit_journal(&mut image, |image, at, size| {
            TestJournal {
                little_endian: config.little_endian,
                jhdr_size: config.jhdr_size as i32,
                blhdr_size: config.blhdr_size as i32,
                start: i64::from(config.jhdr_size),
                lists: vec![TestList::first(
                    1,
                    vec![TestBlock::new(
                        (catalog_node / jhdr) as i64,
                        vec![0xEE; config.jhdr_size as usize],
                    )],
                )],
                ..TestJournal::new(size)
            }
            .write(image, at);
        });
        // Last mounted by something that does not journal.
        set_vh(&mut image, |vh| put32(vh, 8, 0x3130_2E30));
        let before = journal_header(&image);
        assert_ne!(before.start, before.end);
        assert_eq!(
            *crate::mount(Arc::new(MemSource::new(image.clone())))
                .unwrap()
                .journal(),
            JournalState::Clean,
            "the reader ignores a stale journal"
        );

        let target = Arc::new(LogTarget::new(image));
        let fs = mount_writable(target.clone(), opts()).expect("a stale journal is not a refusal");
        assert_eq!(target.events(), 0, "the mount wrote");
        dir(&fs, ROOT, "first");
        // The reset is the very first write, the header with the dirty bit
        // the second.
        let log = target.take_log();
        let writes: Vec<u64> = log
            .iter()
            .filter_map(|e| match e {
                Event::Write(o, _) => Some(*o),
                Event::Flush => None,
            })
            .collect();
        let (journal_base, _) = journal_at(&target.inner.snapshot());
        assert_eq!(writes[0], journal_base as u64, "the journal reset is first");
        assert_eq!(writes[1], 1024, "the dirty bit second");
        let now = journal_header(&target.inner.snapshot());
        assert_eq!(now.start, now.end);
        dir(&fs, ROOT, "second");
        fs.close().unwrap();
        let image = target.inner.snapshot();
        assert_clean(&image);
        assert_journal_empty(&image);
        assert_eq!(header_of(&image).last_mounted_version, 0x4846_534A);
        let ro = crate::mount(Arc::new(MemSource::new(image))).unwrap();
        assert_eq!(*ro.journal(), JournalState::Clean);
        assert!(ro.lookup(ROOT, "first").unwrap().is_some());
        assert!(ro.lookup(ROOT, "second").unwrap().is_some());
    }
}

#[test]
fn a_volume_that_is_not_journaled_still_gets_atls() {
    let target = Arc::new(MemTarget::new(blank(&Blank::default())));
    let fs = mount_writable(target.clone(), opts()).unwrap();
    dir(&fs, ROOT, "x");
    assert_eq!(
        header_of(&target.snapshot()).last_mounted_version,
        0x4154_4C53
    );
    fs.close().unwrap();
    assert_eq!(
        header_of(&target.snapshot()).last_mounted_version,
        0x4154_4C53
    );
}

#[test]
fn a_write_that_fails_part_way_leaves_the_state_before_or_after_and_fails_the_writer() {
    /// A target that refuses every write after the first `left`.
    struct Failing {
        inner: MemTarget,
        left: Mutex<usize>,
    }
    impl BlockSource for Failing {
        fn len(&self) -> u64 {
            self.inner.len()
        }
        fn sector_size(&self) -> u32 {
            512
        }
        fn read_at(&self, o: u64, b: &mut [u8]) -> Result<()> {
            self.inner.read_at(o, b)
        }
    }
    impl BlockTarget for Failing {
        fn write_at(&self, o: u64, b: &[u8]) -> Result<()> {
            let mut left = self.left.lock().unwrap_or_else(PoisonError::into_inner);
            if *left == 0 {
                return Err(Error::unsupported("the disk went away"));
            }
            *left -= 1;
            drop(left);
            self.inner.write_at(o, b)
        }
        fn flush(&self) -> Result<()> {
            self.inner.flush()
        }
    }
    // Count the writes of one `create_dir`, then fail at each of them.
    let base = jvolume(CONFIGS[0], None);
    let log = Arc::new(LogTarget::new(base.clone()));
    let fs = mount_writable(log.clone(), opts()).unwrap();
    dir(&fs, ROOT, "A");
    let n = log
        .take_log()
        .iter()
        .filter(|e| matches!(e, Event::Write(..)))
        .count();
    assert!(n >= 6, "{n}");
    let none = dump(&crate::mount(Arc::new(MemSource::new(base.clone()))).unwrap());
    let mut after = none.clone();
    after.insert("A".to_owned(), None);
    for fail_at in 0..n {
        let target = Arc::new(Failing {
            inner: MemTarget::new(base.clone()),
            left: Mutex::new(fail_at),
        });
        let fs = mount_writable(target.clone(), opts()).unwrap();
        assert!(
            fs.create_dir(ROOT, "A", &NewTimes::default()).is_err(),
            "write {fail_at} failed but the operation did not"
        );
        assert!(fs.create_dir(ROOT, "B", &NewTimes::default()).is_err());
        let image = target.inner.snapshot();
        verify(
            &image,
            &vec![(0, &none), (1, &after)],
            &format!("failed at write {fail_at}"),
        );
    }
}

// ---------------------------------------------------------------------
// The recorder.
// ---------------------------------------------------------------------

#[test]
fn the_recorder_records_in_order_and_writes_nothing() {
    let inner = Arc::new(MemTarget::new(vec![0u8; 4096]));
    let recorder = Recorder::new(inner.clone());
    recorder.write_at(10, &[1, 2, 3]).unwrap();
    recorder.write_at(0, &[9]).unwrap();
    assert!(recorder.write_at(4095, &[1, 2]).is_err());
    let mut b = [7u8; 2];
    recorder.read_at(0, &mut b).unwrap();
    assert_eq!(b, [0, 0], "reads go to the target, not the recording");
    assert_eq!(recorder.take(), vec![(10, vec![1, 2, 3]), (0, vec![9])]);
    assert!(recorder.take().is_empty());
    assert_eq!(inner.snapshot(), vec![0u8; 4096]);
}

// ---------------------------------------------------------------------
// The outside checker.
// ---------------------------------------------------------------------

/// Does to an image from Linux's `mkfs.hfsplus -J` what macOS does at its
/// first mount of it: the journal info block says the journal is "to be
/// initialised" (flag 4) and the journal is zeros, so the journal gets its
/// header (empty, 512-byte blocks, 4096-byte block list headers) and the flag
/// goes. The writer refuses such a volume (it does not create journals); the
/// harness needs a journal to write through. An image without that flag is
/// left alone.
pub(crate) fn init_journal(path: &std::path::Path) {
    let mut bytes = std::fs::read(path).unwrap();
    let h = header_of(&bytes);
    if h.attributes & 0x2000 == 0 || h.journal_info_block == 0 {
        return;
    }
    let jib = jib_at(&bytes);
    let flags = get32(&bytes, jib);
    if flags & 4 == 0 {
        return;
    }
    let (at, size) = journal_at(&bytes);
    TestJournal {
        start: 512,
        ..TestJournal::new(size)
    }
    .write(&mut bytes, at);
    put32(&mut bytes, jib, flags & !4);
    std::fs::write(path, &bytes).unwrap();
}

/// The journal and the header of a harness image, after the run.
fn assert_harness_journal(variant: &str) {
    let image = std::env::var("ATLAS_HFSPLUS_SCRATCH")
        .map_or_else(|_| std::env::temp_dir(), std::path::PathBuf::from)
        .join("atlas-hfsplus-c4a")
        .join(format!("harness-{variant}.img"));
    let bytes = std::fs::read(image).unwrap();
    let h: VolumeHeader = header_of(&bytes);
    assert!(h.attributes & 0x2000 != 0, "{variant} lost its journal");
    assert_eq!(h.last_mounted_version, 0x4846_534A, "HFSJ");
    assert!(h.attributes & 0x100 != 0, "closed cleanly");
    assert_journal_empty(&bytes);
}

#[test]
#[ignore = "needs WSL kali-linux with hfsprogs (fsck.hfsplus, mkfs.hfsplus)"]
fn fsck_hfsplus_accepts_what_the_writer_wrote_on_a_journaled_hfsplus() {
    harness("hfsplus-journaled", "-J", false);
    assert_harness_journal("hfsplus-journaled");
}

#[test]
#[ignore = "needs WSL kali-linux with hfsprogs (fsck.hfsplus, mkfs.hfsplus)"]
fn fsck_hfsplus_accepts_what_the_writer_wrote_on_a_journaled_hfsx() {
    harness("hfsx-journaled", "-J -s", false);
    assert_harness_journal("hfsx-journaled");
}

#[test]
#[ignore = "needs WSL kali-linux with hfsprogs (fsck.hfsplus, mkfs.hfsplus)"]
fn fsck_hfsplus_accepts_a_fragmented_file_on_a_journaled_volume() {
    harness("fragmented-journaled", "-J", true);
    assert_harness_journal("fragmented-journaled");
}

/// A crash in the middle of a transaction (after its journal header, before
/// its blocks are home), through `fsck.hfsplus -fn`. Records what it says:
/// the Linux port may not replay a journal.
#[test]
#[ignore = "needs WSL kali-linux with hfsprogs (fsck.hfsplus, mkfs.hfsplus)"]
#[allow(clippy::print_stdout)]
fn a_crash_cut_image_through_fsck_hfsplus() {
    let (image, _) = base_image("journaled-cut", "-J", 16);
    let bytes = std::fs::read(&image).unwrap();
    let target = Arc::new(LogTarget::new(bytes.clone()));
    let fs = mount_writable(target.clone(), opts()).unwrap();
    let a = dir(&fs, ROOT, "Folder");
    file(&fs, a, "file", &bytes_of(30_000, 4));
    dir(&fs, ROOT, "Another");
    drop(fs);
    let log = target.take_log();
    let (journal_base, _) = journal_at(&bytes);
    // The header writes of the last transaction: step 2 (end moves) then 4.
    let headers: Vec<usize> = log
        .iter()
        .enumerate()
        .filter_map(|(i, e)| match e {
            Event::Write(o, _) if *o == journal_base as u64 => Some(i),
            _ => None,
        })
        .collect();
    let step2 = headers[headers.len() - 2];
    let mut cut = bytes.clone();
    for e in &log[..=step2] {
        if let Event::Write(o, b) = e {
            put_bytes(&mut cut, *o, b);
        }
    }
    let h = journal_header(&cut);
    assert_ne!(h.start, h.end, "the cut is mid-transaction");
    let cut_path = image.with_file_name("journaled-cut-mid.img");
    std::fs::write(&cut_path, &cut).unwrap();
    let win = cut_path.to_string_lossy().replace('\\', "/");
    let wsl_cut = wsl(&format!("wslpath -a '{win}'")).trim().to_owned();
    let out = wsl(&format!(
        "cp '{wsl_cut}' /tmp/atlas-c5-cut.img && fsck.hfsplus -fn /tmp/atlas-c5-cut.img; echo exit=$?"
    ));
    println!("fsck.hfsplus on the image cut after the journal header write:\n{out}");
    // Our own reader replays it to the state after the third operation.
    let ro = crate::mount(Arc::new(MemSource::new(cut.clone()))).unwrap();
    assert!(matches!(ro.journal(), JournalState::Replayed { .. }));
    assert!(ro.lookup(ROOT, "Another").unwrap().is_some());
    let src: Arc<dyn BlockSource> = Arc::new(MemSource::new(cut));
    let header = read_header(&*src).unwrap();
    let opened = journal::open(src, 0, &header).unwrap();
    let report = check(opened.device);
    assert!(
        report
            .problems
            .iter()
            .all(|p| p.contains("not cleanly unmounted")),
        "{report}"
    );
    // And fsck.hfsplus asked to repair the copy: on Linux it does not replay
    // the journal (the second `-fn` still wants it replayed).
    let fixed = wsl(
        "fsck.hfsplus -fy /tmp/atlas-c5-cut.img; echo exit=$?; fsck.hfsplus -fn /tmp/atlas-c5-cut.img; echo exit=$?",
    );
    println!("fsck.hfsplus -fy, then -fn, on the same cut image:\n{fixed}");
}
