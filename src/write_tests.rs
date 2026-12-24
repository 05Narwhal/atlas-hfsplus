// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tests of the writable mount ([`crate::write`]) and the checker
//! ([`crate::check`]): names, the refusals, overflow extents, a cancelled or
//! failed operation, the commit order, hostile headers, and (ignored, needs
//! WSL with `hfsprogs`) the outside checker `fsck.hfsplus`.

use std::collections::BTreeMap;
use std::io::Read;
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};

use atlas_fs_core::error::Error;
use atlas_fs_core::fs::WriteVerdict;
use atlas_fs_core::fs::{
    DirBatch, DirProgress, FileSystem, FileSystemWrite, NewTimes, NodeId, NodeKind, Stream,
    Timestamp,
};
use atlas_fs_core::io::block::{BlockSource, BlockTarget, MemSource, MemTarget};

use crate::catalog::FolderRecord;
use crate::check::check;
use crate::extents::ForkData;
use crate::test_blank::{Blank, HFS_EPOCH, NODE, blank, get32, put16, put32};
use crate::unicode::decompose;
use crate::volume_header::VolumeHeader;
use crate::write::{HfsPlusWrite, WriteOptions, catalog_key, encode_folder, mount_writable};

pub(crate) const ROOT: NodeId = NodeId(2);
/// The fixed clock of the tests.
const NOW_UNIX: i64 = 1_700_000_000;

pub(crate) fn opts() -> WriteOptions {
    WriteOptions {
        utc_offset_secs: 0,
        repair: None,
        now: Arc::new(|| Timestamp::from_unix(NOW_UNIX, 0)),
    }
}

pub(crate) fn mount(image: Vec<u8>) -> (Arc<MemTarget>, HfsPlusWrite) {
    let target = Arc::new(MemTarget::new(image));
    if let Ok(reader) = crate::mount(target.clone()) {
        // What the write mount accepts, health() said it would.
        assert_eq!(reader.health().write, WriteVerdict::Allowed);
    }
    let fs = mount_writable(target.clone(), opts()).expect("mount_writable");
    assert_eq!(fs.health().write, WriteVerdict::Allowed);
    (target, fs)
}

pub(crate) fn refusal(image: Vec<u8>) -> String {
    let target = Arc::new(MemTarget::new(image.clone()));
    let result = mount_writable(target.clone(), opts());
    assert_eq!(target.snapshot(), image, "a refused mount wrote something");
    match result {
        Err(Error::ReadOnly { reason }) => {
            // health() says so too, except for what only reading the bitmap and the trees
            // for editing finds.
            let deep = [
                "bitmap marks block",
                "B-tree is not one",
                "allocation file is not one",
            ]
            .iter()
            .any(|w| reason.contains(w));
            if let Ok(reader) = crate::mount(Arc::new(MemSource::new(image))) {
                let health = reader.health();
                assert!(
                    deep || matches!(health.write, WriteVerdict::Refused(_)),
                    "{reason}: {health:?}"
                );
            }
            reason.into_owned()
        }
        Err(other) => panic!("expected ReadOnly, got {other:?}"),
        Ok(_) => panic!("the mount was not refused"),
    }
}

pub(crate) fn dir(fs: &HfsPlusWrite, parent: NodeId, name: &str) -> NodeId {
    fs.create_dir(parent, name, &NewTimes::default())
        .unwrap_or_else(|e| panic!("create_dir {name:?}: {e}"))
}

pub(crate) fn file(fs: &HfsPlusWrite, parent: NodeId, name: &str, data: &[u8]) -> NodeId {
    fs.create_file(
        parent,
        name,
        &mut &data[..],
        data.len() as u64,
        &NewTimes::default(),
        &mut |_| ControlFlow::Continue(()),
    )
    .unwrap_or_else(|e| panic!("create_file {name:?}: {e}"))
}

pub(crate) fn bytes_of(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| {
            (i as u8)
                .wrapping_mul(31)
                .wrapping_add(seed)
                .wrapping_add((i >> 8) as u8)
        })
        .collect()
}

/// `(node, kind, size)` of every entry of `dir`, by name.
pub(crate) fn list(
    fs: &dyn FileSystem,
    dir: NodeId,
) -> BTreeMap<String, (NodeId, NodeKind, Option<u64>)> {
    let mut stream = fs.read_dir(dir).expect("read_dir");
    let mut batch = DirBatch::new();
    let mut out = BTreeMap::new();
    loop {
        batch.clear();
        let progress = stream.next_batch(&mut batch, 64).expect("next_batch");
        for e in batch.iter() {
            assert!(
                out.insert(e.name.to_owned(), (e.node, e.kind, e.size))
                    .is_none()
            );
        }
        if progress == DirProgress::Done {
            return out;
        }
    }
}

pub(crate) fn read_all(fs: &dyn FileSystem, node: NodeId) -> Vec<u8> {
    let src = fs.open(node, Stream::Data).expect("open");
    let mut out = vec![0u8; src.len() as usize];
    src.read_at(0, &mut out).expect("read");
    out
}

pub(crate) fn assert_clean(image: &[u8]) {
    let report = check(Arc::new(MemSource::new(image.to_vec())));
    assert!(report.is_clean(), "check found problems:\n{report}");
}

pub(crate) fn header_of(image: &[u8]) -> VolumeHeader {
    VolumeHeader::parse(&image[1024..1536]).expect("volume header")
}

fn diff(a: &[u8], b: &[u8]) -> Vec<usize> {
    assert_eq!(a.len(), b.len());
    (0..a.len()).filter(|&i| a[i] != b[i]).collect()
}

pub(crate) fn proceed() -> impl FnMut(u64) -> ControlFlow<()> {
    |_| ControlFlow::Continue(())
}

// ---------------------------------------------------------------------
// Mounting and refusals.
// ---------------------------------------------------------------------

#[test]
fn the_blank_volume_is_clean_and_mounts() {
    for hfsx in [None, Some(0xCF), Some(0xBC)] {
        let image = blank(&Blank {
            hfsx,
            ..Blank::default()
        });
        assert_clean(&image);
        let (_, fs) = mount(image);
        assert!(!fs.is_dirty());
        assert!(fs.writer().is_some());
    }
}

#[test]
fn each_refusal_says_why_and_writes_nothing() {
    let base = blank(&Blank::default());
    let edit = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut image = base.clone();
        f(&mut image);
        image
    };
    let set_attr = |bit: u32, on: bool| {
        edit(&move |image| {
            let end = image.len();
            for at in [1024, end - 1024] {
                let attrs = get32(image, at + 4);
                let attrs = if on { attrs | bit } else { attrs & !bit };
                put32(image, at + 4, attrs);
            }
        })
    };
    assert!(refusal(set_attr(1 << 7, true)).contains("hardware"));
    assert!(refusal(set_attr(1 << 15, true)).contains("software"));
    // The journaled bit with no journal info block (the journal refusals have their own tests).
    assert!(refusal(set_attr(1 << 13, true)).contains("journal info block"));
    assert!(refusal(set_attr(1 << 8, false)).contains("cleanly"));
    assert!(refusal(set_attr(1 << 11, true)).contains("inconsistent"));
    assert!(refusal(set_attr(1 << 12, true)).contains("reuses"));
    // Catalog ids almost used up.
    let ids = edit(&|image| {
        let end = image.len();
        for at in [1024, end - 1024] {
            put32(image, at + 64, u32::MAX - 100);
        }
    });
    assert!(refusal(ids).contains("catalog node id"));
    // A bitmap that marks the catalog's first block free.
    let h = header_of(&base);
    let cat = h.catalog_file.extents[0].start_block as usize;
    let alloc = h.allocation_file.extents[0].start_block as usize;
    let freed = edit(&|image| {
        image[alloc * 4096 + cat / 8] &= !(0x80 >> (cat % 8));
    });
    assert!(refusal(freed).contains("marks block"));
    // The last block (the alternate header's) marked free.
    let last = 599usize;
    let freed = edit(&|image| {
        image[alloc * 4096 + last / 8] &= !(0x80 >> (last % 8));
    });
    assert!(refusal(freed).contains("marks block"));
    // A volume wrapped in an HFS wrapper.
    let wrapped = crate::test_volume::wrap(&base);
    assert!(refusal(wrapped).contains("wrapper"));
    // A target shorter than the block count says.
    let mut short = base.clone();
    short.truncate(base.len() - 4096 * 3);
    let target = Arc::new(MemTarget::new(short));
    assert!(mount_writable(target, opts()).is_err());
}

#[test]
fn a_damaged_primary_header_is_never_written_over() {
    // The signature gone: the reader cannot even find the volume.
    let mut image = blank(&Blank::default());
    image[1024] = b'X';
    image[1025] = b'X';
    let target = Arc::new(MemTarget::new(image.clone()));
    assert!(mount_writable(target.clone(), opts()).is_err());
    assert_eq!(target.snapshot(), image);
    // A bad version: the reader falls back to the alternate header, the
    // writer must not.
    let mut image = blank(&Blank::default());
    put16(&mut image, 1026, 9);
    let reason = refusal(image);
    assert!(reason.contains("damaged"), "{reason}");
}

#[test]
fn hostile_headers_and_truncations_never_panic() {
    let base = blank(&Blank::default());
    // Every byte of the header set to a few hostile values.
    for at in 1024..1536usize {
        for v in [0x00u8, 0xFF, 0x80] {
            let mut image = base.clone();
            image[at] = v;
            let target = Arc::new(MemTarget::new(image));
            if let Ok(fs) = mount_writable(target, opts()) {
                // A mount that is allowed must still work or fail cleanly.
                let _ = fs.create_dir(ROOT, "x", &NewTimes::default());
            }
        }
    }
    // Truncated at every interesting length.
    for len in [
        0usize,
        100,
        1024,
        1535,
        1536,
        2047,
        2560,
        4096,
        8192,
        40_960,
        1 << 20,
    ] {
        let target = Arc::new(MemTarget::new(base[..len.min(base.len())].to_vec()));
        let _ = mount_writable(target, opts());
    }
    // A corrupted catalog node.
    let h = header_of(&base);
    let cat = h.catalog_file.extents[0].start_block as usize * 4096;
    for at in (cat..cat + 2 * NODE).step_by(7) {
        let mut image = base.clone();
        image[at] ^= 0xFF;
        let target = Arc::new(MemTarget::new(image));
        if let Ok(fs) = mount_writable(target, opts()) {
            let _ = fs.create_dir(ROOT, "x", &NewTimes::default());
            let _ = fs.close();
        }
    }
}

// ---------------------------------------------------------------------
// Names.
// ---------------------------------------------------------------------

fn stored_name(fs: &HfsPlusWrite, node: NodeId) -> Vec<u16> {
    fs.read()
        .catalog
        .thread(u32::try_from(node.0).unwrap())
        .unwrap()
        .unwrap()
        .name
}

#[test]
fn names_have_their_limits() {
    let (_, fs) = mount(blank(&Blank::default()));
    // 255 units is the longest, 256 is refused.
    let longest = "a".repeat(255);
    dir(&fs, ROOT, &longest);
    let too_long = "b".repeat(256);
    assert!(matches!(
        fs.create_dir(ROOT, &too_long, &NewTimes::default()),
        Err(Error::InvalidName { .. })
    ));
    // The limit is counted after decomposition: 127 of "é" (2 units each) is
    // 254 units, 128 is 256.
    dir(&fs, ROOT, &"é".repeat(127));
    assert!(matches!(
        fs.create_dir(ROOT, &"é".repeat(128), &NewTimes::default()),
        Err(Error::InvalidName { .. })
    ));
    for bad in ["", "a\0b", "a:b", ".", ".."] {
        assert!(
            matches!(
                fs.create_dir(ROOT, bad, &NewTimes::default()),
                Err(Error::InvalidName { .. })
            ),
            "{bad:?}"
        );
        assert!(matches!(
            fs.check_name(ROOT, bad),
            Err(Error::InvalidName { .. })
        ));
    }
    // The volume's own names in the root, in any case, and only there.
    for bad in [
        ".journal",
        ".JOURNAL",
        ".journal_info_block",
        ".HFS+ Private Directory Data\r",
    ] {
        assert!(
            matches!(
                fs.create_dir(ROOT, bad, &NewTimes::default()),
                Err(Error::InvalidName { .. })
            ),
            "{bad:?}"
        );
    }
    let sub = dir(&fs, ROOT, "sub");
    dir(&fs, sub, ".journal");
    assert_clean(&fs_image(&fs));
}

/// The image as the writer left it, closed.
fn fs_image(fs: &HfsPlusWrite) -> Vec<u8> {
    fs.close().unwrap();
    let source = Arc::clone(&fs.source);
    let mut out = vec![0u8; source.len() as usize];
    source.read_at(0, &mut out).unwrap();
    out
}

#[test]
fn names_are_stored_decomposed_and_found_again() {
    let (_, fs) = mount(blank(&Blank::default()));
    let e = dir(&fs, ROOT, "é");
    assert_eq!(stored_name(&fs, e), vec![0x65, 0x301]);
    // The composed and the decomposed spelling are the same name.
    assert!(matches!(
        fs.create_dir(ROOT, "e\u{301}", &NewTimes::default()),
        Err(Error::AlreadyExists { .. })
    ));
    assert_eq!(fs.lookup(ROOT, "é").unwrap(), Some(e));
    assert_eq!(fs.lookup(ROOT, "e\u{301}").unwrap(), Some(e));
    // Hangul splits into jamo and is found again by its syllables.
    let h = dir(&fs, ROOT, "한국어");
    assert_eq!(stored_name(&fs, h).len(), 8);
    assert_eq!(fs.lookup(ROOT, "한국어").unwrap(), Some(h));
    // A name with a slash round-trips through the reader.
    let s = dir(&fs, ROOT, "a/b");
    assert_eq!(stored_name(&fs, s), vec![0x61, 0x2F, 0x62]);
    let listing = list(&fs, ROOT);
    assert_eq!(listing.get("a/b").map(|e| e.0), Some(s));
    assert_eq!(fs.lookup(ROOT, "a/b").unwrap(), Some(s));
    // Outside the BMP: left as surrogate pairs.
    let smile = dir(&fs, ROOT, "😀");
    assert_eq!(stored_name(&fs, smile), vec![0xD83D, 0xDE00]);
    assert_eq!(list(&fs, ROOT).get("😀").map(|e| e.0), Some(smile));
    assert_clean(&fs_image(&fs));
}

#[test]
fn case_variants_are_duplicates_on_hfsplus_but_not_on_binary_hfsx() {
    for (hfsx, duplicates) in [(None, true), (Some(0xCF), true), (Some(0xBC), false)] {
        let (_, fs) = mount(blank(&Blank {
            hfsx,
            ..Blank::default()
        }));
        dir(&fs, ROOT, "a");
        let second = fs.create_dir(ROOT, "A", &NewTimes::default());
        if duplicates {
            match second {
                Err(Error::AlreadyExists { name }) => assert_eq!(name, "A"),
                other => panic!("{hfsx:?}: expected AlreadyExists, got {other:?}"),
            }
            assert!(matches!(
                fs.check_name(ROOT, "A"),
                Err(Error::AlreadyExists { .. })
            ));
        } else {
            second.unwrap();
            assert_eq!(list(&fs, ROOT).len(), 2);
        }
        // The same name twice is a duplicate everywhere.
        assert!(matches!(
            fs.create_file(
                ROOT,
                "a",
                &mut &b""[..],
                0,
                &NewTimes::default(),
                &mut proceed()
            ),
            Err(Error::AlreadyExists { .. })
        ));
        assert_clean(&fs_image(&fs));
    }
}

// ---------------------------------------------------------------------
// Folders and files.
// ---------------------------------------------------------------------

#[test]
fn dates_counters_and_the_dirty_bit_follow_the_clock() {
    let (target, fs) = mount(blank(&Blank {
        hfsx: Some(0xCF),
        ..Blank::default()
    }));
    let before = header_of(&target.snapshot());
    assert!(before.unmounted_cleanly());
    let now = HFS_EPOCH + u32::try_from(NOW_UNIX).unwrap();
    let times = NewTimes {
        created: Some(Timestamp::from_unix(NOW_UNIX - 5000, 0)),
        modified: Some(Timestamp::from_unix(NOW_UNIX - 100, 0)),
    };
    let d = fs.create_dir(ROOT, "Docs", &times).unwrap();
    // The first operation cleared bit 8 and says who writes.
    assert!(fs.is_dirty());
    let h = header_of(&target.snapshot());
    assert!(!h.unmounted_cleanly());
    assert_eq!(h.last_mounted_version, 0x4154_4C53);
    assert_eq!(h.folder_count, 1);
    assert_eq!(h.file_count, 0);
    assert_eq!(h.next_catalog_id, 17);
    assert_eq!(h.write_count, 2);
    assert_eq!(h.modify_date, now);
    assert_eq!(h.encodings_bitmap & 1, 1);
    let f = file(&fs, d, "note", &bytes_of(5000, 1));
    let h = header_of(&target.snapshot());
    assert_eq!(
        (h.folder_count, h.file_count, h.next_catalog_id),
        (1, 1, 18)
    );
    assert_eq!(
        h.free_blocks,
        header_of(&blank(&Blank {
            hfsx: Some(0xCF),
            ..Blank::default()
        }))
        .free_blocks
            - 2
    );
    // Metadata through the reader.
    let m = fs.metadata(d).unwrap();
    assert_eq!(m.kind, NodeKind::Directory);
    assert_eq!(m.created.unwrap().unix_seconds(), NOW_UNIX - 5000);
    // The file added since moved the folder's modification date to now.
    assert_eq!(m.modified.unwrap().unix_seconds(), NOW_UNIX);
    assert_eq!(m.accessed.unwrap().unix_seconds(), NOW_UNIX);
    let m = fs.metadata(f).unwrap();
    assert_eq!(m.kind, NodeKind::File);
    assert_eq!(m.created.unwrap().unix_seconds(), NOW_UNIX);
    assert_eq!(m.size, Some(5000));
    let owner = m.owner.unwrap();
    assert_eq!((owner.user, owner.group, owner.mode), (99, 99, 0o100_644));
    let owner = fs.metadata(d).unwrap().owner.unwrap();
    assert_eq!(owner.mode, 0o040_755);
    // The root: valence and modification date. The folder: valence 1.
    assert_eq!(list(&fs, ROOT).len(), 1);
    assert_eq!(list(&fs, d).len(), 1);
    assert_eq!(
        fs.metadata(ROOT).unwrap().modified.unwrap().unix_seconds(),
        NOW_UNIX
    );
    // close(): bit 8 again, and the alternate header equals the primary.
    fs.close().unwrap();
    assert!(!fs.is_dirty());
    let image = target.snapshot();
    assert!(header_of(&image).unmounted_cleanly());
    let end = image.len();
    assert_eq!(image[1024..1536], image[end - 1024..end - 512]);
    assert_clean(&image);
    // Closing again writes nothing.
    fs.close().unwrap();
    assert_eq!(target.snapshot(), image);
}

#[test]
fn a_new_folder_has_a_folder_count_on_hfsx_and_follows_its_parent_on_hfsplus() {
    let (target, fs) = mount(blank(&Blank {
        hfsx: Some(0xBC),
        ..Blank::default()
    }));
    let a = dir(&fs, ROOT, "a");
    let b = dir(&fs, a, "b");
    dir(&fs, a, "c");
    dir(&fs, b, "d");
    assert_clean(&fs_image(&fs));
    let reader = crate::mount(Arc::new(MemSource::new(target.snapshot()))).unwrap();
    let rec = |id: u32| match reader.catalog.record(id).unwrap().unwrap() {
        crate::catalog::CatalogRecord::Folder(f) => f,
        _ => panic!(),
    };
    assert_eq!(rec(2).folder_count, 1);
    assert_eq!(rec(a.0 as u32).folder_count, 2);
    assert_eq!(rec(b.0 as u32).folder_count, 1);
    assert_eq!(rec(a.0 as u32).flags & 0x10, 0x10);

    // Plain HFS+: the root has no folder count here, so neither has anything.
    let (target, fs) = mount(blank(&Blank::default()));
    let a = dir(&fs, ROOT, "a");
    dir(&fs, a, "b");
    assert_clean(&fs_image(&fs));
    let reader = crate::mount(Arc::new(MemSource::new(target.snapshot()))).unwrap();
    match reader.catalog.record(a.0 as u32).unwrap().unwrap() {
        crate::catalog::CatalogRecord::Folder(f) => assert_eq!(f.flags & 0x10, 0),
        _ => panic!(),
    }
}

#[test]
fn a_folder_made_as_an_owner_keeps_that_owner_and_mode() {
    use atlas_fs_core::fs::Owner;
    let (target, fs) = mount(blank(&Blank::default()));
    let make = |parent: NodeId, name: &str, owner: Owner| {
        fs.create_dir_as(parent, name, &NewTimes::default(), owner)
            .unwrap()
    };
    // The folder type bits are added; any bits the caller sends beyond the permissions (and
    // sticky, setuid, setgid) are dropped, so a file type cannot be smuggled in.
    let trashes = make(
        ROOT,
        ".Trashes",
        Owner {
            user: 0,
            group: 80,
            mode: 0o1333,
        },
    );
    let mine = make(
        trashes,
        "501",
        Owner {
            user: 501,
            group: 20,
            mode: 0o170_700,
        },
    );
    assert_clean(&fs_image(&fs));
    let reader = crate::mount(Arc::new(MemSource::new(target.snapshot()))).unwrap();
    let owner_of = |node: NodeId| reader.metadata(node).unwrap().owner.unwrap();
    assert_eq!(
        owner_of(trashes),
        Owner {
            user: 0,
            group: 80,
            mode: 0o041_333
        }
    );
    assert_eq!(
        owner_of(mine),
        Owner {
            user: 501,
            group: 20,
            mode: 0o040_700
        }
    );
    // The plain call keeps its old owner and mode.
    let plain = dir(&fs, ROOT, "plain");
    let reader = crate::mount(Arc::new(MemSource::new(fs_image(&fs)))).unwrap();
    assert_eq!(
        reader.metadata(plain).unwrap().owner.unwrap().mode,
        0o040_755
    );
}

fn sequence(block_size: u32) {
    let (target, fs) = mount(blank(&Blank {
        block_size,
        total_blocks: if block_size == 512 { 6000 } else { 800 },
        catalog_nodes: 3,
        ..Blank::default()
    }));
    let bs = block_size as usize;
    let mut expected: Vec<(NodeId, String, Vec<u8>)> = Vec::new();
    let docs = dir(&fs, ROOT, "Docs");
    for (i, size) in [0usize, 1, bs - 1, bs, bs + 1, 3 * bs, 100_000]
        .iter()
        .enumerate()
    {
        let name = format!("file {size}");
        let data = bytes_of(*size, i as u8);
        file(&fs, docs, &name, &data);
        expected.push((docs, name, data));
    }
    // Enough folders to split nodes and grow the catalog file.
    let before = header_of(&target.snapshot()).catalog_file.logical_size;
    let many = dir(&fs, ROOT, "Many");
    for i in 0..400 {
        dir(&fs, many, &format!("Folder number {i:04}"));
    }
    let after = fs.read().catalog.tree.header().total_nodes;
    assert!(after > 3, "the catalog should have grown");
    assert!(header_of(&target.snapshot()).catalog_file.logical_size > before);
    fs.close().unwrap();
    let image = target.snapshot();
    assert_clean(&image);
    // Read back through a fresh read-only mount.
    let ro = crate::mount(Arc::new(MemSource::new(image))).unwrap();
    for (parent, name, data) in &expected {
        let node = ro.lookup(*parent, name).unwrap().unwrap();
        assert_eq!(&read_all(&ro, node), data, "{name}");
    }
    assert_eq!(list(&ro, many).len(), 400);
}

#[test]
fn many_folders_and_files_check_clean_and_read_back() {
    sequence(4096);
}

#[test]
fn the_same_with_small_allocation_blocks() {
    sequence(512);
}

// ---------------------------------------------------------------------
// Extents: eight in the record, the rest in the extents tree.
// ---------------------------------------------------------------------

/// Which blocks the bitmap marks used.
pub(crate) fn bitmap_of(image: &[u8]) -> Vec<bool> {
    let h = header_of(image);
    let bs = h.block_size as usize;
    let start = h.allocation_file.extents[0].start_block as usize * bs;
    (0..h.total_blocks as usize)
        .map(|b| image[start + b / 8] & (0x80 >> (b % 8)) != 0)
        .collect()
}

/// Fragments the free space: `holes` one-block holes, then every other free
/// block taken by a filler file. Returns the number of holes.
pub(crate) fn fragment(fs: &HfsPlusWrite, target: &MemTarget, holes: u32) {
    let image = target.snapshot();
    let used = bitmap_of(&image);
    // The first run of free blocks long enough for the pins.
    let need = 2 * holes as usize + 2;
    let first = (0..used.len() - need)
        .find(|&s| used[s..s + need].iter().all(|u| !u))
        .expect("a free run");
    let pins = dir(fs, ROOT, "Pins");
    for i in 0..holes {
        // Pins at the odd offsets leave the even ones as one-block holes.
        let block = first as u32 + 2 * i + 1;
        fs.create_pinned(pins, &format!("pin {i:03}"), block)
            .unwrap();
    }
    // A filler takes everything but the holes, so nothing else is free.
    let used = bitmap_of(&target.snapshot());
    let free = used.iter().filter(|u| !**u).count() as u32;
    let filler = (free - holes) as usize;
    let data = bytes_of(filler * 4096, 77);
    file(fs, ROOT, "filler", &data);
}

#[test]
fn a_file_of_more_than_eight_extents_goes_through_overflow_records() {
    let (target, fs) = mount(blank(&Blank::default()));
    fragment(&fs, &target, 30);
    let data = bytes_of(20 * 4096 - 17, 5);
    let node = file(&fs, ROOT, "fragmented", &data);
    // 20 one-block extents: eight in the record, two overflow records.
    let extents = fs.extents(node, Stream::Data).unwrap();
    assert_eq!(extents.len(), 20);
    assert_eq!(read_all(&fs, node), data);
    fs.close().unwrap();
    let image = target.snapshot();
    assert_clean(&image);
    let ro = crate::mount(Arc::new(MemSource::new(image.clone()))).unwrap();
    let again = ro.lookup(ROOT, "fragmented").unwrap().unwrap();
    assert_eq!(read_all(&ro, again), data);
    // The extents tree holds the records for blocks 8 and 16.
    let tree = &ro.extents;
    assert_eq!(tree.header().leaf_records, 2);
    // Fully fragmented: another file needs more holes than there are.
    let fs2 = mount_writable(Arc::new(MemTarget::new(image)), opts()).unwrap();
    let big = bytes_of(11 * 4096, 6);
    match fs2.create_file(
        ROOT,
        "too many",
        &mut &big[..],
        big.len() as u64,
        &NewTimes::default(),
        &mut proceed(),
    ) {
        Err(Error::NoSpace { .. }) => {}
        other => panic!("expected NoSpace, got {other:?}"),
    }
}

#[test]
fn the_catalog_file_continues_in_the_extents_tree_when_it_grows_in_pieces() {
    let (target, fs) = mount(blank(&Blank::default()));
    // Only one-block holes are free, so every growth of the catalog is a new
    // extent: past the eighth they are records of the extents tree.
    fragment(&fs, &target, 30);
    let many = dir(&fs, ROOT, "Many");
    let mut made = 0;
    for i in 0..400 {
        match fs.create_dir(many, &format!("Folder number {i:04}"), &NewTimes::default()) {
            Ok(_) => made += 1,
            Err(Error::NoSpace { .. }) => break,
            Err(e) => panic!("{e}"),
        }
    }
    let h = header_of(&target.snapshot());
    let in_header: u32 = h.catalog_file.extents.iter().map(|e| e.block_count).sum();
    assert!(
        h.catalog_file.total_blocks > in_header && h.catalog_file.extents[7].block_count > 0,
        "the catalog should have more than eight extents ({} blocks, {in_header} in the header)",
        h.catalog_file.total_blocks
    );
    assert!(fs.read().extents.header().leaf_records >= 1);
    assert!(made > 100, "{made}");
    fs.close().unwrap();
    let image = target.snapshot();
    assert_clean(&image);
    let ro = crate::mount(Arc::new(MemSource::new(image))).unwrap();
    assert_eq!(list(&ro, many).len(), made);
}

#[test]
fn a_zero_length_file_takes_no_blocks_and_a_full_volume_writes_nothing() {
    let (target, fs) = mount(blank(&Blank::default()));
    let z = file(&fs, ROOT, "empty", b"");
    assert_eq!(fs.extents(z, Stream::Data).unwrap().len(), 0);
    assert_eq!(read_all(&fs, z).len(), 0);
    fs.close().unwrap();
    let image = target.snapshot();
    assert_clean(&image);
    // More than the volume has: nothing is written, not even the dirty bit.
    let (target, fs) = mount(image);
    let free = u64::from(header_of(&target.snapshot()).free_blocks);
    let before = target.snapshot();
    let len = (free + 1) * 4096;
    let mut zeros = std::io::repeat(0).take(len);
    match fs.create_file(
        ROOT,
        "huge",
        &mut zeros,
        len,
        &NewTimes::default(),
        &mut proceed(),
    ) {
        Err(Error::NoSpace {
            needed,
            free: f,
            what,
        }) => {
            assert_eq!((needed, f, what), (free + 1, free, "volume full"));
        }
        other => panic!("expected NoSpace, got {other:?}"),
    }
    assert_eq!(target.snapshot(), before);
    assert!(!fs.is_dirty());
}

#[test]
fn cancel_halfway_changes_only_data_blocks_and_the_dirty_bit() {
    let (target, fs) = mount(blank(&Blank {
        total_blocks: 2000,
        ..Blank::default()
    }));
    dir(&fs, ROOT, "first");
    fs.close().unwrap();
    let before = target.snapshot();
    let used = bitmap_of(&before);
    let data = bytes_of(3 << 20, 9);
    let mut calls = 0;
    let result = fs.create_file(
        ROOT,
        "cancelled",
        &mut &data[..],
        data.len() as u64,
        &NewTimes::default(),
        &mut |done| {
            calls += 1;
            assert!(done > 0);
            if calls == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        },
    );
    assert!(matches!(result, Err(Error::Cancelled)), "{result:?}");
    assert_eq!(calls, 2);
    let after = target.snapshot();
    for at in diff(&before, &after) {
        let block = at / 4096;
        let in_header = (1024..1536).contains(&at);
        assert!(
            in_header || !used[block],
            "byte {at} (block {block}) changed outside the free blocks"
        );
    }
    // The header differs only in the dirty bit and the last mounter.
    let (b, a) = (header_of(&before), header_of(&after));
    assert!(b.unmounted_cleanly() && !a.unmounted_cleanly());
    assert_eq!(
        (b.free_blocks, b.next_catalog_id, b.file_count),
        (a.free_blocks, a.next_catalog_id, a.file_count)
    );
    assert_eq!(bitmap_of(&after), used);
    assert!(fs.lookup(ROOT, "cancelled").unwrap().is_none());
    // And a later operation works and the volume checks clean.
    file(&fs, ROOT, "ok", &bytes_of(10_000, 1));
    fs.close().unwrap();
    assert_clean(&target.snapshot());
}

#[test]
fn a_reader_that_ends_early_is_an_error_and_rolls_back() {
    let (target, fs) = mount(blank(&Blank::default()));
    fs.close().unwrap();
    let before = target.snapshot();
    let short = bytes_of(1000, 1);
    let result = fs.create_file(
        ROOT,
        "short",
        &mut &short[..],
        5000,
        &NewTimes::default(),
        &mut proceed(),
    );
    assert!(result.is_err());
    assert!(fs.lookup(ROOT, "short").unwrap().is_none());
    let after = target.snapshot();
    let used = bitmap_of(&before);
    for at in diff(&before, &after) {
        assert!((1024..1536).contains(&at) || !used[at / 4096], "byte {at}");
    }
    file(&fs, ROOT, "later", b"hello");
    fs.close().unwrap();
    assert_clean(&target.snapshot());
}

// ---------------------------------------------------------------------
// write_support.
// ---------------------------------------------------------------------

#[test]
fn write_support_says_what_is_allowed() {
    let (_, fs) = mount(blank(&Blank::default()));
    let d = dir(&fs, ROOT, "d");
    let f = file(&fs, d, "f", b"abc");
    // The root takes new items and keeps its name.
    let w = fs.write_support(ROOT);
    assert!(w.create.is_yes());
    assert!(!w.rename.is_yes() && !w.remove.is_yes() && !w.overwrite.is_yes());
    // A folder can be renamed and removed, not overwritten.
    let w = fs.write_support(d);
    assert!(w.create.is_yes() && w.rename.is_yes() && w.remove.is_yes());
    assert!(!w.overwrite.is_yes());
    // A file can be renamed, removed and overwritten, and holds no items.
    let w = fs.write_support(f);
    assert!(!w.create.is_yes());
    for allowed in [&w.rename, &w.remove, &w.overwrite] {
        assert!(allowed.is_yes());
    }
    assert!(!fs.write_support(NodeId(9999)).create.is_yes());
    // A file is no parent, a missing node is not found.
    assert!(matches!(
        fs.create_dir(f, "x", &NewTimes::default()),
        Err(Error::NotADirectory { .. })
    ));
    assert!(matches!(
        fs.create_dir(NodeId(777), "x", &NewTimes::default()),
        Err(Error::NotFound { .. })
    ));
}

// ---------------------------------------------------------------------
// Rename, move, remove and overwrite.
// ---------------------------------------------------------------------

use crate::attributes::fixtures::{attr_key, extents_data, fork_data, inline_data};
use crate::btree_write::{TreeWriter, no_growth, write_dirty_nodes};
use crate::catalog::{CatalogRecord, FileRecord, Parsed, parse_raw};
use crate::extents::{ForkType, Geometry, fork_map};
use crate::write::{attributes_comparator, catalog_comparator, encode_file};
use std::sync::atomic::{AtomicI64, Ordering as AtomicOrdering};

/// A mount whose clock the test sets.
fn mount_clock(image: Vec<u8>) -> (Arc<MemTarget>, HfsPlusWrite, Arc<AtomicI64>) {
    let clock = Arc::new(AtomicI64::new(NOW_UNIX));
    let c = Arc::clone(&clock);
    let options = WriteOptions {
        utc_offset_secs: 0,
        repair: None,
        now: Arc::new(move || Timestamp::from_unix(c.load(AtomicOrdering::SeqCst), 0)),
    };
    let target = Arc::new(MemTarget::new(image));
    let fs = mount_writable(target.clone(), options).expect("mount_writable");
    (target, fs, clock)
}

fn hfs_secs(unix: i64) -> u32 {
    (unix + 2_082_844_800) as u32
}

fn folder_record(fs: &HfsPlusWrite, node: NodeId) -> FolderRecord {
    match fs.read().catalog.record(node.0 as u32).unwrap() {
        Some(CatalogRecord::Folder(f)) => f,
        other => panic!("not a folder: {other:?}"),
    }
}

fn file_record(fs: &HfsPlusWrite, node: NodeId) -> FileRecord {
    match fs.read().catalog.record(node.0 as u32).unwrap() {
        Some(CatalogRecord::File(f)) => f,
        other => panic!("not a file: {other:?}"),
    }
}

#[path = "write_links_tests.rs"]
mod links;

/// Rewrites the file record `name` of folder `parent` in a clean `image`.
fn edit_file(image: &mut Vec<u8>, parent: u32, name: &str, edit: impl FnOnce(&mut FileRecord)) {
    let ro = crate::mount(Arc::new(MemSource::new(image.clone()))).unwrap();
    let mut w =
        TreeWriter::open(&ro.catalog.tree, catalog_comparator(ro.catalog.compare())).unwrap();
    let mut units = Vec::new();
    decompose(name, &mut units);
    let key = catalog_key(parent, &units);
    let data = w.get(&key).unwrap().expect("the record");
    let Parsed::Record(CatalogRecord::File(mut f)) = parse_raw(&data).unwrap() else {
        panic!("not a file record");
    };
    edit(&mut f);
    w.replace(&key, &key, &encode_file(&f), &mut no_growth)
        .unwrap();
    let h = header_of(image);
    let map = fork_map(
        Geometry {
            block_size: h.block_size,
            total_blocks: h.total_blocks,
        },
        4,
        ForkType::Data,
        &h.catalog_file,
        None,
    )
    .unwrap();
    let target = MemTarget::new(std::mem::take(image));
    write_dirty_nodes(&target, &map, &w.dirty_nodes()).unwrap();
    *image = target.snapshot();
}

/// One attribute to put into a volume's attributes tree.
struct Attr {
    file: u32,
    name: &'static str,
    start: u32,
    data: Vec<u8>,
}

/// Marks `blocks` used in the bitmap and the free counts of both headers.
fn mark_used(image: &mut [u8], blocks: &[u32]) {
    let h = header_of(image);
    let bs = h.block_size as usize;
    let start = h.allocation_file.extents[0].start_block as usize * bs;
    let end = image.len();
    for &b in blocks {
        let at = start + b as usize / 8;
        assert_eq!(image[at] & (0x80 >> (b % 8)), 0, "block {b} is not free");
        image[at] |= 0x80 >> (b % 8);
    }
    let free = h.free_blocks - blocks.len() as u32;
    for base in [1024, end - 1024] {
        put32(image, base + 48, free);
    }
}

/// Puts `attrs` into the attributes tree of a clean `image` (made with
/// `attr_nodes`).
fn add_attributes(image: &mut Vec<u8>, attrs: &[Attr]) {
    let ro = crate::mount(Arc::new(MemSource::new(image.clone()))).unwrap();
    let tree = &ro.attributes.as_ref().expect("an attributes file").tree;
    let mut w = TreeWriter::open(tree, attributes_comparator()).unwrap();
    for a in attrs {
        let mut units = Vec::new();
        decompose(a.name, &mut units);
        w.insert(&attr_key(a.file, &units, a.start), &a.data, &mut no_growth)
            .unwrap();
    }
    let h = header_of(image);
    let map = fork_map(
        Geometry {
            block_size: h.block_size,
            total_blocks: h.total_blocks,
        },
        8,
        ForkType::Data,
        &h.attributes_file,
        None,
    )
    .unwrap();
    let target = MemTarget::new(std::mem::take(image));
    write_dirty_nodes(&target, &map, &w.dirty_nodes()).unwrap();
    *image = target.snapshot();
}

/// `(file id, name, start block)` of every record of the attributes tree.
fn attribute_records(image: &[u8]) -> Vec<(u32, String, u32)> {
    let ro = crate::mount(Arc::new(MemSource::new(image.to_vec()))).unwrap();
    let Some(attrs) = ro.attributes.as_ref() else {
        return Vec::new();
    };
    let mut cursor = attrs.tree.first().unwrap();
    let mut out = Vec::new();
    while let Some(r) = cursor.next_record().unwrap() {
        let key = crate::attributes::parse_key(r.key).unwrap();
        let units: Vec<u16> = key
            .name_be
            .chunks(2)
            .map(|p| u16::from_be_bytes([p[0], p[1]]))
            .collect();
        out.push((
            key.file_id,
            String::from_utf16_lossy(&units),
            key.start_block,
        ));
    }
    out
}

#[test]
fn rename_and_move_keep_every_counter_and_touch_the_dates() {
    for hfsx in [None, Some(0xCF), Some(0xBC)] {
        let (target, fs, clock) = mount_clock(blank(&Blank {
            hfsx,
            ..Blank::default()
        }));
        let a = dir(&fs, ROOT, "A");
        let b = dir(&fs, ROOT, "B");
        let c = dir(&fs, a, "C");
        let data = bytes_of(9000, 3);
        let f = file(&fs, a, "f.txt", &data);
        fs.close().unwrap();
        let before = target.snapshot();
        assert_clean(&before);

        // The same folder and the same name: nothing is written.
        fs.rename(f, a, "f.txt").unwrap();
        assert_eq!(target.snapshot(), before);
        assert!(!fs.is_dirty());

        // A rename in place: the folder's date moves, the valence does not.
        clock.store(NOW_UNIX + 100, AtomicOrdering::SeqCst);
        fs.rename(f, a, "g.txt").unwrap();
        assert!(fs.lookup(a, "f.txt").unwrap().is_none());
        assert_eq!(fs.lookup(a, "g.txt").unwrap(), Some(f));
        assert_eq!(read_all(&fs, f), data);
        let rec = folder_record(&fs, a);
        assert_eq!(rec.valence, 2);
        assert_eq!(rec.dates.content_modified, hfs_secs(NOW_UNIX + 100));
        assert_eq!(
            file_record(&fs, f).dates.attributes_modified,
            hfs_secs(NOW_UNIX + 100)
        );
        // Content and creation dates of the item are not touched.
        assert_eq!(file_record(&fs, f).dates.created, hfs_secs(NOW_UNIX));
        fs.close().unwrap();
        assert_clean(&target.snapshot());

        // A move to another folder: valences move, both folders get the date.
        clock.store(NOW_UNIX + 200, AtomicOrdering::SeqCst);
        fs.rename(f, b, "h.txt").unwrap();
        assert_eq!(folder_record(&fs, a).valence, 1);
        assert_eq!(folder_record(&fs, b).valence, 1);
        assert_eq!(
            folder_record(&fs, a).dates.content_modified,
            hfs_secs(NOW_UNIX + 200)
        );
        assert_eq!(
            folder_record(&fs, b).dates.content_modified,
            hfs_secs(NOW_UNIX + 200)
        );
        assert_eq!(read_all(&fs, fs.lookup(b, "h.txt").unwrap().unwrap()), data);
        fs.close().unwrap();
        assert_clean(&target.snapshot());

        // A folder with a subfolder moves into another, then to the root.
        let d = dir(&fs, c, "D");
        fs.rename(a, b, "A2").unwrap();
        assert_eq!(fs.lookup(b, "A2").unwrap(), Some(a));
        assert_eq!(list(&fs, a).len(), 1);
        assert_eq!(list(&fs, c).len(), 1);
        fs.rename(c, ROOT, "C moved").unwrap();
        assert_eq!(fs.lookup(ROOT, "C moved").unwrap(), Some(c));
        assert_eq!(folder_record(&fs, c).valence, 1);
        assert_eq!(fs.lookup(c, "D").unwrap(), Some(d));
        // Moving back and forth keeps the folder counts right (a folder count
        // exists where the flag is set: HFSX, and what inherits from the root).
        fs.rename(c, d, "x").unwrap_err();
        fs.rename(d, ROOT, "D top").unwrap();
        fs.rename(c, a, "C back").unwrap();
        fs.close().unwrap();
        let image = target.snapshot();
        assert_clean(&image);
        // The volume's totals are what they were.
        let h = header_of(&image);
        assert_eq!((h.file_count, h.folder_count), (1, 4));
        // And a fresh read-only mount sees the tree.
        let ro = crate::mount(Arc::new(MemSource::new(image))).unwrap();
        assert_eq!(ro.lookup(a, "C back").unwrap(), Some(c));
        assert_eq!(read_all(&ro, ro.lookup(b, "h.txt").unwrap().unwrap()), data);
    }
}

#[test]
fn a_case_only_rename_rewrites_in_place_on_hfsplus_and_is_a_new_key_on_binary_hfsx() {
    for (hfsx, folds) in [(None, true), (Some(0xCF), true), (Some(0xBC), false)] {
        let (target, fs) = mount(blank(&Blank {
            hfsx,
            ..Blank::default()
        }));
        let a = file(&fs, ROOT, "readme", b"1");
        fs.rename(a, ROOT, "README").unwrap();
        assert_eq!(fs.lookup(ROOT, "README").unwrap(), Some(a));
        assert_eq!(list(&fs, ROOT).keys().collect::<Vec<_>>(), ["README"]);
        // A second file differs by case only: a duplicate where names fold.
        let b = file(&fs, ROOT, "b", b"2");
        let clash = fs.rename(b, ROOT, "readme");
        if folds {
            assert!(matches!(clash, Err(Error::AlreadyExists { .. })));
        } else {
            clash.unwrap();
            assert_eq!(list(&fs, ROOT).len(), 2);
        }
        // ...and a folder moves into a folder whose name folds to its own.
        let d = dir(&fs, ROOT, "Dir");
        fs.rename(d, ROOT, "DIR").unwrap();
        fs.close().unwrap();
        assert_clean(&target.snapshot());
        let ro = crate::mount(Arc::new(MemSource::new(target.snapshot()))).unwrap();
        assert!(ro.lookup(ROOT, "DIR").unwrap().is_some());
    }
}

#[test]
fn a_rename_that_cannot_happen_says_why_and_writes_nothing() {
    let image = blank(&Blank {
        hfsx: Some(0xCF),
        private: true,
        ..Blank::default()
    });
    // Lock one file and make another a hard link.
    let (target, fs) = mount(image.clone());
    file(&fs, ROOT, "locked", b"l");
    file(&fs, ROOT, "link", b"k");
    file(&fs, ROOT, "plain", b"p");
    fs.close().unwrap();
    let mut image = target.snapshot();
    edit_file(&mut image, 2, "locked", |f| f.flags |= 0x0001);
    edit_file(&mut image, 2, "link", |f| {
        f.file_type = crate::links::FILE_LINK_TYPE;
        f.creator = crate::links::FILE_LINK_CREATOR;
        f.finder_info[..4].copy_from_slice(&f.file_type.to_be_bytes());
        f.finder_info[4..8].copy_from_slice(&f.creator.to_be_bytes());
    });
    assert_clean(&image);
    let (target, fs) = mount(image);
    let node = |name: &str| fs.lookup(ROOT, name).unwrap().unwrap();
    let (locked, link, plain) = (node("locked"), node("link"), node("plain"));
    let dest = dir(&fs, ROOT, "dest");
    fs.close().unwrap();
    let reason = |r: atlas_fs_core::error::Result<()>| match r {
        Err(Error::ReadOnly { reason }) => reason.into_owned(),
        other => panic!("expected ReadOnly, got {other:?}"),
    };
    assert!(reason(fs.rename(locked, ROOT, "locked 2")).contains("locked"));
    assert!(reason(fs.rename(link, dest, "link")).contains("hard link"));
    assert!(reason(fs.rename(ROOT, dest, "root")).contains("root"));
    assert!(reason(fs.remove(locked)).contains("locked"));
    assert!(reason(fs.remove(link)).contains("hard link"));
    assert!(reason(fs.remove(ROOT)).contains("root"));
    assert!(
        reason(fs.overwrite(
            locked,
            &mut &b"x"[..],
            1,
            &NewTimes::default(),
            &mut proceed()
        ))
        .contains("locked")
    );
    // The private folders and what is inside them (the folder is id 16, its
    // child 17).
    let (private, inside) = (NodeId(16), NodeId(17));
    assert!(reason(fs.rename(private, ROOT, "mine")).contains("private"));
    assert!(reason(fs.rename(inside, ROOT, "dir_100")).contains("private"));
    assert!(reason(fs.remove(inside)).contains("private"));
    assert!(reason(fs.rename(plain, private, "plain")).contains("private"));
    assert!(reason(fs.rename(plain, inside, "plain")).contains("private"));
    // A folder moves into itself or a descendant: refused.
    let outer = dir(&fs, ROOT, "outer");
    let mid = dir(&fs, outer, "mid");
    let leaf = dir(&fs, mid, "leaf");
    fs.close().unwrap();
    let before2 = target.snapshot();
    assert!(reason(fs.rename(outer, outer, "outer")).contains("itself"));
    assert!(reason(fs.rename(outer, leaf, "outer")).contains("itself"));
    assert!(reason(fs.rename(mid, leaf, "mid")).contains("itself"));
    // A file is no parent; a missing item is not found.
    assert!(matches!(
        fs.rename(plain, locked, "x"),
        Err(Error::NotADirectory { .. })
    ));
    assert!(matches!(
        fs.rename(NodeId(5000), ROOT, "x"),
        Err(Error::NotFound { .. })
    ));
    assert!(matches!(
        fs.remove(NodeId(5000)),
        Err(Error::NotFound { .. })
    ));
    // Names: the volume's own, the invalid ones, a duplicate.
    for bad in ["", "a:b", ".journal", "x\0y"] {
        assert!(matches!(
            fs.rename(plain, ROOT, bad),
            Err(Error::InvalidName { .. })
        ));
    }
    assert!(matches!(
        fs.rename(plain, ROOT, "LINK"),
        Err(Error::AlreadyExists { .. })
    ));
    // Nothing above wrote a byte (the volume stayed clean).
    assert_eq!(target.snapshot(), before2);
    assert!(!fs.is_dirty());
    assert_clean(&before2);
    // None of it blocked the allowed operations.
    fs.rename(plain, dest, "moved").unwrap();
    fs.remove(leaf).unwrap();
    fs.close().unwrap();
    assert_clean(&target.snapshot());
}

#[test]
fn remove_frees_both_forks_every_overflow_record_and_every_attribute_of_the_file() {
    for hfsx in [None, Some(0xBC)] {
        let (target, fs) = mount(blank(&Blank {
            hfsx,
            attr_nodes: 4,
            ..Blank::default()
        }));
        let start = target.snapshot();
        assert_clean(&start);
        let keep = file(&fs, ROOT, "keep", &bytes_of(5000, 1));
        // A fragmented free space: 30 one-block holes, 20 of them for the file
        // (eight extents in the record, two overflow records), ten kept free for
        // the attributes.
        fragment(&fs, &target, 32);
        let victim = file(&fs, ROOT, "victim", &bytes_of(20 * 4096 - 17, 5));
        assert_eq!(fs.extents(victim, Stream::Data).unwrap().len(), 20);
        let free_after_create = header_of(&target.snapshot()).free_blocks;
        fs.close().unwrap();
        let mut image = target.snapshot();
        let used = bitmap_of(&image);
        let holes: Vec<u32> = (0..used.len() as u32)
            .filter(|&b| !used[b as usize])
            .take(10)
            .collect();
        assert_eq!(holes.len(), 10);
        let id = victim.0 as u32;
        let ext: Vec<(u32, u32)> = holes.iter().map(|&b| (b, 1)).collect();
        // An inline attribute, a fork attribute with eight extents and an
        // extents record for the other two, and attributes of neighbours.
        add_attributes(
            &mut image,
            &[
                Attr {
                    file: keep.0 as u32,
                    name: "user.keep",
                    start: 0,
                    data: inline_data(b"stays"),
                },
                Attr {
                    file: id,
                    name: "com.apple.FinderInfo",
                    start: 0,
                    data: inline_data(&[1u8; 32]),
                },
                Attr {
                    file: id,
                    name: "user.big",
                    start: 0,
                    data: fork_data(10 * 4096 - 5, 10, &ext[..8]),
                },
                Attr {
                    file: id,
                    name: "user.big",
                    start: 8,
                    data: extents_data(&ext[8..]),
                },
                Attr {
                    file: id,
                    name: "zzz",
                    start: 0,
                    data: inline_data(b"z"),
                },
                Attr {
                    file: keep.0 as u32,
                    name: "user.next",
                    start: 0,
                    data: inline_data(b"neighbour"),
                },
            ],
        );
        mark_used(&mut image, &holes);
        assert_clean(&image);
        let (target, fs) = mount(image.clone());
        let free_before = header_of(&image).free_blocks;
        assert_eq!(free_before, free_after_create - 10);
        fs.remove(victim).unwrap();
        fs.close().unwrap();
        let after = target.snapshot();
        assert_clean(&after);
        // Every block of the file and its attributes is free again; the
        // overflow records are gone; the neighbours' attributes remain.
        let h = header_of(&after);
        assert_eq!(h.free_blocks, free_before + 20 + 10);
        assert_eq!(h.file_count, header_of(&image).file_count - 1);
        let remaining = attribute_records(&after);
        assert!(remaining.iter().all(|r| r.0 != id), "{remaining:?}");
        assert_eq!(remaining.len(), 2, "{remaining:?}");
        let ro = crate::mount(Arc::new(MemSource::new(after.clone()))).unwrap();
        assert_eq!(ro.extents.header().leaf_records, 0);
        assert!(ro.lookup(ROOT, "victim").unwrap().is_none());
        assert!(ro.lookup(ROOT, "keep").unwrap().is_some());
        let used = bitmap_of(&after);
        for &b in &holes {
            assert!(!used[b as usize], "attribute block {b} is still used");
        }
    }
}

#[test]
fn a_damaged_attribute_fork_stops_the_remove_and_writes_nothing() {
    let (target, fs) = mount(blank(&Blank {
        attr_nodes: 4,
        ..Blank::default()
    }));
    let victim = file(&fs, ROOT, "victim", &bytes_of(9000, 2));
    fs.close().unwrap();
    let mut image = target.snapshot();
    let used = bitmap_of(&image);
    let free: Vec<u32> = (0..used.len() as u32)
        .filter(|&b| !used[b as usize])
        .take(2)
        .collect();
    // The fork says three blocks and holds two.
    add_attributes(
        &mut image,
        &[Attr {
            file: victim.0 as u32,
            name: "user.bad",
            start: 0,
            data: fork_data(3 * 4096, 3, &[(free[0], 1), (free[1], 1)]),
        }],
    );
    mark_used(&mut image, &free);
    let (target, fs) = mount(image.clone());
    assert!(matches!(fs.remove(victim), Err(Error::Corrupt(_))));
    assert_eq!(target.snapshot(), image);
}

#[test]
fn remove_takes_files_and_empty_folders_and_gives_the_volume_back() {
    for hfsx in [None, Some(0xBC)] {
        let (target, fs) = mount(blank(&Blank {
            hfsx,
            ..Blank::default()
        }));
        fs.close().unwrap();
        let start = target.snapshot();
        let top = dir(&fs, ROOT, "top");
        let sub = dir(&fs, top, "sub");
        let f1 = file(&fs, sub, "one", &bytes_of(10_000, 1));
        let f2 = file(&fs, top, "two", &bytes_of(0, 2));
        let f3 = file(&fs, ROOT, "three", &bytes_of(70_000, 3));
        assert!(matches!(fs.remove(top), Err(Error::NotEmpty)));
        assert!(matches!(fs.remove(sub), Err(Error::NotEmpty)));
        fs.remove(f1).unwrap();
        fs.remove(sub).unwrap();
        assert!(matches!(fs.metadata(sub), Err(Error::NotFound { .. })));
        assert!(matches!(fs.remove(sub), Err(Error::NotFound { .. })));
        fs.remove(f2).unwrap();
        fs.remove(top).unwrap();
        fs.remove(f3).unwrap();
        fs.close().unwrap();
        let end = target.snapshot();
        assert_clean(&end);
        // Back to the volume's counters: nothing leaked. (The next id and the
        // write count move on.)
        let (a, b) = (header_of(&start), header_of(&end));
        assert_eq!(
            (a.free_blocks, a.file_count, a.folder_count),
            (b.free_blocks, b.file_count, b.folder_count)
        );
        assert_eq!(bitmap_of(&start), bitmap_of(&end));
        assert_eq!(folder_record(&fs, ROOT).valence, 0);
        assert!(list(&fs, ROOT).is_empty());
    }
}

#[test]
fn a_thousand_folders_come_and_go() {
    let (target, fs) = mount(blank(&Blank {
        catalog_nodes: 3,
        total_blocks: 900,
        ..Blank::default()
    }));
    let many = dir(&fs, ROOT, "Many");
    let mut nodes = Vec::new();
    for i in 0..1000 {
        nodes.push(dir(&fs, many, &format!("Folder number {i:04}")));
    }
    fs.close().unwrap();
    assert_clean(&target.snapshot());
    // Every other one, then the rest, in an order that empties leaves from
    // both ends.
    for n in nodes.iter().step_by(2) {
        fs.remove(*n).unwrap();
    }
    assert_eq!(list(&fs, many).len(), 500);
    for n in nodes.iter().skip(1).step_by(2).rev() {
        fs.remove(*n).unwrap();
    }
    fs.remove(many).unwrap();
    fs.close().unwrap();
    let image = target.snapshot();
    assert_clean(&image);
    assert_eq!(header_of(&image).folder_count, 0);
}

#[test]
fn overwrite_replaces_the_data_fork_and_frees_the_old_blocks() {
    let (target, fs, clock) = mount_clock(blank(&Blank::default()));
    let keep = file(&fs, ROOT, "keep", &bytes_of(30_000, 9));
    let f = file(&fs, ROOT, "f", &bytes_of(10_000, 1));
    fs.close().unwrap();
    let free0 = header_of(&target.snapshot()).free_blocks;
    clock.store(NOW_UNIX + 50, AtomicOrdering::SeqCst);
    // Bigger, smaller, empty, bigger again, with sizes around block bounds.
    let mut free = free0;
    for (i, size) in [100_000usize, 4096, 4097, 1, 0, 3 * 4096, 20_000]
        .into_iter()
        .enumerate()
    {
        let data = bytes_of(size, 20 + i as u8);
        fs.overwrite(
            f,
            &mut &data[..],
            size as u64,
            &NewTimes::default(),
            &mut proceed(),
        )
        .unwrap();
        assert_eq!(read_all(&fs, f), data, "size {size}");
        assert_eq!(fs.metadata(f).unwrap().size, Some(size as u64));
        fs.close().unwrap();
        let h = header_of(&target.snapshot());
        let blocks = size.div_ceil(4096) as u32;
        // The 10,000-byte file held three blocks when the run started.
        free = free0 + 3 - blocks;
        assert_eq!(h.free_blocks, free, "size {size}");
        assert_clean(&target.snapshot());
    }
    let rec = file_record(&fs, f);
    assert_eq!(rec.dates.content_modified, hfs_secs(NOW_UNIX + 50));
    assert_eq!(rec.dates.attributes_modified, hfs_secs(NOW_UNIX + 50));
    // The other file and the parent's valence are untouched.
    assert_eq!(read_all(&fs, keep), bytes_of(30_000, 9));
    assert_eq!(folder_record(&fs, ROOT).valence, 2);
    assert_eq!(header_of(&target.snapshot()).free_blocks, free);
    // A volume without room: nothing written.
    let before = target.snapshot();
    let want = (u64::from(free) + 20) * 4096;
    let mut zeros = std::io::repeat(0).take(want);
    assert!(matches!(
        fs.overwrite(f, &mut zeros, want, &NewTimes::default(), &mut proceed()),
        Err(Error::NoSpace { .. })
    ));
    assert_eq!(target.snapshot(), before);
    // A folder has nothing to overwrite.
    assert!(matches!(
        fs.overwrite(ROOT, &mut &b""[..], 0, &NewTimes::default(), &mut proceed()),
        Err(Error::ReadOnly { .. })
    ));
}

#[test]
fn overwrite_across_the_eight_extent_boundary_and_back() {
    let (target, fs) = mount(blank(&Blank::default()));
    fragment(&fs, &target, 30);
    // 20 one-block holes: eight extents in the record and two overflow records.
    let f = file(&fs, ROOT, "f", &bytes_of(20 * 4096, 1));
    assert_eq!(fs.extents(f, Stream::Data).unwrap().len(), 20);
    fs.close().unwrap();
    assert_eq!(
        crate::mount(Arc::new(MemSource::new(target.snapshot())))
            .unwrap()
            .extents
            .header()
            .leaf_records,
        2
    );
    // The same size again: the 10 other holes take the new fork's first runs
    // and the old blocks come free only afterwards, so it needs the space.
    let small = bytes_of(5 * 4096 + 11, 2);
    fs.overwrite(
        f,
        &mut &small[..],
        small.len() as u64,
        &NewTimes::default(),
        &mut proceed(),
    )
    .unwrap();
    assert_eq!(read_all(&fs, f), small);
    fs.close().unwrap();
    let image = target.snapshot();
    assert_clean(&image);
    // The overflow records of the old, longer fork are gone.
    let ro = crate::mount(Arc::new(MemSource::new(image))).unwrap();
    assert_eq!(ro.extents.header().leaf_records, 0);
    // And back to 18 blocks: eight extents and an overflow record again (the
    // freed holes are one block each).
    let big = bytes_of(18 * 4096 - 1, 3);
    fs.overwrite(
        f,
        &mut &big[..],
        big.len() as u64,
        &NewTimes::default(),
        &mut proceed(),
    )
    .unwrap();
    assert_eq!(read_all(&fs, f), big);
    assert!(fs.extents(f, Stream::Data).unwrap().len() > 8);
    fs.close().unwrap();
    assert_clean(&target.snapshot());
}

#[test]
fn an_overwrite_cancelled_halfway_changes_only_data_blocks_and_the_dirty_bit() {
    let (target, fs) = mount(blank(&Blank {
        total_blocks: 2000,
        ..Blank::default()
    }));
    let f = file(&fs, ROOT, "f", &bytes_of(50_000, 1));
    fs.close().unwrap();
    let before = target.snapshot();
    let used = bitmap_of(&before);
    let data = bytes_of(3 << 20, 9);
    let mut calls = 0;
    let result = fs.overwrite(
        f,
        &mut &data[..],
        data.len() as u64,
        &NewTimes::default(),
        &mut |_| {
            calls += 1;
            if calls == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        },
    );
    assert!(matches!(result, Err(Error::Cancelled)), "{result:?}");
    let after = target.snapshot();
    for at in diff(&before, &after) {
        let in_header = (1024..1536).contains(&at);
        assert!(
            in_header || !used[at / 4096],
            "byte {at} changed outside the free blocks"
        );
    }
    assert_eq!(bitmap_of(&after), used);
    assert_eq!(read_all(&fs, f), bytes_of(50_000, 1));
    // The next operation works.
    fs.overwrite(
        f,
        &mut &b"short"[..],
        5,
        &NewTimes::default(),
        &mut proceed(),
    )
    .unwrap();
    fs.close().unwrap();
    assert_clean(&target.snapshot());
}

#[test]
fn overwrite_refuses_compressed_files_and_leaves_rename_and_remove_alone() {
    let mut image = blank(&Blank {
        attr_nodes: 4,
        ..Blank::default()
    });
    let (target, fs) = mount(image.clone());
    let flagged = file(&fs, ROOT, "flagged", b"a");
    let attributed = file(&fs, ROOT, "attributed", b"b");
    fs.close().unwrap();
    image = target.snapshot();
    edit_file(&mut image, 2, "flagged", |f| f.bsd.owner_flags |= 0x20);
    add_attributes(
        &mut image,
        &[Attr {
            file: attributed.0 as u32,
            name: "com.apple.decmpfs",
            start: 0,
            data: inline_data(&[0u8; 16]),
        }],
    );
    let (target, fs) = mount(image);
    for node in [flagged, attributed] {
        let w = fs.write_support(node);
        assert!(w.rename.is_yes() && w.remove.is_yes() && !w.overwrite.is_yes());
        match fs.overwrite(
            node,
            &mut &b"x"[..],
            1,
            &NewTimes::default(),
            &mut proceed(),
        ) {
            Err(Error::ReadOnly { reason }) => assert!(reason.contains("compressed")),
            other => panic!("{other:?}"),
        }
    }
    assert!(!fs.is_dirty());
    // Renamed and removed all the same; the attribute goes with the file.
    fs.rename(attributed, ROOT, "renamed").unwrap();
    fs.remove(attributed).unwrap();
    fs.remove(flagged).unwrap();
    fs.close().unwrap();
    let image = target.snapshot();
    assert_clean(&image);
    assert!(attribute_records(&image).is_empty());
}

// ---------------------------------------------------------------------
// The commit order and the failed-commit guard.
// ---------------------------------------------------------------------

/// A target that logs every write and flush.
struct Recorder {
    inner: MemTarget,
    log: Mutex<Vec<Event>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Event {
    Write(u64, usize),
    Flush,
}

impl Recorder {
    fn take(&self) -> Vec<Event> {
        std::mem::take(&mut self.log.lock().unwrap())
    }
}

impl BlockSource for Recorder {
    fn len(&self) -> u64 {
        self.inner.len()
    }
    fn sector_size(&self) -> u32 {
        self.inner.sector_size()
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> atlas_fs_core::error::Result<()> {
        self.inner.read_at(offset, buf)
    }
}

impl BlockTarget for Recorder {
    fn write_at(&self, offset: u64, buf: &[u8]) -> atlas_fs_core::error::Result<()> {
        self.log
            .lock()
            .unwrap()
            .push(Event::Write(offset, buf.len()));
        self.inner.write_at(offset, buf)
    }
    fn flush(&self) -> atlas_fs_core::error::Result<()> {
        self.log.lock().unwrap().push(Event::Flush);
        self.inner.flush()
    }
}

#[test]
fn a_commit_writes_data_then_bitmap_then_trees_then_the_header() {
    let image = blank(&Blank::default());
    let h = header_of(&image);
    let bs = 4096u64;
    let region = |f: &ForkData| {
        let e = f.extents[0];
        (
            u64::from(e.start_block) * bs,
            u64::from(e.start_block + e.block_count) * bs,
        )
    };
    let (alloc, cat) = (region(&h.allocation_file), region(&h.catalog_file));
    let target = Arc::new(Recorder {
        inner: MemTarget::new(image),
        log: Mutex::new(Vec::new()),
    });
    let fs = mount_writable(target.clone(), opts()).unwrap();
    assert!(target.take().is_empty(), "the mount wrote something");
    file(&fs, ROOT, "f", &bytes_of(10_000, 1));
    let events = target.take();
    let writes: Vec<(usize, u64)> = events
        .iter()
        .enumerate()
        .filter_map(|(i, e)| match e {
            Event::Write(o, _) => Some((i, *o)),
            Event::Flush => None,
        })
        .collect();
    let index_of = |pred: &dyn Fn(u64) -> bool| -> Vec<usize> {
        writes
            .iter()
            .filter(|(_, o)| pred(*o))
            .map(|(i, _)| *i)
            .collect()
    };
    let headers = index_of(&|o| o == 1024);
    let bitmap = index_of(&|o| o >= alloc.0 && o < alloc.1);
    let nodes = index_of(&|o| o >= cat.0 && o < cat.1);
    let data = index_of(&|o| o >= cat.1 && o != 1024 && o < 590 * bs);
    assert_eq!(headers.len(), 2, "{events:?}");
    assert!(
        !bitmap.is_empty() && !nodes.is_empty() && !data.is_empty(),
        "{events:?}"
    );
    // The dirty header first, then data, bitmap, nodes, the final header.
    assert_eq!(headers[0], 0);
    assert!(data.iter().all(|&d| d > headers[0]));
    let last_data = *data.last().unwrap();
    assert!(bitmap.iter().all(|&b| b > last_data));
    let last_bitmap = *bitmap.last().unwrap();
    assert!(nodes.iter().all(|&n| n > last_bitmap));
    let last_node = *nodes.last().unwrap();
    assert!(headers[1] > last_node);
    // A flush separates each stage.
    let flush_between = |from: usize, to: usize| events[from..to].contains(&Event::Flush);
    assert!(flush_between(headers[0], data[0]));
    assert!(flush_between(last_data, bitmap[0]));
    assert!(flush_between(last_bitmap, nodes[0]));
    assert!(flush_between(last_node, headers[1]));
    assert_eq!(events.last(), Some(&Event::Flush));
    // The second operation does not write the dirty header again.
    dir(&fs, ROOT, "second");
    let events = target.take();
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Event::Write(1024, _)))
            .count(),
        1
    );
    // close() writes the header and then its alternate.
    fs.close().unwrap();
    let events = target.take();
    let end = target.len() - 1024;
    let at: Vec<u64> = events
        .iter()
        .filter_map(|e| {
            if let Event::Write(o, _) = e {
                Some(*o)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(at, vec![1024, end]);
}

/// A target that fails every write to the primary volume header once armed.
struct FailHeader {
    inner: MemTarget,
    armed: std::sync::atomic::AtomicBool,
}

impl BlockSource for FailHeader {
    fn len(&self) -> u64 {
        self.inner.len()
    }
    fn sector_size(&self) -> u32 {
        self.inner.sector_size()
    }
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> atlas_fs_core::error::Result<()> {
        self.inner.read_at(offset, buf)
    }
}

impl BlockTarget for FailHeader {
    fn write_at(&self, offset: u64, buf: &[u8]) -> atlas_fs_core::error::Result<()> {
        if offset == 1024 && self.armed.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(Error::unsupported("test: the write failed"));
        }
        self.inner.write_at(offset, buf)
    }
    fn flush(&self) -> atlas_fs_core::error::Result<()> {
        self.inner.flush()
    }
}

#[test]
fn a_commit_that_fails_part_way_refuses_everything_after_and_stays_dirty() {
    let target = Arc::new(FailHeader {
        inner: MemTarget::new(blank(&Blank::default())),
        armed: std::sync::atomic::AtomicBool::new(false),
    });
    let fs = mount_writable(target.clone(), opts()).expect("mount_writable");
    dir(&fs, ROOT, "first");
    target
        .armed
        .store(true, std::sync::atomic::Ordering::SeqCst);
    // The catalog nodes reach the disk, the header does not.
    assert!(fs.create_dir(ROOT, "second", &NewTimes::default()).is_err());
    target
        .armed
        .store(false, std::sync::atomic::Ordering::SeqCst);
    // Disk and memory no longer agree: nothing more is written, not even the
    // clean bit.
    for result in [
        fs.create_dir(ROOT, "third", &NewTimes::default())
            .map(|_| ()),
        fs.close(),
    ] {
        assert!(
            matches!(result, Err(Error::ReadOnly { .. })),
            "expected ReadOnly, got {result:?}"
        );
    }
    let w = fs.write_support(ROOT);
    for allowed in [&w.create, &w.rename, &w.remove, &w.overwrite] {
        assert!(!allowed.is_yes());
    }
    let image = target.inner.snapshot();
    assert!(!header_of(&image).unmounted_cleanly(), "bit 8 stays clear");
    assert!(
        matches!(
            mount_writable(Arc::new(MemTarget::new(image)), opts()),
            Err(Error::ReadOnly { .. })
        ),
        "a reopen asks for First Aid"
    );
}

// ---------------------------------------------------------------------
// The checker.
// ---------------------------------------------------------------------

#[test]
fn the_checker_finds_what_is_wrong() {
    let (target, fs) = mount(blank(&Blank::default()));
    let d = dir(&fs, ROOT, "d");
    file(&fs, d, "f", &bytes_of(9000, 1));
    fs.close().unwrap();
    let good = target.snapshot();
    assert_clean(&good);
    let problems = |image: Vec<u8>| check(Arc::new(MemSource::new(image))).problems.join("\n");
    let h = header_of(&good);
    let end = good.len();
    let patch = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut image = good.clone();
        f(&mut image);
        image
    };
    // Counters, in both copies of the header.
    let counters = |at: usize, v: u32| {
        patch(&|image| {
            for base in [1024, end - 1024] {
                put32(image, base + at, v);
            }
        })
    };
    assert!(problems(counters(32, 5)).contains("fileCount"));
    assert!(problems(counters(36, 5)).contains("folderCount"));
    assert!(problems(counters(48, 3)).contains("freeBlocks"));
    assert!(problems(counters(64, 17)).contains("next catalog id"));
    // Not cleanly unmounted.
    assert!(problems(counters(4, 0)).contains("cleanly"));
    // A bit in the bitmap that no fork holds, and one a fork needs but lacks.
    let alloc = h.allocation_file.extents[0].start_block as usize * 4096;
    assert!(problems(patch(&|image| image[alloc + 40] |= 0x01)).contains("no fork holds it"));
    let data_block = bitmap_of(&good).iter().rposition(|u| *u).unwrap();
    let data_block = bitmap_of(&good)[..data_block - 4]
        .iter()
        .rposition(|u| *u)
        .unwrap();
    assert!(
        problems(patch(
            &|image| image[alloc + data_block / 8] &= !(0x80 >> (data_block % 8))
        ))
        .contains("marks it free")
    );
    // The alternate header describing other files.
    assert!(problems(patch(&|image| put32(image, end - 1024 + 44, 601))).contains("alternate"));
    // Garbage in a catalog node.
    let cat = h.catalog_file.extents[0].start_block as usize * 4096;
    assert!(!problems(patch(&|image| image[cat + 4096 + 8] = 0x7F)).is_empty());
    // A volume that is no volume at all, and nothing at all.
    assert!(!check(Arc::new(MemSource::new(vec![0u8; 8192]))).is_clean());
    assert!(!check(Arc::new(MemSource::new(Vec::new()))).is_clean());
    // A volume shorter than its block count.
    assert!(problems(good[..good.len() / 2].to_vec()).contains("shorter"));
}

// ---------------------------------------------------------------------
// The outside checker: fsck.hfsplus in WSL.
// ---------------------------------------------------------------------

/// Runs `wsl -d kali-linux -- bash -c script`; the output, or a panic.
pub(crate) fn wsl(script: &str) -> String {
    let out = std::process::Command::new("wsl")
        .args(["-d", "kali-linux", "--", "bash", "-c", script])
        .output()
        .expect("wsl is not available");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "wsl failed ({script}):\n{text}");
    text
}

/// Names in every class the writer cares about: plain, case variants, accents
/// (composed and decomposed), Hangul, a slash, outside the BMP, a long one.
fn unicode_names() -> Vec<String> {
    let mut names: Vec<String> = [
        "plain",
        "Plain",
        "PLAIN",
        "Café",
        "Cafe\u{301}",
        "CAFÉ",
        "Ünïcödé",
        "a/b",
        "a b",
        "한국어 파일",
        "한",
        "日本語のファイル",
        "😀 smile",
        "Ελληνικά",
        "ß and ẞ",
        "ﬁ ligature",
        "x.y.z",
        ".hidden",
        "~tilde",
        "tab\tname",
        "trailing space ",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    names.push("n".repeat(255));
    names.push("é".repeat(127));
    names
}

#[allow(clippy::print_stdout)]
pub(crate) fn harness(variant: &str, mkfs_flags: &str, fragmented: bool) {
    use atlas_fs_core::io::file::FileTarget;

    let scratch = std::env::var("ATLAS_HFSPLUS_SCRATCH")
        .map_or_else(|_| std::env::temp_dir(), std::path::PathBuf::from)
        .join("atlas-hfsplus-c4a");
    std::fs::create_dir_all(&scratch).unwrap();
    let image = scratch.join(format!("harness-{variant}.img"));
    let win = image.to_string_lossy().replace('\\', "/");
    let wsl_path = wsl(&format!("wslpath -a '{win}'")).trim().to_owned();
    let tmp = format!("/tmp/atlas-c4a-{variant}.img");
    // A fresh image from mkfs.hfsplus, made in WSL's own /tmp, then copied.
    // Linux's mkfs leaves the root's HasFolderCount flag unset on HFSX, so
    // that one is repaired once first.
    let flags = if mkfs_flags.is_empty() {
        String::new()
    } else {
        format!("{mkfs_flags} ")
    };
    wsl(&format!(
        "rm -f {tmp} && dd if=/dev/zero of={tmp} bs=1M count=16 2>/dev/null \
         && mkfs.hfsplus {flags}-v AtlasTest {tmp} >/dev/null && fsck.hfsplus -fy {tmp} >/dev/null; \
         cp {tmp} '{wsl_path}'"
    ));
    let base = wsl(&format!("fsck.hfsplus -fn {tmp}"));
    assert!(
        base.contains("appears to be OK"),
        "the base image is not clean:\n{base}"
    );
    crate::journal_write_tests::init_journal(&image);

    let catalog_len = |image: &std::path::Path| {
        let source = atlas_fs_core::io::file::FileSource::open(image).unwrap();
        let mut raw = [0u8; 512];
        source.read_at(1024, &mut raw).unwrap();
        VolumeHeader::parse(&raw).unwrap().catalog_file.logical_size
    };
    let before = catalog_len(&image);

    let target: Arc<dyn BlockTarget> = Arc::new(FileTarget::open(&image).unwrap());
    let fs = mount_writable(target, WriteOptions::new(0)).expect("mount_writable");
    let bs = {
        let source = atlas_fs_core::io::file::FileSource::open(&image).unwrap();
        let mut raw = [0u8; 512];
        source.read_at(1024, &mut raw).unwrap();
        VolumeHeader::parse(&raw).unwrap().block_size as usize
    };
    let mut expected: Vec<(NodeId, String, Vec<u8>)> = Vec::new();

    // Names, as folders with a file in each and as files in one folder.
    let all = dir(&fs, ROOT, "Names");
    for (i, name) in unicode_names().iter().enumerate() {
        match fs.create_dir(ROOT, name, &NewTimes::default()) {
            Ok(folder) => {
                let data = bytes_of(i * 211 % 5000, i as u8);
                file(&fs, folder, "inside", &data);
                expected.push((folder, "inside".to_owned(), data));
            }
            Err(Error::AlreadyExists { .. }) => {}
            Err(Error::InvalidName { .. }) if name == "." => {}
            Err(e) => panic!("create_dir {name:?}: {e}"),
        }
        let data = bytes_of(i, i as u8);
        match fs.create_file(
            all,
            name,
            &mut &data[..],
            data.len() as u64,
            &NewTimes::default(),
            &mut proceed(),
        ) {
            Ok(_) => expected.push((all, name.clone(), data)),
            Err(Error::AlreadyExists { .. }) => {}
            Err(e) => panic!("create_file {name:?}: {e}"),
        }
    }
    // Sizes around block boundaries and several MiB.
    for (i, size) in [
        0usize,
        1,
        bs - 1,
        bs,
        bs + 1,
        5 * bs + 3,
        3 * 1024 * 1024 + 7,
    ]
    .iter()
    .enumerate()
    {
        let data = bytes_of(*size, 99 + i as u8);
        let name = format!("size {size}");
        file(&fs, ROOT, &name, &data);
        expected.push((ROOT, name, data));
    }
    // Nested folders.
    let mut parent = ROOT;
    for depth in 0..6 {
        parent = dir(&fs, parent, &format!("level {depth}"));
        let data = bytes_of(depth * 700, depth as u8);
        let name = format!("deep {depth}");
        file(&fs, parent, &name, &data);
        expected.push((parent, name, data));
    }
    // Many folders in one place, until the catalog file has grown.
    let many = dir(&fs, ROOT, "Many");
    let mut made = 0usize;
    while catalog_len(&image) == before {
        for _ in 0..200 {
            dir(&fs, many, &format!("Folder number {made:05}"));
            made += 1;
        }
        assert!(made < 60_000, "the catalog never grew");
    }
    // A few more after the growth.
    for _ in 0..50 {
        dir(&fs, many, &format!("Folder number {made:05}"));
        made += 1;
    }
    println!(
        "{variant}: {made} folders; catalog {before} -> {} bytes",
        catalog_len(&image)
    );

    let cont = || |_: u64| ControlFlow::Continue(());
    if !fragmented {
        // ---- rename, move, overwrite, remove ----
        let ops = dir(&fs, ROOT, "Ops");
        let sub = dir(&fs, ops, "Sub");
        let inner = dir(&fs, sub, "Inner");
        let empty = dir(&fs, ops, "Empty");
        let data_a = bytes_of(3000, 1);
        let data_b = bytes_of(10, 2);
        let data_c = bytes_of(700, 3);
        let a = file(&fs, ops, "alpha", &data_a);
        let b = file(&fs, ops, "Beta", &data_b);
        let c = file(&fs, inner, "deep", &data_c);
        // In place, and case only, on files and folders.
        fs.rename(a, ops, "Alpha two").unwrap();
        fs.rename(b, ops, "BETA").unwrap();
        fs.rename(sub, ops, "SUB").unwrap();
        fs.rename(empty, ops, "EMPTY").unwrap();
        // Accents: composed to decomposed spellings and back, then case.
        fs.rename(b, ops, "Caf\u{e9}").unwrap();
        fs.rename(b, ops, "Cafe\u{301}").unwrap();
        fs.rename(b, ops, "CAF\u{c9}").unwrap();
        fs.rename(b, ops, "Beta \u{1f600} \u{d55c}").unwrap();
        // Moves: into a subfolder, up to the root and back, folders as well.
        fs.rename(a, inner, "Alpha moved").unwrap();
        fs.rename(c, ROOT, "deep in root").unwrap();
        fs.rename(inner, ROOT, "Inner in root").unwrap();
        fs.rename(b, ROOT, "Beta in root").unwrap();
        fs.rename(b, ops, "BETA again").unwrap();
        fs.rename(inner, ops, "Inner back").unwrap();
        fs.rename(c, inner, "deep back").unwrap();
        assert!(matches!(
            fs.rename(ops, inner, "loop"),
            Err(Error::ReadOnly { .. })
        ));
        // Overwrite: bigger, smaller, empty, bigger again.
        let big = bytes_of(200_000, 4);
        fs.overwrite(
            a,
            &mut &big[..],
            big.len() as u64,
            &NewTimes::default(),
            &mut cont(),
        )
        .unwrap();
        let small = bytes_of(100, 5);
        fs.overwrite(
            a,
            &mut &small[..],
            small.len() as u64,
            &NewTimes::default(),
            &mut cont(),
        )
        .unwrap();
        fs.overwrite(c, &mut &[][..], 0, &NewTimes::default(), &mut cont())
            .unwrap();
        let again = bytes_of(5 * bs + 1, 6);
        fs.overwrite(
            c,
            &mut &again[..],
            again.len() as u64,
            &NewTimes::default(),
            &mut cont(),
        )
        .unwrap();
        // Remove: an empty folder, a thousand folders made for it (in an
        // order that empties nodes from both ends), half of the many folders.
        fs.remove(empty).unwrap();
        let gone = dir(&fs, ROOT, "Gone");
        let gone_ids: Vec<NodeId> = (0..1000)
            .map(|i| dir(&fs, gone, &format!("Doomed folder {i:04}")))
            .collect();
        fs.close().unwrap();
        {
            let source: Arc<dyn BlockSource> =
                Arc::new(atlas_fs_core::io::file::FileSource::open(&image).unwrap());
            let report = check(source);
            assert!(report.is_clean(), "our checker, mid-way:\n{report}");
        }
        for id in gone_ids.iter().step_by(2) {
            fs.remove(*id).unwrap();
        }
        for id in gone_ids.iter().skip(1).step_by(2).rev() {
            fs.remove(*id).unwrap();
        }
        assert!(list(&fs, gone).is_empty());
        fs.remove(gone).unwrap();
        let many_ids: Vec<NodeId> = list(&fs, many).values().map(|e| e.0).collect();
        for id in many_ids.iter().step_by(2) {
            fs.remove(*id).unwrap();
        }
        assert!(matches!(fs.remove(many), Err(Error::NotEmpty)));
        for (parent, name, data, node) in [
            (inner, "Alpha moved", small, a),
            (inner, "deep back", again, c),
            (ops, "BETA again", data_b, b),
        ] {
            assert_eq!(fs.lookup(parent, name).unwrap(), Some(node), "{name}");
            expected.push((parent, name.to_owned(), data));
        }
    }
    if fragmented {
        // One-block holes between pinned files, everything else full, then a
        // file of 20 extents: two overflow records.
        let source = atlas_fs_core::io::file::FileSource::open(&image).unwrap();
        let mut raw = [0u8; 512];
        source.read_at(1024, &mut raw).unwrap();
        let h = VolumeHeader::parse(&raw).unwrap();
        let map = crate::extents::fork_map(
            crate::extents::Geometry {
                block_size: h.block_size,
                total_blocks: h.total_blocks,
            },
            6,
            crate::extents::ForkType::Data,
            &h.allocation_file,
            None,
        )
        .unwrap();
        let bitmap = crate::extents::ForkSource::new(Arc::new(source), Arc::new(map));
        let mut bits = vec![0u8; h.total_blocks.div_ceil(8) as usize];
        bitmap.read_at(0, &mut bits).unwrap();
        let used = |b: usize| bits[b / 8] & (0x80 >> (b % 8)) != 0;
        let holes = 30usize;
        let first = (0..h.total_blocks as usize - 2 * holes - 2)
            .find(|&s| (s..s + 2 * holes + 2).all(|b| !used(b)))
            .expect("a free run");
        let pins = dir(&fs, ROOT, "Pins");
        let mut pinned = Vec::new();
        for i in 0..holes {
            pinned.push(
                fs.create_pinned(pins, &format!("pin {i:03}"), (first + 2 * i + 1) as u32)
                    .unwrap(),
            );
        }
        // A filler takes everything but the holes.
        let free_now = fs.info().free_bytes.unwrap() as usize / bs;
        let filler = bytes_of((free_now - holes) * bs, 3);
        let filler_node = file(&fs, ROOT, "filler", &filler);
        let data = bytes_of(20 * bs - 17, 8);
        let node = file(&fs, ROOT, "fragmented", &data);
        assert_eq!(fs.extents(node, Stream::Data).unwrap().len(), 20);
        fs.close().unwrap();
        // Across the eight-extent boundary: shrink (the overflow records go),
        // grow again into one-block holes (new overflow records).
        let short = bytes_of(2 * bs, 9);
        fs.overwrite(
            node,
            &mut &short[..],
            short.len() as u64,
            &NewTimes::default(),
            &mut cont(),
        )
        .unwrap();
        assert!(fs.extents(node, Stream::Data).unwrap().len() <= 2);
        let wide = bytes_of(18 * bs - 3, 10);
        fs.overwrite(
            node,
            &mut &wide[..],
            wide.len() as u64,
            &NewTimes::default(),
            &mut cont(),
        )
        .unwrap();
        assert_eq!(fs.extents(node, Stream::Data).unwrap().len(), 18);
        expected.push((ROOT, "fragmented".to_owned(), wide));
        // A second fragmented file with overflow records, removed again, then
        // the filler, the pinned files and their folder.
        let second = file(&fs, ROOT, "second", &bytes_of(10 * bs, 11));
        assert_eq!(fs.extents(second, Stream::Data).unwrap().len(), 10);
        fs.remove(second).unwrap();
        fs.remove(filler_node).unwrap();
        for id in pinned.iter().step_by(2) {
            fs.remove(*id).unwrap();
        }
        for id in pinned.iter().skip(1).step_by(2) {
            fs.remove(*id).unwrap();
        }
        fs.remove(pins).unwrap();
    }
    fs.close().unwrap();
    drop(fs);

    // Our checker, then fsck.hfsplus.
    let source: Arc<dyn BlockSource> =
        Arc::new(atlas_fs_core::io::file::FileSource::open(&image).unwrap());
    let report = check(source);
    println!("{variant}: our checker: {report}");
    assert!(report.is_clean(), "our checker:\n{report}");
    let fsck = wsl(&format!(
        "cp '{wsl_path}' /tmp/atlas-c4a-out-{variant}.img && fsck.hfsplus -fn /tmp/atlas-c4a-out-{variant}.img; echo exit=$?"
    ));
    println!("{variant}: fsck.hfsplus said:\n{fsck}");
    assert!(
        fsck.contains("appears to be OK"),
        "fsck.hfsplus said:\n{fsck}"
    );

    // And the files read back through a read-only mount.
    let ro = crate::mount(Arc::new(
        atlas_fs_core::io::file::FileSource::open(&image).unwrap(),
    ))
    .unwrap();
    for (parent, name, data) in &expected {
        let node = ro
            .lookup(*parent, name)
            .unwrap()
            .unwrap_or_else(|| panic!("{name}"));
        assert_eq!(&read_all(&ro, node), data, "{name}");
    }
}

#[test]
#[ignore = "needs WSL kali-linux with hfsprogs (fsck.hfsplus, mkfs.hfsplus)"]
fn fsck_hfsplus_accepts_what_the_writer_wrote_on_hfsplus() {
    harness("hfsplus", "", false);
}

#[test]
#[ignore = "needs WSL kali-linux with hfsprogs (fsck.hfsplus, mkfs.hfsplus)"]
fn fsck_hfsplus_accepts_what_the_writer_wrote_on_hfsx() {
    harness("hfsx", "-s", false);
}

#[test]
#[ignore = "needs WSL kali-linux with hfsprogs (fsck.hfsplus, mkfs.hfsplus)"]
fn fsck_hfsplus_accepts_a_fragmented_file_with_overflow_extents() {
    harness("fragmented", "", true);
}

#[test]
fn the_checker_finds_an_attribute_of_nothing() {
    let mut image = blank(&Blank {
        attr_nodes: 4,
        ..Blank::default()
    });
    add_attributes(
        &mut image,
        &[Attr {
            file: 999,
            name: "user.orphan",
            start: 0,
            data: inline_data(b"x"),
        }],
    );
    let report = check(Arc::new(MemSource::new(image)));
    assert!(
        report.problems.join("\n").contains("which is no item"),
        "{report}"
    );
}

/// A fresh image from `mkfs.hfsplus` (made in WSL's own /tmp, repaired once
/// with `fsck.hfsplus -fy` as the HFSX base needs), copied into the scratch
/// folder. Returns its path here and in WSL.
pub(crate) fn base_image(
    variant: &str,
    mkfs_flags: &str,
    megabytes: u32,
) -> (std::path::PathBuf, String) {
    let scratch = std::env::var("ATLAS_HFSPLUS_SCRATCH")
        .map_or_else(|_| std::env::temp_dir(), std::path::PathBuf::from)
        .join("atlas-hfsplus-c4b");
    std::fs::create_dir_all(&scratch).unwrap();
    let image = scratch.join(format!("{variant}.img"));
    let win = image.to_string_lossy().replace('\\', "/");
    let wsl_path = wsl(&format!("wslpath -a '{win}'")).trim().to_owned();
    let tmp = format!("/tmp/atlas-c4b-{variant}.img");
    wsl(&format!(
        "rm -f {tmp} && dd if=/dev/zero of={tmp} bs=1M count={megabytes} 2>/dev/null \
         && mkfs.hfsplus {mkfs_flags} -v AtlasTest {tmp} >/dev/null && fsck.hfsplus -fy {tmp} >/dev/null; \
         cp {tmp} '{wsl_path}'"
    ));
    let base = wsl(&format!("fsck.hfsplus -fn {tmp}"));
    assert!(
        base.contains("appears to be OK"),
        "the base image is not clean:\n{base}"
    );
    crate::journal_write_tests::init_journal(&image);
    (image, wsl_path)
}

/// `fsck.hfsplus -fn` on a copy of the image; panics unless it is clean.
#[allow(clippy::print_stdout)]
pub(crate) fn fsck_clean(variant: &str, wsl_path: &str) {
    let fsck = wsl(&format!(
        "cp '{wsl_path}' /tmp/atlas-c4b-out-{variant}.img && fsck.hfsplus -fn /tmp/atlas-c4b-out-{variant}.img; echo exit=$?"
    ));
    println!("{variant}: fsck.hfsplus said:\n{fsck}");
    assert!(
        fsck.contains("appears to be OK"),
        "fsck.hfsplus said:\n{fsck}"
    );
}

#[test]
#[ignore = "needs WSL kali-linux with hfsprogs (fsck.hfsplus, mkfs.hfsplus)"]
#[allow(clippy::print_stdout)]
fn fsck_hfsplus_accepts_removing_files_and_folders_that_have_attributes() {
    use atlas_fs_core::io::file::FileTarget;

    // mkfs makes an (empty) attributes file when asked for one.
    let (image, wsl_path) = base_image("attributes", "-c a=8 -n a=4096", 16);
    let open = |image: &std::path::Path| {
        let target: Arc<dyn BlockTarget> = Arc::new(FileTarget::open(image).unwrap());
        mount_writable(target, WriteOptions::new(0)).expect("mount_writable")
    };
    let fs = open(&image);
    let area = dir(&fs, ROOT, "Area");
    let keeper = file(&fs, ROOT, "keeper", &bytes_of(9000, 1));
    let victim1 = file(&fs, area, "victim one", &bytes_of(30_000, 2));
    let victim2 = file(&fs, area, "victim two", &bytes_of(0, 3));
    let folder = dir(&fs, area, "folder with attributes");
    fs.close().unwrap();
    drop(fs);

    // Attributes of every kind, written with our own tree writer.
    let mut bytes = std::fs::read(&image).unwrap();
    let used = bitmap_of(&bytes);
    let spare: Vec<u32> = (0..used.len() as u32)
        .filter(|&b| !used[b as usize])
        .take(12)
        .collect();
    let ext: Vec<(u32, u32)> = spare.iter().map(|&b| (b, 1)).collect();
    let id = |n: NodeId| n.0 as u32;
    add_attributes(
        &mut bytes,
        &[
            Attr {
                file: id(keeper),
                name: "com.apple.FinderInfo",
                start: 0,
                data: inline_data(&[3u8; 32]),
            },
            Attr {
                file: id(victim1),
                name: "com.apple.FinderInfo",
                start: 0,
                data: inline_data(&[1u8; 32]),
            },
            Attr {
                file: id(victim1),
                name: "com.apple.metadata",
                start: 0,
                data: fork_data(10 * 4096 - 7, 10, &ext[..8]),
            },
            Attr {
                file: id(victim1),
                name: "com.apple.metadata",
                start: 8,
                data: extents_data(&ext[8..10]),
            },
            Attr {
                file: id(victim1),
                name: "com.apple.quarantine",
                start: 0,
                data: inline_data(b"0081;5f5e1000;Atlas;"),
            },
            Attr {
                file: id(victim2),
                name: "user.note",
                start: 0,
                data: inline_data(b"two"),
            },
            Attr {
                file: id(folder),
                name: "com.apple.FinderInfo",
                start: 0,
                data: inline_data(&[2u8; 32]),
            },
            Attr {
                file: id(folder),
                name: "user.big",
                start: 0,
                data: fork_data(2 * 4096, 2, &ext[10..12]),
            },
        ],
    );
    mark_used(&mut bytes, &spare);
    flag_has_attributes(&mut bytes, id(area), "folder with attributes");
    flag_has_attributes(&mut bytes, id(area), "victim one");
    flag_has_attributes(&mut bytes, id(area), "victim two");
    flag_has_attributes(&mut bytes, 2, "keeper");
    std::fs::write(&image, &bytes).unwrap();
    let source: Arc<dyn BlockSource> =
        Arc::new(atlas_fs_core::io::file::FileSource::open(&image).unwrap());
    let report = check(source);
    assert!(report.is_clean(), "our checker, before:\n{report}");
    fsck_clean("attributes-before", &wsl_path);

    let fs = open(&image);
    fs.remove(victim1).unwrap();
    fs.remove(victim2).unwrap();
    fs.remove(folder).unwrap();
    fs.close().unwrap();
    drop(fs);
    let after = std::fs::read(&image).unwrap();
    let left = attribute_records(&after);
    assert_eq!(left.len(), 1, "{left:?}");
    assert_eq!(left[0].0, id(keeper));
    let used = bitmap_of(&after);
    for b in &spare {
        assert!(!used[*b as usize], "attribute block {b} is still used");
    }
    let source: Arc<dyn BlockSource> =
        Arc::new(atlas_fs_core::io::file::FileSource::open(&image).unwrap());
    let report = check(source);
    println!("attributes: our checker: {report}");
    assert!(report.is_clean(), "our checker:\n{report}");
    fsck_clean("attributes", &wsl_path);
}

/// Sets `kHFSHasAttributesMask` on the file or folder `name` of `parent` (what
/// macOS does for an item with attributes, and `fsck_hfs` counts).
fn flag_has_attributes(image: &mut Vec<u8>, parent: u32, name: &str) {
    let ro = crate::mount(Arc::new(MemSource::new(image.clone()))).unwrap();
    let mut w =
        TreeWriter::open(&ro.catalog.tree, catalog_comparator(ro.catalog.compare())).unwrap();
    let mut units = Vec::new();
    decompose(name, &mut units);
    let key = catalog_key(parent, &units);
    let data = w.get(&key).unwrap().expect("the record");
    let record = match parse_raw(&data).unwrap() {
        Parsed::Record(CatalogRecord::File(mut f)) => {
            f.flags |= 0x0004;
            encode_file(&f)
        }
        Parsed::Record(CatalogRecord::Folder(mut f)) => {
            f.flags |= 0x0004;
            encode_folder(&f)
        }
        Parsed::Thread(_) => panic!("a thread"),
    };
    w.replace(&key, &key, &record, &mut no_growth).unwrap();
    let h = header_of(image);
    let map = fork_map(
        Geometry {
            block_size: h.block_size,
            total_blocks: h.total_blocks,
        },
        4,
        ForkType::Data,
        &h.catalog_file,
        None,
    )
    .unwrap();
    let target = MemTarget::new(std::mem::take(image));
    write_dirty_nodes(&target, &map, &w.dirty_nodes()).unwrap();
    *image = target.snapshot();
}

/// A catalog past the 30,720 nodes of its header node's map: a map node.
/// `mkfs.hfsplus` refuses catalog nodes under 4,096 bytes, so the tree has to
/// be filled for real: names of 255 units make the records big. Runs in
/// memory (the image is read, written through a `MemTarget`, and written back).
#[test]
#[ignore = "needs WSL kali-linux with hfsprogs; builds a 120 MB catalog (a minute or two)"]
#[allow(clippy::print_stdout)]
fn fsck_hfsplus_accepts_a_catalog_with_a_map_node() {
    let (image, wsl_path) = base_image("map", "", 192);
    let target = Arc::new(MemTarget::new(std::fs::read(&image).unwrap()));
    let fs = mount_writable(target.clone(), WriteOptions::new(0)).expect("mount_writable");
    let big = dir(&fs, ROOT, "Big");
    let started = std::time::Instant::now();
    let mut made = 0u32;
    // The header node of a 4,096-byte tree maps 30,720 nodes.
    let capacity = 30_720u32;
    while fs.read().catalog.tree.header().total_nodes <= capacity + 40 {
        let name = format!("{made:07}{}", "x".repeat(248));
        dir(&fs, big, &name);
        made += 1;
        assert!(made < 400_000, "the catalog never reached the map's end");
        if made.is_multiple_of(10_000) {
            println!(
                "map: {made} folders, {} nodes, {:?}",
                fs.read().catalog.tree.header().total_nodes,
                started.elapsed()
            );
        }
    }
    println!(
        "map: {made} folders, {} nodes, {:?}",
        fs.read().catalog.tree.header().total_nodes,
        started.elapsed()
    );
    // Remove a few thousand again: nodes beyond the first map piece free up
    // and clear their bits in the map node.
    let listing = list(&fs, big);
    for (_, (node, _, _)) in listing.iter().rev().take(4000) {
        fs.remove(*node).unwrap();
    }
    fs.close().unwrap();
    std::fs::write(&image, target.snapshot()).unwrap();
    let source: Arc<dyn BlockSource> =
        Arc::new(atlas_fs_core::io::file::FileSource::open(&image).unwrap());
    let report = check(source);
    println!("map: our checker: {report}");
    assert!(report.is_clean(), "our checker:\n{report}");
    let ro = crate::mount(Arc::new(
        atlas_fs_core::io::file::FileSource::open(&image).unwrap(),
    ))
    .unwrap();
    let stats = crate::btree_write::verify_tree(
        &ro.catalog.tree,
        crate::write::catalog_comparator(ro.catalog.compare()),
    )
    .unwrap();
    println!("map: {stats:?}");
    assert_eq!(stats.map_nodes, 1, "{stats:?}");
    assert!(stats.total_nodes > capacity);
    fsck_clean("map", &wsl_path);
}

#[test]
fn hostile_forks_and_attributes_make_remove_and_overwrite_fail_cleanly() {
    let (target, fs) = mount(blank(&Blank {
        attr_nodes: 4,
        ..Blank::default()
    }));
    let a = file(&fs, ROOT, "missing overflow", &bytes_of(9000, 1));
    let b = file(&fs, ROOT, "past the end", &bytes_of(9000, 2));
    let c = file(&fs, ROOT, "too small", &bytes_of(9000, 3));
    let d = file(&fs, ROOT, "wild attribute", &bytes_of(9000, 4));
    fs.close().unwrap();
    let mut image = target.snapshot();
    // A fork that claims blocks no overflow record describes.
    edit_file(&mut image, 2, "missing overflow", |f| {
        f.data_fork.total_blocks += 5;
    });
    // A fork whose extent lies past the end of the volume.
    edit_file(&mut image, 2, "past the end", |f| {
        f.data_fork.extents[0].start_block = 5_000_000;
    });
    // A size that the blocks cannot hold.
    edit_file(&mut image, 2, "too small", |f| {
        f.data_fork.logical_size = 100 * 4096;
    });
    // An attribute fork with an extent outside the volume.
    add_attributes(
        &mut image,
        &[Attr {
            file: d.0 as u32,
            name: "user.wild",
            start: 0,
            data: fork_data(4096, 1, &[(7_000_000, 1)]),
        }],
    );
    let (target, fs) = mount(image);
    for node in [a, b, c, d] {
        let before = folder_record(&fs, ROOT).valence;
        let result = fs.remove(node);
        assert!(
            matches!(result, Err(Error::Corrupt(_) | Error::OutOfBounds { .. })),
            "remove {node:?}: {result:?}"
        );
        assert_eq!(folder_record(&fs, ROOT).valence, before);
        assert!(fs.lookup(ROOT, "missing overflow").unwrap().is_some());
        if node != d {
            // The same damaged fork stops an overwrite too.
            assert!(
                fs.overwrite(
                    node,
                    &mut &b"x"[..],
                    1,
                    &NewTimes::default(),
                    &mut proceed()
                )
                .is_err()
            );
        }
    }
    // The writer is still sound: nothing failed part-way (the failures were
    // all found before the commit), so ordinary work goes on.
    file(&fs, ROOT, "after", b"fine");
    fs.close().unwrap();
    let _ = target;
}

// ---------------------------------------------------------------------
// Y2 H2: BSD flags and the volume's own files.
// ---------------------------------------------------------------------

/// Sets the BSD flags of the file or folder `name` in `parent` of the image.
fn set_flags(image: &mut Vec<u8>, parent: u32, name: &str, admin: u8, owner: u8) {
    edit_catalog(image, |w| {
        let mut units = Vec::new();
        decompose(name, &mut units);
        let key = catalog_key(parent, &units);
        let data = w.get(&key).unwrap().expect("the record");
        let encoded = match parse_raw(&data).unwrap() {
            Parsed::Record(CatalogRecord::File(mut f)) => {
                f.bsd.admin_flags = admin;
                f.bsd.owner_flags = owner;
                encode_file(&f)
            }
            Parsed::Record(CatalogRecord::Folder(mut f)) => {
                f.bsd.admin_flags = admin;
                f.bsd.owner_flags = owner;
                encode_folder(&f)
            }
            Parsed::Thread(_) => panic!("a thread"),
        };
        w.replace(&key, &key, &encoded, &mut no_growth).unwrap();
    });
}

/// Gives the item `name` of the root another name in the catalog (its key
/// and its thread), as a volume that macOS made would have it.
fn rename_in_image(image: &mut Vec<u8>, name: &str, new_name: &str) {
    edit_catalog(image, |w| {
        let (mut old, mut new) = (Vec::new(), Vec::new());
        decompose(name, &mut old);
        decompose(new_name, &mut new);
        let (old_key, new_key) = (catalog_key(2, &old), catalog_key(2, &new));
        let data = w.get(&old_key).unwrap().expect("the record");
        let (id, kind) = match parse_raw(&data).unwrap() {
            Parsed::Record(CatalogRecord::File(f)) => (f.file_id, crate::catalog::ThreadKind::File),
            Parsed::Record(CatalogRecord::Folder(f)) => {
                (f.folder_id, crate::catalog::ThreadKind::Folder)
            }
            Parsed::Thread(_) => panic!("a thread"),
        };
        w.delete(&old_key).unwrap();
        w.insert(&new_key, &data, &mut no_growth).unwrap();
        let thread_key = catalog_key(id, &[]);
        w.replace(
            &thread_key,
            &thread_key,
            &crate::write::encode_thread(kind, 2, &new),
            &mut no_growth,
        )
        .unwrap();
    });
}

/// Runs `edit` on a writer over the catalog of `image` and writes the dirty
/// nodes back.
fn edit_catalog(image: &mut Vec<u8>, edit: impl FnOnce(&mut TreeWriter<crate::write::Cmp>)) {
    let ro = crate::mount(Arc::new(MemSource::new(image.clone()))).unwrap();
    let mut w =
        TreeWriter::open(&ro.catalog.tree, catalog_comparator(ro.catalog.compare())).unwrap();
    edit(&mut w);
    let h = header_of(image);
    let map = fork_map(
        Geometry {
            block_size: h.block_size,
            total_blocks: h.total_blocks,
        },
        4,
        ForkType::Data,
        &h.catalog_file,
        None,
    )
    .unwrap();
    let target = MemTarget::new(std::mem::take(image));
    write_dirty_nodes(&target, &map, &w.dirty_nodes()).unwrap();
    *image = target.snapshot();
}

fn why(r: atlas_fs_core::error::Result<impl std::fmt::Debug>) -> String {
    match r {
        Err(Error::ReadOnly { reason }) => reason.into_owned(),
        other => panic!("expected ReadOnly, got {other:?}"),
    }
}

#[test]
fn immutable_and_append_only_items_and_folders_are_refused_with_a_reason() {
    let (target, fs) = mount(blank(&Blank {
        hfsx: Some(0xCF),
        ..Blank::default()
    }));
    for name in ["uchg", "schg", "uappnd", "plain"] {
        file(&fs, ROOT, name, b"x");
    }
    let frozen = dir(&fs, ROOT, "frozen");
    file(&fs, frozen, "kid", b"k");
    let append = dir(&fs, ROOT, "append");
    file(&fs, append, "kid", b"k");
    fs.close().unwrap();
    let mut image = target.snapshot();
    set_flags(&mut image, 2, "uchg", 0, 0x02);
    set_flags(&mut image, 2, "schg", 0x02, 0);
    set_flags(&mut image, 2, "uappnd", 0, 0x04);
    set_flags(&mut image, 2, "frozen", 0, 0x02);
    set_flags(&mut image, 2, "append", 0x04, 0);
    assert_clean(&image);
    let (target, fs) = mount(image);
    let node = |parent: NodeId, name: &str| fs.lookup(parent, name).unwrap().unwrap();
    let new = NewTimes::default();
    let over = |n: NodeId| why(fs.overwrite(n, &mut &b"y"[..], 1, &new, &mut proceed()));
    let (frozen, append) = (node(ROOT, "frozen"), node(ROOT, "append"));
    let before = target.snapshot();
    // The item's own flags: no rename, remove or overwrite.
    for (name, word) in [
        ("uchg", "immutable"),
        ("schg", "immutable"),
        ("uappnd", "append-only"),
    ] {
        let n = node(ROOT, name);
        assert!(why(fs.rename(n, ROOT, "other")).contains(word), "{name}");
        assert!(why(fs.remove(n)).contains(word), "{name}");
        assert!(over(n).contains(word), "{name}");
        let w = fs.write_support(n);
        assert!(!w.rename.is_yes() && !w.remove.is_yes() && !w.overwrite.is_yes());
    }
    assert!(why(fs.remove(frozen)).contains("immutable"));
    assert!(why(fs.rename(frozen, ROOT, "thawed")).contains("immutable"));
    // An immutable folder takes nothing in or out; its files stay writable in place.
    let kid = node(frozen, "kid");
    assert!(why(fs.create_dir(frozen, "x", &new)).contains("immutable"));
    assert!(why(fs.remove(kid)).contains("immutable"));
    assert!(why(fs.rename(kid, frozen, "kid 2")).contains("immutable"));
    assert!(why(fs.rename(node(ROOT, "plain"), frozen, "plain")).contains("immutable"));
    let w = fs.write_support(frozen);
    assert!(!w.create.is_yes() && !w.remove.is_yes());
    assert!(!fs.write_support(kid).remove.is_yes());
    assert!(fs.write_support(kid).overwrite.is_yes());
    // An append-only folder takes new items but gives none up.
    let akid = node(append, "kid");
    assert!(why(fs.remove(akid)).contains("append-only"));
    assert!(why(fs.rename(akid, ROOT, "out")).contains("append-only"));
    assert!(fs.write_support(append).create.is_yes());
    assert!(!fs.write_support(akid).remove.is_yes());
    // None of the refusals wrote a byte.
    assert_eq!(target.snapshot(), before);
    assert!(!fs.is_dirty());
    // ...and the allowed things still work.
    file(&fs, append, "new", b"n");
    fs.rename(node(ROOT, "plain"), append, "plain").unwrap();
    fs.overwrite(kid, &mut &b"zz"[..], 2, &new, &mut proceed())
        .unwrap();
    fs.close().unwrap();
    assert_clean(&target.snapshot());
}

#[test]
fn the_journal_files_of_the_volume_are_never_changed() {
    let (target, fs) = mount(blank(&Blank::default()));
    file(&fs, ROOT, "a", b"a");
    file(&fs, ROOT, "b", b"b");
    file(&fs, ROOT, "c", b"c");
    fs.close().unwrap();
    let mut image = target.snapshot();
    rename_in_image(&mut image, "a", ".journal");
    rename_in_image(&mut image, "b", ".journal_info_block");
    rename_in_image(&mut image, "c", ".journal2");
    assert_clean(&image);
    let (target, fs) = mount(image);
    let before = target.snapshot();
    let node = |name: &str| fs.lookup(ROOT, name).unwrap().unwrap();
    let new = NewTimes::default();
    for name in [".journal", ".journal_info_block"] {
        let n = node(name);
        assert!(
            why(fs.rename(n, ROOT, "other")).contains("own files"),
            "{name}"
        );
        assert!(why(fs.remove(n)).contains("own files"), "{name}");
        assert!(
            why(fs.overwrite(n, &mut &b"y"[..], 1, &new, &mut proceed())).contains("own files"),
            "{name}"
        );
        let w = fs.write_support(n);
        assert!(!w.rename.is_yes() && !w.remove.is_yes() && !w.overwrite.is_yes());
    }
    // A name that only looks like one of them is an ordinary file.
    assert!(fs.write_support(node(".journal2")).remove.is_yes());
    assert_eq!(target.snapshot(), before);
    assert!(!fs.is_dirty());
}

#[test]
fn catalog_ids_stop_at_the_margin_and_never_wrap() {
    // The last id a mount still accepts: one create works, the next is
    // refused (so "IDs reused" bit 12 is never needed: we refuse instead).
    let mut image = blank(&Blank::default());
    let end = image.len();
    for at in [1024, end - 1024] {
        put32(&mut image, at + 64, u32::MAX - (1 << 20));
    }
    let (target, fs) = mount(image);
    file(&fs, ROOT, "last", b"x");
    let before = target.snapshot();
    let err = fs
        .create_file(
            ROOT,
            "one more",
            &mut &b"x"[..],
            1,
            &NewTimes::default(),
            &mut proceed(),
        )
        .unwrap_err();
    assert!(err.to_string().contains("catalog node id"), "{err}");
    assert_eq!(target.snapshot(), before);
    fs.close().unwrap();
    let h = header_of(&target.snapshot());
    assert_eq!(h.attributes & (1 << 12), 0, "bit 12 must stay clear");
    assert_eq!(h.next_catalog_id, u32::MAX - (1 << 20) + 1);
}

/// Writes images a writable mount has worked on, for `fsck.hfsplus` (hfsprogs,
/// in WSL) to check: `DISK_ATLAS_FSCK_DIR=<dir> cargo test -p atlas-hfsplus
/// --lib write_fsck_images -- --ignored`.
#[test]
#[ignore = "writes images for an external checker; set DISK_ATLAS_FSCK_DIR"]
fn write_fsck_images() {
    let Some(var) = std::env::var_os("DISK_ATLAS_FSCK_DIR") else {
        return;
    };
    let out = std::path::PathBuf::from(var);
    std::fs::create_dir_all(&out).unwrap();
    let cases = [
        ("plain.img", Blank::default()),
        (
            "hfsx.img",
            Blank {
                hfsx: Some(0xCF),
                ..Blank::default()
            },
        ),
        (
            "journaled.img",
            Blank {
                journal: Some(crate::test_blank::BlankJournal::default()),
                ..Blank::default()
            },
        ),
    ];
    for (name, spec) in cases {
        std::fs::write(out.join(format!("untouched-{name}")), blank(&spec)).unwrap();
        let (target, fs) = mount(blank(&spec));
        let a = dir_node(&fs, "a");
        let b = dir_node(&fs, "b");
        for i in 0..40 {
            file(
                &fs,
                a,
                &format!("file {i}.bin"),
                &bytes_of(1000 + i * 700, i as u8),
            );
        }
        let big = file(&fs, b, "big.bin", &bytes_of(300_000, 7));
        let keep = file(&fs, b, "keep.txt", b"keep");
        let gone = file(&fs, b, "gone.txt", &bytes_of(9000, 3));
        let sub = dir(&fs, a, "sub");
        fs.rename(keep, sub, "kept.txt").unwrap();
        fs.remove(gone).unwrap();
        fs.overwrite(
            big,
            &mut &b"short"[..],
            5,
            &NewTimes::default(),
            &mut proceed(),
        )
        .unwrap();
        fs.close().unwrap();
        let image = target.snapshot();
        assert_clean(&image);
        std::fs::write(out.join(name), image).unwrap();
    }
}

fn dir_node(fs: &HfsPlusWrite, name: &str) -> NodeId {
    dir(fs, ROOT, name)
}

// ---------------------------------------------------------------------
// Batches (Y2 H4): many creations, one commit.
// ---------------------------------------------------------------------

/// `count` small files in `folder`, through `w`.
fn make_files(w: &dyn FileSystemWrite, folder: NodeId, prefix: &str, count: usize) {
    for i in 0..count {
        let data = bytes_of(100 + i % 50, i as u8);
        w.create_file(
            folder,
            &format!("{prefix} {i:04}"),
            &mut &data[..],
            data.len() as u64,
            &NewTimes::default(),
            &mut proceed(),
        )
        .unwrap_or_else(|e| panic!("create_file {i}: {e}"));
    }
}

fn assert_files(image: &[u8], folder: &str, prefix: &str, count: usize) {
    let ro = crate::mount(Arc::new(MemSource::new(image.to_vec()))).unwrap();
    let folder = ro.lookup(ROOT, folder).unwrap().unwrap();
    for i in 0..count {
        let name = format!("{prefix} {i:04}");
        let node = ro
            .lookup(folder, &name)
            .unwrap()
            .unwrap_or_else(|| panic!("{name} is missing"));
        assert_eq!(
            read_all(&ro, node),
            bytes_of(100 + i % 50, i as u8),
            "{name}"
        );
    }
}

#[test]
fn a_batch_of_a_thousand_files_commits_in_a_few_steps_and_checks_clean() {
    for hfsx in [None, Some(0xCF)] {
        let (target, fs) = mount(blank(&Blank {
            hfsx,
            catalog_nodes: 3,
            total_blocks: 4000,
            ..Blank::default()
        }));
        let before = header_of(&target.snapshot()).write_count;
        fs.batch(&mut |w| {
            let a = w.create_dir(ROOT, "many", &NewTimes::default())?;
            make_files(w, a, "a", 500);
            let b = w.create_dir(a, "sub", &NewTimes::default())?;
            make_files(w, b, "b", 500);
            Ok(())
        })
        .unwrap();
        let commits = header_of(&target.snapshot()).write_count - before;
        // 1,002 creations at 256 a commit, not 1,002 commits.
        assert!((4..=8).contains(&commits), "{commits} commits");
        fs.close().unwrap();
        let image = target.snapshot();
        assert_clean(&image);
        assert_files(&image, "many", "a", 500);
        let ro = crate::mount(Arc::new(MemSource::new(image.clone()))).unwrap();
        let many = ro.lookup(ROOT, "many").unwrap().unwrap();
        let sub = ro.lookup(many, "sub").unwrap().unwrap();
        assert_eq!(list(&ro, sub).len(), 500);
    }
}

#[test]
fn a_batch_on_a_journaled_volume_splits_by_the_journal_room() {
    let (target, fs) = mount(blank(&Blank {
        journal: Some(crate::test_blank::BlankJournal::default()),
        catalog_nodes: 3,
        total_blocks: 4000,
        ..Blank::default()
    }));
    // A ring a transaction of 1,000 files could never fit in.
    fs.limit_journal_room(Some(96 * 1024));
    fs.batch(&mut |w| {
        let a = w.create_dir(ROOT, "many", &NewTimes::default())?;
        make_files(w, a, "a", 1000);
        Ok(())
    })
    .unwrap();
    fs.close().unwrap();
    let image = target.snapshot();
    assert_files(&image, "many", "a", 1000);
}

#[test]
fn a_cancel_inside_a_batch_keeps_the_finished_files_and_nothing_of_the_cancelled_one() {
    let (target, fs) = mount(blank(&Blank {
        total_blocks: 2000,
        ..Blank::default()
    }));
    let result = fs.batch(&mut |w| {
        let a = w.create_dir(ROOT, "many", &NewTimes::default())?;
        make_files(w, a, "a", 5);
        let data = bytes_of(50_000, 7);
        w.create_file(
            a,
            "cancelled",
            &mut &data[..],
            data.len() as u64,
            &NewTimes::default(),
            &mut |_| ControlFlow::Break(()),
        )
        .map(|_| ())
    });
    assert!(matches!(result, Err(Error::Cancelled)), "{result:?}");
    fs.close().unwrap();
    let image = target.snapshot();
    assert_clean(&image);
    assert_files(&image, "many", "a", 5);
    let ro = crate::mount(Arc::new(MemSource::new(image))).unwrap();
    let many = ro.lookup(ROOT, "many").unwrap().unwrap();
    assert!(ro.lookup(many, "cancelled").unwrap().is_none());
}

#[test]
fn a_refused_name_between_two_good_files_loses_neither() {
    let (target, fs) = mount(blank(&Blank::default()));
    fs.batch(&mut |w| {
        let a = w.create_dir(ROOT, "d", &NewTimes::default())?;
        make_files(w, a, "x", 1);
        assert!(w.create_dir(a, "bad:name", &NewTimes::default()).is_err());
        assert!(w.create_dir(a, "x 0000", &NewTimes::default()).is_err());
        make_files(w, a, "y", 1);
        Ok(())
    })
    .unwrap();
    fs.close().unwrap();
    let image = target.snapshot();
    assert_clean(&image);
    assert_files(&image, "d", "x", 1);
    assert_files(&image, "d", "y", 1);
}

#[test]
fn any_other_call_inside_a_batch_commits_what_is_pending_first() {
    let (target, fs) = mount(blank(&Blank::default()));
    fs.batch(&mut |w| {
        let a = w.create_dir(ROOT, "d", &NewTimes::default())?;
        make_files(w, a, "x", 3);
        // The reader and write_support know the new folder and files.
        assert!(w.write_support(a).create.is_yes());
        assert_eq!(list(&fs, a).len(), 3);
        make_files(w, a, "y", 2);
        let x = list(&fs, a)["x 0000"].0;
        w.rename(x, a, "renamed")?;
        assert_eq!(list(&fs, a).len(), 5);
        Ok(())
    })
    .unwrap();
    fs.close().unwrap();
    assert_clean(&target.snapshot());
}

#[test]
fn a_batch_whose_commit_fails_says_so_and_refuses_what_follows() {
    let target = Arc::new(FailHeader {
        inner: MemTarget::new(blank(&Blank::default())),
        armed: std::sync::atomic::AtomicBool::new(false),
    });
    let fs = mount_writable(target.clone(), opts()).expect("mount_writable");
    let result = fs.batch(&mut |w| {
        let a = w.create_dir(ROOT, "d", &NewTimes::default())?;
        make_files(w, a, "x", 3);
        target
            .armed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    });
    assert!(result.is_err(), "the commit at the end failed");
    target
        .armed
        .store(false, std::sync::atomic::Ordering::SeqCst);
    assert!(matches!(
        fs.create_dir(ROOT, "later", &NewTimes::default()),
        Err(Error::ReadOnly { .. })
    ));
    assert!(!header_of(&target.inner.snapshot()).unmounted_cleanly());
}

/// Images written through `batch` (plain, HFSX, journaled with a small ring)
/// for `fsck.hfsplus -fn`: `DISK_ATLAS_FSCK_DIR=<dir> cargo test -p atlas-hfsplus
/// --lib write_batch_fsck_images -- --ignored`.
#[test]
#[ignore = "writes images for an external checker; set DISK_ATLAS_FSCK_DIR"]
fn write_batch_fsck_images() {
    let Some(var) = std::env::var_os("DISK_ATLAS_FSCK_DIR") else {
        return;
    };
    let out = std::path::PathBuf::from(var);
    std::fs::create_dir_all(&out).unwrap();
    for (name, hfsx) in [("batch-plain.img", None), ("batch-hfsx.img", Some(0xCF))] {
        let spec = Blank {
            hfsx,
            catalog_nodes: 3,
            total_blocks: 4000,
            ..Blank::default()
        };
        let (target, fs) = mount(blank(&spec));
        for round in 0..3 {
            fs.batch(&mut |w| {
                let a = w.create_dir(ROOT, &format!("many {round}"), &NewTimes::default())?;
                make_files(w, a, "a", 600);
                let b = w.create_dir(a, "sub", &NewTimes::default())?;
                make_files(w, b, "b", 100);
                Ok(())
            })
            .unwrap();
        }
        fs.close().unwrap();
        std::fs::write(out.join(name), target.snapshot()).unwrap();
    }
}

#[test]
fn a_pending_commit_the_journal_cannot_hold_puts_every_pending_creation_back() {
    let (target, fs) = mount(blank(&Blank {
        journal: Some(crate::test_blank::BlankJournal::default()),
        catalog_nodes: 3,
        total_blocks: 4000,
        ..Blank::default()
    }));
    dir(&fs, ROOT, "kept");
    let result = fs.batch(&mut |w| {
        let a = w.create_dir(ROOT, "gone", &NewTimes::default())?;
        // Enough files to split the catalog and grow its file, none committed yet.
        let mut made = 0;
        while fs.pending_ops() < 40 {
            make_files(w, a, &format!("p{made}"), 1);
            made += 1;
        }
        // The ring now holds less than the pending nodes need.
        fs.limit_journal_room(Some(4096));
        let data = bytes_of(100, 1);
        let refused = w
            .create_file(
                a,
                "one more",
                &mut &data[..],
                100,
                &NewTimes::default(),
                &mut proceed(),
            )
            .unwrap_err();
        assert!(matches!(refused, Error::NoSpace { .. }), "{refused:?}");
        assert_eq!(fs.pending_ops(), 0);
        // The writer is not failed: with room again, the batch goes on.
        fs.limit_journal_room(None);
        let b = w.create_dir(ROOT, "after", &NewTimes::default())?;
        make_files(w, b, "n", 30);
        Ok(())
    });
    result.unwrap();
    fs.close().unwrap();
    let image = target.snapshot();
    assert_clean(&image);
    assert_files(&image, "after", "n", 30);
    let ro = crate::mount(Arc::new(MemSource::new(image))).unwrap();
    assert!(ro.lookup(ROOT, "kept").unwrap().is_some());
    assert!(
        ro.lookup(ROOT, "gone").unwrap().is_none(),
        "the rolled-back folder is not on the disk"
    );
}
