// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (C) 2026 Julian A. Loy.

//! Tests of the writable mount ([`crate::write`]) and the checker
//! ([`crate::check`]): names, the refusals, overflow extents, a cancelled or
//! failed operation, the commit order, hostile headers, and (ignored, needs
//! WSL with `hfsprogs`) the outside checker `fsck.hfsplus`.

use std::collections::BTreeMap;
use std::io::Read;
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};

use atlas_fs_core::error::Error;
use atlas_fs_core::fs::{
    DirBatch, DirProgress, FileSystem, FileSystemWrite, NewTimes, NodeId, NodeKind, Stream,
    Timestamp,
};
use atlas_fs_core::io::block::{BlockSource, BlockTarget, MemSource, MemTarget};

use crate::btree::{HeaderRecord, NodeKind as TreeNodeKind};
use crate::btree_write::{
    encode_empty_tree, encode_header_node, encode_node, leaf_record, set_map_bit,
};
use crate::catalog::{BsdInfo, Dates, FolderRecord, ThreadKind};
use crate::check::check;
use crate::extents::{ExtentDescriptor, ForkData};
use crate::unicode::decompose;
use crate::volume_header::VolumeHeader;
use crate::write::{
    HfsPlusWrite, WriteOptions, catalog_key, encode_folder, encode_thread, mount_writable,
};

const ROOT: NodeId = NodeId(2);
/// The fixed clock of the tests.
const NOW_UNIX: i64 = 1_700_000_000;
const NODE: usize = 4096;
const HFS_EPOCH: u32 = 2_082_844_800;

fn opts() -> WriteOptions {
    WriteOptions {
        utc_offset_secs: 0,
        now: Arc::new(|| Timestamp::from_unix(NOW_UNIX, 0)),
    }
}

// ---------------------------------------------------------------------
// A blank volume.
// ---------------------------------------------------------------------

/// What [`blank`] builds.
#[derive(Clone)]
struct Blank {
    block_size: u32,
    total_blocks: u32,
    /// `Some(0xCF)` or `Some(0xBC)`: an HFSX volume.
    hfsx: Option<u8>,
    /// Nodes in the catalog file (the header node, the root's leaf, spares).
    catalog_nodes: u32,
    catalog_clump: u32,
}

impl Default for Blank {
    fn default() -> Self {
        Self {
            block_size: 4096,
            total_blocks: 600,
            hfsx: None,
            catalog_nodes: 16,
            catalog_clump: 0,
        }
    }
}

fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_be_bytes());
}

fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_be_bytes());
}

fn get32(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(b[at..at + 4].try_into().unwrap())
}

fn fork(logical: u64, clump: u32, start: u32, blocks: u32) -> ForkData {
    let mut f = ForkData {
        logical_size: logical,
        clump_size: clump,
        total_blocks: blocks,
        extents: [ExtentDescriptor::default(); 8],
    };
    f.extents[0] = ExtentDescriptor {
        start_block: start,
        block_count: blocks,
    };
    f
}

/// A consistent, clean, empty volume (just the root folder), the way
/// `mkfs.hfsplus` lays one out: boot blocks and header, the allocation file,
/// the extents tree, the catalog, free space, the last blocks for the alternate
/// header.
fn blank(b: &Blank) -> Vec<u8> {
    let bs = b.block_size as usize;
    let total = b.total_blocks as usize;
    let len = bs * total;
    let head = 1536usize.div_ceil(bs);
    let alloc_blocks = total.div_ceil(8).div_ceil(bs);
    let ext_blocks = NODE.div_ceil(bs);
    let cat_blocks = (b.catalog_nodes as usize * NODE).div_ceil(bs);
    let alloc_start = head;
    let ext_start = alloc_start + alloc_blocks;
    let cat_start = ext_start + ext_blocks;
    let used_head = cat_start + cat_blocks;
    let tail_first = (len - 1024) / bs;
    assert!(used_head < tail_first, "the blank volume is too small");
    let mut image = vec![0u8; len];

    // The extents tree: empty.
    let ext_nodes = (ext_blocks * bs / NODE) as u32;
    let tree = encode_empty_tree(NODE as u16, ext_nodes, 10, 0x2, 0).unwrap();
    image[ext_start * bs..ext_start * bs + tree.len()].copy_from_slice(&tree);

    // The catalog: header node, the root's leaf (node 1), free nodes.
    let mut name = Vec::new();
    decompose("Atlas", &mut name);
    let compare_type = b.hfsx.unwrap_or(0);
    let cat_nodes = b.catalog_nodes;
    let h = HeaderRecord {
        depth: 1,
        root_node: 1,
        leaf_records: 2,
        first_leaf: 1,
        last_leaf: 1,
        node_size: NODE as u16,
        max_key_length: 516,
        total_nodes: cat_nodes,
        free_nodes: cat_nodes - 2,
        btree_type: 0,
        key_compare_type: compare_type,
        attributes: 0x6,
    };
    let mut header = encode_header_node(&h).unwrap();
    for n in 2..cat_nodes as usize {
        set_map_bit(&mut header, n, false).unwrap();
    }
    let rules = h.rules();
    let root_flags = if b.hfsx.is_some() { 0x10 } else { 0 };
    let root = FolderRecord {
        flags: root_flags,
        valence: 0,
        folder_id: 2,
        dates: Dates {
            created: HFS_EPOCH + 1_000,
            content_modified: HFS_EPOCH + 1_000,
            attributes_modified: HFS_EPOCH + 1_000,
            accessed: HFS_EPOCH + 1_000,
            backed_up: 0,
        },
        bsd: BsdInfo {
            owner_id: 0,
            group_id: 0,
            admin_flags: 0,
            owner_flags: 0,
            file_mode: 0o040_755,
            special: 0,
        },
        finder_flags: 0,
        finder_info: [0; 32],
        text_encoding: 0,
        folder_count: 0,
    };
    let even = |mut v: Vec<u8>| {
        if v.len() % 2 == 1 {
            v.push(0);
        }
        v
    };
    let r1 = even(leaf_record(&rules, &catalog_key(1, &name), &encode_folder(&root)).unwrap());
    let r2 = even(
        leaf_record(
            &rules,
            &catalog_key(2, &[]),
            &encode_thread(ThreadKind::Folder, 1, &name),
        )
        .unwrap(),
    );
    let leaf = encode_node(NODE, TreeNodeKind::Leaf, 1, 0, 0, &[&r1, &r2]).unwrap();
    let at = cat_start * bs;
    image[at..at + NODE].copy_from_slice(&header);
    image[at + NODE..at + 2 * NODE].copy_from_slice(&leaf);

    // The bitmap.
    let bitmap = alloc_start * bs;
    for block in (0..used_head).chain(tail_first..total) {
        image[bitmap + block / 8] |= 0x80 >> (block % 8);
    }
    let used = used_head + (total - tail_first);

    // The volume header.
    let mut vh = vec![0u8; 512];
    vh[0..2].copy_from_slice(if b.hfsx.is_some() { b"HX" } else { b"H+" });
    put16(&mut vh, 2, if b.hfsx.is_some() { 5 } else { 4 });
    put32(&mut vh, 4, 1 << 8);
    put32(&mut vh, 8, 0x382E_3000);
    put32(&mut vh, 16, HFS_EPOCH + 500);
    put32(&mut vh, 20, HFS_EPOCH + 1_000);
    put32(&mut vh, 40, b.block_size);
    put32(&mut vh, 44, b.total_blocks);
    put32(&mut vh, 48, (total - used) as u32);
    put32(&mut vh, 52, used_head as u32);
    put32(&mut vh, 56, 65_536);
    put32(&mut vh, 60, 65_536);
    put32(&mut vh, 64, 16);
    put32(&mut vh, 68, 1);
    let forks = [
        (
            112,
            fork(
                (alloc_blocks * bs) as u64,
                0,
                alloc_start as u32,
                alloc_blocks as u32,
            ),
        ),
        (
            192,
            fork(
                (ext_blocks * bs) as u64,
                0,
                ext_start as u32,
                ext_blocks as u32,
            ),
        ),
        (
            272,
            fork(
                (cat_blocks * bs) as u64,
                b.catalog_clump,
                cat_start as u32,
                cat_blocks as u32,
            ),
        ),
    ];
    for (at, f) in forks {
        vh[at..at + 80].copy_from_slice(&f.encode());
    }
    image[1024..1536].copy_from_slice(&vh);
    image[len - 1024..len - 512].copy_from_slice(&vh);
    image
}

fn mount(image: Vec<u8>) -> (Arc<MemTarget>, HfsPlusWrite) {
    let target = Arc::new(MemTarget::new(image));
    let fs = mount_writable(target.clone(), opts()).expect("mount_writable");
    (target, fs)
}

fn refusal(image: Vec<u8>) -> String {
    let target = Arc::new(MemTarget::new(image.clone()));
    let result = mount_writable(target.clone(), opts());
    assert_eq!(target.snapshot(), image, "a refused mount wrote something");
    match result {
        Err(Error::ReadOnly { reason }) => reason.into_owned(),
        Err(other) => panic!("expected ReadOnly, got {other:?}"),
        Ok(_) => panic!("the mount was not refused"),
    }
}

fn dir(fs: &HfsPlusWrite, parent: NodeId, name: &str) -> NodeId {
    fs.create_dir(parent, name, &NewTimes::default())
        .unwrap_or_else(|e| panic!("create_dir {name:?}: {e}"))
}

fn file(fs: &HfsPlusWrite, parent: NodeId, name: &str, data: &[u8]) -> NodeId {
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

fn bytes_of(len: usize, seed: u8) -> Vec<u8> {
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
fn list(fs: &dyn FileSystem, dir: NodeId) -> BTreeMap<String, (NodeId, NodeKind, Option<u64>)> {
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

fn read_all(fs: &dyn FileSystem, node: NodeId) -> Vec<u8> {
    let src = fs.open(node, Stream::Data).expect("open");
    let mut out = vec![0u8; src.len() as usize];
    src.read_at(0, &mut out).expect("read");
    out
}

fn assert_clean(image: &[u8]) {
    let report = check(Arc::new(MemSource::new(image.to_vec())));
    assert!(report.is_clean(), "check found problems:\n{report}");
}

fn header_of(image: &[u8]) -> VolumeHeader {
    VolumeHeader::parse(&image[1024..1536]).expect("volume header")
}

fn diff(a: &[u8], b: &[u8]) -> Vec<usize> {
    assert_eq!(a.len(), b.len());
    (0..a.len()).filter(|&i| a[i] != b[i]).collect()
}

fn proceed() -> impl FnMut(u64) -> ControlFlow<()> {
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
    assert!(refusal(set_attr(1 << 13, true)).contains("journaled volume"));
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
fn bitmap_of(image: &[u8]) -> Vec<bool> {
    let h = header_of(image);
    let bs = h.block_size as usize;
    let start = h.allocation_file.extents[0].start_block as usize * bs;
    (0..h.total_blocks as usize)
        .map(|b| image[start + b / 8] & (0x80 >> (b % 8)) != 0)
        .collect()
}

/// Fragments the free space: `holes` one-block holes, then every other free
/// block taken by a filler file. Returns the number of holes.
fn fragment(fs: &HfsPlusWrite, target: &MemTarget, holes: u32) {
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
    let w = fs.write_support(ROOT);
    assert!(w.create.is_yes());
    assert!(!w.rename.is_yes() && !w.remove.is_yes() && !w.overwrite.is_yes());
    assert!(fs.write_support(d).create.is_yes());
    let w = fs.write_support(f);
    assert!(!w.create.is_yes());
    for allowed in [&w.rename, &w.remove, &w.overwrite] {
        assert!(!allowed.is_yes());
    }
    assert!(!fs.write_support(NodeId(9999)).create.is_yes());
    // Not there yet: a refusal with a reason, nothing written.
    assert!(matches!(fs.rename(f, d, "g"), Err(Error::ReadOnly { .. })));
    assert!(matches!(fs.remove(f), Err(Error::ReadOnly { .. })));
    assert!(matches!(
        fs.overwrite(f, &mut &b""[..], 0, &NewTimes::default(), &mut proceed()),
        Err(Error::ReadOnly { .. })
    ));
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
fn wsl(script: &str) -> String {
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
fn harness(variant: &str, mkfs_flags: &str, fragmented: bool) {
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
        for i in 0..holes {
            fs.create_pinned(pins, &format!("pin {i:03}"), (first + 2 * i + 1) as u32)
                .unwrap();
        }
        // A filler takes everything but the holes.
        let free_now = fs.info().free_bytes.unwrap() as usize / bs;
        let filler = bytes_of((free_now - holes) * bs, 3);
        file(&fs, ROOT, "filler", &filler);
        let data = bytes_of(20 * bs - 17, 8);
        let node = file(&fs, ROOT, "fragmented", &data);
        assert_eq!(fs.extents(node, Stream::Data).unwrap().len(), 20);
        expected.push((ROOT, "fragmented".to_owned(), data));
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
