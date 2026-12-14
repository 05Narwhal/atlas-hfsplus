// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A blank, consistent HFS+ or HFSX volume with room to write, for the tests
//! of the writer and the fuzz target of it ([`blank`]).

use crate::btree::{HeaderRecord, NodeKind as TreeNodeKind};
use crate::btree_write::{
    encode_empty_tree, encode_header_node, encode_node, leaf_record, set_map_bit,
};
use crate::catalog::{BsdInfo, Dates, FolderRecord, ThreadKind};
use crate::extents::{ExtentDescriptor, ForkData};
use crate::test_volume::TestJournal;
use crate::unicode::decompose;
use crate::write::{catalog_key, encode_folder, encode_thread};

pub(crate) const NODE: usize = 4096;
pub(crate) const HFS_EPOCH: u32 = 2_082_844_800;

/// The journal of a [`Blank`] volume.
#[derive(Clone, Copy, Debug)]
pub struct BlankJournal {
    /// Its size in bytes (at least 256 KiB).
    pub size: u64,
    /// `jhdr_size`: 512 or 4096.
    pub jhdr_size: u32,
    /// `blhdr_size`.
    pub blhdr_size: u32,
    /// Journal structures in little-endian byte order.
    pub little_endian: bool,
}

impl Default for BlankJournal {
    fn default() -> Self {
        Self {
            size: crate::test_volume::MIN_JOURNAL,
            jhdr_size: 512,
            blhdr_size: 4096,
            little_endian: false,
        }
    }
}

// ---------------------------------------------------------------------
// A blank volume.
// ---------------------------------------------------------------------

/// What [`blank`] builds.
#[derive(Clone)]
pub struct Blank {
    pub block_size: u32,
    pub total_blocks: u32,
    /// `Some(0xCF)` or `Some(0xBC)`: an HFSX volume.
    pub hfsx: Option<u8>,
    /// Nodes in the catalog file (the header node, the root's leaf, spares).
    pub catalog_nodes: u32,
    pub catalog_clump: u32,
    /// Nodes in an (empty) attributes file; 0 for a volume without one.
    pub attr_nodes: u32,
    /// The directory-hard-link folder (id 16) with one folder `dir_100` in it
    /// (id 17).
    pub private: bool,
    /// A journal (the volume is journaled, `lastMountedVersion` is `HFSJ`).
    pub journal: Option<BlankJournal>,
}

impl Default for Blank {
    fn default() -> Self {
        Self {
            block_size: 4096,
            total_blocks: 600,
            hfsx: None,
            catalog_nodes: 16,
            catalog_clump: 0,
            attr_nodes: 0,
            private: false,
            journal: None,
        }
    }
}

pub(crate) fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_be_bytes());
}

pub(crate) fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_be_bytes());
}

pub(crate) fn get32(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(b[at..at + 4].try_into().unwrap())
}

pub(crate) fn fork(logical: u64, clump: u32, start: u32, blocks: u32) -> ForkData {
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
pub fn blank(b: &Blank) -> Vec<u8> {
    let bs = b.block_size as usize;
    let total = b.total_blocks as usize;
    let len = bs * total;
    let head = 1536usize.div_ceil(bs);
    let alloc_blocks = total.div_ceil(8).div_ceil(bs);
    let ext_blocks = NODE.div_ceil(bs);
    let cat_blocks = (b.catalog_nodes as usize * NODE).div_ceil(bs);
    let attr_blocks = (b.attr_nodes as usize * NODE).div_ceil(bs);
    let alloc_start = head;
    let ext_start = alloc_start + alloc_blocks;
    let cat_start = ext_start + ext_blocks;
    let attr_start = cat_start + cat_blocks;
    let after_trees = attr_start + attr_blocks;
    // The journal info block, then the journal, after everything else.
    let jib_block = after_trees;
    let journal_blocks = b
        .journal
        .as_ref()
        .map_or(0, |j| (j.size as usize).div_ceil(bs));
    let used_head = after_trees
        + if b.journal.is_some() {
            1 + journal_blocks
        } else {
            0
        };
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
        leaf_records: if b.private { 6 } else { 2 },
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
        valence: u32::from(b.private),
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
        folder_count: u32::from(b.private && b.hfsx.is_some()),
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
    let mut records = vec![r1, r2];
    if b.private {
        let private_name = crate::links::DIR_PRIVATE_FOLDER.to_vec();
        let mut sub_name = Vec::new();
        decompose("dir_100", &mut sub_name);
        let folder = |id: u32, valence: u32| FolderRecord {
            valence,
            folder_id: id,
            folder_count: valence * u32::from(b.hfsx.is_some()),
            ..root
        };
        let mut push = |parent: u32, units: &[u16], data: Vec<u8>| {
            records.push(even(
                leaf_record(&rules, &catalog_key(parent, units), &data).unwrap(),
            ));
        };
        push(2, &private_name, encode_folder(&folder(16, 1)));
        push(16, &[], encode_thread(ThreadKind::Folder, 2, &private_name));
        push(16, &sub_name, encode_folder(&folder(17, 0)));
        push(17, &[], encode_thread(ThreadKind::Folder, 16, &sub_name));
    }
    let refs: Vec<&[u8]> = records.iter().map(Vec::as_slice).collect();
    let leaf = encode_node(NODE, TreeNodeKind::Leaf, 1, 0, 0, &refs).unwrap();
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
    put32(
        &mut vh,
        4,
        if b.journal.is_some() {
            (1 << 8) | (1 << 13)
        } else {
            1 << 8
        },
    );
    put32(
        &mut vh,
        8,
        if b.journal.is_some() {
            0x4846_534A
        } else {
            0x382E_3000
        },
    );
    if b.journal.is_some() {
        put32(&mut vh, 12, jib_block as u32);
    }
    put32(&mut vh, 16, HFS_EPOCH + 500);
    put32(&mut vh, 20, HFS_EPOCH + 1_000);
    put32(&mut vh, 40, b.block_size);
    put32(&mut vh, 44, b.total_blocks);
    put32(&mut vh, 48, (total - used) as u32);
    put32(&mut vh, 52, used_head as u32);
    put32(&mut vh, 56, 65_536);
    put32(&mut vh, 60, 65_536);
    put32(&mut vh, 36, if b.private { 2 } else { 0 });
    put32(&mut vh, 64, if b.private { 18 } else { 16 });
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
    let mut forks = forks.to_vec();
    if b.attr_nodes > 0 {
        let tree = encode_empty_tree(NODE as u16, b.attr_nodes, 266, 0x6, 0).unwrap();
        image[attr_start * bs..attr_start * bs + tree.len()].copy_from_slice(&tree);
        forks.push((
            352,
            fork(
                (attr_blocks * bs) as u64,
                0,
                attr_start as u32,
                attr_blocks as u32,
            ),
        ));
    }
    for (at, f) in forks {
        vh[at..at + 80].copy_from_slice(&f.encode());
    }
    if let Some(j) = &b.journal {
        let at = jib_block * bs;
        image[at..at + 4].copy_from_slice(&1u32.to_be_bytes());
        image[at + 36..at + 44].copy_from_slice(&(((jib_block + 1) * bs) as u64).to_be_bytes());
        image[at + 44..at + 52].copy_from_slice(&j.size.to_be_bytes());
        TestJournal {
            little_endian: j.little_endian,
            jhdr_size: j.jhdr_size as i32,
            blhdr_size: j.blhdr_size as i32,
            start: i64::from(j.jhdr_size),
            ..TestJournal::new(j.size)
        }
        .write(&mut image, (jib_block + 1) * bs);
    }
    image[1024..1536].copy_from_slice(&vh);
    image[len - 1024..len - 512].copy_from_slice(&vh);
    image
}
