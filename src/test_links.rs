// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A writable volume with hard links, for the writer's tests and its fuzz
//! target: the writer makes ordinary files, and their records are then turned
//! into the private folder, a target and three names of it.

use std::cmp::Ordering;
use std::ops::ControlFlow;
use std::sync::Arc;

use atlas_fs_core::error::{Error, Result};
use atlas_fs_core::fs::{FileSystemWrite, NewTimes, NodeId, Timestamp};
use atlas_fs_core::io::block::{MemSource, MemTarget};

use crate::btree_write::{TreeWriter, write_dirty_nodes};
use crate::catalog::ThreadKind;
use crate::extents::{ForkType, Geometry, fork_map};
use crate::links::FILE_PRIVATE_FOLDER;
use crate::test_blank::{Blank, blank};
use crate::unicode::decompose;
use crate::volume_header::VolumeHeader;
use crate::write::{WriteOptions, catalog_comparator, catalog_key, encode_thread, mount_writable};

/// The catalog's comparator.
pub type Comparator = Box<dyn Fn(&[u8], &[u8]) -> Result<Ordering> + Send + Sync>;

/// A volume where `a`, `d/b` and `c` are the names of `iNode7`, which holds
/// `shared data`, and the IDs a test needs.
pub struct Linked {
    /// The image.
    pub image: Vec<u8>,
    /// The private folder of link targets.
    pub private: u32,
    /// The folder `d`.
    pub d: u32,
    /// The IDs of the link records `a`, `d/b` and `c`.
    pub links: [u32; 3],
}

/// The growth hook of an edit that must fit: it refuses.
fn no_growth(_: u64) -> Result<u64> {
    Err(Error::unsupported("the catalog would have to grow"))
}

/// A catalog name as UTF-16 code units.
pub fn units(name: &str) -> Vec<u16> {
    let mut out = Vec::new();
    decompose(name, &mut out);
    out
}

/// Runs `edit` on the catalog of `image` and writes what it changed. The
/// catalog must have room: nothing grows it.
pub fn edit_catalog(image: &mut Vec<u8>, edit: impl FnOnce(&mut TreeWriter<Comparator>)) {
    let ro = crate::mount(Arc::new(MemSource::new(image.clone()))).expect("mount");
    let mut tree = TreeWriter::open(&ro.catalog.tree, catalog_comparator(ro.catalog.compare()))
        .expect("catalog");
    edit(&mut tree);
    let header =
        VolumeHeader::parse(image[1024..].first_chunk::<512>().expect("header")).expect("header");
    let geometry = Geometry {
        block_size: header.block_size,
        total_blocks: header.total_blocks,
    };
    let map = fork_map(geometry, 4, ForkType::Data, &header.catalog_file, None).expect("map");
    let target = MemTarget::new(std::mem::take(image));
    write_dirty_nodes(&target, &map, &tree.dirty_nodes()).expect("write");
    *image = target.snapshot();
}

/// Overwrites big-endian words of the record `name` in folder `parent`.
pub fn patch(image: &mut Vec<u8>, parent: u32, name: &[u16], fields: &[(usize, u32)]) {
    edit_catalog(image, |tree| {
        let key = catalog_key(parent, name);
        let mut data = tree.get(&key).expect("get").expect("a record");
        for &(at, value) in fields {
            data[at..at + 4].copy_from_slice(&value.to_be_bytes());
        }
        tree.replace(&key, &key, &data, &mut no_growth)
            .expect("replace");
    });
}

/// Makes the volume of `spec` and links in it, chained as a Mac does when
/// `chained` and plain as Linux does when not.
pub fn linked(spec: &Blank, chained: bool) -> Linked {
    let target = Arc::new(MemTarget::new(blank(spec)));
    let options = WriteOptions {
        utc_offset_secs: 0,
        repair: None,
        now: Arc::new(|| Timestamp::from_unix(1_700_000_000, 0)),
    };
    let fs = mount_writable(target.clone(), options).expect("mount_writable");
    let root = NodeId(2);
    let times = NewTimes::default();
    let folder = |name: &str| fs.create_dir(root, name, &times).expect("folder");
    let file = |parent: NodeId, name: &str, data: &[u8]| {
        fs.create_file(
            parent,
            name,
            &mut &data[..],
            data.len() as u64,
            &times,
            &mut |_| ControlFlow::Continue(()),
        )
        .expect("file")
    };
    let private = folder("private");
    let d = folder("d");
    file(private, "iNode7", b"shared data");
    let a = file(root, "a", b"");
    let b = file(d, "b", b"");
    let c = file(root, "c", b"");
    fs.close().expect("close");
    let mut image = target.snapshot();
    let (private, d) = (private.0 as u32, d.0 as u32);
    let links = [a.0 as u32, b.0 as u32, c.0 as u32];

    // The folder takes the private folder's name.
    edit_catalog(&mut image, |tree| {
        let old = catalog_key(2, &units("private"));
        let data = tree.get(&old).expect("get").expect("the folder");
        tree.delete(&old).expect("delete");
        tree.insert(&catalog_key(2, &FILE_PRIVATE_FOLDER), &data, &mut no_growth)
            .expect("insert");
        let thread = catalog_key(private, &[]);
        let new = encode_thread(ThreadKind::Folder, 2, &FILE_PRIVATE_FOLDER);
        tree.replace(&thread, &thread, &new, &mut no_growth)
            .expect("thread");
    });
    // `special`: the reference in a link, the count of names in the target.
    // The type and creator (bytes 48 and 52) make a link.
    for (parent, name) in [(2, "a"), (d, "b"), (2, "c")] {
        let fields = [
            (44, 7),
            (48, crate::links::FILE_LINK_TYPE),
            (52, crate::links::FILE_LINK_CREATOR),
        ];
        patch(&mut image, parent, &units(name), &fields);
    }
    let inode = units("iNode7");
    patch(&mut image, private, &inode, &[(44, 3)]);
    if chained {
        let [a, b, c] = links;
        // The record type, then the flags: thread and link chain.
        const HEAD: u32 = 0x0002_0022;
        patch(&mut image, private, &inode, &[(0, HEAD), (4, a)]);
        for (parent, name, previous, next) in [(2, "a", 0, b), (d, "b", a, c), (2, "c", b, 0)] {
            let fields = [(0, HEAD), (32, previous), (36, next)];
            patch(&mut image, parent, &units(name), &fields);
        }
    }
    Linked {
        image,
        private,
        d,
        links,
    }
}
