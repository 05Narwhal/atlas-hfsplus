// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! One name of a file with hard links renamed and removed, without the chain
//! (as Linux writes links) and with it (as a Mac does). A volume whose
//! records are damaged is refused and left as it was.
//! `fsck.hfsplus` judges both kinds in `tools/y5/hfs-native.sh`.

use super::*;
use crate::catalog::ThreadKind;
use crate::links::{FILE_PRIVATE_FOLDER, FILE_TARGET_PREFIX};
use crate::write::encode_thread;

type Comparator =
    Box<dyn Fn(&[u8], &[u8]) -> atlas_fs_core::error::Result<std::cmp::Ordering> + Send + Sync>;

/// Runs `edit` on the catalog of `image` and writes what it changed.
fn edit_catalog(image: &mut Vec<u8>, edit: impl FnOnce(&mut TreeWriter<Comparator>)) {
    let ro = crate::mount(Arc::new(MemSource::new(image.clone()))).unwrap();
    let mut w =
        TreeWriter::open(&ro.catalog.tree, catalog_comparator(ro.catalog.compare())).unwrap();
    edit(&mut w);
    let h = header_of(image);
    let geometry = Geometry {
        block_size: h.block_size,
        total_blocks: h.total_blocks,
    };
    let map = fork_map(geometry, 4, ForkType::Data, &h.catalog_file, None).unwrap();
    let target = MemTarget::new(std::mem::take(image));
    write_dirty_nodes(&target, &map, &w.dirty_nodes()).unwrap();
    *image = target.snapshot();
}

fn units(name: &str) -> Vec<u16> {
    let mut out = Vec::new();
    decompose(name, &mut out);
    out
}

fn field(data: &[u8], at: usize) -> u32 {
    get32(data, at)
}

/// The record bytes of `name` in `parent`.
fn record(image: &[u8], parent: u32, name: &[u16]) -> Vec<u8> {
    let mut found = Vec::new();
    edit_catalog(&mut image.to_vec(), |w| {
        found = w
            .get(&catalog_key(parent, name))
            .unwrap()
            .expect("a record");
    });
    found
}

fn patch(image: &mut Vec<u8>, parent: u32, name: &[u16], fields: &[(usize, u32)]) {
    edit_catalog(image, |w| {
        let key = catalog_key(parent, name);
        let mut data = w.get(&key).unwrap().expect("a record");
        for &(at, value) in fields {
            put32(&mut data, at, value);
        }
        w.replace(&key, &key, &data, &mut no_growth).unwrap();
    });
}

struct Linked {
    image: Vec<u8>,
    private: u32,
    d: u32,
    /// The IDs of the link records `a`, `d/b` and `c`.
    links: [u32; 3],
}

/// `a`, `d/b` and `c` as names of `iNode7`, chained in that order when
/// `chained`.
fn linked(chained: bool) -> Linked {
    let (target, fs) = mount(blank(&Blank::default()));
    let private = dir(&fs, ROOT, "private").0 as u32;
    let d = dir(&fs, ROOT, "d");
    let node = file(&fs, NodeId(private.into()), "iNode7", b"shared data");
    let a = file(&fs, ROOT, "a", b"");
    let b = file(&fs, d, "b", b"");
    let c = file(&fs, ROOT, "c", b"");
    fs.close().unwrap();
    let mut image = target.snapshot();
    let d = d.0 as u32;
    let links = [a.0 as u32, b.0 as u32, c.0 as u32];
    let _ = node;

    edit_catalog(&mut image, |w| {
        let old = catalog_key(2, &units("private"));
        let data = w.get(&old).unwrap().expect("the folder");
        w.delete(&old).unwrap();
        w.insert(&catalog_key(2, &FILE_PRIVATE_FOLDER), &data, &mut no_growth)
            .unwrap();
        let thread = catalog_key(private, &[]);
        let new = encode_thread(ThreadKind::Folder, 2, &FILE_PRIVATE_FOLDER);
        w.replace(&thread, &thread, &new, &mut no_growth).unwrap();
    });
    for (parent, name) in [(2, "a"), (d, "b"), (2, "c")] {
        edit_file(&mut image, parent, name, |f| {
            f.file_type = crate::links::FILE_LINK_TYPE;
            f.creator = crate::links::FILE_LINK_CREATOR;
            f.finder_info[..4].copy_from_slice(&f.file_type.to_be_bytes());
            f.finder_info[4..8].copy_from_slice(&f.creator.to_be_bytes());
            f.bsd.special = 7;
        });
    }
    edit_file(&mut image, private, "iNode7", |f| f.bsd.special = 3);
    if chained {
        let [a, b, c] = links;
        let inode = units("iNode7");
        // Flags 0x22 (thread, link chain) share the first word with the type.
        const HEAD: u32 = 0x0002_0022;
        patch(&mut image, private, &inode, &[(0, HEAD), (4, a)]);
        for (parent, name, previous, next) in [(2, "a", 0, b), (d, "b", a, c), (2, "c", b, 0)] {
            patch(
                &mut image,
                parent,
                &units(name),
                &[(0, HEAD), (32, previous), (36, next)],
            );
        }
    }
    assert_clean(&image);
    assert_eq!(FILE_TARGET_PREFIX, b"iNode");
    Linked {
        image,
        private,
        d,
        links,
    }
}

fn reason(r: atlas_fs_core::error::Result<()>) -> String {
    match r {
        Err(Error::ReadOnly { reason }) => reason.into_owned(),
        other => panic!("expected ReadOnly, got {other:?}"),
    }
}

#[test]
fn a_linked_file_is_renamed_and_removed_one_name_at_a_time() {
    for chained in [false, true] {
        let volume = linked(chained);
        let (private, d, [a, _, c]) = (volume.private, volume.d, volume.links);
        let (target, fs) = mount(volume.image);
        let dir_d = NodeId(d.into());
        let node = fs.lookup(ROOT, "a").unwrap().unwrap();
        assert_eq!(fs.lookup(ROOT, "c").unwrap(), Some(node));
        assert_eq!(fs.lookup(dir_d, "b").unwrap(), Some(node));
        let support = fs.write_support(node);
        assert!(support.rename.is_yes() && support.remove.is_yes() && support.links.is_yes());
        assert!(!support.overwrite.is_yes());
        assert!(fs.write_support(ROOT).links.is_yes());
        // By node, nobody knows which name is meant.
        assert!(reason(fs.remove(node)).contains("several names"));
        assert!(reason(fs.rename(node, ROOT, "x")).contains("several names"));

        fs.rename_name(ROOT, "c", dir_d, "c2").unwrap();
        fs.rename_name(dir_d, "c2", dir_d, "c2").unwrap();
        assert_eq!(fs.lookup(dir_d, "c2").unwrap(), Some(node));
        assert_eq!(fs.lookup(ROOT, "c").unwrap(), None);

        // The middle of the chain, then its head, then the last name.
        let count = |image: &[u8]| field(&record(image, private, &units("iNode7")), 44);
        let before = header_of(&target.snapshot()).file_count;
        fs.remove_name(dir_d, "b").unwrap();
        fs.close().unwrap();
        let image = target.snapshot();
        assert_clean(&image);
        assert_eq!(count(&image), 2, "chained {chained}");
        if chained {
            assert_eq!(field(&record(&image, 2, &units("a")), 36), c);
            assert_eq!(field(&record(&image, d, &units("c2")), 32), a);
        }
        fs.remove_name(ROOT, "a").unwrap();
        fs.close().unwrap();
        let image = target.snapshot();
        assert_eq!(count(&image), 1);
        if chained {
            assert_eq!(field(&record(&image, private, &units("iNode7")), 4), c);
            assert_eq!(field(&record(&image, d, &units("c2")), 32), 0);
        }
        assert_eq!(read_all(&fs, node), b"shared data");
        fs.remove_name(dir_d, "c2").unwrap();
        fs.close().unwrap();
        let image = target.snapshot();
        assert_clean(&image);
        // Three link records and the file they named.
        assert_eq!(header_of(&image).file_count, before - 4);
        assert_eq!(fs.lookup(dir_d, "c2").unwrap(), None);
        assert!(list(&fs, NodeId(private.into())).is_empty());
    }
}

#[test]
fn damaged_hard_links_are_refused_and_nothing_is_written() {
    let refused = |image: Vec<u8>, parent: u32, name: &str| {
        let (target, fs) = mount(image.clone());
        let said = reason(fs.remove_name(NodeId(parent.into()), name));
        fs.close().unwrap();
        assert_eq!(target.snapshot(), image, "{said}");
        said
    };
    // A count that says one name where there are three would drop the data.
    let mut volume = linked(false);
    edit_file(&mut volume.image, volume.private, "iNode7", |f| {
        f.bsd.special = 1;
    });
    assert!(refused(volume.image, 2, "a").contains("count of names"));
    // A link that forgot the one before it.
    let mut volume = linked(true);
    patch(&mut volume.image, volume.d, &units("b"), &[(32, 0)]);
    assert!(refused(volume.image, volume.d, "b").contains("damaged"));
    // A locked file keeps its names.
    let mut volume = linked(false);
    edit_file(&mut volume.image, volume.private, "iNode7", |f| {
        f.flags |= 0x0001;
    });
    assert!(refused(volume.image, 2, "a").contains("locked"));
    // A Time Machine folder link stays.
    let mut volume = linked(false);
    edit_file(&mut volume.image, 2, "a", |f| {
        f.finder_info[..4].copy_from_slice(b"fdrp");
        f.finder_info[4..8].copy_from_slice(b"MACS");
    });
    assert!(refused(volume.image, 2, "a").contains("Time Machine"));
}
