// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! One name of a file with hard links renamed and removed, without the chain
//! (as Linux writes links) and with it (as a Mac does). A volume whose
//! records are damaged is refused and left as it was.
//! `fsck.hfsplus` judges both kinds in `tools/y5/hfs-native.sh`.

use super::*;
use crate::test_links::{self, Linked, edit_catalog, patch, units};
use crate::write::catalog_key;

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

fn linked(chained: bool) -> Linked {
    let volume = test_links::linked(&Blank::default(), chained);
    assert_clean(&volume.image);
    volume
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
        assert_eq!(fs.link_count(node).unwrap(), Some(3), "chained {chained}");
        assert_eq!(fs.link_count(dir_d).unwrap(), Some(1));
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
        assert_eq!(fs.link_count(node).unwrap(), Some(2));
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
