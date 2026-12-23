// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Our writer on a volume another system made: the Linux driver filled it (Disk Atlas's
//! `tools/y5/hfs-populate.sh`, on `mkfs.hfsplus` volumes: plain, HFSX and journaled), and
//! `fsck.hfsplus` and the kernel judge the result afterwards (`tools/y5/hfs-native.sh`).
//! The journaled volume comes as `mkfs.hfsplus -J` leaves it, its journal never initialised.

use std::path::PathBuf;
use std::sync::Arc;

use atlas_fs_core::error::Error;
use atlas_fs_core::fs::Allowed;
use atlas_fs_core::fs::{FileSystem, FileSystemWrite, NewTimes, NodeId};
use atlas_fs_core::io::block::MemSource;

use crate::write_tests::{ROOT, assert_clean, bytes_of, dir, file, list, mount, proceed, read_all};

fn child(fs: &dyn FileSystem, parent: NodeId, name: &str) -> NodeId {
    fs.lookup(parent, name)
        .unwrap()
        .unwrap_or_else(|| panic!("{name} is missing"))
}

fn at(fs: &dyn FileSystem, path: &[&str]) -> NodeId {
    path.iter()
        .fold(ROOT, |parent, name| child(fs, parent, name))
}

fn overwrite(fs: &dyn FileSystemWrite, node: NodeId, data: &[u8]) {
    fs.overwrite(
        node,
        &mut &data[..],
        data.len() as u64,
        &NewTimes::default(),
        &mut proceed(),
    )
    .unwrap();
}

#[test]
#[ignore = "needs ATLAS_HFSPLUS_NATIVE=<in.img> and ATLAS_HFSPLUS_NATIVE_OUT=<out.img>"]
fn writes_on_a_volume_linux_made() {
    let (Some(input), Some(output)) = (
        std::env::var_os("ATLAS_HFSPLUS_NATIVE").map(PathBuf::from),
        std::env::var_os("ATLAS_HFSPLUS_NATIVE_OUT").map(PathBuf::from),
    ) else {
        panic!("set ATLAS_HFSPLUS_NATIVE and ATLAS_HFSPLUS_NATIVE_OUT");
    };
    let (target, fs) = mount(std::fs::read(&input).unwrap());
    let native = at(&fs, &["Native"]);
    // What must be in the finished volume, by path under `Native`.
    let mut expected: Vec<(Vec<String>, Vec<u8>)> = Vec::new();
    let mut want = |path: &[&str], data: &[u8]| {
        expected.push((
            path.iter().map(|s| (*s).to_owned()).collect(),
            data.to_vec(),
        ));
    };

    // Removals and renames spread through the kernel's big folder.
    let many = child(&fs, native, "many");
    for (i, (name, (node, ..))) in list(&fs, many).into_iter().enumerate() {
        if i % 3 == 0 {
            fs.remove(node).unwrap();
        } else if i % 5 == 0 {
            fs.rename(node, many, &format!("renamed {name}")).unwrap();
        }
    }

    // New folders and enough files to split the kernel's catalog nodes.
    let ours = dir(&fs, native, "ours");
    fs.batch(&mut |w| {
        for i in 0..900usize {
            let data = bytes_of(i * 97 % 9000, i as u8);
            w.create_file(
                ours,
                &format!("new {i:04}.bin"),
                &mut &data[..],
                data.len() as u64,
                &NewTimes::default(),
                &mut proceed(),
            )?;
        }
        Ok(())
    })
    .unwrap();
    for i in [0usize, 1, 450, 899] {
        want(
            &["ours", &format!("new {i:04}.bin")],
            &bytes_of(i * 97 % 9000, i as u8),
        );
    }
    let big = bytes_of(3_000_000, 9);
    file(&fs, ours, "big.bin", &big);
    want(&["ours", "big.bin"], &big);
    // No character above U+FFFF: the Linux driver cannot look such a name up (it shows
    // "??"), so it could not judge it. The write tests cover those names.
    for name in ["Ünïcode ours é", "한국어 파일", "a b  c"] {
        file(&fs, ours, name, name.as_bytes());
        want(&["ours", name], name.as_bytes());
    }

    // Overwrites of the kernel's files, the fragmented ones with overflow extents among them.
    let edit = child(&fs, native, "edit");
    let grown = bytes_of(300_000, 1);
    overwrite(&fs, child(&fs, edit, "shrink.bin"), b"small now");
    want(&["edit", "shrink.bin"], b"small now");
    overwrite(&fs, child(&fs, edit, "empty"), &grown);
    want(&["edit", "empty"], &grown);
    let frag = child(&fs, native, "frag");
    overwrite(&fs, child(&fs, frag, "a.bin"), b"a was long");
    want(&["frag", "a.bin"], b"a was long");
    let longer = bytes_of(900_000, 2);
    overwrite(&fs, child(&fs, frag, "b.bin"), &longer);
    want(&["frag", "b.bin"], &longer);

    // Moves of the kernel's folders and files, and removals.
    let deep = at(&fs, &["Native", "deep"]);
    fs.rename(child(&fs, deep, "a"), ours, "a moved").unwrap();
    want(
        &[
            "ours",
            "a moved",
            "b",
            "c",
            "d",
            "e",
            "f",
            "g",
            "h",
            "bottom.txt",
        ],
        b"deep\n",
    );
    fs.remove(deep).unwrap();
    let names = child(&fs, native, "names");
    // Linux's hfsplus cannot encode a character above U+FFFF: it stored "????".
    let emoji = child(&fs, names, "emoji ???? name");
    fs.rename(emoji, names, "émoji renamed").unwrap();
    want(&["names", "émoji renamed"], "emoji 😀 name\n".as_bytes());
    fs.remove(child(&fs, names, "symlink")).unwrap();
    fs.remove(child(&fs, names, "café")).unwrap();
    // The populate script removed the odd ones; the even ones go now.
    for i in (2..=200).step_by(2) {
        fs.remove(child(&fs, frag, &format!("h{i:03}"))).unwrap();
    }

    // Hard links are changed one name at a time. `keep.txt` has three names: one moves, two
    // go (in a Mac's chain: the middle and an end). `grow.bin` loses both, and so its data.
    let linked = child(&fs, edit, "keep.txt");
    let kept = read_all(&fs, linked);
    assert!(matches!(fs.remove(linked), Err(Error::ReadOnly { .. })));
    assert_eq!(fs.write_support(linked).links, Allowed::Yes);
    fs.rename_name(edit, "keep-link.txt", ours, "keep moved.txt")
        .unwrap();
    want(&["ours", "keep moved.txt"], &kept);
    fs.remove_name(names, "keep-third.txt").unwrap();
    fs.remove_name(edit, "keep.txt").unwrap();
    fs.remove_name(edit, "grow.bin").unwrap();
    fs.remove_name(names, "grow-link.bin").unwrap();
    for (parent, name) in [
        (edit, "keep.txt"),
        (edit, "grow.bin"),
        (names, "grow-link.bin"),
    ] {
        assert_eq!(fs.lookup(parent, name).unwrap(), None, "{name}");
    }

    // The attribute the kernel put on a file stays through an overwrite.
    let shrunk = at(&fs, &["Native", "edit", "shrink.bin"]);
    let attribute = fs.read_xattr(shrunk, "user.big", 4096).unwrap();
    assert_eq!(attribute, Some(vec![b'x'; 2000]), "user.big");

    fs.close().unwrap();
    let image = target.snapshot();
    assert_clean(&image);
    std::fs::write(&output, &image).unwrap();

    let ro = crate::mount(Arc::new(MemSource::new(image))).unwrap();
    for (path, data) in &expected {
        let mut full = vec!["Native"];
        full.extend(path.iter().map(String::as_str));
        let node = at(&ro, &full);
        assert_eq!(&read_all(&ro, node), data, "{full:?}");
    }
}
