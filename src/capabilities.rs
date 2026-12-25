// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//! What this crate can do, as data. The README table is generated from it;
//! `tests/capabilities.rs` fails when the two drift apart.

use atlas_fs_core::capability::{
    Capabilities, Cell, Feature as F, Kind, Level as L, NameRule, NameUnit,
};

const HFSPLUS_READ: &[Cell] = &[
    Cell::new(F::Browse, L::GeneratedImages).proof("release:HFS+ (HFSX, journaled)"),
    Cell::new(F::ReadData, L::GeneratedImages).proof("release:HFS+ (HFSX, journaled)"),
    Cell::new(F::Journal, L::GeneratedImages)
        .proof("release:HFS+ (HFSX, journaled)")
        .note("dirty journal replayed in memory, never written on a read"),
    Cell::new(F::Compression, L::Implemented).note("decmpfs: zlib, LZVN, LZFSE"),
    Cell::new(F::Xattrs, L::GeneratedImages).proof("doc:tools/y5/hfs-native.sh"),
    Cell::new(F::ResourceForks, L::Implemented),
    Cell::new(F::HardLinks, L::GeneratedImages)
        .proof("doc:tools/y5/hfs-native.sh")
        .note("to files and folders; files compared with the Linux driver"),
    Cell::new(F::SymLinks, L::GeneratedImages).proof("doc:tools/y5/hfs-native.sh"),
    Cell::new(F::CaseFolding, L::Implemented).note("HFSX is case-sensitive; HFS+ folds"),
    Cell::new(F::Acls, L::Partial)
        .note("the ACL is an extended attribute, readable raw and not interpreted"),
    Cell::new(F::Encryption, L::NotApplicable)
        .note("FileVault 2 is Core Storage (atlas-corestorage)"),
];

const HFSPLUS_WRITE: &[Cell] = &[
    Cell::new(F::Create, L::GeneratedImages).proof("release:HFS+ (HFSX, journaled)"),
    Cell::new(F::Rename, L::GeneratedImages).proof("release:HFS+ (HFSX, journaled)"),
    Cell::new(F::Remove, L::GeneratedImages).proof("release:HFS+ (HFSX, journaled)"),
    Cell::new(F::Overwrite, L::GeneratedImages).proof("release:HFS+ (HFSX, journaled)"),
    Cell::new(F::Journal, L::GeneratedImages)
        .proof("release:HFS+ (HFSX, journaled)")
        .note("764 cut images on journaled volumes: old or new state; a journal never initialised (mkfs -J) gets its header with the first write"),
    Cell::new(F::Check, L::GeneratedImages)
        .proof("release:HFS+ (HFSX, journaled)")
        .note("fsck.hfsplus -fn, also on volumes mkfs and the Linux driver made, which that driver then reads and writes (tools/y5/hfs-native.sh); Linux fsck does not replay a journal"),
    Cell::new(F::CrashSafety, L::GeneratedImages).proof("release:HFS+ (HFSX, journaled)"),
    Cell::new(F::VerifyAfterWrite, L::Implemented).proof("test:a_copy_that_reads_back_wrong_stops_and_names_the_file").note("every file copied in is read back after the commit and compared with the source (done by Disk Atlas, not by this crate); a difference stops the job and names the file; on by default except NTFS on Windows"),
    Cell::new(F::RepairInWrite, L::GeneratedImages)
        .proof("test:lost_blocks_and_a_stale_count_are_put_right_by_the_first_write")
        .note("blocks nothing holds are freed, blocks of files marked free are marked used and the free count corrected, as fsck.hfsplus -fp does, with a repair journal that keeps the old bytes first; nothing is freed when anything else is wrong, and a volume whose used blocks are marked free and cannot be repaired is then refused; judged by fsck.hfsplus on volumes mkfs.hfsplus made and the Linux driver filled"),
];

/// What this crate reads and writes, per feature, and how each is known.
pub const CAPABILITIES: &[Capabilities] = &[Capabilities::new(
    "hfsplus",
    "HFS+ and HFSX",
    Kind::Filesystem,
    HFSPLUS_READ,
    HFSPLUS_WRITE,
)
.crate_name("atlas-hfsplus")
.limits(&[
    "A volume inside an HFS wrapper, and a volume that needs First Aid, are read and not written.",
    "A file's hard links are renamed and removed one name at a time; none is made, and a linked file's data is not replaced.",
    "Folder hard links (Time Machine backups) are read and not changed.",
])
.name_rule(
    NameRule::new(255, NameUnit::Utf16, "UTF-16, decomposed form on disk")
        .forbidden("colon is stored as a slash"),
)];
