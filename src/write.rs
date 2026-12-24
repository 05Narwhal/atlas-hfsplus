// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The HFS+ and HFSX volume mounted for writing: [`mount_writable`] and
//! [`HfsPlusWrite`].
//!
//! [`HfsPlusWrite`] owns a reader ([`HfsPlus`], re-mounted after every
//! committed operation, behind an `RwLock` so a listing never sees half an
//! operation) and the writer state (the allocation file through an
//! [`Allocator`], writers over the extents overflow and catalog trees, the
//! volume header), behind one `Mutex` that serialises operations. It is the HFS+
//! twin of `atlas_hfs::write`.
//!
//! # Mounting
//!
//! [`mount_writable`] first does the normal read mount, then refuses with
//! [`Error::ReadOnly`] (and a reason a person can read) when the volume is
//! locked, not cleanly unmounted (a journaled volume whose journal is empty
//! and current counts as clean), marked inconsistent, short of catalog ids,
//! embedded in an HFS wrapper, longer than its target, marks free a block a
//! special file or the volume's own areas use, or has a B-tree this writer
//! will not edit. A journaled volume is refused when its journal needs
//! replaying, is on another device, is in the old
//! header format, or is damaged. A journal that macOS would ignore (the
//! volume was last mounted by a non-journaling implementation) and that is not
//! empty is reset by the first operation, before `'HFSJ'` is written.
//!
//! # Commit order
//!
//! An operation builds every change in memory, then commits in one step: data
//! blocks (already written to free blocks) -> flush -> when blocks were taken,
//! the bitmap pieces with the taken blocks set and the blocks freed by the
//! operation still set -> flush -> extents tree nodes, then catalog nodes (new
//! nodes before the nodes that point at them) -> flush -> when blocks were
//! freed, the final bitmap pieces -> flush -> volume header -> flush. A crash at
//! any point leaves leaked blocks at worst, never a freed block a record still
//! points at. The first operation after a mount (or after
//! [`close`](FileSystemWrite::close)) clears the "unmounted cleanly" bit (8),
//! sets `lastMountedVersion` to `'ATLS'` (`'HFSJ'` on a journaled volume) and
//! writes the header before anything else. `close` flushes, sets bit 8 and
//! writes the volume header and its alternate copy. The alternate copy is also written whenever the extents of
//! the catalog or extents file change (tree growth). The attributes tree's
//! nodes go with the catalog's.
//!
//! # Journaled volumes
//!
//! On a journaled volume a commit is: file data to new blocks -> flush -> one
//! journal transaction holding the final bitmap pieces, every dirty node of
//! every tree and the volume header ([`crate::journal_write`]) -> the
//! alternate volume header when pending. A crash leaves the volume as it was or
//! as the transaction made it (our reader and macOS replay it); the journal is
//! empty again when the commit returns, and stays so after `close`. A
//! transaction the journal cannot hold is `NoSpace { "journal too small" }`
//! before any write. A journal with `JIB_NEED_INIT` set (formatted, never
//! mounted by a Mac) gets its empty header with the first operation, and the
//! flag is cleared after it.
//!
//! # Rename, remove, overwrite
//!
//! `rename` renames and moves in one call. `remove` frees both forks, every
//! extents overflow record of the file and every attributes-tree record of its
//! id (their blocks too); a folder must be empty. `overwrite` writes the new
//! data fork to fresh blocks, swaps it into the file record and frees the old
//! runs last. All three refuse (with [`Error::ReadOnly`] and a reason, before
//! anything is written) the root, anything in a private folder, hard links and
//! locked files; `overwrite` also refuses compressed files, and a folder moved
//! into itself or a descendant is refused.

#[path = "write_links.rs"]
mod write_links;
#[path = "write_repair.rs"]
mod write_repair;

use std::borrow::Cow;
use std::cmp::Ordering;
use std::io::Read;
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard};

use atlas_fs_core::error::{CorruptKind, Corruption, Error, Location, Result};
use atlas_fs_core::fs::{
    AllocationMap, Allowed, DirStream, Extent, FileSystem, FileSystemWrite, HealthFlag, Metadata,
    NewTimes, NodeId, NodeKind, Owner, ScanEntry, ScanSummary, Stream, Timestamp, VolumeHealth,
    VolumeIdentity, VolumeInfo, VolumeUuid, WriteSupport, XattrInfo,
};
use atlas_fs_core::io::block::{BlockSource, BlockTarget, WritableSlice};
use atlas_fs_core::repair::RepairJournal;

use crate::alloc::{Allocator, Checkpoint, Run};
use crate::btree_write::{TreeCheckpoint, TreeWriter, write_dirty_nodes, write_fork_bytes};
use crate::catalog::{
    BsdInfo, CatalogKey, CatalogRecord, Dates, FileRecord, FolderRecord, MAX_NAME_UNITS, Parsed,
    ROOT_FOLDER_ID, Thread, ThreadKind, parse_raw,
};
use crate::compression::is_compressed;
use crate::extents::{
    ExtentDescriptor, ForkData, ForkMap, ForkSource, ForkType, Geometry, fork_map,
};
use crate::fork_write::{
    EXTENTS_PER_RECORD, ForkRuns, NewFork, attribute_records_of, compare_extent_keys,
    overflow_record, read_fork_runs, remove_overflow_keys, runs_of, write_new_fork,
};
use crate::journal_write::{JournalWriter, Recorder};
use crate::links::{DIR_PRIVATE_FOLDER, FILE_PRIVATE_FOLDER, link_of};
use crate::unicode::{NameCompare, compose, decompose};
use crate::volume_header::{
    JOURNALED_MOUNT_VERSION, Located, VOLUME_HEADER_LEN, VOLUME_HEADER_OFFSET, VolumeHeader, locate,
};
use crate::{CATALOG_FILE_ID, EXTENTS_FILE_ID, HfsPlus, cnid, mount, mount_judged};
use atlas_fs_core::capability::Capabilities;
use atlas_fs_core::fs::JournalState;

/// `kHFSVolumeHardwareLockBit`.
pub const ATTR_HARDWARE_LOCK: u32 = 1 << 7;
/// `kHFSVolumeUnmountedBit`: the volume was unmounted cleanly.
pub const ATTR_CLEAN: u32 = 1 << 8;
/// `kHFSBootVolumeInconsistentBit`.
pub const ATTR_INCONSISTENT: u32 = 1 << 11;
/// `kHFSCatalogNodeIDsReusedBit`.
pub const ATTR_IDS_REUSED: u32 = 1 << 12;
/// `kHFSVolumeJournaledBit`.
pub const ATTR_JOURNALED: u32 = 1 << 13;
/// `kHFSVolumeSoftwareLockBit`.
pub const ATTR_SOFTWARE_LOCK: u32 = 1 << 15;

/// `lastMountedVersion` this writer leaves: `'ATLS'`. No implementation
/// treats it as journaling.
pub const LAST_MOUNTED_ATLAS: u32 = 0x4154_4C53;
/// `lastMountedVersion` this writer leaves on a journaled volume: `'HFSJ'`,
/// so a transaction a crash interrupted is replayed by whoever mounts next.
pub const LAST_MOUNTED_JOURNALED: u32 = JOURNALED_MOUNT_VERSION;

/// Catalog record `flags` bit 4 (`kHFSHasFolderCountMask`): the folder keeps
/// the number of its child folders in `folderCount`.
pub const FLAG_HAS_FOLDER_COUNT: u16 = 0x0010;
/// Catalog record `flags` bit 1 (`kHFSThreadExistsMask`): set on every file.
pub const FLAG_THREAD_EXISTS: u16 = 0x0002;
/// Catalog record `flags` bit 0 (`kHFSFileLockedMask`).
pub const FLAG_LOCKED: u16 = 0x0001;

/// BSD mode of a new file: a regular file, rw-r--r--.
pub const MODE_FILE: u16 = 0o100_644;
/// BSD mode of a new folder: rwxr-xr-x.
pub const MODE_DIR: u16 = 0o040_755;
/// The folder type bits of a BSD mode.
const MODE_DIR_TYPE: u16 = 0o040_000;
/// Owner and group of new items: 99, which macOS maps to the current user.
const UNKNOWN_ID: u32 = 99;

/// The catalog ids a volume must keep free at its top end.
const ID_MARGIN: u32 = 1 << 20;
/// First id of a user item.
const FIRST_USER_ID: u32 = 16;

/// Seconds from 1904-01-01 to 1970-01-01.
const HFS_EPOCH_TO_UNIX: i64 = 2_082_844_800;

/// Most runs a growth of the catalog or extents file may use.
const GROWTH_RUNS: usize = 4;
/// Bytes zeroed per write when a tree file grows.
const ZERO_PIECE: usize = 64 * 1024;

/// Header offsets (TN1150 "Volume Header").
mod at {
    pub(super) const ATTRIBUTES: usize = 4;
    pub(super) const LAST_MOUNTED: usize = 8;
    pub(super) const MODIFY_DATE: usize = 20;
    pub(super) const FILE_COUNT: usize = 32;
    pub(super) const FOLDER_COUNT: usize = 36;
    pub(super) const FREE_BLOCKS: usize = 48;
    pub(super) const NEXT_ALLOCATION: usize = 52;
    pub(super) const NEXT_CATALOG_ID: usize = 64;
    pub(super) const WRITE_COUNT: usize = 68;
    pub(super) const ENCODINGS: usize = 72;
    pub(super) const EXTENTS_FORK: usize = 192;
    pub(super) const CATALOG_FORK: usize = 272;
}

/// The comparator type of both tree writers.
pub type Cmp = Box<dyn Fn(&[u8], &[u8]) -> Result<Ordering> + Send + Sync>;

/// What a writable mount needs from its surroundings.
#[derive(Clone)]
pub struct WriteOptions {
    /// Seconds to add to UTC to get the volume's local time. HFS+ stores GMT,
    /// so this is not used; it is here so one set of options serves classic HFS
    /// and HFS+.
    pub utc_offset_secs: i32,
    /// The clock. Tests inject a fixed one.
    pub now: Arc<dyn Fn() -> Timestamp + Send + Sync>,
    /// Keeps the old bytes of a repair, and allows one: with a journal the mount checks the
    /// whole volume, and the first write puts the space map right (see [`atlas_fs_core::repair`]).
    pub repair: Option<Arc<dyn RepairJournal>>,
}

impl WriteOptions {
    /// UTC offset `utc_offset_secs` (unused by HFS+), the system clock.
    pub fn new(utc_offset_secs: i32) -> Self {
        Self {
            utc_offset_secs,
            now: Arc::new(|| Timestamp::from_system_time(std::time::SystemTime::now())),
            repair: None,
        }
    }

    /// The same options with a journal for repairs, which allows them.
    pub fn with_repair(mut self, journal: Arc<dyn RepairJournal>) -> Self {
        self.repair = Some(journal);
        self
    }
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self::new(0)
    }
}

impl std::fmt::Debug for WriteOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WriteOptions")
            .field("utc_offset_secs", &self.utc_offset_secs)
            .finish_non_exhaustive()
    }
}

/// Why a writer refuses everything after a commit failed part-way.
const FAILED_REASON: &str = "a write to this volume failed; open it again (run First Aid on a Mac)";
/// Why a locked file cannot be changed.
const LOCKED_REASON: &str = "the file is locked";
/// Why a hard link cannot be changed.
const LINK_REASON: &str = "this file has several names (hard links): rename or remove one by its name; its data is not replaced";
/// Why a compressed file cannot be changed.
const COMPRESSED_REASON: &str = "the file is compressed (decmpfs): its content is not changed";
/// Why nothing is created inside a private folder.
const PRIVATE_REASON: &str = "this is one of the volume's private folders (hard link storage)";
/// Why the root folder cannot be renamed, moved or removed.
const ROOT_REASON: &str = "the root folder of a volume cannot be renamed, moved or deleted";
/// Most folders a walk up the folder threads passes (a guard against loops).
const MAX_ANCESTORS: u32 = 65_536;
/// BSD `UF_COMPRESSED` in the owner flags.
const UF_COMPRESSED: u8 = 0x20;
/// BSD `UF_IMMUTABLE` and `SF_IMMUTABLE` (`uchg` and `schg`): the same bit in
/// the owner flags and in the admin flags.
const FLAG_IMMUTABLE_BSD: u8 = 0x02;
/// BSD `UF_APPEND` and `SF_APPEND` (`uappnd` and `sappnd`).
const FLAG_APPEND_BSD: u8 = 0x04;
/// Why an immutable item cannot be changed.
const IMMUTABLE_REASON: &str = "the item is marked immutable (uchg or schg): clear the flag first";
/// Why an append-only item cannot be renamed or removed.
const APPEND_REASON: &str =
    "the item is marked append-only (uappnd or sappnd): clear the flag first";
/// Why nothing is added to an immutable folder.
const IMMUTABLE_FOLDER_REASON: &str =
    "the folder is marked immutable (uchg or schg): nothing is added to or taken out of it";
/// Why nothing is taken out of an append-only folder.
const APPEND_FOLDER_REASON: &str =
    "the folder is marked append-only (uappnd or sappnd): nothing is taken out of it";
/// Why the volume's own files cannot be changed.
const SYSTEM_REASON: &str = "this is one of the volume's own files (the journal)";
/// The names in the root folder that belong to the volume.
const SYSTEM_NAMES: [&str; 3] = [
    ".HFS+ Private Directory Data\r",
    ".journal",
    ".journal_info_block",
];

/// The reason an item with these BSD flags cannot be renamed, removed or
/// have its data replaced, if any.
fn item_flags_reason(bsd: &BsdInfo) -> Option<&'static str> {
    let both = bsd.admin_flags | bsd.owner_flags;
    if both & FLAG_IMMUTABLE_BSD != 0 {
        Some(IMMUTABLE_REASON)
    } else if both & FLAG_APPEND_BSD != 0 {
        Some(APPEND_REASON)
    } else {
        None
    }
}

/// The reason nothing is added to a folder with these BSD flags, if any.
fn folder_adds_reason(bsd: &BsdInfo) -> Option<&'static str> {
    ((bsd.admin_flags | bsd.owner_flags) & FLAG_IMMUTABLE_BSD != 0)
        .then_some(IMMUTABLE_FOLDER_REASON)
}

/// The reason nothing is taken out of a folder with these BSD flags, if any.
fn folder_removes_reason(bsd: &BsdInfo) -> Option<&'static str> {
    let both = bsd.admin_flags | bsd.owner_flags;
    if both & FLAG_IMMUTABLE_BSD != 0 {
        Some(IMMUTABLE_FOLDER_REASON)
    } else if both & FLAG_APPEND_BSD != 0 {
        Some(APPEND_FOLDER_REASON)
    } else {
        None
    }
}

/// True when `units` (a stored name in the root folder) is one of the
/// volume's own names, compared as the volume compares names.
fn is_system_name(units: &[u16]) -> bool {
    SYSTEM_NAMES.iter().any(|system| {
        let mut s = Vec::new();
        decompose(system, &mut s);
        NameCompare::CaseFolding.compare(units, &s) == Ordering::Equal
    })
}

const WRAPPED: &str = "the volume is embedded in an HFS wrapper: writing to it is not supported";
const HARDWARE_LOCKED: &str = "the volume is locked by hardware";
const SOFTWARE_LOCKED: &str = "the volume is locked by software";
const NOT_UNMOUNTED: &str = "not cleanly unmounted: run First Aid";
const IDS_REUSED: &str =
    "the volume reuses catalog node ids (bit 12): writing to it is not supported";
const IDS_USED_UP: &str =
    "the volume has almost used every catalog node id: writing to it is not supported";

fn refuse(reason: impl Into<Cow<'static, str>>) -> Error {
    Error::ReadOnly {
        reason: reason.into(),
    }
}

fn corrupt_kind(kind: CorruptKind) -> Error {
    Error::Corrupt(Corruption::new(
        "catalog B-tree",
        Location::Unspecified,
        kind,
    ))
}

fn invalid_name(reason: &'static str) -> Error {
    Error::InvalidName {
        reason: Cow::Borrowed(reason),
    }
}

fn full(needed: u64, what: &'static str) -> Error {
    Error::NoSpace {
        needed,
        free: 0,
        what,
    }
}

// ---------------------------------------------------------------------
// Comparators and keys.
// ---------------------------------------------------------------------

/// The catalog's key order for a volume with name order `compare`: parent id,
/// then the name by `compare`. Bytes after the name are ignored.
pub fn catalog_comparator(compare: NameCompare) -> Cmp {
    fn parse(key: &[u8]) -> Result<CatalogKey<'_>> {
        CatalogKey::parse(key)
            .ok_or_else(|| corrupt_kind(CorruptKind::Other("catalog key does not parse")))
    }
    Box::new(move |a, b| {
        let (a, b) = (parse(a)?, parse(b)?);
        Ok(a.parent_id
            .cmp(&b.parent_id)
            .then_with(|| compare.compare_stored_pair(a.name_be, b.name_be)))
    })
}

/// The extents overflow tree's key order.
pub fn extents_comparator() -> Cmp {
    Box::new(compare_extent_keys)
}

/// The catalog key bytes (after the length field) of `parent` and `units`.
pub(crate) fn catalog_key(parent: u32, units: &[u16]) -> Vec<u8> {
    let mut key = Vec::with_capacity(units.len().saturating_mul(2).saturating_add(6));
    key.extend_from_slice(&parent.to_be_bytes());
    key.extend_from_slice(&u16::try_from(units.len()).unwrap_or(u16::MAX).to_be_bytes());
    for unit in units {
        key.extend_from_slice(&unit.to_be_bytes());
    }
    key
}

/// The attributes tree's key order (`hfs_attrkeycompare`): file id, name as
/// binary code units, start block. Bytes after the name are ignored.
pub fn attributes_comparator() -> Cmp {
    fn parse(key: &[u8]) -> Result<crate::attributes::AttrKey<'_>> {
        crate::attributes::parse_key(key).map_err(|kind| {
            Error::Corrupt(Corruption::new(
                "attributes B-tree",
                Location::Unspecified,
                kind,
            ))
        })
    }
    Box::new(|a, b| {
        let (a, b) = (parse(a)?, parse(b)?);
        // Big-endian code units compare like their bytes.
        Ok(a.file_id
            .cmp(&b.file_id)
            .then_with(|| a.name_be.cmp(b.name_be))
            .then_with(|| a.start_block.cmp(&b.start_block)))
    })
}

/// An attributes-tree key (the bytes after the length field).
fn attribute_key(file_id: u32, name: &[u16], start_block: u32) -> Vec<u8> {
    let mut key = vec![0u8, 0];
    key.extend_from_slice(&file_id.to_be_bytes());
    key.extend_from_slice(&start_block.to_be_bytes());
    key.extend_from_slice(&u16::try_from(name.len()).unwrap_or(u16::MAX).to_be_bytes());
    for unit in name {
        key.extend_from_slice(&unit.to_be_bytes());
    }
    key
}

/// Whether `units` name one of the two private folders.
fn is_private_name(units: &[u16]) -> bool {
    units == FILE_PRIVATE_FOLDER.as_slice() || units == DIR_PRIVATE_FOLDER.as_slice()
}

/// True when the folder `start`, or an ancestor of it, is a private folder
/// (a child of the root): `thread(id)` gives a folder's thread. Bounded by
/// [`MAX_ANCESTORS`]; a longer walk is a loop in a damaged catalog.
fn walk_private(start: u32, mut thread: impl FnMut(u32) -> Result<Option<Thread>>) -> Result<bool> {
    let mut cur = start;
    for _ in 0..MAX_ANCESTORS {
        if cur <= ROOT_FOLDER_ID {
            return Ok(false);
        }
        let Some(t) = thread(cur)? else {
            return Ok(false);
        };
        if t.parent_id == ROOT_FOLDER_ID && is_private_name(&t.name) {
            return Ok(true);
        }
        cur = t.parent_id;
    }
    Err(corrupt_kind(CorruptKind::LimitExceeded {
        what: "folder depth",
        limit: u64::from(MAX_ANCESTORS),
    }))
}

/// A file found through its thread.
#[derive(Clone)]
struct FileItem {
    id: u32,
    key_parent: u32,
    key_units: Vec<u16>,
    rec: FileRecord,
}

/// A folder or a file.
enum Item {
    Folder(Folder),
    File(FileItem),
}

impl Item {
    fn node(&self) -> NodeId {
        NodeId(u64::from(match self {
            Item::Folder(f) => f.id,
            Item::File(f) => f.id,
        }))
    }

    /// The parent id and name of its own record.
    fn key(&self) -> (u32, &[u16]) {
        match self {
            Item::Folder(f) => (f.key_parent, &f.key_units),
            Item::File(f) => (f.key_parent, &f.key_units),
        }
    }
}
// ---------------------------------------------------------------------
// Record encoders.
// ---------------------------------------------------------------------

fn put(buf: &mut [u8], at: usize, bytes: &[u8]) {
    if let Some(end) = at.checked_add(bytes.len())
        && let Some(slot) = buf.get_mut(at..end)
    {
        slot.copy_from_slice(bytes);
    }
}

fn put_common(buf: &mut [u8], id: u32, dates: &Dates, bsd: &BsdInfo, finder_info: &[u8; 32]) {
    put(buf, 8, &id.to_be_bytes());
    put(buf, 12, &dates.created.to_be_bytes());
    put(buf, 16, &dates.content_modified.to_be_bytes());
    put(buf, 20, &dates.attributes_modified.to_be_bytes());
    put(buf, 24, &dates.accessed.to_be_bytes());
    put(buf, 28, &dates.backed_up.to_be_bytes());
    put(buf, 32, &bsd.owner_id.to_be_bytes());
    put(buf, 36, &bsd.group_id.to_be_bytes());
    put(buf, 40, &[bsd.admin_flags, bsd.owner_flags]);
    put(buf, 42, &bsd.file_mode.to_be_bytes());
    put(buf, 44, &bsd.special.to_be_bytes());
    put(buf, 48, finder_info);
}

/// The 88 bytes of an `HFSPlusCatalogFolder`.
pub(crate) fn encode_folder(f: &FolderRecord) -> Vec<u8> {
    let mut d = vec![0u8; 88];
    put(&mut d, 0, &1u16.to_be_bytes());
    put(&mut d, 2, &f.flags.to_be_bytes());
    put(&mut d, 4, &f.valence.to_be_bytes());
    put_common(&mut d, f.folder_id, &f.dates, &f.bsd, &f.finder_info);
    put(&mut d, 80, &f.text_encoding.to_be_bytes());
    put(&mut d, 84, &f.folder_count.to_be_bytes());
    d
}

/// The 248 bytes of an `HFSPlusCatalogFile`.
pub(crate) fn encode_file(f: &FileRecord) -> Vec<u8> {
    let mut d = vec![0u8; 248];
    put(&mut d, 0, &2u16.to_be_bytes());
    put(&mut d, 2, &f.flags.to_be_bytes());
    put_common(&mut d, f.file_id, &f.dates, &f.bsd, &f.finder_info);
    put(&mut d, 80, &f.text_encoding.to_be_bytes());
    put(&mut d, 88, &f.data_fork.encode());
    put(&mut d, 168, &f.resource_fork.encode());
    d
}

/// An `HFSPlusCatalogThread`.
pub(crate) fn encode_thread(kind: ThreadKind, parent: u32, units: &[u16]) -> Vec<u8> {
    let mut d = Vec::with_capacity(units.len().saturating_mul(2).saturating_add(10));
    let ty: u16 = match kind {
        ThreadKind::Folder => 3,
        ThreadKind::File => 4,
    };
    d.extend_from_slice(&ty.to_be_bytes());
    d.extend_from_slice(&[0, 0]);
    d.extend_from_slice(&parent.to_be_bytes());
    d.extend_from_slice(&u16::try_from(units.len()).unwrap_or(u16::MAX).to_be_bytes());
    for unit in units {
        d.extend_from_slice(&unit.to_be_bytes());
    }
    d
}

// ---------------------------------------------------------------------
// Special files and the header.
// ---------------------------------------------------------------------

/// A special file: where its blocks are and how long its content is.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Special {
    id: u32,
    /// Every run, in fork order (the first eight are in the volume header,
    /// the rest in records of the extents tree).
    runs: Vec<Run>,
    /// `logicalSize`.
    size: u64,
    /// `clumpSize`.
    clump: u32,
}

impl Special {
    fn blocks(&self) -> u32 {
        self.runs
            .iter()
            .fold(0u32, |sum, r| sum.saturating_add(r.count))
    }

    fn map(&self, geometry: Geometry) -> Result<ForkMap> {
        let runs = self
            .runs
            .iter()
            .map(|r| ExtentDescriptor {
                start_block: r.start,
                block_count: r.count,
            })
            .collect();
        ForkMap::from_runs(self.id, self.size, runs, geometry)
    }

    fn fork_data(&self) -> ForkData {
        ForkData {
            logical_size: self.size,
            clump_size: self.clump,
            total_blocks: self.blocks(),
            extents: crate::fork_write::record_of(&self.runs),
        }
    }
}

/// The volume header and the two special files it describes: what a
/// tree-growth hook changes.
#[derive(Clone)]
struct Meta {
    /// The fields the writer changes, as the header has them now.
    vh: VolumeHeader,
    /// The header's 512 bytes as read; every field the writer does not own
    /// is written back as it was.
    raw: [u8; VOLUME_HEADER_LEN],
    xt: Special,
    ct: Special,
    /// The extents of a special file changed: write the alternate volume
    /// header with the next commit.
    alt_pending: bool,
    geometry: Geometry,
    /// The whole volume, addressed by allocation block.
    area: WritableSlice,
}

impl Meta {
    /// The header as it is written: `raw` with the owned fields replaced.
    fn header_bytes(&self) -> [u8; VOLUME_HEADER_LEN] {
        let mut b = self.raw;
        let v = &self.vh;
        put(&mut b, at::ATTRIBUTES, &v.attributes.to_be_bytes());
        put(
            &mut b,
            at::LAST_MOUNTED,
            &v.last_mounted_version.to_be_bytes(),
        );
        put(&mut b, at::MODIFY_DATE, &v.modify_date.to_be_bytes());
        put(&mut b, at::FILE_COUNT, &v.file_count.to_be_bytes());
        put(&mut b, at::FOLDER_COUNT, &v.folder_count.to_be_bytes());
        put(&mut b, at::FREE_BLOCKS, &v.free_blocks.to_be_bytes());
        put(
            &mut b,
            at::NEXT_ALLOCATION,
            &v.next_allocation.to_be_bytes(),
        );
        put(
            &mut b,
            at::NEXT_CATALOG_ID,
            &v.next_catalog_id.to_be_bytes(),
        );
        put(&mut b, at::WRITE_COUNT, &v.write_count.to_be_bytes());
        put(&mut b, at::ENCODINGS, &v.encodings_bitmap.to_be_bytes());
        put(&mut b, at::EXTENTS_FORK, &self.xt.fork_data().encode());
        put(&mut b, at::CATALOG_FORK, &self.ct.fork_data().encode());
        b
    }
}

/// Everything an operation can undo.
struct Snapshot {
    alloc: Checkpoint,
    extents: TreeCheckpoint,
    catalog: TreeCheckpoint,
    attrs: Option<TreeCheckpoint>,
    meta: Meta,
}

/// A folder found through its thread.
#[derive(Clone)]
struct Folder {
    id: u32,
    /// The key of its own record: parent id and name.
    key_parent: u32,
    key_units: Vec<u16>,
    rec: FolderRecord,
}

// ---------------------------------------------------------------------
// Runs and growth.
// ---------------------------------------------------------------------

/// `new` appended to `old`, a run that continues the one before it merged
/// into it.
fn merge_runs(old: &[Run], new: &[Run]) -> Vec<Run> {
    let mut out: Vec<Run> = old.to_vec();
    for run in new {
        if let Some(last) = out.last_mut()
            && last.start.checked_add(last.count) == Some(run.start)
            && let Some(count) = last.count.checked_add(run.count)
        {
            last.count = count;
            continue;
        }
        out.push(*run);
    }
    out
}

fn gcd(a: u64, b: u64) -> u64 {
    let (mut a, mut b) = (a, b);
    // Euclid: b shrinks every turn.
    while b != 0 {
        let t = a.checked_rem(b).unwrap_or(0);
        a = b;
        b = t;
    }
    a
}

fn round_up(n: u64, unit: u64) -> u64 {
    if unit == 0 {
        return n;
    }
    n.div_ceil(unit).saturating_mul(unit)
}

/// Zeroes the blocks of `runs` (the new tail of a tree file: unused nodes
/// read as zeros).
fn zero_runs(meta: &Meta, runs: &[Run]) -> Result<()> {
    let bs = u64::from(meta.geometry.block_size);
    let zeros = vec![0u8; ZERO_PIECE];
    for run in runs {
        let mut at = u64::from(run.start).saturating_mul(bs);
        let mut left = u64::from(run.count).saturating_mul(bs);
        // Bounded: every turn writes at least one byte of the run.
        while left > 0 {
            let n = usize::try_from(left).unwrap_or(usize::MAX).min(ZERO_PIECE);
            let piece = zeros.get(..n).unwrap_or(&zeros);
            meta.area.write_at(at, piece)?;
            let n64 = u64::try_from(piece.len()).unwrap_or(u64::MAX).max(1);
            at = at.saturating_add(n64);
            left = left.saturating_sub(n64);
        }
    }
    Ok(())
}

/// Takes the blocks for a tree file to grow by at least `node` bytes, in
/// whole units of `lcm(block size, node size)` so the file stays a multiple of
/// both. Asks for the clump size first (at most 1/32 of the volume) and falls
/// back to the smallest growth.
fn take_growth(alloc: &mut Allocator, meta: &Meta, node: u64, clump: u32) -> Result<Vec<Run>> {
    let bs = u64::from(meta.geometry.block_size);
    let unit = node
        .checked_div(gcd(bs, node).max(1))
        .and_then(|n| n.checked_mul(bs))
        .filter(|&u| u > 0)
        .ok_or_else(|| full(node, "catalog full"))?;
    let area = u64::from(meta.geometry.total_blocks).saturating_mul(bs);
    let wanted = u64::from(clump)
        .min(area.checked_div(32).unwrap_or(0))
        .max(node);
    let smallest = round_up(node, unit);
    let preferred = round_up(wanted, unit);
    let blocks = |bytes: u64| u32::try_from(bytes.checked_div(bs).unwrap_or(0)).unwrap_or(u32::MAX);
    if preferred > smallest {
        match alloc.allocate(blocks(preferred), GROWTH_RUNS) {
            Ok(runs) => return Ok(runs),
            Err(Error::NoSpace { .. }) => {}
            Err(e) => return Err(e),
        }
    }
    alloc.allocate(blocks(smallest), GROWTH_RUNS)
}

/// The new length of a special file after its runs became `merged`: all the
/// mapped bytes, down to whole nodes.
fn grown_len(meta: &Meta, merged: &[Run], node: u64) -> Result<u64> {
    let blocks: u64 = merged.iter().map(|r| u64::from(r.count)).sum();
    let physical = blocks.saturating_mul(u64::from(meta.geometry.block_size));
    physical
        .checked_div(node)
        .and_then(|n| n.checked_mul(node))
        .ok_or_else(|| full(node, "catalog full"))
}

/// Growth hook of the extents overflow tree. The extents file keeps its
/// extents in the volume header and never in the tree it holds, so it can
/// have eight at most.
fn grow_extents_file(alloc: &mut Allocator, meta: &mut Meta, node: u64) -> Result<u64> {
    let cp = alloc.checkpoint();
    let result = (|| {
        let new = take_growth(alloc, meta, node, meta.xt.clump)?;
        let merged = merge_runs(&meta.xt.runs, &new);
        if merged.len() > EXTENTS_PER_RECORD {
            return Err(full(node, "catalog full"));
        }
        let len = grown_len(meta, &merged, node)?;
        if len <= meta.xt.size {
            return Err(full(node, "catalog full"));
        }
        zero_runs(meta, &new)?;
        meta.xt.runs = merged;
        meta.xt.size = len;
        meta.alt_pending = true;
        Ok(len)
    })();
    if result.is_err() {
        alloc.rollback(cp);
    }
    result
}

/// Keeps the extents overflow records of file `file_id` in step with its new
/// runs: runs past the eighth are eight to a record, keyed by the
/// fork-relative block they start at. Growth only appends or extends the last
/// run, so records are inserted or replaced, never removed.
fn sync_overflow(
    extents: &mut TreeWriter<Cmp>,
    alloc: &mut Allocator,
    meta: &mut Meta,
    file_id: u32,
    old: &[Run],
    new: &[Run],
) -> Result<()> {
    let old_chunks: Vec<&[Run]> = old.chunks(EXTENTS_PER_RECORD).collect();
    let mut mapped: u32 = 0;
    for (i, chunk) in new.chunks(EXTENTS_PER_RECORD).enumerate() {
        if i > 0 && old_chunks.get(i).copied() != Some(chunk) {
            let (key, data) = overflow_record(file_id, ForkType::Data, mapped, chunk);
            let mut hook = |min: u64| grow_extents_file(alloc, meta, min);
            if i < old_chunks.len() {
                extents.replace(&key, &key, &data, &mut hook)?;
            } else {
                extents.insert(&key, &data, &mut hook)?;
            }
        }
        for run in chunk {
            mapped = mapped.saturating_add(run.count);
        }
    }
    Ok(())
}

/// Growth hook of the catalog tree: more blocks for the catalog file, its
/// first eight extents in the volume header and the rest in the extents tree.
fn grow_catalog_file(
    alloc: &mut Allocator,
    meta: &mut Meta,
    extents: &mut TreeWriter<Cmp>,
    node: u64,
) -> Result<u64> {
    let cp_alloc = alloc.checkpoint();
    let cp_tree = extents.checkpoint();
    let result = (|| {
        let new = take_growth(alloc, meta, node, meta.ct.clump)?;
        let old = meta.ct.runs.clone();
        let merged = merge_runs(&old, &new);
        let len = grown_len(meta, &merged, node)?;
        if len <= meta.ct.size {
            return Err(full(node, "catalog full"));
        }
        zero_runs(meta, &new)?;
        sync_overflow(extents, alloc, meta, CATALOG_FILE_ID, &old, &merged)?;
        meta.ct.runs = merged;
        meta.ct.size = len;
        meta.alt_pending = true;
        Ok(len)
    })();
    if result.is_err() {
        alloc.rollback(cp_alloc);
        extents.rollback(cp_tree);
    }
    result
}

// ---------------------------------------------------------------------
// The writer state.
// ---------------------------------------------------------------------

/// The writer state, behind the mount's mutex.
struct Volume {
    target: Arc<dyn BlockTarget>,
    meta: Meta,
    alloc: Allocator,
    /// The allocation file, for writing the bitmap pieces.
    alloc_map: ForkMap,
    extents: TreeWriter<Cmp>,
    catalog: TreeWriter<Cmp>,
    /// The attributes tree, and where its file is, when the volume has one.
    attrs: Option<TreeWriter<Cmp>>,
    attr_map: Option<ForkMap>,
    hfsx: bool,
    opts: WriteOptions,
    /// Where the alternate volume header is.
    alt_offset: u64,
    /// The header on disk has bit 8 clear: operations have run since mount or
    /// `close`.
    dirty: bool,
    /// A commit failed part-way: the disk may hold some of its writes while
    /// the in-memory state was put back, so the two no longer agree. Every
    /// later operation is refused and `close` leaves the volume marked dirty
    /// (bit 8 clear), so First Aid runs on it.
    failed: bool,
    /// The journal of a journaled volume: every commit goes through it.
    journal: Option<JournalWriter>,
    /// The running commit has written to the target (or tried to): a failure
    /// from here on leaves `failed` set. A commit that fails before that (a
    /// transaction the journal cannot hold) leaves the disk as it was.
    touched: bool,
    /// Creations of a batch that are in the trees and on the disk's data
    /// blocks but not committed yet (see [`FileSystemWrite::batch`]).
    pending: usize,
    /// The state before the first pending creation: where a pending commit
    /// that wrote nothing puts the writers back to.
    pending_snap: Option<Snapshot>,
    /// Link records per hard link number, counted when first needed.
    link_census: Option<std::collections::HashMap<u32, u32>>,
    /// What the mount found to put right, until the first write has seen to it.
    repair: Option<write_repair::Repair>,
}

/// Creations a batch holds before it commits.
const BATCH_OPS: usize = 256;
/// A file at least this long first commits what is pending, so the folder
/// listing does not wait on a long copy.
const BATCH_BIG_FILE: u64 = 32 * 1024 * 1024;

impl Volume {
    fn snapshot(&self) -> Snapshot {
        Snapshot {
            alloc: self.alloc.checkpoint(),
            extents: self.extents.checkpoint(),
            catalog: self.catalog.checkpoint(),
            attrs: self.attrs.as_ref().map(TreeWriter::checkpoint),
            meta: self.meta.clone(),
        }
    }

    fn restore(&mut self, snap: Snapshot) {
        // Counted from records the rollback may take back.
        self.link_census = None;
        self.alloc.rollback(snap.alloc);
        self.extents.rollback(snap.extents);
        self.catalog.rollback(snap.catalog);
        if let (Some(attrs), Some(cp)) = (self.attrs.as_mut(), snap.attrs) {
            attrs.rollback(cp);
        }
        let regrown = snap.meta.xt != self.meta.xt || snap.meta.ct != self.meta.ct;
        self.meta = snap.meta;
        self.sync_state_bits();
        if regrown {
            // The tree files are as they were before the growth.
            let _ = self.resync_sources();
        }
    }

    /// Makes the header's bit 8 and `lastMountedVersion` follow `dirty`.
    fn sync_state_bits(&mut self) {
        if self.dirty {
            self.meta.vh.attributes &= !ATTR_CLEAN;
            self.meta.vh.last_mounted_version = if self.journal.is_some() {
                LAST_MOUNTED_JOURNALED
            } else {
                LAST_MOUNTED_ATLAS
            };
        } else {
            self.meta.vh.attributes |= ATTR_CLEAN;
        }
    }

    /// Points both tree writers at the files as the special files' runs
    /// describe them now.
    fn resync_sources(&mut self) -> Result<()> {
        let area: Arc<dyn BlockSource> = Arc::new(self.meta.area.clone());
        let xt = self.meta.xt.map(self.meta.geometry)?;
        self.extents
            .set_source(Arc::new(ForkSource::new(Arc::clone(&area), Arc::new(xt))));
        let ct = self.meta.ct.map(self.meta.geometry)?;
        self.catalog
            .set_source(Arc::new(ForkSource::new(area, Arc::new(ct))));
        Ok(())
    }

    fn hfs_seconds(&self, time: Timestamp) -> u32 {
        let secs = time.unix_seconds().saturating_add(HFS_EPOCH_TO_UNIX);
        u32::try_from(secs.clamp(1, i64::from(u32::MAX))).unwrap_or(u32::MAX)
    }

    fn now(&self) -> u32 {
        self.hfs_seconds((self.opts.now)())
    }

    fn write_header_at(&self, offset: u64) -> Result<()> {
        self.target.write_at(offset, &self.meta.header_bytes())
    }

    /// Clears bit 8, sets `lastMountedVersion` and writes the header, before
    /// anything else of an operation reaches the disk.
    fn ensure_dirty(&mut self) -> Result<()> {
        if self.dirty {
            return Ok(());
        }
        self.dirty = true;
        self.sync_state_bits();
        let result = (|| {
            // A stale journal (macOS would ignore it) is emptied first, or
            // once `'HFSJ'` is written it would be replayed over our changes.
            if let Some(journal) = self.journal.as_mut()
                && journal.needs_reset()
            {
                journal.reset(&*self.target)?;
            }
            self.write_header_at(VOLUME_HEADER_OFFSET)?;
            self.target.flush()
        })();
        if result.is_err() {
            self.dirty = false;
            self.sync_state_bits();
        }
        result
    }

    /// Writes the pending bitmap pieces through the allocation file.
    fn write_bitmap(&self, pieces: &[(u64, &[u8])]) -> Result<()> {
        for &(offset, bytes) in pieces {
            write_fork_bytes(&self.meta.area, &self.alloc_map, offset, bytes)?;
        }
        Ok(())
    }

    /// Writes the pending changes (see the module documentation) and marks
    /// every writer clean. The reader is swapped for a fresh mount while the
    /// lock is held, so no reader sees the disk half-written.
    fn commit(&mut self, reader: &RwLock<HfsPlus>, source: &Arc<dyn BlockSource>) -> Result<()> {
        let mut guard = reader.write().unwrap_or_else(PoisonError::into_inner);
        let regrown = if self.journal.is_some() {
            self.commit_journaled()?
        } else {
            self.touched = true;
            self.commit_direct()?
        };
        self.alloc.mark_clean();
        self.extents.mark_clean();
        self.catalog.mark_clean();
        if let Some(attrs) = self.attrs.as_mut() {
            attrs.mark_clean();
        }
        if regrown {
            // Best effort: the files are whole now.
            let _ = self.resync_sources();
        }
        // A fresh view of what is now on disk. A failure leaves the old one
        // (stale, not wrong about structure); the next commit tries again.
        if let Ok(fresh) = mount_judged(Arc::clone(source), false) {
            *guard = fresh;
        }
        Ok(())
    }

    /// The header fields every commit changes: the free count and allocation
    /// hint, `writeCount`, `modifyDate`, and bit 8.
    fn update_header_fields(&mut self) {
        let now = self.now();
        let vh = &mut self.meta.vh;
        vh.free_blocks = self.alloc.free_blocks();
        vh.next_allocation = self.alloc.hint();
        vh.write_count = vh.write_count.wrapping_add(1);
        vh.modify_date = now;
        self.sync_state_bits();
    }

    /// A commit on a volume without a journal, in the order of the module
    /// documentation. Returns whether the alternate header was written.
    fn commit_direct(&mut self) -> Result<bool> {
        // Data blocks first.
        self.target.flush()?;
        // The bitmap with the new blocks taken and the old ones still held:
        // a crash after this leaks blocks at worst. (With no frees it is the
        // final bitmap.)
        if self.alloc.allocated_since_clean() {
            let pieces = self.alloc.dirty_pieces_before_frees();
            let refs: Vec<(u64, &[u8])> = pieces.iter().map(|(o, b)| (*o, b.as_slice())).collect();
            self.write_bitmap(&refs)?;
            self.target.flush()?;
        }
        // The trees: extents first (a catalog record may need its records).
        let xt_map = self.meta.xt.map(self.meta.geometry)?;
        write_dirty_nodes(&self.meta.area, &xt_map, &self.extents.dirty_nodes())?;
        let ct_map = self.meta.ct.map(self.meta.geometry)?;
        write_dirty_nodes(&self.meta.area, &ct_map, &self.catalog.dirty_nodes())?;
        if let (Some(attrs), Some(map)) = (&self.attrs, &self.attr_map) {
            write_dirty_nodes(&self.meta.area, map, &attrs.dirty_nodes())?;
        }
        self.target.flush()?;
        // Only now are freed blocks let go: no record points at them any more.
        if self.alloc.freed_since_clean() {
            self.write_bitmap(&self.alloc.dirty_pieces())?;
            self.target.flush()?;
        }
        // The volume header.
        self.update_header_fields();
        self.write_header_at(VOLUME_HEADER_OFFSET)?;
        self.target.flush()?;
        self.write_alternate_if_pending()
    }

    /// Writes the alternate volume header when a special file's extents
    /// changed. Returns whether it did.
    fn write_alternate_if_pending(&mut self) -> Result<bool> {
        let regrown = self.meta.alt_pending;
        if regrown {
            self.write_header_at(self.alt_offset)?;
            self.target.flush()?;
            self.meta.alt_pending = false;
        }
        Ok(regrown)
    }

    /// A commit on a journaled volume (design 3.4 and 3.5): the file data is
    /// flushed, then every metadata write (the final bitmap pieces, the dirty
    /// nodes of every tree, the volume header) goes into one journal
    /// transaction, so a crash leaves all of it or none. The alternate volume
    /// header, which the journal does not cover, follows when pending. A
    /// transaction the journal cannot hold fails before anything is written.
    fn commit_journaled(&mut self) -> Result<bool> {
        let recorder = Arc::new(Recorder::new(Arc::clone(&self.target)));
        let record: &dyn BlockTarget = &*recorder;
        for (offset, bytes) in self.alloc.dirty_pieces() {
            write_fork_bytes(record, &self.alloc_map, offset, bytes)?;
        }
        let xt_map = self.meta.xt.map(self.meta.geometry)?;
        write_dirty_nodes(record, &xt_map, &self.extents.dirty_nodes())?;
        let ct_map = self.meta.ct.map(self.meta.geometry)?;
        write_dirty_nodes(record, &ct_map, &self.catalog.dirty_nodes())?;
        if let (Some(attrs), Some(map)) = (&self.attrs, &self.attr_map) {
            write_dirty_nodes(record, map, &attrs.dirty_nodes())?;
        }
        self.update_header_fields();
        record.write_at(VOLUME_HEADER_OFFSET, &self.meta.header_bytes())?;
        let writes = recorder.take();
        let Some(journal) = self.journal.as_mut() else {
            return Err(refuse("the volume has no journal to write through"));
        };
        let transaction = journal.plan(&*self.target, &writes)?;
        self.touched = true;
        // The file data first: the transaction may point at it.
        self.target.flush()?;
        journal.apply(&*self.target, &transaction)?;
        self.write_alternate_if_pending()
    }

    /// Runs `f`, then commits (everything pending too); any error puts the
    /// writer state back to before `f`.
    fn transact<T>(
        &mut self,
        reader: &RwLock<HfsPlus>,
        source: &Arc<dyn BlockSource>,
        f: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.transact_with(false, reader, source, f)
    }

    /// As [`Self::transact`]; with `defer` the commit waits (for the next
    /// call that does not defer, [`Self::flush_pending`], or the cap).
    fn transact_with<T>(
        &mut self,
        defer: bool,
        reader: &RwLock<HfsPlus>,
        source: &Arc<dyn BlockSource>,
        f: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        if self.failed {
            return Err(refuse(FAILED_REASON));
        }
        // What an operation fails over is its own: earlier creations are
        // committed (or put back) before it starts.
        if self.pending > 0 && (!defer || self.pending_full()) {
            self.flush_pending(reader, source)?;
        }
        if self.repair.is_some() {
            self.run_repair(reader, source)?;
        }
        let snap = self.snapshot();
        self.touched = false;
        let value = match f(self) {
            Ok(value) => value,
            Err(error) => {
                self.restore(snap);
                return Err(error);
            }
        };
        if defer {
            if self.pending == 0 {
                self.pending_snap = Some(snap);
            }
            self.pending = self.pending.saturating_add(1);
            return Ok(value);
        }
        match self.commit(reader, source) {
            Ok(()) => Ok(value),
            Err(error) => {
                // Only a commit that wrote something can disagree with the
                // state that is put back.
                if self.touched {
                    self.failed = true;
                }
                self.restore(snap);
                Err(error)
            }
        }
    }

    /// Whether the pending creations should be committed before another one:
    /// the count cap, and on a journaled volume a quarter of the journal.
    fn pending_full(&self) -> bool {
        if self.pending >= BATCH_OPS {
            return true;
        }
        let Some(journal) = &self.journal else {
            return false;
        };
        let bytes = self
            .alloc
            .dirty_len()
            .saturating_add(self.extents.dirty_len())
            .saturating_add(self.catalog.dirty_len())
            .saturating_add(self.attrs.as_ref().map_or(0, TreeWriter::dirty_len));
        bytes > journal.room() / 4
    }

    /// Commits the pending creations. A commit that wrote nothing (a
    /// transaction the journal cannot hold) puts them back, so the error is
    /// for all of them; one that wrote something fails the writer.
    fn flush_pending(
        &mut self,
        reader: &RwLock<HfsPlus>,
        source: &Arc<dyn BlockSource>,
    ) -> Result<()> {
        if self.pending == 0 {
            return Ok(());
        }
        if self.failed {
            return Err(refuse(FAILED_REASON));
        }
        self.touched = false;
        let result = self.commit(reader, source);
        if result.is_err() {
            if self.touched {
                self.failed = true;
            } else if let Some(snap) = self.pending_snap.take() {
                self.restore(snap);
            }
        }
        self.pending = 0;
        self.pending_snap = None;
        result
    }

    // ---- names and lookups ----

    /// The parsed record at `key`.
    fn get_parsed(&mut self, key: &[u8]) -> Result<Option<Parsed>> {
        let Some(data) = self.catalog.get(key)? else {
            return Ok(None);
        };
        parse_raw(&data).map(Some).map_err(corrupt_kind)
    }

    /// The thread record of id `id`.
    fn thread_of(&mut self, id: u32) -> Result<Option<Thread>> {
        match self.get_parsed(&catalog_key(id, &[]))? {
            Some(Parsed::Thread(t)) => Ok(Some(t)),
            Some(Parsed::Record(_)) => Err(corrupt_kind(CorruptKind::Other(
                "the record at (id, \"\") is not a thread",
            ))),
            None => Ok(None),
        }
    }

    /// The folder `node`, found through its thread.
    fn folder(&mut self, node: NodeId) -> Result<Folder> {
        let id = cnid(node)?;
        let thread = match self.thread_of(id)? {
            Some(t) if t.kind == ThreadKind::Folder => t,
            Some(_) => return Err(Error::NotADirectory { node: node.0 }),
            None => return Err(Error::NotFound { node: node.0 }),
        };
        match self.get_parsed(&catalog_key(thread.parent_id, &thread.name))? {
            Some(Parsed::Record(CatalogRecord::Folder(rec))) if rec.folder_id == id => Ok(Folder {
                id,
                key_parent: thread.parent_id,
                key_units: thread.name,
                rec,
            }),
            _ => Err(corrupt_kind(CorruptKind::Other(
                "folder thread names a record that is not the folder",
            ))),
        }
    }

    /// True when `folder` is one of the volume's private folders or lies in
    /// one, at any depth: nothing is created, renamed or removed there.
    fn in_private(&mut self, folder: &Folder) -> Result<bool> {
        if folder.id == ROOT_FOLDER_ID {
            return Ok(false);
        }
        self.in_private_tree(folder.id)
    }

    /// True when the folder `start`, or one of its ancestors, is a private
    /// folder (a child of the root). Walks the folder threads up; bounded by
    /// [`MAX_ANCESTORS`], so a loop in a damaged catalog is an error.
    fn in_private_tree(&mut self, start: u32) -> Result<bool> {
        walk_private(start, |id| self.thread_of(id))
    }

    /// Fails when folder `moving` is `target` or one of its ancestors, so
    /// moving it into `target` would put it inside itself. Walks the folder
    /// threads up from `target`, bounded like [`Self::in_private_tree`].
    fn check_not_inside(&mut self, moving: u32, target: u32) -> Result<()> {
        let mut cur = target;
        for _ in 0..MAX_ANCESTORS {
            if cur == moving {
                return Err(refuse(
                    "a folder cannot be moved into itself or one of its own subfolders",
                ));
            }
            if cur == ROOT_FOLDER_ID {
                return Ok(());
            }
            cur = match self.thread_of(cur)? {
                Some(t) if t.kind == ThreadKind::Folder => t.parent_id,
                _ => {
                    return Err(corrupt_kind(CorruptKind::Other(
                        "a folder has no folder thread",
                    )));
                }
            };
        }
        Err(corrupt_kind(CorruptKind::LimitExceeded {
            what: "folder depth",
            limit: u64::from(MAX_ANCESTORS),
        }))
    }

    /// The name as stored after the format's rules (design §4.1): the exact
    /// inverse of the reader's display decoding (the reader shows a stored
    /// name composed and otherwise as it is), decomposed.
    fn encode_name(&self, parent: u32, name: &str) -> Result<Vec<u16>> {
        if name.is_empty() {
            return Err(invalid_name("the name is empty"));
        }
        if name.chars().any(|c| c == '\0') {
            return Err(invalid_name("names cannot contain a NUL"));
        }
        if name.chars().any(|c| c == ':') {
            return Err(invalid_name(
                "names cannot contain ':' (it is the separator the volume's own tools use)",
            ));
        }
        if name == "." || name == ".." {
            return Err(invalid_name("'.' and '..' are not valid names"));
        }
        // Every char gives at least one unit, so this bounds the work.
        if name.chars().nth(MAX_NAME_UNITS).is_some() {
            return Err(invalid_name("names are limited to 255 characters"));
        }
        let mut units = Vec::with_capacity(name.len());
        decompose(name, &mut units);
        if units.len() > MAX_NAME_UNITS {
            return Err(invalid_name(
                "the name is longer than 255 UTF-16 units once decomposed",
            ));
        }
        // What the reader would show for the stored name must decompose back
        // to the stored name, or the name could not be found again.
        let mut shown = String::with_capacity(name.len());
        compose(&units, &mut shown);
        let mut again = Vec::with_capacity(units.len());
        decompose(&shown, &mut again);
        if again != units {
            return Err(invalid_name(
                "the name would not show back the same on this volume",
            ));
        }
        if parent == ROOT_FOLDER_ID && is_system_name(&units) {
            return Err(invalid_name(
                "this name is reserved for the volume's own use",
            ));
        }
        Ok(units)
    }

    /// Checks `name` for `folder` and that it is free there.
    fn checked_name(&mut self, folder: &Folder, name: &str) -> Result<Vec<u16>> {
        if self.in_private(folder)? {
            return Err(refuse(PRIVATE_REASON));
        }
        if let Some(reason) = folder_adds_reason(&folder.rec.bsd) {
            return Err(refuse(reason));
        }
        let units = self.encode_name(folder.id, name)?;
        if self.catalog.get(&catalog_key(folder.id, &units))?.is_some() {
            return Err(Error::AlreadyExists {
                name: name.to_owned(),
            });
        }
        Ok(units)
    }

    fn insert_record(
        &mut self,
        parent: u32,
        units: &[u16],
        data: &[u8],
        shown: &str,
    ) -> Result<()> {
        let key = catalog_key(parent, units);
        let result = self.catalog.insert(&key, data, &mut |min| {
            grow_catalog_file(&mut self.alloc, &mut self.meta, &mut self.extents, min)
        });
        match result {
            Err(Error::AlreadyExists { .. }) => Err(Error::AlreadyExists {
                name: shown.to_owned(),
            }),
            other => other,
        }
    }

    /// A new folder or file id from `nextCatalogID`, which moves on.
    fn new_id(&mut self) -> Result<u32> {
        let id = self.meta.vh.next_catalog_id;
        if id < FIRST_USER_ID {
            return Err(refuse(
                "the next catalog node id is below 16: run First Aid",
            ));
        }
        if id.checked_add(ID_MARGIN).is_none() {
            return Err(Error::unsupported(
                "the volume has almost used every catalog node id",
            ));
        }
        if self.thread_of(id)?.is_some() {
            return Err(refuse(
                "the next catalog node id is already in use: run First Aid",
            ));
        }
        self.meta.vh.next_catalog_id = id
            .checked_add(1)
            .ok_or_else(|| Error::unsupported("the volume has used every catalog node id"))?;
        Ok(id)
    }

    /// Valence +1 and modify dates = now on the parent folder, `folderCount`
    /// when it keeps one and a folder was added, and the volume's counters.
    fn add_child(&mut self, parent: &Folder, now: u32, is_dir: bool) -> Result<()> {
        let mut rec = parent.rec;
        rec.valence = rec
            .valence
            .checked_add(1)
            .ok_or_else(|| Error::unsupported("a folder holds at most 4,294,967,295 items"))?;
        rec.dates.content_modified = now;
        rec.dates.attributes_modified = now;
        if is_dir && rec.flags & FLAG_HAS_FOLDER_COUNT != 0 {
            rec.folder_count = rec
                .folder_count
                .checked_add(1)
                .ok_or_else(|| Error::unsupported("a folder holds too many folders"))?;
        }
        let key = catalog_key(parent.key_parent, &parent.key_units);
        let data = encode_folder(&rec);
        self.catalog.replace(&key, &key, &data, &mut |min| {
            grow_catalog_file(&mut self.alloc, &mut self.meta, &mut self.extents, min)
        })?;
        let vh = &mut self.meta.vh;
        let counter = if is_dir {
            &mut vh.folder_count
        } else {
            &mut vh.file_count
        };
        *counter = counter
            .checked_add(1)
            .ok_or_else(|| Error::unsupported("a volume holds at most 4,294,967,295 items"))?;
        vh.encodings_bitmap |= 1;
        Ok(())
    }

    fn times(&self, times: &NewTimes, now: u32) -> (u32, u32) {
        let created = times.created.map_or(now, |t| self.hfs_seconds(t));
        let modified = times.modified.map_or(now, |t| self.hfs_seconds(t));
        (created, modified)
    }

    fn new_bsd(mode: u16) -> BsdInfo {
        BsdInfo {
            owner_id: UNKNOWN_ID,
            group_id: UNKNOWN_ID,
            admin_flags: 0,
            owner_flags: 0,
            file_mode: mode,
            special: 0,
        }
    }

    // ---- operations ----

    fn do_create_dir(
        &mut self,
        parent: NodeId,
        name: &str,
        times: &NewTimes,
        owner: Option<Owner>,
    ) -> Result<NodeId> {
        let folder = self.folder(parent)?;
        let units = self.checked_name(&folder, name)?;
        self.ensure_dirty()?;
        let id = self.new_id()?;
        let now = self.now();
        let (created, modified) = self.times(times, now);
        // HFSX volumes keep a folder count in every folder (`fsck_hfs` wants
        // it); HFS+ folders follow their parent.
        let flags = if self.hfsx || folder.rec.flags & FLAG_HAS_FOLDER_COUNT != 0 {
            FLAG_HAS_FOLDER_COUNT
        } else {
            0
        };
        let record = FolderRecord {
            flags,
            valence: 0,
            folder_id: id,
            dates: Dates {
                created,
                content_modified: modified,
                attributes_modified: now,
                accessed: now,
                backed_up: 0,
            },
            bsd: match owner {
                Some(owner) => BsdInfo {
                    owner_id: owner.user,
                    group_id: owner.group,
                    file_mode: MODE_DIR_TYPE | (owner.mode & 0o7777),
                    ..Self::new_bsd(MODE_DIR)
                },
                None => Self::new_bsd(MODE_DIR),
            },
            finder_flags: 0,
            finder_info: [0; 32],
            text_encoding: 0,
            folder_count: 0,
        };
        let thread = encode_thread(ThreadKind::Folder, folder.id, &units);
        self.insert_record(id, &[], &thread, name)?;
        self.insert_record(folder.id, &units, &encode_folder(&record), name)?;
        self.add_child(&folder, now, true)?;
        Ok(NodeId(u64::from(id)))
    }

    /// The catalog records of a new file whose fork is `fork`.
    #[allow(clippy::too_many_arguments)]
    fn insert_file(
        &mut self,
        folder: &Folder,
        units: &[u16],
        id: u32,
        fork: &NewFork,
        times: &NewTimes,
        now: u32,
        shown: &str,
    ) -> Result<()> {
        let (created, modified) = self.times(times, now);
        let record = FileRecord {
            flags: FLAG_THREAD_EXISTS,
            file_id: id,
            dates: Dates {
                created,
                content_modified: modified,
                attributes_modified: now,
                accessed: now,
                backed_up: 0,
            },
            bsd: Self::new_bsd(MODE_FILE),
            file_type: 0,
            creator: 0,
            finder_flags: 0,
            finder_info: [0; 32],
            text_encoding: 0,
            data_fork: ForkData {
                logical_size: fork.logical_size,
                clump_size: 0,
                total_blocks: fork.total_blocks,
                extents: fork.first,
            },
            resource_fork: ForkData::default(),
        };
        let thread = encode_thread(ThreadKind::File, folder.id, units);
        self.insert_record(id, &[], &thread, shown)?;
        self.insert_record(folder.id, units, &encode_file(&record), shown)?;
        self.add_child(folder, now, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn do_create_file(
        &mut self,
        parent: NodeId,
        name: &str,
        data: &mut dyn Read,
        len: u64,
        times: &NewTimes,
        progress: &mut dyn FnMut(u64) -> ControlFlow<()>,
    ) -> Result<NodeId> {
        let folder = self.folder(parent)?;
        let units = self.checked_name(&folder, name)?;
        let geometry = self.meta.geometry;
        let bs = u64::from(geometry.block_size);
        let blocks = len.div_ceil(bs);
        let free = u64::from(self.alloc.free_blocks());
        // The count first: a full volume writes nothing, not even the dirty bit.
        if u32::try_from(blocks).is_err() || blocks > free {
            return Err(Error::NoSpace {
                needed: blocks,
                free,
                what: "volume full",
            });
        }
        self.ensure_dirty()?;
        let id = self.new_id()?;
        let area = self.meta.area.clone();
        let fork = write_new_fork(
            &area,
            geometry,
            &mut self.alloc,
            &mut self.extents,
            id,
            ForkType::Data,
            data,
            len,
            progress,
            &mut |alloc, min| grow_extents_file(alloc, &mut self.meta, min),
        )?;
        let now = self.now();
        self.insert_file(&folder, &units, id, &fork, times, now, name)?;
        Ok(NodeId(u64::from(id)))
    }

    // ---- looking items up ----

    /// The folder or file `node`, found through its thread.
    fn item(&mut self, node: NodeId) -> Result<Item> {
        let id = cnid(node)?;
        let Some(thread) = self.thread_of(id)? else {
            return Err(Error::NotFound { node: node.0 });
        };
        match thread.kind {
            ThreadKind::Folder => self.folder(node).map(Item::Folder),
            ThreadKind::File => {
                match self.get_parsed(&catalog_key(thread.parent_id, &thread.name))? {
                    Some(Parsed::Record(CatalogRecord::File(rec))) if rec.file_id == id => {
                        Ok(Item::File(FileItem {
                            id,
                            key_parent: thread.parent_id,
                            key_units: thread.name,
                            rec,
                        }))
                    }
                    _ => Err(corrupt_kind(CorruptKind::Other(
                        "file thread names a record that is not the file",
                    ))),
                }
            }
        }
    }

    /// Refuses (with a reason, before anything is written) an item that must
    /// not be changed: the root, anything in a private folder, a hard link, a
    /// locked file.
    fn check_changeable(&mut self, item: &Item) -> Result<()> {
        match item {
            Item::Folder(f) => {
                if f.id == ROOT_FOLDER_ID {
                    return Err(refuse(ROOT_REASON));
                }
                if self.in_private_tree(f.id)? {
                    return Err(refuse(PRIVATE_REASON));
                }
                if f.key_parent == ROOT_FOLDER_ID && is_system_name(&f.key_units) {
                    return Err(refuse(SYSTEM_REASON));
                }
                if let Some(reason) = item_flags_reason(&f.rec.bsd) {
                    return Err(refuse(reason));
                }
            }
            Item::File(f) => {
                if self.in_private_tree(f.key_parent)? {
                    let private = self
                        .catalog
                        .get(&catalog_key(ROOT_FOLDER_ID, &FILE_PRIVATE_FOLDER))?;
                    let private = match private.as_deref().map(parse_raw) {
                        Some(Ok(Parsed::Record(CatalogRecord::Folder(p)))) => Some(p.folder_id),
                        _ => None,
                    };
                    let target =
                        write_links::is_link_target(private, f.key_parent, &f.key_units, &f.rec);
                    return Err(refuse(if target { LINK_REASON } else { PRIVATE_REASON }));
                }
                if f.key_parent == ROOT_FOLDER_ID && is_system_name(&f.key_units) {
                    return Err(refuse(SYSTEM_REASON));
                }
                if link_of(&f.rec).is_some() {
                    return Err(refuse(LINK_REASON));
                }
                if f.rec.flags & FLAG_LOCKED != 0 {
                    return Err(refuse(LOCKED_REASON));
                }
                if let Some(reason) = item_flags_reason(&f.rec.bsd) {
                    return Err(refuse(reason));
                }
            }
        }
        Ok(())
    }

    /// Refuses taking `item` out of its folder (a remove, or a rename that
    /// moves or renames it) when that folder is immutable or append-only.
    fn check_leaving(&mut self, item: &Item) -> Result<()> {
        let (parent, _) = item.key();
        let folder = self.folder(NodeId(u64::from(parent)))?;
        match folder_removes_reason(&folder.rec.bsd) {
            Some(reason) => Err(refuse(reason)),
            None => Ok(()),
        }
    }

    /// True when some catalog record has folder `id` as its parent (the
    /// folder's own thread, keyed by its id with no name, does not count).
    fn has_children(&mut self, id: u32) -> Result<bool> {
        let mut found = false;
        let mut bad = false;
        self.catalog.scan_from(
            &catalog_key(id, &[]),
            &mut |key, _| match CatalogKey::parse(key) {
                Some(k) if k.parent_id == id && k.name_be.is_empty() => ControlFlow::Continue(()),
                Some(k) if k.parent_id == id => {
                    found = true;
                    ControlFlow::Break(())
                }
                Some(_) => ControlFlow::Break(()),
                None => {
                    bad = true;
                    ControlFlow::Break(())
                }
            },
        )?;
        if bad {
            return Err(corrupt_kind(CorruptKind::Other("a catalog key is damaged")));
        }
        Ok(found)
    }

    /// Rewrites the record at `key` (which compares equal to `new_key`).
    fn replace_record(&mut self, key: &[u8], new_key: &[u8], data: &[u8]) -> Result<()> {
        self.catalog.replace(key, new_key, data, &mut |min| {
            grow_catalog_file(&mut self.alloc, &mut self.meta, &mut self.extents, min)
        })
    }

    /// Valence by `valence` (+1, -1 or 0), `folderCount` by `folders` when
    /// the folder keeps one, and both modification dates = now.
    fn update_folder(&mut self, folder: &Folder, valence: i8, folders: i8, now: u32) -> Result<()> {
        fn step(n: u32, by: i8) -> Result<u32> {
            let moved = match by {
                0 => Some(n),
                b if b > 0 => n.checked_add(1),
                _ => n.checked_sub(1),
            };
            moved.ok_or_else(|| {
                corrupt_kind(CorruptKind::Other(
                    "a folder's valence or folder count over- or underflows",
                ))
            })
        }
        let mut rec = folder.rec;
        rec.valence = step(rec.valence, valence)?;
        if rec.flags & FLAG_HAS_FOLDER_COUNT != 0 {
            rec.folder_count = step(rec.folder_count, folders)?;
        }
        rec.dates.content_modified = now;
        rec.dates.attributes_modified = now;
        let key = catalog_key(folder.key_parent, &folder.key_units);
        self.replace_record(&key, &key, &encode_folder(&rec))
    }

    /// `fileCount` or `folderCount` of the volume after an item was removed.
    fn count_removed(&mut self, is_dir: bool) -> Result<()> {
        let vh = &mut self.meta.vh;
        let counter = if is_dir {
            &mut vh.folder_count
        } else {
            &mut vh.file_count
        };
        *counter = counter.checked_sub(1).ok_or_else(|| {
            corrupt_kind(CorruptKind::Other(
                "a counter of the volume's items is already zero",
            ))
        })?;
        Ok(())
    }

    // ---- rename and move ----

    /// Whether renaming `node` to `new_name` in `new_parent` changes nothing:
    /// the same folder and the same stored name. Makes the refusals first.
    fn rename_is_noop(&mut self, node: NodeId, new_parent: NodeId, new_name: &str) -> Result<bool> {
        let item = self.item(node)?;
        self.check_changeable(&item)?;
        self.check_leaving(&item)?;
        let dest = self.folder(new_parent)?;
        let units = self.encode_name(dest.id, new_name)?;
        let (parent, name) = item.key();
        Ok(parent == dest.id && name == units.as_slice())
    }

    fn do_rename(&mut self, node: NodeId, new_parent: NodeId, new_name: &str) -> Result<()> {
        let item = self.item(node)?;
        self.check_changeable(&item)?;
        self.check_leaving(&item)?;
        self.move_item(item, new_parent, new_name)
    }

    /// Moves the record of `item`, already allowed to leave its folder, to
    /// `new_name` in `new_parent`.
    fn move_item(&mut self, item: Item, new_parent: NodeId, new_name: &str) -> Result<()> {
        let dest = self.folder(new_parent)?;
        if self.in_private(&dest)? {
            return Err(refuse(PRIVATE_REASON));
        }
        if let Some(reason) = folder_adds_reason(&dest.rec.bsd) {
            return Err(refuse(reason));
        }
        let new_units = self.encode_name(dest.id, new_name)?;
        let id = cnid(item.node())?;
        let (old_parent, old_units) = {
            let (parent, units) = item.key();
            (parent, units.to_vec())
        };
        let is_dir = matches!(item, Item::Folder(_));
        if is_dir {
            self.check_not_inside(id, dest.id)?;
        }
        // A name the catalog already has in the folder, unless it is this very
        // item under another spelling (a case-only rename on a case-insensitive
        // volume: the same key position, the record is rewritten).
        let new_key = catalog_key(dest.id, &new_units);
        let old_key = catalog_key(old_parent, &old_units);
        let mut same_slot = false;
        if let Some(existing) = self.get_parsed(&new_key)? {
            let existing_id = match existing {
                Parsed::Record(CatalogRecord::Folder(f)) => f.folder_id,
                Parsed::Record(CatalogRecord::File(f)) => f.file_id,
                Parsed::Thread(_) => {
                    return Err(corrupt_kind(CorruptKind::Other(
                        "a thread record has a name key",
                    )));
                }
            };
            if existing_id != id || dest.id != old_parent {
                return Err(Error::AlreadyExists {
                    name: new_name.to_owned(),
                });
            }
            same_slot = true;
        }
        let old_folder = if dest.id == old_parent {
            dest.clone()
        } else {
            self.folder(NodeId(u64::from(old_parent)))?
        };
        self.ensure_dirty()?;
        let now = self.now();

        let (kind, data) = match &item {
            Item::Folder(f) => {
                let mut rec = f.rec;
                rec.dates.attributes_modified = now;
                (ThreadKind::Folder, encode_folder(&rec))
            }
            Item::File(f) => {
                let mut rec = f.rec;
                rec.dates.attributes_modified = now;
                (ThreadKind::File, encode_file(&rec))
            }
        };
        if same_slot {
            self.replace_record(&old_key, &new_key, &data)?;
        } else {
            self.catalog.delete(&old_key)?;
            self.insert_record(dest.id, &new_units, &data, new_name)?;
        }
        let thread_key = catalog_key(id, &[]);
        let thread = encode_thread(kind, dest.id, &new_units);
        self.replace_record(&thread_key, &thread_key, &thread)?;
        let folder_step = i8::from(is_dir);
        if dest.id == old_parent {
            self.update_folder(&dest, 0, 0, now)?;
        } else {
            self.update_folder(&old_folder, -1, 0i8.saturating_sub(folder_step), now)?;
            self.update_folder(&dest, 1, folder_step, now)?;
        }
        self.meta.vh.encodings_bitmap |= 1;
        Ok(())
    }

    // ---- remove ----

    /// The runs of the fork `fork` of file `file_id`, through the extents
    /// tree writer.
    fn runs_of_fork(&mut self, file_id: u32, fork: &ForkData, kind: ForkType) -> Result<ForkRuns> {
        read_fork_runs(
            &mut self.extents,
            self.meta.geometry.block_size,
            file_id,
            kind,
            fork,
        )
    }

    fn do_remove(&mut self, node: NodeId) -> Result<()> {
        let item = self.item(node)?;
        self.check_changeable(&item)?;
        self.check_leaving(&item)?;
        self.remove_item(item)
    }

    /// Takes `item`, already allowed to go, out of the volume.
    fn remove_item(&mut self, item: Item) -> Result<()> {
        let id = cnid(item.node())?;
        let (parent_id, key_units) = {
            let (parent, units) = item.key();
            (parent, units.to_vec())
        };
        let forks = match &item {
            Item::Folder(f) => {
                // The valence, and the catalog itself: no record may have this
                // folder as its parent.
                if f.rec.valence != 0 || self.has_children(id)? {
                    return Err(Error::NotEmpty);
                }
                None
            }
            Item::File(f) => {
                let data = self.runs_of_fork(id, &f.rec.data_fork, ForkType::Data)?;
                let rsrc = self.runs_of_fork(id, &f.rec.resource_fork, ForkType::Resource)?;
                Some((data, rsrc))
            }
        };
        let attrs = match self.attrs.as_mut() {
            Some(tree) => attribute_records_of(tree, id)?,
            None => crate::fork_write::AttributeRecords::default(),
        };
        let parent = self.folder(NodeId(u64::from(parent_id)))?;
        self.ensure_dirty()?;
        let now = self.now();

        if let Some((data, rsrc)) = &forks {
            remove_overflow_keys(&mut self.extents, &data.overflow_keys)?;
            remove_overflow_keys(&mut self.extents, &rsrc.overflow_keys)?;
        }
        if let Some(tree) = self.attrs.as_mut() {
            for key in &attrs.keys {
                tree.delete(key)?;
            }
        }
        self.catalog.delete(&catalog_key(parent_id, &key_units))?;
        self.catalog.delete(&catalog_key(id, &[]))?;
        let is_dir = forks.is_none();
        self.update_folder(&parent, -1, 0i8.saturating_sub(i8::from(is_dir)), now)?;
        self.count_removed(is_dir)?;
        self.meta.vh.encodings_bitmap |= 1;
        // The blocks last: the records that pointed at them are gone.
        if let Some((data, rsrc)) = &forks {
            self.alloc.free(&data.runs)?;
            self.alloc.free(&rsrc.runs)?;
        }
        self.alloc.free(&attrs.runs)?;
        Ok(())
    }

    // ---- overwrite ----

    /// Whether the file `id` has a decmpfs attribute, through the writer's
    /// own view of the attributes tree.
    fn has_decmpfs(&mut self, id: u32) -> Result<bool> {
        let Some(tree) = self.attrs.as_mut() else {
            return Ok(false);
        };
        let name: Vec<u16> = crate::compression::DECMPFS_XATTR.encode_utf16().collect();
        Ok(tree.get(&attribute_key(id, &name, 0))?.is_some())
    }

    fn do_overwrite(
        &mut self,
        node: NodeId,
        data: &mut dyn Read,
        len: u64,
        times: &NewTimes,
        progress: &mut dyn FnMut(u64) -> ControlFlow<()>,
    ) -> Result<()> {
        let item = self.item(node)?;
        let Item::File(file) = &item else {
            return Err(refuse("folders have no data to overwrite"));
        };
        let file = file.clone();
        self.check_changeable(&item)?;
        if file.rec.bsd.owner_flags & UF_COMPRESSED != 0 || self.has_decmpfs(file.id)? {
            return Err(refuse(COMPRESSED_REASON));
        }
        let geometry = self.meta.geometry;
        let bs = u64::from(geometry.block_size);
        let blocks = len.div_ceil(bs.max(1));
        let free = u64::from(self.alloc.free_blocks());
        // The old blocks are freed last, so they do not count.
        if u32::try_from(blocks).is_err() || blocks > free {
            return Err(Error::NoSpace {
                needed: blocks,
                free,
                what: "volume full",
            });
        }
        let old = self.runs_of_fork(file.id, &file.rec.data_fork, ForkType::Data)?;
        self.ensure_dirty()?;

        remove_overflow_keys(&mut self.extents, &old.overflow_keys)?;
        // Fresh blocks: the old ones are still marked used.
        let area = self.meta.area.clone();
        let fork = write_new_fork(
            &area,
            geometry,
            &mut self.alloc,
            &mut self.extents,
            file.id,
            ForkType::Data,
            data,
            len,
            progress,
            &mut |alloc, min| grow_extents_file(alloc, &mut self.meta, min),
        )?;
        self.alloc.free(&old.runs)?;

        let now = self.now();
        let modified = times.modified.map_or(now, |t| self.hfs_seconds(t));
        let mut rec = file.rec;
        rec.data_fork = ForkData {
            logical_size: fork.logical_size,
            clump_size: rec.data_fork.clump_size,
            total_blocks: fork.total_blocks,
            extents: fork.first,
        };
        rec.dates.content_modified = modified;
        rec.dates.attributes_modified = now;
        let key = catalog_key(file.key_parent, &file.key_units);
        self.replace_record(&key, &key, &encode_file(&rec))
    }

    fn close(&mut self) -> Result<()> {
        if self.failed {
            return Err(refuse(FAILED_REASON));
        }
        if !self.dirty {
            return Ok(());
        }
        self.target.flush()?;
        self.dirty = false;
        self.sync_state_bits();
        let result = self
            .write_header_at(VOLUME_HEADER_OFFSET)
            .and_then(|()| self.target.flush())
            .and_then(|()| self.write_header_at(self.alt_offset))
            .and_then(|()| self.target.flush());
        if result.is_err() {
            self.dirty = true;
            self.sync_state_bits();
        } else {
            self.meta.alt_pending = false;
        }
        result
    }
}

// ---------------------------------------------------------------------
// Mounting.
// ---------------------------------------------------------------------

/// An HFS+ or HFSX volume mounted for writing.
///
/// Reads (the [`FileSystem`] side) and operations (the [`FileSystemWrite`]
/// side) can come from any thread.
pub struct HfsPlusWrite {
    volume: Mutex<Volume>,
    reader: RwLock<HfsPlus>,
    pub(crate) source: Arc<dyn BlockSource>,
}

// `FileSystem` requires it; this names the failure here if a field breaks it.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<HfsPlusWrite>();
};

/// What the write mount needs from the volume's header once it has passed every check.
struct Gate {
    vh: VolumeHeader,
    raw: [u8; VOLUME_HEADER_LEN],
    journal: Option<JournalWriter>,
    /// Bytes of the volume.
    area_len: u64,
    /// Where the alternate volume header is.
    alt_offset: u64,
}

/// The checks of the volume's header and journal that decide whether it may be written.
/// The write mount stops at the first refusal and [`health_of`] reports it. `replay` is what
/// the reader's mount made of the journal. Reads only.
fn write_gate(
    source: &Arc<dyn BlockSource>,
    located: &Located,
    replay: &JournalState,
) -> Result<Gate> {
    if located.wrapped || located.offset != 0 {
        return Err(refuse(WRAPPED));
    }
    let mut raw = [0u8; VOLUME_HEADER_LEN];
    source.read_at(VOLUME_HEADER_OFFSET, &mut raw)?;
    let vh = VolumeHeader::parse(&raw).map_err(|_| {
        refuse("the volume header is damaged (only its alternate copy is valid): run First Aid")
    })?;
    let attrs = vh.attributes;
    if attrs & ATTR_HARDWARE_LOCK != 0 {
        return Err(refuse(HARDWARE_LOCKED));
    }
    if attrs & ATTR_SOFTWARE_LOCK != 0 {
        return Err(refuse(SOFTWARE_LOCKED));
    }
    // A journaled volume's journal must be one this writer can use: empty
    // (or stale, and then reset by the first operation), in this volume,
    // whole. The journal says what the volume's state is: bit 8 clear on a
    // journaled volume whose journal is empty is only an interrupted mount.
    let journal = if attrs & ATTR_JOURNALED != 0 {
        Some(JournalWriter::open(source, &vh, replay)?)
    } else {
        None
    };
    let journal_is_current = journal.as_ref().is_some_and(JournalWriter::is_live);
    if attrs & ATTR_CLEAN == 0 && !journal_is_current {
        return Err(refuse(NOT_UNMOUNTED));
    }
    if attrs & ATTR_INCONSISTENT != 0 {
        return Err(refuse(
            "the volume is marked inconsistent (bit 11): run First Aid",
        ));
    }
    if attrs & ATTR_IDS_REUSED != 0 {
        return Err(refuse(IDS_REUSED));
    }
    if vh.next_catalog_id.checked_add(ID_MARGIN).is_none() {
        return Err(refuse(IDS_USED_UP));
    }
    let area_len = vh
        .volume_bytes()
        .ok_or_else(|| refuse("the volume's size overflows"))?;
    if area_len > source.len() {
        return Err(refuse(
            "the device or image is shorter than the volume's block count says",
        ));
    }
    let alt_offset = source
        .len()
        .checked_sub(1024)
        .filter(|&a| a >= VOLUME_HEADER_OFFSET.saturating_add(512))
        .ok_or_else(|| refuse("the device or image has no room for the alternate volume header"))?;
    Ok(Gate {
        vh,
        raw,
        journal,
        area_len,
        alt_offset,
    })
}

/// What a write mount would say about the volume, from the checks of its header and journal
/// ([`write_gate`]); a check that cannot be made leaves the verdict unknown. The write mount
/// also reads the allocation bitmap and opens the B-trees for editing: what only those find
/// (damage, or a tree this writer cannot edit) is left to it.
pub(crate) fn health_of(
    source: &Arc<dyn BlockSource>,
    located: &Located,
    replay: &JournalState,
) -> VolumeHealth {
    match write_gate(source, located, replay) {
        Ok(_) => VolumeHealth::clean(),
        Err(Error::ReadOnly { reason }) => VolumeHealth::refused(flag_of(&reason)),
        Err(_) => VolumeHealth::unknown(),
    }
}

/// What a refusal's words mean as a health flag.
fn flag_of(reason: &str) -> HealthFlag {
    match reason {
        NOT_UNMOUNTED => HealthFlag::Dirty,
        WRAPPED | HARDWARE_LOCKED | SOFTWARE_LOCKED | IDS_REUSED | IDS_USED_UP => {
            HealthFlag::ReadOnlyFeature
        }
        r if r.starts_with(crate::journal_write::REPLAY_REASON) => HealthFlag::UnreplayedJournal,
        r if r.ends_with("not supported") => HealthFlag::ReadOnlyFeature,
        _ => HealthFlag::ErrorsRecorded,
    }
}

/// Mounts the HFS+ or HFSX volume in `target` for writing. See
/// [`mount_writable_with`].
pub fn mount_writable(target: Arc<dyn BlockTarget>, opts: WriteOptions) -> Result<HfsPlusWrite> {
    mount_writable_with(target, opts)
}

/// Mounts the HFS+ or HFSX volume in `target` for writing.
///
/// Does the normal read mount first. Then fails with [`Error::ReadOnly`] and a
/// reason when the volume must not be written (see the module documentation);
/// nothing is written to `target` by the mount. (The classic HFS mount has an
/// encoding argument here; HFS+ names are Unicode, so this takes the same
/// arguments as [`mount_writable`]. A journaled volume is written through its
/// journal; see the module documentation for the refusals.)
pub fn mount_writable_with(
    target: Arc<dyn BlockTarget>,
    opts: WriteOptions,
) -> Result<HfsPlusWrite> {
    let source: Arc<dyn BlockSource> = target.clone();
    let reader = mount(Arc::clone(&source))?;
    let located = locate(&*source)?;
    let Gate {
        vh,
        raw,
        journal,
        area_len,
        alt_offset,
    } = write_gate(&source, &located, &reader.journal)?;

    let geometry = Geometry {
        block_size: vh.block_size,
        total_blocks: vh.total_blocks,
    };
    let bs = u64::from(geometry.block_size);
    let volume_len = target.len();

    // The special files' blocks, and the blocks the volume's own areas touch.
    let alloc_map = fork_map(
        geometry,
        crate::allocation::ALLOCATION_FILE_ID,
        ForkType::Data,
        &vh.allocation_file,
        Some(&reader.extents),
    )?;
    let xt_map = fork_map(
        geometry,
        EXTENTS_FILE_ID,
        ForkType::Data,
        &vh.extents_file,
        None,
    )?;
    let ct_map = fork_map(
        geometry,
        CATALOG_FILE_ID,
        ForkType::Data,
        &vh.catalog_file,
        Some(&reader.extents),
    )?;
    let mut reserved: Vec<Run> = Vec::new();
    for map in [&alloc_map, &xt_map, &ct_map] {
        reserved.extend(runs_of(map));
    }
    for (id, fork) in [
        (crate::attributes::ATTRIBUTES_FILE_ID, &vh.attributes_file),
        (7, &vh.startup_file),
    ] {
        if fork.total_blocks != 0 || fork.logical_size != 0 {
            let map = fork_map(geometry, id, ForkType::Data, fork, Some(&reader.extents))?;
            reserved.extend(runs_of(&map));
        }
    }
    // [lo, hi) byte ranges of the volume that are not file data.
    let mut ranges = vec![
        (0, VOLUME_HEADER_OFFSET.saturating_add(512)),
        (alt_offset, volume_len),
    ];
    if vh.journal_info_block != 0 {
        let block = u64::from(vh.journal_info_block);
        ranges.push((
            block.saturating_mul(bs),
            block.saturating_add(1).saturating_mul(bs),
        ));
        // The journal itself, as its info block says (flags 1: in this volume).
        let mut info = [0u8; 52];
        if source.read_at(block.saturating_mul(bs), &mut info).is_ok() {
            let flags = crate::bytes::be_u32(&info, 0).unwrap_or(0);
            let offset = crate::bytes::be_u64(&info, 36).unwrap_or(0);
            let size = crate::bytes::be_u64(&info, 44).unwrap_or(0);
            if flags & 1 != 0 && size > 0 {
                ranges.push((offset, offset.saturating_add(size)));
            }
        }
    }
    for (lo, hi) in ranges {
        let hi = hi.min(area_len);
        if lo >= hi || bs == 0 {
            continue;
        }
        let first = lo.checked_div(bs).unwrap_or(0);
        let last = hi.div_ceil(bs).min(u64::from(geometry.total_blocks));
        if first < last {
            reserved.push(Run {
                start: u32::try_from(first).unwrap_or(u32::MAX),
                count: u32::try_from(last.saturating_sub(first)).unwrap_or(u32::MAX),
            });
        }
    }
    let bitmap: Arc<dyn BlockSource> = Arc::new(ForkSource::new(
        Arc::clone(&source),
        Arc::new(alloc_map.clone()),
    ));
    let free = count_free(&*bitmap, geometry.total_blocks)?;
    let mut alloc = Allocator::new(
        bitmap,
        geometry.total_blocks,
        free,
        vh.next_allocation,
        reserved,
    )
    .map_err(|e| {
        refuse(format!(
            "the allocation file is not one this writer can use: {e}"
        ))
    })?;
    if let Some(block) = alloc.reserved_marked_free()? {
        return Err(refuse(format!(
            "the allocation bitmap marks block {block} free, but a special file or the volume's own structures use it: run First Aid"
        )));
    }
    let tree_error = |tree: &str, e: Error| {
        refuse(format!(
            "the {tree} B-tree is not one this writer can edit: {e}"
        ))
    };
    let compare = reader.catalog.compare();
    let extents = TreeWriter::open(&reader.extents, extents_comparator())
        .map_err(|e| tree_error("extents overflow", e))?;
    let catalog = TreeWriter::open(&reader.catalog.tree, catalog_comparator(compare))
        .map_err(|e| tree_error("catalog", e))?;
    // The attributes tree, when there is one: its records go with the files
    // they belong to.
    let (attrs, attr_map) = match reader.attributes.as_ref() {
        Some(a) => {
            let writer = TreeWriter::open(&a.tree, attributes_comparator())
                .map_err(|e| tree_error("attributes", e))?;
            // Its keys are parsed with 16-bit lengths.
            if !writer.header().rules().big_keys {
                return Err(refuse(
                    "the attributes B-tree has 8-bit key lengths: not one this writer can edit",
                ));
            }
            let map = fork_map(
                geometry,
                crate::attributes::ATTRIBUTES_FILE_ID,
                ForkType::Data,
                &vh.attributes_file,
                Some(&reader.extents),
            )?;
            (Some(writer), Some(map))
        }
        None => (None, None),
    };

    let area = WritableSlice::new(Arc::clone(&target), 0, area_len)?;
    let meta = Meta {
        xt: Special {
            id: EXTENTS_FILE_ID,
            runs: runs_of(&xt_map),
            size: vh.extents_file.logical_size,
            clump: vh.extents_file.clump_size,
        },
        ct: Special {
            id: CATALOG_FILE_ID,
            runs: runs_of(&ct_map),
            size: vh.catalog_file.logical_size,
            clump: vh.catalog_file.clump_size,
        },
        vh,
        raw,
        alt_pending: false,
        geometry,
        area,
    };
    let hfsx = meta.vh.is_hfsx();
    let repair = match &opts.repair {
        Some(journal) => write_repair::plan(&source, Arc::clone(journal), reader.info().name)?,
        None => None,
    };
    let volume = Volume {
        target,
        meta,
        alloc,
        alloc_map,
        extents,
        catalog,
        attrs,
        attr_map,
        hfsx,
        opts,
        alt_offset,
        dirty: false,
        failed: false,
        journal,
        touched: false,
        pending: 0,
        pending_snap: None,
        link_census: None,
        repair,
    };
    Ok(HfsPlusWrite {
        volume: Mutex::new(volume),
        reader: RwLock::new(reader),
        source,
    })
}

/// Blocks whose bit is clear in `bitmap`, of the first `total`.
fn count_free(bitmap: &dyn BlockSource, total: u32) -> Result<u32> {
    let mut bytes = vec![0u8; usize::try_from(total.div_ceil(8)).unwrap_or(0)];
    bitmap.read_at(0, &mut bytes)?;
    let mut free: u32 = 0;
    for block in 0..total {
        let byte = bytes.get(usize::try_from(block >> 3).unwrap_or(usize::MAX));
        if byte.is_some_and(|b| b & (0x80 >> (block & 7)) == 0) {
            free = free.saturating_add(1);
        }
    }
    Ok(free)
}

impl HfsPlusWrite {
    fn lock(&self) -> MutexGuard<'_, Volume> {
        self.volume.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn read(&self) -> RwLockReadGuard<'_, HfsPlus> {
        self.reader.read().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the volume has been written since the mount (or since
    /// [`close`](FileSystemWrite::close)): its bit 8 is clear on disk.
    pub fn is_dirty(&self) -> bool {
        self.lock().dirty
    }

    /// Tests: how many creations of a batch wait for their commit.
    #[cfg(test)]
    pub(crate) fn pending_ops(&self) -> usize {
        self.lock().pending
    }

    /// Tests: lets the journal's ring hold only `bytes` per transaction.
    #[cfg(test)]
    pub(crate) fn limit_journal_room(&self, bytes: Option<u64>) {
        if let Some(journal) = self.lock().journal.as_mut() {
            journal.limit_room(bytes);
        }
    }

    /// Creates a one-block file at exactly `block`: a way to fragment the
    /// free space in tests.
    #[cfg(test)]
    pub(crate) fn create_pinned(&self, parent: NodeId, name: &str, block: u32) -> Result<NodeId> {
        let mut volume = self.lock();
        volume.transact(&self.reader, &self.source, |v| {
            let folder = v.folder(parent)?;
            let units = v.checked_name(&folder, name)?;
            v.ensure_dirty()?;
            let id = v.new_id()?;
            v.alloc.allocate_at(block, 1)?;
            let bs = u64::from(v.meta.geometry.block_size);
            let fork = NewFork {
                first: crate::fork_write::record_of(&[Run {
                    start: block,
                    count: 1,
                }]),
                logical_size: bs,
                total_blocks: 1,
                runs: vec![Run {
                    start: block,
                    count: 1,
                }],
            };
            let now = v.now();
            v.insert_file(&folder, &units, id, &fork, &NewTimes::default(), now, name)?;
            Ok(NodeId(u64::from(id)))
        })
    }
}

impl FileSystem for HfsPlusWrite {
    fn info(&self) -> VolumeInfo {
        self.read().info()
    }

    fn root(&self) -> NodeId {
        self.read().root()
    }

    fn capabilities(&self) -> Option<&'static Capabilities> {
        self.read().capabilities()
    }

    fn volume_uuid(&self) -> Option<VolumeUuid> {
        self.read().volume_uuid()
    }

    fn link_count(&self, node: NodeId) -> Result<Option<u32>> {
        self.read().link_count(node)
    }

    /// The mount passed every check. After a write failed the volume is left marked as not
    /// cleanly unmounted.
    fn health(&self) -> VolumeHealth {
        let failed = match self.volume.try_lock() {
            Ok(volume) => volume.failed,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner().failed,
            Err(std::sync::TryLockError::WouldBlock) => false,
        };
        if failed {
            VolumeHealth::refused(HealthFlag::Dirty)
        } else {
            VolumeHealth::clean()
        }
    }

    fn metadata(&self, node: NodeId) -> Result<Metadata> {
        self.read().metadata(node)
    }

    fn lookup(&self, dir: NodeId, name: &str) -> Result<Option<NodeId>> {
        self.read().lookup(dir, name)
    }

    fn read_dir(&self, dir: NodeId) -> Result<Box<dyn DirStream>> {
        self.read().read_dir(dir)
    }

    fn extents(&self, node: NodeId, stream: Stream) -> Result<Vec<Extent>> {
        self.read().extents(node, stream)
    }

    fn open(&self, node: NodeId, stream: Stream) -> Result<Arc<dyn BlockSource>> {
        self.read().open(node, stream)
    }

    fn xattrs(&self, node: NodeId) -> Result<Vec<XattrInfo>> {
        self.read().xattrs(node)
    }

    fn read_xattr(&self, node: NodeId, name: &str, max: usize) -> Result<Option<Vec<u8>>> {
        self.read().read_xattr(node, name, max)
    }

    fn allocation_map(&self, buckets: usize) -> Result<AllocationMap> {
        self.read().allocation_map(buckets)
    }

    fn scan(&self, visit: &mut dyn FnMut(ScanEntry<'_>) -> ControlFlow<()>) -> Result<ScanSummary> {
        self.read().scan(visit)
    }

    fn identity(&self) -> Option<VolumeIdentity> {
        self.read().identity()
    }

    fn writer(&self) -> Option<&dyn FileSystemWrite> {
        Some(self)
    }
}

impl FileSystemWrite for HfsPlusWrite {
    fn write_support(&self, node: NodeId) -> WriteSupport {
        // A running operation holds the lock: it is not a failed writer, and
        // the answer must not wait for it.
        let failed = match self.volume.try_lock() {
            Ok(volume) => volume.failed,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner().failed,
            Err(std::sync::TryLockError::WouldBlock) => false,
        };
        if failed {
            return WriteSupport::none(FAILED_REASON);
        }
        let reader = self.read();
        let meta = match reader.metadata(node) {
            Ok(meta) => meta,
            Err(_) => return WriteSupport::none("the item is not on the volume"),
        };
        let no = |reason: &'static str| Allowed::No(Cow::Borrowed(reason));
        let id = u32::try_from(node.0).unwrap_or(0);
        let record = reader.catalog.record(id).ok().flatten();
        // The folder an item lives in, or the folder itself: is it, or does
        // it lie in, a private folder?
        let private_from =
            |folder: u32| walk_private(folder, |id| reader.catalog.thread(id)).unwrap_or(true);
        // The BSD flags of the folder `id`, for what may be added to or taken out of it.
        let folder_bsd = |id: u32| match reader.catalog.record(id).ok().flatten() {
            Some(CatalogRecord::Folder(f)) => Some(f.bsd),
            _ => None,
        };
        match (meta.kind, record) {
            (NodeKind::Directory, rec) => {
                let root = id == ROOT_FOLDER_ID;
                let private = !root && private_from(id);
                let thread = reader.catalog.thread(id).ok().flatten();
                let own = match &rec {
                    Some(CatalogRecord::Folder(f)) => Some(f.bsd),
                    _ => None,
                };
                let adds = own.as_ref().and_then(folder_adds_reason);
                let leaves = thread
                    .as_ref()
                    .and_then(|t| folder_bsd(t.parent_id))
                    .as_ref()
                    .and_then(folder_removes_reason);
                let system = thread
                    .as_ref()
                    .is_some_and(|t| t.parent_id == ROOT_FOLDER_ID && is_system_name(&t.name));
                let (create, change) = if root {
                    (adds.map_or(Allowed::Yes, no), no(ROOT_REASON))
                } else if private {
                    (no(PRIVATE_REASON), no(PRIVATE_REASON))
                } else if system {
                    (no(SYSTEM_REASON), no(SYSTEM_REASON))
                } else if let Some(reason) = own.as_ref().and_then(item_flags_reason) {
                    (adds.map_or(Allowed::Yes, no), no(reason))
                } else {
                    (
                        adds.map_or(Allowed::Yes, no),
                        leaves.map_or(Allowed::Yes, no),
                    )
                };
                let mut support = WriteSupport {
                    create,
                    rename: change.clone(),
                    remove: change,
                    overwrite: no("folders have no data to overwrite"),
                    ..WriteSupport::all()
                };
                // Asked of the top folder: whether this volume's files may have
                // several names, so a caller goes by name.
                if root && reader.links.file_folder().is_some() {
                    support.links = Allowed::Yes;
                }
                support
            }
            (_, Some(CatalogRecord::File(f))) => {
                let thread = reader.catalog.thread(id).ok().flatten();
                let thread_parent = thread.as_ref().map(|t| t.parent_id);
                let system = thread
                    .as_ref()
                    .is_some_and(|t| t.parent_id == ROOT_FOLDER_ID && is_system_name(&t.name));
                // The node every name of a linked file shows: it is renamed and
                // removed one name at a time, by `rename_name` and `remove_name`.
                let linked = thread.as_ref().is_some_and(|t| {
                    write_links::is_link_target(
                        reader.links.file_folder(),
                        t.parent_id,
                        &t.name,
                        &f,
                    )
                });
                // A linked file's names are in folders this node does not say.
                let leaves = thread_parent
                    .filter(|_| !linked)
                    .and_then(folder_bsd)
                    .as_ref()
                    .and_then(folder_removes_reason);
                let reason = if !linked && thread_parent.is_none_or(private_from) {
                    Some(PRIVATE_REASON)
                } else if system {
                    Some(SYSTEM_REASON)
                } else if link_of(&f).is_some() {
                    Some(LINK_REASON)
                } else if f.flags & FLAG_LOCKED != 0 {
                    Some(LOCKED_REASON)
                } else {
                    item_flags_reason(&f.bsd)
                };
                let change = || reason.or(leaves).map_or(Allowed::Yes, no);
                let compressed = is_compressed(&f)
                    || f.bsd.owner_flags & UF_COMPRESSED != 0
                    || reader.attributes.as_ref().is_some_and(|a| {
                        a.read_head(id, crate::compression::DECMPFS_XATTR, 0, &mut Vec::new())
                            .ok()
                            .flatten()
                            .is_some()
                    });
                let mut support = WriteSupport {
                    create: no("only folders can hold items"),
                    rename: change(),
                    remove: change(),
                    overwrite: match reason {
                        Some(r) => no(r),
                        None if linked => no(LINK_REASON),
                        None if compressed => no(COMPRESSED_REASON),
                        None => Allowed::Yes,
                    },
                    ..WriteSupport::all()
                };
                if linked {
                    support.links = Allowed::Yes;
                }
                support
            }
            _ => WriteSupport::none("the item is not a file or a folder of this volume"),
        }
    }

    fn create_dir(&self, parent: NodeId, name: &str, times: &NewTimes) -> Result<NodeId> {
        let mut volume = self.lock();
        volume.transact(&self.reader, &self.source, |v| {
            v.do_create_dir(parent, name, times, None)
        })
    }

    fn create_dir_as(
        &self,
        parent: NodeId,
        name: &str,
        times: &NewTimes,
        owner: Owner,
    ) -> Result<NodeId> {
        let mut volume = self.lock();
        volume.transact(&self.reader, &self.source, |v| {
            v.do_create_dir(parent, name, times, Some(owner))
        })
    }

    fn create_file(
        &self,
        parent: NodeId,
        name: &str,
        data: &mut dyn Read,
        len: u64,
        times: &NewTimes,
        progress: &mut dyn FnMut(u64) -> ControlFlow<()>,
    ) -> Result<NodeId> {
        let mut volume = self.lock();
        volume.transact(&self.reader, &self.source, |v| {
            v.do_create_file(parent, name, data, len, times, progress)
        })
    }

    fn overwrite(
        &self,
        node: NodeId,
        data: &mut dyn Read,
        len: u64,
        times: &NewTimes,
        progress: &mut dyn FnMut(u64) -> ControlFlow<()>,
    ) -> Result<()> {
        let mut volume = self.lock();
        volume.transact(&self.reader, &self.source, |v| {
            v.do_overwrite(node, data, len, times, progress)
        })
    }

    fn rename(&self, node: NodeId, new_parent: NodeId, new_name: &str) -> Result<()> {
        let mut volume = self.lock();
        if volume.failed {
            return Err(refuse(FAILED_REASON));
        }
        // The same folder and name: nothing to write, not even a commit.
        if volume.rename_is_noop(node, new_parent, new_name)? {
            return Ok(());
        }
        volume.transact(&self.reader, &self.source, |v| {
            v.do_rename(node, new_parent, new_name)
        })
    }

    fn remove(&self, node: NodeId) -> Result<()> {
        let mut volume = self.lock();
        volume.transact(&self.reader, &self.source, |v| v.do_remove(node))
    }

    fn remove_name(&self, parent: NodeId, name: &str) -> Result<()> {
        let mut volume = self.lock();
        volume.transact(&self.reader, &self.source, |v| {
            v.do_remove_name(parent, name)
        })
    }

    fn rename_name(
        &self,
        parent: NodeId,
        name: &str,
        new_parent: NodeId,
        new_name: &str,
    ) -> Result<()> {
        let mut volume = self.lock();
        if volume.failed {
            return Err(refuse(FAILED_REASON));
        }
        if volume.rename_name_is_noop(parent, name, new_parent, new_name)? {
            return Ok(());
        }
        volume.transact(&self.reader, &self.source, |v| {
            v.do_rename_name(parent, name, new_parent, new_name)
        })
    }

    fn check_name(&self, parent: NodeId, name: &str) -> Result<()> {
        let mut volume = self.lock();
        let folder = volume.folder(parent)?;
        volume.checked_name(&folder, name).map(|_| ())
    }

    fn batch(&self, f: &mut dyn FnMut(&dyn FileSystemWrite) -> Result<()>) -> Result<()> {
        let batch = Batch { inner: self };
        let result = f(&batch);
        // Always: what the closure made before it failed or was cancelled
        // is finished work and is committed.
        let flushed = self.flush();
        match (result, flushed) {
            (Err(error), _) | (Ok(()), Err(error)) => Err(error),
            (Ok(()), Ok(())) => Ok(()),
        }
    }

    fn close(&self) -> Result<()> {
        let mut volume = self.lock();
        volume.flush_pending(&self.reader, &self.source)?;
        volume.close()
    }
}

impl HfsPlusWrite {
    /// Commits what a batch left pending.
    fn flush(&self) -> Result<()> {
        self.lock().flush_pending(&self.reader, &self.source)
    }
}

/// The writer a [`FileSystemWrite::batch`] closure gets: creations wait for
/// the batch's commit, every other call first commits what is pending.
struct Batch<'a> {
    inner: &'a HfsPlusWrite,
}

impl FileSystemWrite for Batch<'_> {
    fn write_support(&self, node: NodeId) -> WriteSupport {
        // The reader must know the folders the batch made.
        if let Err(error) = self.inner.flush() {
            return WriteSupport::none(error.to_string());
        }
        self.inner.write_support(node)
    }

    fn create_dir(&self, parent: NodeId, name: &str, times: &NewTimes) -> Result<NodeId> {
        let mut volume = self.inner.lock();
        volume.transact_with(true, &self.inner.reader, &self.inner.source, |v| {
            v.do_create_dir(parent, name, times, None)
        })
    }

    fn create_dir_as(
        &self,
        parent: NodeId,
        name: &str,
        times: &NewTimes,
        owner: Owner,
    ) -> Result<NodeId> {
        let mut volume = self.inner.lock();
        volume.transact_with(true, &self.inner.reader, &self.inner.source, |v| {
            v.do_create_dir(parent, name, times, Some(owner))
        })
    }

    fn create_file(
        &self,
        parent: NodeId,
        name: &str,
        data: &mut dyn Read,
        len: u64,
        times: &NewTimes,
        progress: &mut dyn FnMut(u64) -> ControlFlow<()>,
    ) -> Result<NodeId> {
        let mut volume = self.inner.lock();
        if len >= BATCH_BIG_FILE {
            volume.flush_pending(&self.inner.reader, &self.inner.source)?;
        }
        volume.transact_with(true, &self.inner.reader, &self.inner.source, |v| {
            v.do_create_file(parent, name, data, len, times, progress)
        })
    }

    fn overwrite(
        &self,
        node: NodeId,
        data: &mut dyn Read,
        len: u64,
        times: &NewTimes,
        progress: &mut dyn FnMut(u64) -> ControlFlow<()>,
    ) -> Result<()> {
        self.inner.overwrite(node, data, len, times, progress)
    }

    fn rename(&self, node: NodeId, new_parent: NodeId, new_name: &str) -> Result<()> {
        self.inner.rename(node, new_parent, new_name)
    }

    fn remove(&self, node: NodeId) -> Result<()> {
        self.inner.remove(node)
    }

    fn remove_name(&self, parent: NodeId, name: &str) -> Result<()> {
        self.inner.remove_name(parent, name)
    }

    fn rename_name(
        &self,
        parent: NodeId,
        name: &str,
        new_parent: NodeId,
        new_name: &str,
    ) -> Result<()> {
        self.inner.rename_name(parent, name, new_parent, new_name)
    }

    fn check_name(&self, parent: NodeId, name: &str) -> Result<()> {
        self.inner.check_name(parent, name)
    }

    fn close(&self) -> Result<()> {
        self.inner.close()
    }
}
