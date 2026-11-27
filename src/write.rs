// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (C) 2026 Julian A. Loy.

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
//! locked, journaled (until the journal writer exists), not cleanly unmounted,
//! marked inconsistent, short of catalog ids, embedded in an HFS wrapper,
//! longer than its target, marks free a block a special file or the volume's own
//! areas use, or has a B-tree this writer will not edit.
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
//! sets `lastMountedVersion` to `'ATLS'` and writes the header before anything
//! else. `close` flushes, sets bit 8 and writes the volume header and its
//! alternate copy. The alternate copy is also written whenever the extents of
//! the catalog or extents file change (tree growth).

use std::borrow::Cow;
use std::cmp::Ordering;
use std::io::Read;
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard};

use atlas_fs_core::error::{CorruptKind, Corruption, Error, Location, Result};
use atlas_fs_core::fs::{
    AllocationMap, Allowed, DirStream, Extent, FileSystem, FileSystemWrite, Metadata, NewTimes,
    NodeId, NodeKind, ScanEntry, ScanSummary, Stream, Timestamp, VolumeIdentity, VolumeInfo,
    WriteSupport, XattrInfo,
};
use atlas_fs_core::io::block::{BlockSource, BlockTarget, WritableSlice};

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
    EXTENTS_PER_RECORD, NewFork, compare_extent_keys, overflow_record, runs_of, write_new_fork,
};
use crate::links::{DIR_PRIVATE_FOLDER, FILE_PRIVATE_FOLDER, link_of};
use crate::unicode::{NameCompare, compose, decompose};
use crate::volume_header::{VOLUME_HEADER_LEN, VOLUME_HEADER_OFFSET, VolumeHeader, locate};
use crate::{CATALOG_FILE_ID, EXTENTS_FILE_ID, HfsPlus, cnid, mount};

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
}

impl WriteOptions {
    /// UTC offset `utc_offset_secs` (unused by HFS+), the system clock.
    pub fn new(utc_offset_secs: i32) -> Self {
        Self {
            utc_offset_secs,
            now: Arc::new(|| Timestamp::from_system_time(std::time::SystemTime::now())),
        }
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
/// Why rename, remove and overwrite are not there yet.
const NOT_YET: &str = "not supported yet";
/// Why a locked file cannot be changed.
const LOCKED_REASON: &str = "the file is locked";
/// Why a hard link cannot be changed.
const LINK_REASON: &str = "hard links are not changed by Disk Atlas";
/// Why a compressed file cannot be changed.
const COMPRESSED_REASON: &str = "the file is compressed (decmpfs): its content is not changed";
/// Why nothing is created inside a private folder.
const PRIVATE_REASON: &str = "this is one of the volume's private folders (hard link storage)";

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
}

impl Volume {
    fn snapshot(&self) -> Snapshot {
        Snapshot {
            alloc: self.alloc.checkpoint(),
            extents: self.extents.checkpoint(),
            catalog: self.catalog.checkpoint(),
            meta: self.meta.clone(),
        }
    }

    fn restore(&mut self, snap: Snapshot) {
        self.alloc.rollback(snap.alloc);
        self.extents.rollback(snap.extents);
        self.catalog.rollback(snap.catalog);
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
            self.meta.vh.last_mounted_version = LAST_MOUNTED_ATLAS;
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
        let result = self
            .write_header_at(VOLUME_HEADER_OFFSET)
            .and_then(|()| self.target.flush());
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
        self.target.flush()?;
        // Only now are freed blocks let go: no record points at them any more.
        if self.alloc.freed_since_clean() {
            self.write_bitmap(&self.alloc.dirty_pieces())?;
            self.target.flush()?;
        }
        // The volume header.
        let now = self.now();
        let vh = &mut self.meta.vh;
        vh.free_blocks = self.alloc.free_blocks();
        vh.next_allocation = self.alloc.hint();
        vh.write_count = vh.write_count.wrapping_add(1);
        vh.modify_date = now;
        self.sync_state_bits();
        self.write_header_at(VOLUME_HEADER_OFFSET)?;
        self.target.flush()?;
        let regrown = self.meta.alt_pending;
        if regrown {
            self.write_header_at(self.alt_offset)?;
            self.target.flush()?;
            self.meta.alt_pending = false;
        }
        self.alloc.mark_clean();
        self.extents.mark_clean();
        self.catalog.mark_clean();
        if regrown {
            // Best effort: the files are whole now.
            let _ = self.resync_sources();
        }
        // A fresh view of what is now on disk. A failure leaves the old one
        // (stale, not wrong about structure); the next commit tries again.
        if let Ok(fresh) = mount(Arc::clone(source)) {
            *guard = fresh;
        }
        Ok(())
    }

    /// Runs `f`, then commits; any error puts the writer state back.
    fn transact<T>(
        &mut self,
        reader: &RwLock<HfsPlus>,
        source: &Arc<dyn BlockSource>,
        f: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        if self.failed {
            return Err(refuse(FAILED_REASON));
        }
        let snap = self.snapshot();
        let result = f(self).and_then(|value| {
            self.commit(reader, source)
                .map(|()| value)
                .inspect_err(|_| {
                    self.failed = true;
                })
        });
        if result.is_err() {
            self.restore(snap);
        }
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
    /// one: nothing is created there.
    fn in_private(&mut self, folder: &Folder) -> Result<bool> {
        let is_private = |units: &[u16]| {
            units == FILE_PRIVATE_FOLDER.as_slice() || units == DIR_PRIVATE_FOLDER.as_slice()
        };
        if folder.key_parent == ROOT_FOLDER_ID && is_private(&folder.key_units) {
            return Ok(true);
        }
        if folder.key_parent == ROOT_FOLDER_ID || folder.id == ROOT_FOLDER_ID {
            return Ok(false);
        }
        Ok(match self.thread_of(folder.key_parent)? {
            Some(t) => t.parent_id == ROOT_FOLDER_ID && is_private(&t.name),
            None => false,
        })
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
        if parent == ROOT_FOLDER_ID {
            for system in [
                ".HFS+ Private Directory Data\r",
                ".journal",
                ".journal_info_block",
            ] {
                let mut s = Vec::new();
                decompose(system, &mut s);
                if NameCompare::CaseFolding.compare(&units, &s) == Ordering::Equal {
                    return Err(invalid_name(
                        "this name is reserved for the volume's own use",
                    ));
                }
            }
        }
        Ok(units)
    }

    /// Checks `name` for `folder` and that it is free there.
    fn checked_name(&mut self, folder: &Folder, name: &str) -> Result<Vec<u16>> {
        if self.in_private(folder)? {
            return Err(refuse(PRIVATE_REASON));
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

    fn do_create_dir(&mut self, parent: NodeId, name: &str, times: &NewTimes) -> Result<NodeId> {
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
            bsd: Self::new_bsd(MODE_DIR),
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
/// arguments as [`mount_writable`]. The journal option arrives with the
/// journal writer.)
pub fn mount_writable_with(
    target: Arc<dyn BlockTarget>,
    opts: WriteOptions,
) -> Result<HfsPlusWrite> {
    let source: Arc<dyn BlockSource> = target.clone();
    let reader = mount(Arc::clone(&source))?;
    let located = locate(&*source)?;
    if located.wrapped || located.offset != 0 {
        return Err(refuse(
            "the volume is embedded in an HFS wrapper: writing to it is not supported",
        ));
    }
    let mut raw = [0u8; VOLUME_HEADER_LEN];
    source.read_at(VOLUME_HEADER_OFFSET, &mut raw)?;
    let vh = VolumeHeader::parse(&raw).map_err(|_| {
        refuse("the volume header is damaged (only its alternate copy is valid): run First Aid")
    })?;
    let attrs = vh.attributes;
    if attrs & ATTR_HARDWARE_LOCK != 0 {
        return Err(refuse("the volume is locked by hardware"));
    }
    if attrs & ATTR_SOFTWARE_LOCK != 0 {
        return Err(refuse("the volume is locked by software"));
    }
    if attrs & ATTR_JOURNALED != 0 {
        return Err(refuse("journaled volume: writing comes in a later update"));
    }
    if attrs & ATTR_CLEAN == 0 {
        return Err(refuse("not cleanly unmounted: run First Aid"));
    }
    if attrs & ATTR_INCONSISTENT != 0 {
        return Err(refuse(
            "the volume is marked inconsistent (bit 11): run First Aid",
        ));
    }
    if attrs & ATTR_IDS_REUSED != 0 {
        return Err(refuse(
            "the volume reuses catalog node ids (bit 12): writing to it is not supported",
        ));
    }
    if vh.next_catalog_id.checked_add(ID_MARGIN).is_none() {
        return Err(refuse(
            "the volume has almost used every catalog node id: writing to it is not supported",
        ));
    }

    let geometry = Geometry {
        block_size: vh.block_size,
        total_blocks: vh.total_blocks,
    };
    let bs = u64::from(geometry.block_size);
    let volume_len = target.len();
    let area_len = vh
        .volume_bytes()
        .ok_or_else(|| refuse("the volume's size overflows"))?;
    if area_len > volume_len {
        return Err(refuse(
            "the device or image is shorter than the volume's block count says",
        ));
    }
    let alt_offset = volume_len
        .checked_sub(1024)
        .filter(|&a| a >= VOLUME_HEADER_OFFSET.saturating_add(512))
        .ok_or_else(|| refuse("the device or image has no room for the alternate volume header"))?;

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
    let volume = Volume {
        target,
        meta,
        alloc,
        alloc_map,
        extents,
        catalog,
        hfsx,
        opts,
        alt_offset,
        dirty: false,
        failed: false,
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
        let record = u32::try_from(node.0)
            .ok()
            .and_then(|id| reader.catalog.record(id).ok().flatten());
        match meta.kind {
            NodeKind::Directory => {
                let private = u32::try_from(node.0)
                    .ok()
                    .and_then(|id| reader.catalog.thread(id).ok().flatten())
                    .is_some_and(|t| {
                        t.parent_id == ROOT_FOLDER_ID
                            && (t.name == FILE_PRIVATE_FOLDER.as_slice()
                                || t.name == DIR_PRIVATE_FOLDER.as_slice())
                    });
                let hint = if private {
                    no(PRIVATE_REASON)
                } else {
                    no(NOT_YET)
                };
                WriteSupport {
                    create: if private {
                        no(PRIVATE_REASON)
                    } else {
                        Allowed::Yes
                    },
                    rename: hint.clone(),
                    remove: hint,
                    overwrite: no("folders have no data to overwrite"),
                }
            }
            _ => {
                let reason = match record {
                    Some(CatalogRecord::File(f)) if link_of(&f).is_some() => LINK_REASON,
                    Some(CatalogRecord::File(f)) if f.flags & FLAG_LOCKED != 0 => LOCKED_REASON,
                    Some(CatalogRecord::File(f)) if is_compressed(&f) => COMPRESSED_REASON,
                    _ => NOT_YET,
                };
                WriteSupport {
                    create: no("only folders can hold items"),
                    rename: no(reason),
                    remove: no(reason),
                    overwrite: no(reason),
                }
            }
        }
    }

    fn create_dir(&self, parent: NodeId, name: &str, times: &NewTimes) -> Result<NodeId> {
        let mut volume = self.lock();
        volume.transact(&self.reader, &self.source, |v| {
            v.do_create_dir(parent, name, times)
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
        _node: NodeId,
        _data: &mut dyn Read,
        _len: u64,
        _times: &NewTimes,
        _progress: &mut dyn FnMut(u64) -> ControlFlow<()>,
    ) -> Result<()> {
        Err(refuse(NOT_YET))
    }

    fn rename(&self, _node: NodeId, _new_parent: NodeId, _new_name: &str) -> Result<()> {
        Err(refuse(NOT_YET))
    }

    fn remove(&self, _node: NodeId) -> Result<()> {
        Err(refuse(NOT_YET))
    }

    fn check_name(&self, parent: NodeId, name: &str) -> Result<()> {
        let mut volume = self.lock();
        let folder = volume.folder(parent)?;
        volume.checked_name(&folder, name).map(|_| ())
    }

    fn close(&self) -> Result<()> {
        self.lock().close()
    }
}
