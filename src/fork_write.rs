// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The HFS+ fork writer core: new forks.
//!
//! The part of writing a file that does not depend on the catalog: take
//! blocks from the allocator, stream the data into them, and describe the runs
//! the way HFS+ does, with eight extents in the file record and further
//! extents in records of the extents overflow B-tree (key: `keyLength` 10,
//! `forkType`, a pad byte, `fileID`, the fork-relative start block; data: an
//! `HFSPlusExtentRecord` of eight extents). It is the HFS+ twin of
//! `atlas_hfs::fork_write`.
//!
//! Nothing here reaches the disk but the data blocks: the allocator's bitmap
//! pieces and the extents tree's nodes stay in memory until the caller commits
//! them in the order of the design (data, bitmap, nodes, volume header). A
//! failed or cancelled write leaves the allocator and the extents tree exactly
//! as they were; the data blocks it already wrote are free blocks and hold
//! garbage.

use std::cmp::Ordering;
use std::io::Read;
use std::ops::ControlFlow;

use atlas_fs_core::error::{CorruptKind, Corruption, Error, IoContext, Location, Result};
use atlas_fs_core::io::block::BlockTarget;

use crate::alloc::{Allocator, Run};
use crate::btree_write::{TreeWriter, no_growth};
use crate::bytes::{be_u32, u8_at};
use crate::extents::{
    ExtentDescriptor, ExtentRecord, ForkMap, ForkType, Geometry, encode_extent_record,
};

/// Most runs one fork may use (design §3.1). More is "too fragmented".
pub const MAX_RUNS: usize = 512;

/// Extents in a fork descriptor and in an overflow record.
pub const EXTENTS_PER_RECORD: usize = 8;

/// Bytes of an extents overflow key after the length field.
pub const EXTENT_KEY_LEN: usize = 10;

/// Bytes of an extents overflow record's data.
pub const EXTENT_RECORD_LEN: usize = 64;

/// The growth hook of [`write_new_fork`]: asked for `min_bytes` more room in
/// the extents overflow tree file, with the allocator it must take the blocks
/// from (the fork writer holds the allocator, so it hands it on). Returns the
/// tree file's new length in bytes.
pub type GrowWith<'a> = &'a mut dyn FnMut(&mut Allocator, u64) -> Result<u64>;

/// The growth hook for a tree that cannot grow: always `NoSpace`.
pub fn no_growth_with(_alloc: &mut Allocator, min_bytes: u64) -> Result<u64> {
    no_growth(min_bytes)
}

/// Bytes streamed to the target per write.
pub const PIECE: usize = 1 << 20;

/// A fork written by [`write_new_fork`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewFork {
    /// The first eight extents, for the file record.
    pub first: ExtentRecord,
    /// Bytes of data (`logicalSize`).
    pub logical_size: u64,
    /// Blocks held (`totalBlocks`).
    pub total_blocks: u32,
    /// Every run, in fork order. Runs past the eighth are also in the
    /// extents tree writer, eight to a record.
    pub runs: Vec<Run>,
}

fn bad_key(len: usize) -> Error {
    Error::Corrupt(Corruption::new(
        "extents overflow B-tree",
        Location::Unspecified,
        CorruptKind::Truncated {
            needed: EXTENT_KEY_LEN as u64,
            available: u64::try_from(len).unwrap_or(u64::MAX),
        },
    ))
}

/// `(file id, fork type, start block)` of an extents overflow key (the bytes
/// after the length field): the order TN1150 gives.
pub fn parse_extent_key(key: &[u8]) -> Result<(u32, u8, u32)> {
    let parsed = (|| Some((be_u32(key, 2)?, u8_at(key, 0)?, be_u32(key, 6)?)))();
    parsed.ok_or_else(|| bad_key(key.len()))
}

/// Orders extents overflow keys (the bytes after the length field): file id,
/// then fork type, then start block, as the reader seeks. Bytes past the key
/// proper are ignored.
pub fn compare_extent_keys(a: &[u8], b: &[u8]) -> Result<Ordering> {
    Ok(parse_extent_key(a)?.cmp(&parse_extent_key(b)?))
}

/// The runs of a fork map as allocator runs, in fork order.
pub fn runs_of(map: &ForkMap) -> Vec<Run> {
    map.runs()
        .map(|(_, extent)| Run {
            start: extent.start_block,
            count: extent.block_count,
        })
        .collect()
}

fn fork_type_byte(t: ForkType) -> u8 {
    match t {
        ForkType::Data => 0x00,
        ForkType::Resource => 0xFF,
    }
}

/// An extents overflow key: fork type, a pad byte, file id, start block.
pub fn extent_key(file_id: u32, fork_type: ForkType, start_block: u32) -> [u8; EXTENT_KEY_LEN] {
    let [a, b, c, d] = file_id.to_be_bytes();
    let [e, f, g, h] = start_block.to_be_bytes();
    [fork_type_byte(fork_type), 0, a, b, c, d, e, f, g, h]
}

/// The extents of `runs` as an extent record (at most eight; the rest of the
/// record is empty).
pub fn record_of(runs: &[Run]) -> ExtentRecord {
    let mut record = [ExtentDescriptor::default(); EXTENTS_PER_RECORD];
    for (slot, run) in record.iter_mut().zip(runs) {
        *slot = ExtentDescriptor {
            start_block: run.start,
            block_count: run.count,
        };
    }
    record
}

/// The overflow record for `runs` (up to eight), keyed by `first_block`, the
/// fork-relative block it starts at: the key bytes after the length field and
/// the 64 data bytes.
pub fn overflow_record(
    file_id: u32,
    fork_type: ForkType,
    first_block: u32,
    runs: &[Run],
) -> ([u8; EXTENT_KEY_LEN], [u8; EXTENT_RECORD_LEN]) {
    (
        extent_key(file_id, fork_type, first_block),
        encode_extent_record(&record_of(runs)),
    )
}

fn too_big() -> Error {
    Error::unsupported("a size in this operation does not fit the volume's integers")
}

/// Writes a new fork of `len` bytes read from `data`.
///
/// All `ceil(len / block size)` blocks are taken from `alloc` first (at most
/// [`MAX_RUNS`] runs), so a full or too fragmented volume fails before
/// anything is written. The overflow records for runs past the eighth go into
/// `extents` (the extents overflow tree) next, so a full tree fails before any
/// data is written either; `grow` is its growth hook. The data is then
/// streamed to the runs in pieces of [`PIECE`] bytes, the tail of the last
/// block zero-filled, and `progress` gets the bytes done after each piece;
/// `Break` cancels.
///
/// `target` is addressed like the allocation blocks: block `b` at byte
/// `b * block_size`. On any error, including `Cancelled` and a `data` that ends
/// before `len` bytes, the allocator and the extents tree writer are rolled
/// back to the state they had on entry.
#[allow(clippy::too_many_arguments)]
pub fn write_new_fork<C>(
    target: &dyn BlockTarget,
    geometry: Geometry,
    alloc: &mut Allocator,
    extents: &mut TreeWriter<C>,
    file_id: u32,
    fork_type: ForkType,
    data: &mut dyn Read,
    len: u64,
    progress: &mut dyn FnMut(u64) -> ControlFlow<()>,
    grow: GrowWith<'_>,
) -> Result<NewFork>
where
    C: Fn(&[u8], &[u8]) -> Result<Ordering>,
{
    write_new_fork_in(
        target, geometry, alloc, extents, file_id, fork_type, data, len, progress, grow, PIECE,
    )
}

/// [`write_new_fork`] with the piece size given: the bytes streamed to the
/// target per write, rounded up to whole blocks. Tests use small ones to
/// cancel half-way.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn write_new_fork_in<C>(
    target: &dyn BlockTarget,
    geometry: Geometry,
    alloc: &mut Allocator,
    extents: &mut TreeWriter<C>,
    file_id: u32,
    fork_type: ForkType,
    data: &mut dyn Read,
    len: u64,
    progress: &mut dyn FnMut(u64) -> ControlFlow<()>,
    grow: GrowWith<'_>,
    piece: usize,
) -> Result<NewFork>
where
    C: Fn(&[u8], &[u8]) -> Result<Ordering>,
{
    let cp_alloc = alloc.checkpoint();
    let cp_tree = extents.checkpoint();
    let result = write_inner(
        target, geometry, alloc, extents, file_id, fork_type, data, len, progress, grow, piece,
    );
    if result.is_err() {
        alloc.rollback(cp_alloc);
        extents.rollback(cp_tree);
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn write_inner<C>(
    target: &dyn BlockTarget,
    geometry: Geometry,
    alloc: &mut Allocator,
    extents: &mut TreeWriter<C>,
    file_id: u32,
    fork_type: ForkType,
    data: &mut dyn Read,
    len: u64,
    progress: &mut dyn FnMut(u64) -> ControlFlow<()>,
    grow: GrowWith<'_>,
    piece: usize,
) -> Result<NewFork>
where
    C: Fn(&[u8], &[u8]) -> Result<Ordering>,
{
    let bs = u64::from(geometry.block_size);
    if bs == 0 {
        return Err(Error::unsupported("allocation block size is zero"));
    }
    let blocks = len.div_ceil(bs);
    let blocks = u32::try_from(blocks).map_err(|_| Error::NoSpace {
        needed: blocks,
        free: u64::from(alloc.free_blocks()),
        what: "volume full",
    })?;
    let runs = alloc.allocate(blocks, MAX_RUNS)?;

    // The first record is the file record's; the rest go to the tree.
    let mut first = [ExtentDescriptor::default(); EXTENTS_PER_RECORD];
    let mut mapped: u32 = 0;
    for (i, chunk) in runs.chunks(EXTENTS_PER_RECORD).enumerate() {
        if i == 0 {
            first = record_of(chunk);
        } else {
            let (key, record) = overflow_record(file_id, fork_type, mapped, chunk);
            extents.insert(&key, &record, &mut |min| grow(&mut *alloc, min))?;
        }
        for run in chunk {
            mapped = mapped.checked_add(run.count).ok_or_else(too_big)?;
        }
    }

    // The data, a run at a time, in pieces of whole blocks.
    let block = usize::try_from(bs).map_err(|_| too_big())?;
    let piece = piece.max(block).checked_div(block).unwrap_or(1).max(1);
    let piece = piece.checked_mul(block).ok_or_else(too_big)?;
    let mut buf = vec![0u8; piece];
    let mut remaining = len;
    let mut done: u64 = 0;
    for run in &runs {
        let mut at = u64::from(run.start).checked_mul(bs).ok_or_else(too_big)?;
        let mut left = u64::from(run.count).checked_mul(bs).ok_or_else(too_big)?;
        // Bounded: every turn writes at least one block of the run.
        while left > 0 {
            let n = usize::try_from(left).unwrap_or(usize::MAX).min(piece);
            let want = usize::try_from(remaining).unwrap_or(usize::MAX).min(n);
            let (head, tail) = buf
                .get_mut(..n)
                .and_then(|b| b.split_at_mut_checked(want))
                .ok_or_else(too_big)?;
            data.read_exact(head).map_err(|e| {
                Error::io(
                    IoContext::Read {
                        offset: done,
                        len: u64::try_from(want).unwrap_or(u64::MAX),
                    },
                    e,
                )
            })?;
            tail.fill(0);
            let out = buf.get(..n).ok_or_else(too_big)?;
            target.write_at(at, out)?;
            let n64 = u64::try_from(n).unwrap_or(u64::MAX);
            let want64 = u64::try_from(want).unwrap_or(u64::MAX);
            at = at.saturating_add(n64);
            left = left.saturating_sub(n64);
            remaining = remaining.saturating_sub(want64);
            done = done.saturating_add(want64);
            if progress(done).is_break() {
                return Err(Error::Cancelled);
            }
        }
    }
    Ok(NewFork {
        first,
        logical_size: len,
        total_blocks: blocks,
        runs,
    })
}

/// Most overflow records one fork is read through (a guard on a loop that
/// also ends when a record is missing; a fork cannot have more records than
/// extents, and no real fork has a million).
const MAX_OVERFLOW_RECORDS: u32 = 1 << 20;

/// The blocks of a fork as the volume holds them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForkRuns {
    /// Every run, in fork order.
    pub runs: Vec<Run>,
    /// The overflow records read, as extents tree key bytes (after the
    /// length field), in the order read.
    pub overflow_keys: Vec<[u8; EXTENT_KEY_LEN]>,
}

fn bad_fork(file_id: u32, what: &'static str) -> Error {
    Error::Corrupt(Corruption::new(
        "extents overflow B-tree",
        Location::Object(u64::from(file_id)),
        CorruptKind::Other(what),
    ))
}

/// Reads the runs of one fork of file `file_id` from its fork descriptor's
/// eight extents and the overflow records of `extents`, the writer's own view
/// of the tree (so a change made earlier in the same operation is seen).
///
/// The runs must add up to exactly `total_blocks`, and the content must fit
/// them: a record that is missing or adds nothing, a fork with more blocks
/// than its descriptor says, or a `logical_size` past the blocks is `Corrupt`.
/// The loop is bounded by [`MAX_OVERFLOW_RECORDS`] and stops at the first
/// record that is missing.
pub fn read_fork_runs<C>(
    extents: &mut TreeWriter<C>,
    block_size: u32,
    file_id: u32,
    fork_type: ForkType,
    fork: &crate::extents::ForkData,
) -> Result<ForkRuns>
where
    C: Fn(&[u8], &[u8]) -> Result<Ordering>,
{
    let total = u64::from(fork.total_blocks);
    let capacity = total.saturating_mul(u64::from(block_size));
    if fork.logical_size > capacity {
        return Err(bad_fork(
            file_id,
            "the fork's size is more than its blocks hold",
        ));
    }
    let mut runs: Vec<Run> = Vec::new();
    let mut mapped: u64 = 0;
    let mut take = |record: &[ExtentDescriptor], mapped: &mut u64| {
        for extent in record {
            if extent.block_count == 0 {
                break;
            }
            runs.push(Run {
                start: extent.start_block,
                count: extent.block_count,
            });
            *mapped = mapped.saturating_add(u64::from(extent.block_count));
        }
    };
    take(&fork.extents, &mut mapped);
    let mut overflow_keys = Vec::new();
    let mut guard: u32 = 0;
    while mapped < total {
        guard = guard.saturating_add(1);
        if guard > MAX_OVERFLOW_RECORDS {
            return Err(bad_fork(file_id, "fork has too many overflow records"));
        }
        let at = u32::try_from(mapped).map_err(|_| bad_fork(file_id, "fork is too long"))?;
        let key = extent_key(file_id, fork_type, at);
        let data = extents
            .get(&key)?
            .ok_or_else(|| bad_fork(file_id, "an overflow extent record is missing"))?;
        let record = crate::extents::parse_extent_record(&data)
            .ok_or_else(|| bad_fork(file_id, "an overflow extent record is too short"))?;
        let before = mapped;
        take(&record, &mut mapped);
        if mapped == before {
            return Err(bad_fork(file_id, "an overflow extent record is empty"));
        }
        overflow_keys.push(key);
    }
    if mapped != total {
        return Err(bad_fork(
            file_id,
            "the fork's extents do not add up to its block count",
        ));
    }
    Ok(ForkRuns {
        runs,
        overflow_keys,
    })
}

/// Deletes the overflow records named by `keys` (from [`read_fork_runs`]).
pub fn remove_overflow_keys<C>(
    extents: &mut TreeWriter<C>,
    keys: &[[u8; EXTENT_KEY_LEN]],
) -> Result<()>
where
    C: Fn(&[u8], &[u8]) -> Result<Ordering>,
{
    for key in keys {
        extents.delete(key)?;
    }
    Ok(())
}

/// The attributes-tree records of one catalog id, and the blocks their
/// values hold.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AttributeRecords {
    /// The keys of every record (the bytes after the length field), in tree
    /// order.
    pub keys: Vec<Vec<u8>>,
    /// The blocks of every fork-kind (`0x20`) and extents-kind (`0x30`)
    /// record, each extent as stored.
    pub runs: Vec<Run>,
}

fn bad_attr(file_id: u32, what: &'static str) -> Error {
    Error::Corrupt(Corruption::new(
        "attributes B-tree",
        Location::Object(u64::from(file_id)),
        CorruptKind::Other(what),
    ))
}

/// Finds every record of the attributes tree that belongs to `file_id`
/// (inline `0x10`, fork `0x20` and extents `0x30` kinds), for removing the
/// file. Nothing is changed.
///
/// Every record must be one of the three kinds, and for each attribute name
/// the extents of its fork record and its extents records must add up to the
/// block count the fork record states, or the result is `Corrupt` (a record
/// freed on a guess could belong to another file's blocks).
pub fn attribute_records_of<C>(attrs: &mut TreeWriter<C>, file_id: u32) -> Result<AttributeRecords>
where
    C: Fn(&[u8], &[u8]) -> Result<Ordering>,
{
    // The lowest key of the id: empty name, block 0 (pad, id, start, units).
    let [a, b, c, d] = file_id.to_be_bytes();
    let first = [0, 0, a, b, c, d, 0, 0, 0, 0, 0, 0];
    let mut out = AttributeRecords::default();
    // Per name: the block count the fork record states, and the blocks the
    // extents of all its records add up to.
    let mut forks: std::collections::HashMap<Vec<u8>, (Option<u32>, u64)> =
        std::collections::HashMap::new();
    let mut failure: Option<Error> = None;
    attrs.scan_from(&first, &mut |key, data| {
        let (Some(id), Some(units)) = (be_u32(key, 2), crate::bytes::be_u16(key, 10)) else {
            failure = Some(bad_attr(file_id, "an attribute key is too short"));
            return ControlFlow::Break(());
        };
        if id != file_id {
            return ControlFlow::Break(());
        }
        let name = key
            .get(12..12usize.saturating_add(usize::from(units).saturating_mul(2)))
            .map(<[u8]>::to_vec);
        let Some(name) = name else {
            failure = Some(bad_attr(file_id, "an attribute name runs past its key"));
            return ControlFlow::Break(());
        };
        let record_extents = match be_u32(data, 0) {
            Some(0x10) => None,
            Some(0x20) => {
                let fork = data.get(8..).and_then(crate::extents::ForkData::parse);
                let Some(fork) = fork else {
                    failure = Some(bad_attr(file_id, "an attribute fork record is too short"));
                    return ControlFlow::Break(());
                };
                forks.entry(name.clone()).or_default().0 = Some(fork.total_blocks);
                Some(fork.extents)
            }
            Some(0x30) => {
                let record = data.get(8..).and_then(crate::extents::parse_extent_record);
                let Some(record) = record else {
                    failure = Some(bad_attr(
                        file_id,
                        "an attribute extents record is too short",
                    ));
                    return ControlFlow::Break(());
                };
                Some(record)
            }
            _ => {
                failure = Some(bad_attr(
                    file_id,
                    "an attribute record is of an unknown kind",
                ));
                return ControlFlow::Break(());
            }
        };
        if let Some(record) = record_extents {
            let entry = forks.entry(name).or_default();
            for extent in record.iter().take_while(|e| e.block_count != 0) {
                out.runs.push(Run {
                    start: extent.start_block,
                    count: extent.block_count,
                });
                entry.1 = entry.1.saturating_add(u64::from(extent.block_count));
            }
        }
        out.keys.push(key.to_vec());
        ControlFlow::Continue(())
    })?;
    if let Some(e) = failure {
        return Err(e);
    }
    for (stated, mapped) in forks.values() {
        match stated {
            Some(total) if u64::from(*total) == *mapped => {}
            Some(_) => {
                return Err(bad_attr(
                    file_id,
                    "an attribute fork's extents do not add up to its block count",
                ));
            }
            None => {
                return Err(bad_attr(
                    file_id,
                    "an attribute extents record has no fork record",
                ));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extent_keys_order_by_file_then_fork_then_block() {
        let k = |f, t, b| extent_key(f, t, b);
        let order = |a: [u8; 10], b: [u8; 10]| compare_extent_keys(&a, &b).unwrap();
        assert_eq!(
            order(k(4, ForkType::Data, 9), k(5, ForkType::Data, 0)),
            Ordering::Less
        );
        assert_eq!(
            order(k(5, ForkType::Resource, 0), k(5, ForkType::Data, 99)),
            Ordering::Greater
        );
        assert_eq!(
            order(k(5, ForkType::Data, 8), k(5, ForkType::Data, 8)),
            Ordering::Equal
        );
        assert!(compare_extent_keys(&[0; 9], &[0; 10]).is_err());
    }

    #[test]
    fn a_key_is_forktype_pad_fileid_start() {
        let key = extent_key(0x0102_0304, ForkType::Resource, 0x0A0B_0C0D);
        assert_eq!(key, [0xFF, 0, 1, 2, 3, 4, 0x0A, 0x0B, 0x0C, 0x0D]);
    }
}
