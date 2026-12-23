// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The block-bitmap allocator, shared by HFS (the volume bitmap at `drVBMSt`)
//! and HFS+ (the allocation file).
//!
//! The bitmap has one bit per allocation block, most significant bit first
//! within each byte, set when the block is in use. The caller hands over a
//! [`BlockSource`] that is exactly the bitmap bytes: a slice of the device
//! for classic HFS, the allocation file's fork for HFS+. Bits past
//! `total_blocks` in the last byte are ignored on read and never set.
//!
//! The allocator reads the bitmap lazily in 4096-byte pieces and keeps them
//! cached. Changes stay in memory and mark their piece dirty;
//! [`Allocator::dirty_pieces`] gives the caller the bytes to write in the
//! operation's commit and [`Allocator::mark_clean`] says they were written.
//! The allocator never writes by itself.
//!
//! The free count the caller passes in is the volume header's value and is
//! not trusted over the bitmap: `allocate` only ever hands out blocks the
//! bitmap shows as free, and fails with `NoSpace` (changing nothing) when the
//! bitmap runs out before the count says it should.
//!
//! Blocks in `reserved` (the volume header areas, the bitmap itself, the
//! journal, the special files) are never handed out, whatever the bitmap
//! says; [`Allocator::reserved_marked_free`] reports a reserved block the
//! bitmap shows as free, which makes the mount refuse writing.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::collections::BinaryHeap;
use std::collections::btree_map::Entry;
use std::sync::Arc;

use atlas_fs_core::error::{CorruptKind, Corruption, Error, Location, Result};
use atlas_fs_core::io::block::BlockSource;

/// Structure name for errors from the bitmap.
const STRUCTURE: &str = "allocation bitmap";

/// Bytes of bitmap per cached piece.
const PIECE_BYTES: u64 = 4096;

/// A run of consecutive allocation blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Run {
    /// First block of the run.
    pub start: u32,
    /// Number of blocks.
    pub count: u32,
}

/// One cached piece of the bitmap.
struct Piece {
    bytes: Vec<u8>,
    dirty: bool,
}

/// A saved state of an [`Allocator`], for [`Allocator::rollback`].
#[derive(Debug, Clone)]
pub struct Checkpoint {
    epoch: u64,
    log_len: usize,
    free: u32,
    hint: u32,
    dirty: Vec<u64>,
}

/// The block-bitmap allocator. See the module documentation.
pub struct Allocator {
    bitmap: Arc<dyn BlockSource>,
    total_blocks: u32,
    /// Bytes of bitmap that carry bits: `ceil(total_blocks / 8)`.
    bitmap_bytes: u64,
    free: u32,
    hint: u32,
    /// Sorted, non-overlapping, non-adjacent `[start, end)` block ranges, all
    /// inside `total_blocks`.
    reserved: Vec<(u32, u32)>,
    pieces: BTreeMap<u64, Piece>,
    /// Changes since the last `mark_clean`: `(start, count, previous value)`.
    undo: Vec<(u32, u32, bool)>,
    /// Bumped by `mark_clean`, which invalidates older checkpoints.
    epoch: u64,
}

fn out_of_bounds(start: u32, count: u32, total: u32) -> Error {
    Error::OutOfBounds {
        offset: u64::from(start),
        len: u64::from(count),
        size: u64::from(total),
    }
}

fn corrupt(block: u32, what: &'static str) -> Error {
    Corruption::new(
        STRUCTURE,
        Location::Block(u64::from(block)),
        CorruptKind::Other(what),
    )
    .into()
}

/// The bits `[from, to)` of one byte (bit 0 is the most significant), as a
/// mask. `from <= to <= 8`.
fn bit_mask(from: u32, to: u32) -> u8 {
    let high = 0xFFu16.checked_shr(from).unwrap_or(0);
    let low = 0xFFu16.checked_shr(to).unwrap_or(0);
    u8::try_from(high & !low & 0xFF).unwrap_or(0)
}

/// Loads (or finds) the piece `idx` of the bitmap.
fn load<'a>(
    pieces: &'a mut BTreeMap<u64, Piece>,
    bitmap: &dyn BlockSource,
    bitmap_bytes: u64,
    idx: u64,
) -> Result<&'a mut Piece> {
    match pieces.entry(idx) {
        Entry::Occupied(entry) => Ok(entry.into_mut()),
        Entry::Vacant(entry) => {
            let start = idx
                .checked_mul(PIECE_BYTES)
                .ok_or_else(|| corrupt(0, "bitmap piece offset overflows"))?;
            let len = bitmap_bytes.saturating_sub(start).min(PIECE_BYTES);
            let len = usize::try_from(len).map_err(|_| corrupt(0, "bitmap piece too large"))?;
            let mut bytes = vec![0u8; len];
            bitmap.read_at(start, &mut bytes)?;
            Ok(entry.insert(Piece {
                bytes,
                dirty: false,
            }))
        }
    }
}

/// Sets or clears the bits of blocks `[start, start + count)` that fall in
/// `bytes`, the bitmap piece that begins at byte `piece_offset` of the bitmap.
/// Blocks outside the piece are left to the piece that has them.
fn write_bits(bytes: &mut [u8], piece_offset: u64, start: u32, count: u32, value: bool) {
    let first_bit = piece_offset.saturating_mul(8);
    let bits = u64::try_from(bytes.len()).unwrap_or(0).saturating_mul(8);
    let lo = u64::from(start).max(first_bit);
    let hi = u64::from(start)
        .saturating_add(u64::from(count))
        .min(first_bit.saturating_add(bits));
    // Bounded: `hi - lo` is at most the piece's bits, one per turn.
    let mut bit = lo;
    while bit < hi {
        let rel = bit.saturating_sub(first_bit);
        let mask = 0x80u8 >> u32::try_from(rel & 7).unwrap_or(0);
        if let Some(byte) = bytes.get_mut(usize::try_from(rel >> 3).unwrap_or(usize::MAX)) {
            if value {
                *byte |= mask;
            } else {
                *byte &= !mask;
            }
        }
        bit = bit.saturating_add(1);
    }
}

impl Allocator {
    /// An allocator over `bitmap` (the bitmap bytes themselves).
    ///
    /// Fails when the bitmap is shorter than `ceil(total_blocks / 8)` bytes
    /// or `free_blocks > total_blocks`. A `hint` past the end becomes 0.
    /// `reserved` ranges are clipped to `total_blocks`; one whose end
    /// overflows `u32` is an error.
    pub fn new(
        bitmap: Arc<dyn BlockSource>,
        total_blocks: u32,
        free_blocks: u32,
        hint: u32,
        reserved: Vec<Run>,
    ) -> Result<Self> {
        let bitmap_bytes = u64::from(total_blocks).div_ceil(8);
        if bitmap.len() < bitmap_bytes {
            return Err(Error::OutOfBounds {
                offset: 0,
                len: bitmap_bytes,
                size: bitmap.len(),
            });
        }
        if free_blocks > total_blocks {
            return Err(corrupt(
                free_blocks,
                "free block count past the block count",
            ));
        }
        let mut ranges = Vec::with_capacity(reserved.len());
        for run in reserved {
            let end = run
                .start
                .checked_add(run.count)
                .ok_or_else(|| corrupt(run.start, "reserved range overflows"))?;
            let end = end.min(total_blocks);
            if run.start < end {
                ranges.push((run.start, end));
            }
        }
        ranges.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
        for (start, end) in ranges {
            match merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        Ok(Self {
            bitmap,
            total_blocks,
            bitmap_bytes,
            free: free_blocks,
            hint: if hint >= total_blocks { 0 } else { hint },
            reserved: merged,
            pieces: BTreeMap::new(),
            undo: Vec::new(),
            epoch: 0,
        })
    }

    /// The free block count, as tracked from the caller's header value.
    pub fn free_blocks(&self) -> u32 {
        self.free
    }

    /// The next-fit hint (the block after the last allocation).
    pub fn hint(&self) -> u32 {
        self.hint
    }

    /// Whether `block` is marked used in the bitmap. Fails for a block past
    /// `total_blocks`.
    pub fn is_used(&mut self, block: u32) -> Result<bool> {
        if block >= self.total_blocks {
            return Err(out_of_bounds(block, 1, self.total_blocks));
        }
        let byte = u64::from(block >> 3);
        let piece = load(
            &mut self.pieces,
            self.bitmap.as_ref(),
            self.bitmap_bytes,
            byte >> 12,
        )?;
        let offset = usize::try_from(byte & 0xFFF).map_err(|_| corrupt(block, "bad offset"))?;
        let value = piece
            .bytes
            .get(offset)
            .ok_or_else(|| corrupt(block, "bitmap piece is short"))?;
        Ok(value & bit_mask(block & 7, (block & 7).saturating_add(1)) != 0)
    }

    /// The first reserved block the bitmap marks free, if any. The mount
    /// refuses writing when there is one.
    pub fn reserved_marked_free(&mut self) -> Result<Option<u32>> {
        for i in 0..self.reserved.len() {
            let Some(&(start, end)) = self.reserved.get(i) else {
                break;
            };
            let found = self.find_bit(start, end, false)?;
            if found < end {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// Takes `count` blocks: one contiguous run when the bitmap has one
    /// (next-fit from the hint), else the largest free runs until `count` is
    /// covered, at most `max_runs` of them (adjacent runs are merged, so the
    /// result never has more). The runs come back in ascending block order.
    ///
    /// Fails with `NoSpace` before changing anything when the volume has too
    /// few free blocks (`"volume full"`) or they lie in more than `max_runs`
    /// runs (`"too fragmented"`).
    pub fn allocate(&mut self, count: u32, max_runs: usize) -> Result<Vec<Run>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let no_space = |free: u32, what: &'static str| Error::NoSpace {
            needed: u64::from(count),
            free: u64::from(free),
            what,
        };
        if self.free < count {
            return Err(no_space(self.free, "volume full"));
        }
        if max_runs == 0 {
            return Err(no_space(self.free, "too fragmented"));
        }
        let hint = if self.hint >= self.total_blocks {
            0
        } else {
            self.hint
        };
        // The `max_runs` longest runs seen so far (shortest on top); ties keep
        // the lower address.
        let mut longest: BinaryHeap<Reverse<(u32, Reverse<u32>)>> = BinaryHeap::new();
        let mut seen_free: u64 = 0;
        for (from, limit) in [(hint, self.total_blocks), (0, hint)] {
            let mut pos = from;
            while let Some(run) = self.next_free_run(pos, limit)? {
                seen_free = seen_free.saturating_add(u64::from(run.count));
                if run.count >= count {
                    let taken = vec![Run {
                        start: run.start,
                        count,
                    }];
                    self.take(&taken, count);
                    return Ok(taken);
                }
                longest.push(Reverse((run.count, Reverse(run.start))));
                if longest.len() > max_runs {
                    longest.pop();
                }
                // Progress: run.count >= 1 and the run starts at or after pos.
                pos = run
                    .start
                    .checked_add(run.count)
                    .ok_or_else(|| corrupt(run.start, "run end overflows"))?;
            }
        }
        let seen = u32::try_from(seen_free).unwrap_or(u32::MAX);
        if seen_free < u64::from(count) {
            return Err(no_space(seen, "volume full"));
        }
        // Longest first, then lowest address.
        let mut candidates: Vec<Run> = longest
            .into_iter()
            .map(|Reverse((len, Reverse(start)))| Run { start, count: len })
            .collect();
        candidates.sort_unstable_by_key(|r| (Reverse(r.count), r.start));
        let mut remaining = count;
        let mut picked: Vec<Run> = Vec::with_capacity(candidates.len());
        for run in candidates {
            if remaining == 0 {
                break;
            }
            let part = run.count.min(remaining);
            picked.push(Run {
                start: run.start,
                count: part,
            });
            remaining = remaining.saturating_sub(part);
        }
        if remaining != 0 {
            return Err(no_space(seen, "too fragmented"));
        }
        picked.sort_unstable();
        let mut merged: Vec<Run> = Vec::with_capacity(picked.len());
        for run in picked {
            match merged.last_mut() {
                Some(last) if last.start.checked_add(last.count) == Some(run.start) => {
                    last.count = last.count.saturating_add(run.count);
                }
                _ => merged.push(run),
            }
        }
        self.take(&merged, count);
        Ok(merged)
    }

    /// Marks `runs`, blocks something already holds, used. Fails, changing nothing, on a
    /// run outside the volume or a block already marked used.
    pub fn claim(&mut self, runs: &[Run]) -> Result<()> {
        let cp = self.checkpoint();
        let result = self.claim_inner(runs);
        if result.is_err() {
            self.rollback(cp);
        }
        result
    }

    fn claim_inner(&mut self, runs: &[Run]) -> Result<()> {
        for run in runs {
            if run.count == 0 {
                continue;
            }
            let end = run
                .start
                .checked_add(run.count)
                .filter(|&end| end <= self.total_blocks)
                .ok_or_else(|| out_of_bounds(run.start, run.count, self.total_blocks))?;
            let used = self.find_bit(run.start, end, true)?;
            if used < end {
                return Err(corrupt(used, "claiming a block that is already used"));
            }
            self.set_range(run.start, run.count, true)?;
            self.undo.push((run.start, run.count, false));
            self.free = self.free.saturating_sub(run.count);
        }
        Ok(())
    }

    /// Marks `runs` free again. Fails, changing nothing, on a run outside the
    /// volume, a run that touches a reserved block, or a block that is
    /// already free.
    pub fn free(&mut self, runs: &[Run]) -> Result<()> {
        let cp = self.checkpoint();
        let result = self.free_inner(runs);
        if result.is_err() {
            self.rollback(cp);
        }
        result
    }

    fn free_inner(&mut self, runs: &[Run]) -> Result<()> {
        for run in runs {
            if run.count == 0 {
                continue;
            }
            let end = run
                .start
                .checked_add(run.count)
                .filter(|&end| end <= self.total_blocks)
                .ok_or_else(|| out_of_bounds(run.start, run.count, self.total_blocks))?;
            if self
                .reserved
                .iter()
                .any(|&(rs, re)| run.start < re && rs < end)
            {
                return Err(corrupt(run.start, "freeing a reserved block"));
            }
            let clear = self.find_bit(run.start, end, false)?;
            if clear < end {
                return Err(corrupt(clear, "freeing a block that is already free"));
            }
            self.set_range(run.start, run.count, false)?;
            self.undo.push((run.start, run.count, true));
            self.free = self.free.saturating_add(run.count).min(self.total_blocks);
        }
        Ok(())
    }

    /// Bytes in the pieces changed since the last `mark_clean`.
    pub fn dirty_len(&self) -> u64 {
        self.pieces
            .values()
            .filter(|piece| piece.dirty)
            .fold(0u64, |sum, piece| {
                sum.saturating_add(u64::try_from(piece.bytes.len()).unwrap_or(u64::MAX))
            })
    }

    /// The pieces changed since the last `mark_clean`, as `(byte offset in
    /// the bitmap, bytes)`, in ascending offset order. Each piece is at most
    /// 4096 bytes and never reaches past the bits that carry blocks.
    pub fn dirty_pieces(&self) -> Vec<(u64, &[u8])> {
        self.pieces
            .iter()
            .filter(|(_, piece)| piece.dirty)
            .map(|(&idx, piece)| (idx.saturating_mul(PIECE_BYTES), piece.bytes.as_slice()))
            .collect()
    }

    /// Whether any block was taken since the last `mark_clean`.
    pub fn allocated_since_clean(&self) -> bool {
        self.undo
            .iter()
            .any(|&(_, count, previous)| !previous && count > 0)
    }

    /// Whether any block was freed since the last `mark_clean`.
    pub fn freed_since_clean(&self) -> bool {
        self.undo
            .iter()
            .any(|&(_, count, previous)| previous && count > 0)
    }

    /// The dirty pieces as [`Self::dirty_pieces`] gives them, but with every
    /// bit that was set at the last `mark_clean` and has been cleared since
    /// set again: the bitmap with this operation's allocations and without its
    /// frees. A commit writes this first and the real pieces after the trees,
    /// so a crash in between leaks blocks (set but unowned) and never frees a
    /// block a record still points at (design 3.4). The pieces are copies.
    pub fn dirty_pieces_before_frees(&self) -> Vec<(u64, Vec<u8>)> {
        let mut out: Vec<(u64, Vec<u8>)> = self
            .pieces
            .iter()
            .filter(|(_, piece)| piece.dirty)
            .map(|(&idx, piece)| (idx.saturating_mul(PIECE_BYTES), piece.bytes.clone()))
            .collect();
        if !self.freed_since_clean() {
            return out;
        }
        // The bitmap as it was at the last `mark_clean`: the log undone,
        // newest first, on a second copy. Current OR original has every bit
        // set that either has: the freed blocks come back, and nothing else
        // changes (a block taken and freed again within the operation was
        // clear at the start, so it stays clear).
        let mut original: Vec<(u64, Vec<u8>)> = out.clone();
        for &(start, count, previous) in self.undo.iter().rev() {
            for (offset, bytes) in &mut original {
                write_bits(bytes, *offset, start, count, previous);
            }
        }
        for ((_, now), (_, then)) in out.iter_mut().zip(&original) {
            for (n, t) in now.iter_mut().zip(then) {
                *n |= *t;
            }
        }
        out
    }

    /// Says the dirty pieces are written. Older checkpoints stop being valid.
    pub fn mark_clean(&mut self) {
        for piece in self.pieces.values_mut() {
            piece.dirty = false;
        }
        self.undo.clear();
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Saves the bits, the free count and the hint for [`Self::rollback`].
    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            epoch: self.epoch,
            log_len: self.undo.len(),
            free: self.free,
            hint: self.hint,
            dirty: self
                .pieces
                .iter()
                .filter(|(_, piece)| piece.dirty)
                .map(|(&idx, _)| idx)
                .collect(),
        }
    }

    /// Restores the state of `cp`: every bit, the free count, the hint and
    /// which pieces are dirty. A checkpoint from before the last
    /// [`Self::mark_clean`] is stale and does nothing.
    pub fn rollback(&mut self, cp: Checkpoint) {
        if cp.epoch != self.epoch || cp.log_len > self.undo.len() {
            return;
        }
        while self.undo.len() > cp.log_len {
            let Some((start, count, previous)) = self.undo.pop() else {
                break;
            };
            // The pieces were loaded when the change was made and are never
            // evicted, so this cannot need to read; ignoring a read error
            // would only leave the bits as they were.
            let _ = self.set_range(start, count, previous);
        }
        self.free = cp.free;
        self.hint = cp.hint;
        for (idx, piece) in &mut self.pieces {
            piece.dirty = cp.dirty.binary_search(idx).is_ok();
        }
    }

    /// Takes exactly the blocks `[start, start + count)`, which must be free
    /// and not reserved. Tests use it to fragment the free space.
    #[cfg(test)]
    pub(crate) fn allocate_at(&mut self, start: u32, count: u32) -> Result<()> {
        let end = start
            .checked_add(count)
            .filter(|&end| end <= self.total_blocks)
            .ok_or_else(|| out_of_bounds(start, count, self.total_blocks))?;
        if self.reserved.iter().any(|&(rs, re)| start < re && rs < end) {
            return Err(corrupt(start, "taking a reserved block"));
        }
        if self.find_bit(start, end, true)? < end {
            return Err(corrupt(start, "taking a block that is in use"));
        }
        self.take(&[Run { start, count }], count);
        Ok(())
    }

    /// Marks `runs` used, records them and updates the count and the hint.
    /// The runs were found free by the caller's own scan, so the pieces are
    /// loaded.
    fn take(&mut self, runs: &[Run], count: u32) {
        for run in runs {
            if self.set_range(run.start, run.count, true).is_err() {
                // Cannot happen (pieces are cached); keep the log honest.
                continue;
            }
            self.undo.push((run.start, run.count, false));
        }
        self.free = self.free.saturating_sub(count);
        let end = runs
            .last()
            .and_then(|run| run.start.checked_add(run.count))
            .unwrap_or(0);
        self.hint = if end >= self.total_blocks { 0 } else { end };
    }

    /// The first free, non-reserved run that starts in `[from, limit)`,
    /// clipped at `limit`.
    fn next_free_run(&mut self, from: u32, limit: u32) -> Result<Option<Run>> {
        let limit = limit.min(self.total_blocks);
        let mut pos = from;
        // Each pass either returns or moves `pos` past a reserved range.
        for _ in 0..=self.reserved.len() {
            if pos >= limit {
                return Ok(None);
            }
            let start = self.find_bit(pos, limit, false)?;
            if start >= limit {
                return Ok(None);
            }
            let index = self.reserved.partition_point(|&(_, end)| end <= start);
            let mut end = self.find_bit(start, limit, true)?;
            if let Some(&(rs, re)) = self.reserved.get(index) {
                if rs <= start {
                    pos = re;
                    continue;
                }
                end = end.min(rs);
            }
            return Ok(Some(Run {
                start,
                count: end.saturating_sub(start),
            }));
        }
        Ok(None)
    }

    /// The first block in `[from, limit)` whose bit is set (`want_set`) or
    /// clear, or `limit` (clipped to the block count) when there is none.
    /// Skips whole bytes that cannot match.
    fn find_bit(&mut self, from: u32, limit: u32, want_set: bool) -> Result<u32> {
        let limit = limit.min(self.total_blocks);
        let limit64 = u64::from(limit);
        let mut pos = u64::from(from);
        while pos < limit64 {
            let byte = pos >> 3;
            let idx = byte >> 12;
            let piece = load(
                &mut self.pieces,
                self.bitmap.as_ref(),
                self.bitmap_bytes,
                idx,
            )?;
            let first = usize::try_from(byte & 0xFFF).map_err(|_| corrupt(from, "bad offset"))?;
            let tail = piece
                .bytes
                .get(first..)
                .filter(|tail| !tail.is_empty())
                .ok_or_else(|| corrupt(from, "bitmap piece is short"))?;
            let skip = u32::try_from(pos & 7).unwrap_or(0);
            for (i, &raw) in tail.iter().enumerate() {
                let wanted = if want_set { raw } else { !raw };
                let masked = if i == 0 {
                    wanted & bit_mask(skip, 8)
                } else {
                    wanted
                };
                if masked != 0 {
                    let at = byte
                        .checked_add(u64::try_from(i).unwrap_or(u64::MAX))
                        .and_then(|b| b.checked_mul(8))
                        .and_then(|b| b.checked_add(u64::from(masked.leading_zeros())))
                        .ok_or_else(|| corrupt(from, "bit position overflows"))?;
                    return Ok(u32::try_from(at.min(limit64)).unwrap_or(limit));
                }
            }
            // The whole piece from `pos` on held nothing: continue in the next.
            pos = idx
                .checked_add(1)
                .and_then(|next| next.checked_mul(PIECE_BYTES * 8))
                .ok_or_else(|| corrupt(from, "bit position overflows"))?;
        }
        Ok(limit)
    }

    /// Sets or clears the bits of `[start, start + count)`, which must lie
    /// inside the volume, and marks the pieces dirty.
    fn set_range(&mut self, start: u32, count: u32, value: bool) -> Result<()> {
        let end = start
            .checked_add(count)
            .filter(|&end| end <= self.total_blocks)
            .ok_or_else(|| out_of_bounds(start, count, self.total_blocks))?;
        let end = u64::from(end);
        let mut bit = u64::from(start);
        while bit < end {
            let idx = (bit >> 3) >> 12;
            let piece = load(
                &mut self.pieces,
                self.bitmap.as_ref(),
                self.bitmap_bytes,
                idx,
            )?;
            piece.dirty = true;
            let piece_first = idx
                .checked_mul(PIECE_BYTES * 8)
                .ok_or_else(|| corrupt(start, "bit position overflows"))?;
            let piece_bits = u64::try_from(piece.bytes.len())
                .unwrap_or(0)
                .saturating_mul(8);
            let chunk_end = end.min(piece_first.saturating_add(piece_bits));
            if chunk_end <= bit {
                return Err(corrupt(start, "bitmap piece is short"));
            }
            while bit < chunk_end {
                let in_byte = u32::try_from(bit & 7).unwrap_or(0);
                let span = chunk_end
                    .saturating_sub(bit)
                    .min(u64::from(8u32.saturating_sub(in_byte)));
                let to = in_byte.saturating_add(u32::try_from(span).unwrap_or(0));
                let mask = bit_mask(in_byte, to);
                let offset = usize::try_from((bit >> 3) & 0xFFF).unwrap_or(usize::MAX);
                let byte = piece
                    .bytes
                    .get_mut(offset)
                    .ok_or_else(|| corrupt(start, "bitmap piece is short"))?;
                if value {
                    *byte |= mask;
                } else {
                    *byte &= !mask;
                }
                bit = bit.saturating_add(span.max(1));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use atlas_fs_core::io::block::{BlockTarget, MemTarget};

    /// A bitmap target for `total` blocks with the given blocks set.
    fn bitmap(total: u32, used: &[(u32, u32)]) -> Arc<MemTarget> {
        let mut bytes = vec![0u8; usize::try_from(total.div_ceil(8)).unwrap()];
        for &(start, count) in used {
            for b in start..start + count {
                bytes[(b / 8) as usize] |= 0x80 >> (b % 8);
            }
        }
        Arc::new(MemTarget::new(bytes))
    }

    fn alloc(total: u32, used: &[(u32, u32)], reserved: Vec<Run>) -> (Allocator, Arc<MemTarget>) {
        let target = bitmap(total, used);
        let used_count: u32 = used.iter().map(|u| u.1).sum();
        let a = Allocator::new(target.clone(), total, total - used_count, 0, reserved).unwrap();
        (a, target)
    }

    fn bits(a: &mut Allocator, total: u32) -> Vec<bool> {
        (0..total).map(|b| a.is_used(b).unwrap()).collect()
    }

    fn run(start: u32, count: u32) -> Run {
        Run { start, count }
    }

    #[test]
    fn new_validates() {
        let t = bitmap(64, &[]);
        assert!(Allocator::new(t.clone(), 65, 65, 0, vec![]).is_err());
        assert!(Allocator::new(t.clone(), 64, 65, 0, vec![]).is_err());
        assert!(Allocator::new(t.clone(), 64, 64, 0, vec![run(u32::MAX, 2)]).is_err());
        // A hint past the end becomes 0; a reserved range is clipped.
        let a = Allocator::new(t, 64, 64, 99, vec![run(60, 100)]).unwrap();
        assert_eq!(a.hint(), 0);
        assert_eq!(a.reserved, vec![(60, 64)]);
    }

    #[test]
    fn first_allocation_is_one_run_from_the_hint() {
        let (mut a, target) = alloc(100, &[(0, 10)], vec![]);
        let runs = a.allocate(20, 4).unwrap();
        assert_eq!(runs, vec![run(10, 20)]);
        assert_eq!(a.free_blocks(), 70);
        assert_eq!(a.hint(), 30);
        // Next-fit: the following allocation continues after the last one.
        assert_eq!(a.allocate(5, 4).unwrap(), vec![run(30, 5)]);
        assert!(a.is_used(34).unwrap() && !a.is_used(35).unwrap());
        // Nothing is written until the caller does it.
        assert_eq!(target.snapshot()[1], 0xC0);
        let dirty = a.dirty_pieces();
        assert_eq!(dirty.len(), 1);
        assert_eq!(dirty[0].0, 0);
        assert_eq!(dirty[0].1.len(), 13);
        a.mark_clean();
        assert!(a.dirty_pieces().is_empty());
    }

    #[test]
    fn wraps_around_to_blocks_before_the_hint() {
        let (mut a, _t) = alloc(64, &[(10, 54)], vec![]);
        a.hint = 40;
        assert_eq!(a.allocate(5, 2).unwrap(), vec![run(0, 5)]);
        assert_eq!(a.hint(), 5);
    }

    #[test]
    fn full_bitmap_is_no_space_and_changes_nothing() {
        let (mut a, _t) = alloc(64, &[(0, 64)], vec![]);
        match a.allocate(1, 4) {
            Err(Error::NoSpace {
                needed: 1,
                free: 0,
                what: "volume full",
            }) => {}
            other => panic!("{other:?}"),
        }
        assert_eq!(a.free_blocks(), 0);
        assert!(a.dirty_pieces().is_empty());
        assert!(a.allocate(0, 4).unwrap().is_empty());
    }

    #[test]
    fn header_count_is_not_trusted_over_the_bitmap() {
        // The header claims 10 free blocks but the bitmap has none.
        let t = bitmap(64, &[(0, 64)]);
        let mut a = Allocator::new(t, 64, 10, 0, vec![]).unwrap();
        assert!(matches!(
            a.allocate(5, 4),
            Err(Error::NoSpace {
                what: "volume full",
                ..
            })
        ));
        assert_eq!(a.free_blocks(), 10);
        assert!(a.dirty_pieces().is_empty());
        // And never a used block when some are free.
        let t = bitmap(64, &[(0, 60)]);
        let mut a = Allocator::new(t, 64, 64, 0, vec![]).unwrap();
        assert_eq!(a.allocate(4, 1).unwrap(), vec![run(60, 4)]);
    }

    #[test]
    fn one_block_holes_and_the_run_cap() {
        // Free blocks: 1, 3, 5, 7 (every other block of 0..8 is used).
        let used = [(0, 1), (2, 1), (4, 1), (6, 1), (8, 56)];
        let (mut a, _t) = alloc(64, &used, vec![]);
        let before = bits(&mut a, 64);
        // Four holes cannot satisfy a cap of three ...
        match a.allocate(4, 3) {
            Err(Error::NoSpace {
                needed: 4,
                what: "too fragmented",
                ..
            }) => {}
            other => panic!("{other:?}"),
        }
        assert_eq!(bits(&mut a, 64), before);
        assert_eq!(a.free_blocks(), 4);
        assert!(a.dirty_pieces().is_empty());
        // ... but three blocks fit in three runs, four in four.
        let runs = a.allocate(3, 3).unwrap();
        assert_eq!(runs.len(), 3);
        let (mut b, _t) = alloc(64, &used, vec![]);
        let runs = b.allocate(4, 4).unwrap();
        assert_eq!(runs, vec![run(1, 1), run(3, 1), run(5, 1), run(7, 1)]);
        assert_eq!(b.free_blocks(), 0);
        // Asking for more than exists is "volume full", not "fragmented".
        let (mut c, _t) = alloc(64, &used, vec![]);
        assert!(matches!(
            c.allocate(5, 8),
            Err(Error::NoSpace {
                what: "volume full",
                ..
            })
        ));
    }

    #[test]
    fn largest_runs_are_taken_first_and_adjacent_runs_merge() {
        // Free: 2..4 (2), 6..11 (5), 13..14 (1), 16..24 (8).
        let used = [(0, 2), (4, 2), (11, 2), (14, 2), (24, 40)];
        let (mut a, _t) = alloc(64, &used, vec![]);
        // 12 blocks: no single run; the 8 and the 5 are the largest.
        let runs = a.allocate(12, 2).unwrap();
        assert_eq!(runs.iter().map(|r| r.count).sum::<u32>(), 12);
        assert_eq!(runs, vec![run(6, 4), run(16, 8)]);
        assert_eq!(a.free_blocks(), 16 - 12);
    }

    #[test]
    fn reserved_blocks_are_never_handed_out() {
        // The bitmap wrongly shows 10..20 free, but they are reserved.
        let (mut a, _t) = alloc(32, &[(0, 10), (20, 12)], vec![run(10, 10)]);
        assert_eq!(a.reserved_marked_free().unwrap(), Some(10));
        assert!(matches!(
            a.allocate(1, 4),
            Err(Error::NoSpace {
                what: "volume full",
                ..
            })
        ));
        // With a free block beside the reserved range, only that is handed out.
        let (mut a, _t) = alloc(32, &[(0, 10), (21, 11)], vec![run(10, 10)]);
        assert_eq!(a.allocate(1, 4).unwrap(), vec![run(20, 1)]);
        // A reserved block that the bitmap shows used is fine.
        let (mut a, _t) = alloc(32, &[(0, 32)], vec![run(0, 4)]);
        assert_eq!(a.reserved_marked_free().unwrap(), None);
        // A free run that straddles a reserved range is cut at it.
        let (mut a, _t) = alloc(32, &[], vec![run(8, 8)]);
        a.hint = 4;
        assert_eq!(a.allocate(6, 4).unwrap(), vec![run(16, 6)]);
        let runs = a.allocate(3, 1).unwrap();
        assert_eq!(runs, vec![run(22, 3)]);
        let (mut a, _t) = alloc(32, &[], vec![run(8, 8)]);
        a.hint = 4;
        let runs = a.allocate(20, 4).unwrap();
        assert!(runs.iter().all(|r| r.start + r.count <= 8 || r.start >= 16));
        assert_eq!(runs.iter().map(|r| r.count).sum::<u32>(), 20);
    }

    #[test]
    fn free_errors_do_not_panic_or_change_anything() {
        let (mut a, _t) = alloc(64, &[(0, 16)], vec![run(0, 4)]);
        let before = bits(&mut a, 64);
        let free = a.free_blocks();
        // Already free (second run of the call), out of range, overflow, reserved.
        assert!(a.free(&[run(4, 4), run(16, 1)]).is_err());
        assert!(a.free(&[run(60, 5)]).is_err());
        assert!(a.free(&[run(u32::MAX, 2)]).is_err());
        assert!(a.free(&[run(2, 4)]).is_err());
        // The same run twice in one call is a double free.
        assert!(a.free(&[run(8, 2), run(9, 2)]).is_err());
        assert_eq!(bits(&mut a, 64), before);
        assert_eq!(a.free_blocks(), free);
        assert!(a.dirty_pieces().is_empty());
        a.free(&[run(4, 4), run(8, 0)]).unwrap();
        assert_eq!(a.free_blocks(), free + 4);
        assert!(!a.is_used(4).unwrap() && a.is_used(8).unwrap());
    }

    #[test]
    fn checkpoint_rollback_restores_every_bit() {
        let (mut a, _t) = alloc(100, &[(0, 10), (50, 5)], vec![]);
        a.mark_clean();
        let before = bits(&mut a, 100);
        let (free, hint) = (a.free_blocks(), a.hint());
        let cp = a.checkpoint();
        let runs = a.allocate(30, 4).unwrap();
        a.free(&runs[..1]).unwrap();
        a.allocate(7, 4).unwrap();
        assert_ne!(bits(&mut a, 100), before);
        assert!(!a.dirty_pieces().is_empty());
        a.rollback(cp);
        assert_eq!(bits(&mut a, 100), before);
        assert_eq!((a.free_blocks(), a.hint()), (free, hint));
        assert!(a.dirty_pieces().is_empty());
        // A stale checkpoint (before a mark_clean) is ignored.
        let stale = a.checkpoint();
        a.allocate(3, 4).unwrap();
        a.mark_clean();
        let after = bits(&mut a, 100);
        a.rollback(stale);
        assert_eq!(bits(&mut a, 100), after);
    }

    #[test]
    fn before_frees_keeps_freed_bits_set_and_the_flags_follow_the_log() {
        // 100,000 blocks: the frees and takes below touch two pieces.
        let total = 100_000;
        let (mut a, _t) = alloc(total, &[(0, 40_000)], vec![]);
        assert!(!a.allocated_since_clean() && !a.freed_since_clean());
        assert!(a.dirty_pieces_before_frees().is_empty());

        // Only a take: the same bytes as `dirty_pieces`.
        let taken = a.allocate(10, 1).unwrap();
        assert_eq!(taken, vec![run(40_000, 10)]);
        assert!(a.allocated_since_clean() && !a.freed_since_clean());
        let plain: Vec<(u64, Vec<u8>)> = a
            .dirty_pieces()
            .into_iter()
            .map(|(o, b)| (o, b.to_vec()))
            .collect();
        assert_eq!(a.dirty_pieces_before_frees(), plain);
        a.mark_clean();
        assert!(!a.allocated_since_clean() && !a.freed_since_clean());

        // A free across the 32,768-block piece edge plus a take elsewhere,
        // and a block taken and freed again within the operation.
        a.free(&[run(32_760, 20)]).unwrap();
        let fresh = a.allocate(5, 1).unwrap();
        assert_eq!(fresh, vec![run(40_010, 5)]);
        let temp = a.allocate(3, 1).unwrap();
        a.free(&temp).unwrap();
        assert!(a.allocated_since_clean() && a.freed_since_clean());
        let before = a.dirty_pieces_before_frees();
        let after: Vec<(u64, Vec<u8>)> = a
            .dirty_pieces()
            .into_iter()
            .map(|(o, b)| (o, b.to_vec()))
            .collect();
        assert_eq!(before.len(), after.len());
        let bit = |pieces: &[(u64, Vec<u8>)], block: u32| {
            let byte = u64::from(block / 8);
            let (offset, bytes) = pieces
                .iter()
                .rev()
                .find(|(o, _)| *o <= byte)
                .expect("a piece");
            bytes[usize::try_from(byte - offset).unwrap()] & (0x80 >> (block % 8)) != 0
        };
        for block in 32_760..32_780 {
            assert!(
                bit(&before, block),
                "freed block {block} is set before the frees"
            );
            assert!(!bit(&after, block), "freed block {block} is clear after");
        }
        for block in 40_000..40_015 {
            assert!(bit(&before, block) && bit(&after, block));
        }
        // Taken and freed again: clear at the start, clear in both.
        for block in 40_015..40_018 {
            assert!(!bit(&before, block) && !bit(&after, block));
        }
        // Bits nothing touched are the same.
        assert!(bit(&before, 100) && bit(&before, 20_000));
        // The two images differ only in the freed run.
        let differing: usize = before
            .iter()
            .zip(&after)
            .map(|((_, x), (_, y))| x.iter().zip(y).filter(|(p, q)| p != q).count())
            .sum();
        assert!(differing > 0 && differing <= 4);
        // Rolling the operation back leaves no flags behind.
        a.mark_clean();
        assert!(!a.freed_since_clean());
    }

    #[test]
    fn total_not_a_multiple_of_eight() {
        // 13 blocks: the last byte's low 3 bits are padding, set to 1 on disk.
        let target = Arc::new(MemTarget::new(vec![0x00, 0b0000_0111]));
        let mut a = Allocator::new(target.clone(), 13, 13, 0, vec![]).unwrap();
        assert_eq!(a.allocate(13, 1).unwrap(), vec![run(0, 13)]);
        assert!(matches!(
            a.allocate(1, 1),
            Err(Error::NoSpace {
                what: "volume full",
                ..
            })
        ));
        assert!(a.is_used(12).unwrap());
        assert!(a.is_used(13).is_err());
        let dirty = a.dirty_pieces();
        let bytes = dirty[0].1;
        assert_eq!(bytes, &[0xFF, 0b1111_1000 | 0b0000_0111]);
        // Padding bits are never set by us: freeing and allocating leaves them.
        let target = Arc::new(MemTarget::new(vec![0x00, 0x00]));
        let mut a = Allocator::new(target, 13, 13, 0, vec![]).unwrap();
        a.allocate(13, 1).unwrap();
        assert_eq!(a.dirty_pieces()[0].1, &[0xFF, 0b1111_1000]);
        a.free(&[run(8, 5)]).unwrap();
        assert_eq!(a.dirty_pieces()[0].1, &[0xFF, 0x00]);
        // A bitmap that is too short is refused.
        let short = Arc::new(MemTarget::new(vec![0x00]));
        assert!(Allocator::new(short, 13, 13, 0, vec![]).is_err());
    }

    #[test]
    fn works_across_piece_boundaries() {
        // 100,000 blocks: 12,500 bitmap bytes, 4 pieces.
        let total = 100_000;
        let (mut a, target) = alloc(total, &[(0, 32_760)], vec![]);
        let runs = a.allocate(10, 2).unwrap();
        assert_eq!(runs, vec![run(32_760, 10)]);
        // A run that crosses the 32768-block piece edge.
        assert!(a.is_used(32_768).unwrap());
        assert!(!a.is_used(32_770).unwrap());
        let big = a.allocate(40_000, 1).unwrap();
        assert_eq!(big, vec![run(32_770, 40_000)]);
        let offsets: Vec<u64> = a.dirty_pieces().iter().map(|d| d.0).collect();
        assert_eq!(offsets, vec![0, 4096, 8192]);
        // Write the dirty pieces back and read them as a fresh allocator.
        for (offset, bytes) in a.dirty_pieces() {
            target.write_at(offset, bytes).unwrap();
        }
        a.mark_clean();
        let mut b = Allocator::new(target, total, a.free_blocks(), a.hint(), vec![]).unwrap();
        assert!(b.is_used(72_769).unwrap() && !b.is_used(72_770).unwrap());
        assert_eq!(b.allocate(1, 1).unwrap(), vec![run(72_770, 1)]);
    }

    #[test]
    fn unreadable_bitmap_is_an_error() {
        // The source is shorter than the pieces it is asked for after open.
        struct Failing;
        impl BlockSource for Failing {
            fn len(&self) -> u64 {
                64
            }
            fn sector_size(&self) -> u32 {
                512
            }
            fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
                Err(Error::OutOfBounds {
                    offset,
                    len: buf.len() as u64,
                    size: 0,
                })
            }
        }
        let mut a = Allocator::new(Arc::new(Failing), 64, 64, 0, vec![]).unwrap();
        assert!(a.allocate(1, 1).is_err());
        assert!(a.is_used(0).is_err());
        assert_eq!(a.free_blocks(), 64);
    }
}
