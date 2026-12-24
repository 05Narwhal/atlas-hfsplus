// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The HFS+ journal transaction writer: the inverse of the replay in
//! [`crate::journal`].
//!
//! A writable mount of a journaled volume does not write its metadata where
//! it belongs. It collects every metadata write of an operation (the bitmap
//! pieces, the dirty B-tree nodes, the volume header) and hands the list to a
//! [`JournalWriter`], which makes one transaction of it (design 3.5):
//!
//! 1. the transaction goes into the journal at `end` (block list headers of
//!    `blhdr_size` bytes, each followed by its blocks), and the target is
//!    flushed;
//! 2. the journal header gets the new `end` and `sequence_num` (and its
//!    checksum), and the target is flushed: the transaction is durable;
//! 3. every block is written where it belongs, and the target is flushed;
//! 4. the journal header gets `start = end`, and the target is flushed.
//!
//! A crash before step 2 leaves the volume as it was (the journal is empty);
//! from step 2 on it is replayed, by macOS and by [`crate::journal::open`],
//! to what the transaction holds. Nothing in between exists.
//!
//! The journal is in the byte order its header's magic gives; blocks are
//! `jhdr_size` bytes, so a write that is not aligned to it (the volume header
//! is 512 bytes at 1024, `jhdr_size` may be 4096) is widened to whole blocks
//! with the bytes around it taken from the target, overlaid with the earlier
//! writes of the same transaction. Overlapping writes merge and the later one
//! wins. Adjacent blocks share one `block_info` (up to 64 KiB). After the last
//! block list the writer zeroes the first 32 bytes at the new `end`, so that
//! stale block lists of an earlier lap, which the replay would otherwise keep
//! walking into (xnu does the same past `end`), end the walk there.
//!
//! The writer only works on an empty journal (`start == end`), which a
//! writable mount checks and every transaction leaves. Everything it reads
//! from the disk is validated first; a journal it cannot write is a refusal
//! ([`Error::ReadOnly`]) with a reason.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use atlas_fs_core::error::{Error, Result};
use atlas_fs_core::io::block::{BlockSource, BlockTarget, check_range};

use crate::bytes::{be_u32, be_u64};
use crate::journal::{
    BLHDR_CHECKSUM_FIELD, BLHDR_LEN, BLOCK_INFO_LEN, CHECK_CHECKSUMS, FIRST_HEADER,
    HEADER_CHECKSUM_FIELD, HEADER_CHECKSUM_LEN, HEADER_LEN, Header, JIB_IN_FS, JIB_LEN,
    JIB_NEED_INIT, JIB_ON_OTHER_DEVICE, JOURNAL_ALIGN, JournalState, MAGIC, Order, block_checksum,
};
use crate::volume_header::VolumeHeader;

/// Why a journal that has transactions in it is not written.
pub(crate) const REPLAY_REASON: &str =
    "the journal needs replaying: connect to a Mac, or let Disk Atlas open it read-only";
/// Why a journal on another device is not written.
const EXTERNAL_REASON: &str =
    "the journal is on another device (or not in this volume): writing to it is not supported";
/// Why a journal that is to be initialised cannot be.
const INIT_REASON: &str =
    "the journal has not been initialised and its place or size does not allow it: run First Aid";
/// The `endian` word of a journal header, as written by the machine.
const ENDIAN_MARK: u32 = 0x1234_5678;
/// The largest block list header an initialised journal gets (macOS's).
const INIT_BLHDR: u64 = 16 * 1024;

/// Most bytes one `block_info` covers.
const MAX_ENTRY: u64 = 64 * 1024;
/// Bytes zeroed after a transaction, at the new `end`.
const TAIL: usize = BLHDR_LEN;

fn refuse(reason: impl Into<Cow<'static, str>>) -> Error {
    Error::ReadOnly {
        reason: reason.into(),
    }
}

fn refusal_damaged(what: &str, e: &Error) -> Error {
    refuse(format!("the {what} is damaged: {e}"))
}

/// Writes `v` at `at` in the journal's byte order; out of range does nothing
/// (every buffer here is built by this module, at a size it checked).
fn put32(order: Order, b: &mut [u8], at: usize, v: u32) {
    let bytes = match order {
        Order::Big => v.to_be_bytes(),
        Order::Little => v.to_le_bytes(),
    };
    if let Some(slot) = at.checked_add(4).and_then(|end| b.get_mut(at..end)) {
        slot.copy_from_slice(&bytes);
    }
}

fn put16(order: Order, b: &mut [u8], at: usize, v: u16) {
    let bytes = match order {
        Order::Big => v.to_be_bytes(),
        Order::Little => v.to_le_bytes(),
    };
    if let Some(slot) = at.checked_add(2).and_then(|end| b.get_mut(at..end)) {
        slot.copy_from_slice(&bytes);
    }
}

fn put64(order: Order, b: &mut [u8], at: usize, v: u64) {
    let bytes = match order {
        Order::Big => v.to_be_bytes(),
        Order::Little => v.to_le_bytes(),
    };
    if let Some(slot) = at.checked_add(8).and_then(|end| b.get_mut(at..end)) {
        slot.copy_from_slice(&bytes);
    }
}

fn len64(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// A [`BlockTarget`] that records every write instead of making it, and reads
/// through to the target it wraps. A commit builds its metadata writes with
/// it; the journal turns them into a transaction.
pub(crate) struct Recorder {
    inner: Arc<dyn BlockTarget>,
    writes: Mutex<Vec<(u64, Vec<u8>)>>,
}

impl Recorder {
    pub(crate) fn new(inner: Arc<dyn BlockTarget>) -> Self {
        Self {
            inner,
            writes: Mutex::new(Vec::new()),
        }
    }

    /// The writes recorded so far, in order; the recorder is empty after.
    pub(crate) fn take(&self) -> Vec<(u64, Vec<u8>)> {
        std::mem::take(&mut *self.writes.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl BlockSource for Recorder {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn sector_size(&self) -> u32 {
        self.inner.sector_size()
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.inner.read_at(offset, buf)
    }
}

impl BlockTarget for Recorder {
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<()> {
        check_range(offset, buf.len(), self.inner.len())?;
        self.writes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((offset, buf.to_vec()));
        Ok(())
    }

    fn flush(&self) -> Result<()> {
        Ok(())
    }
}

/// An encoded transaction, ready to be applied.
#[derive(Debug)]
pub(crate) struct Transaction {
    /// Block lists, their blocks, then [`TAIL`] zero bytes: written at the
    /// journal's `end`, wrapping at its size.
    ring: Vec<u8>,
    /// Where each block belongs: device byte and its bytes, in block order.
    blocks: Vec<(u64, Vec<u8>)>,
    /// `end` after the transaction.
    new_end: u64,
    /// The `sequence_num` the header gets.
    next_sequence: u32,
}

#[cfg(test)]
impl Transaction {
    /// `end` after the transaction.
    pub(crate) fn new_end(&self) -> u64 {
        self.new_end
    }

    /// `block_info` entries (not block lists, not disk blocks).
    pub(crate) fn block_count(&self) -> usize {
        self.blocks.len()
    }
}

/// The journal of a volume, as a writer sees it.
pub(crate) struct JournalWriter {
    /// Device byte of the journal header.
    base: u64,
    /// The journal header as the disk has it (and as the writer left it).
    header: Header,
    /// The journal header's block: `jhdr_size` bytes, patched and written
    /// back whole.
    block: Vec<u8>,
    /// The last mount journaled, so the journal is the one macOS uses.
    live: bool,
    /// The journal is stale (last mounted by a non-journaling implementation)
    /// and not empty: it must be reset before `'HFSJ'` is written.
    stale: bool,
    /// The journal info block says the journal is still to be initialised:
    /// its device byte. [`reset`](Self::reset) writes the header and then
    /// clears the flag.
    init: Option<u64>,
    /// Tests: pretend the ring has only this much room.
    #[cfg(test)]
    room: Option<u64>,
}

impl JournalWriter {
    /// Opens the journal of `vh`'s volume (which starts at byte 0 of
    /// `source`, and whose replay the reader's mount left as `replay`) for writing, or says with [`Error::ReadOnly`] why it cannot
    /// be written: no journal info block, a journal that is to be
    /// initialised, on another device, damaged, in an old format, one that
    /// needs replaying. Reads only.
    pub(crate) fn open(
        source: &Arc<dyn BlockSource>,
        vh: &VolumeHeader,
        replay: &JournalState,
    ) -> Result<Self> {
        if vh.journal_info_block == 0 {
            return Err(refuse(
                "the volume is marked journaled but names no journal info block: run First Aid",
            ));
        }
        let bs = u64::from(vh.block_size);
        let volume_len = vh
            .volume_bytes()
            .map_or(source.len(), |v| v.min(source.len()));
        let jib_at = u64::from(vh.journal_info_block)
            .checked_mul(bs)
            .filter(|at| at.saturating_add(JIB_LEN as u64) <= volume_len)
            .ok_or_else(|| {
                refuse("the journal info block lies outside the volume: run First Aid")
            })?;
        let mut jib = [0u8; JIB_LEN];
        source.read_at(jib_at, &mut jib)?;
        let flags = be_u32(&jib, 0).unwrap_or(0);
        let offset = be_u64(&jib, 36).unwrap_or(0);
        let size = be_u64(&jib, 44).unwrap_or(0);
        if flags & JIB_IN_FS == 0 || flags & JIB_ON_OTHER_DEVICE != 0 {
            return Err(refuse(EXTERNAL_REASON));
        }
        if offset.checked_add(size).is_none_or(|end| end > volume_len) {
            return Err(refuse(
                "the journal info block puts the journal outside the volume: run First Aid",
            ));
        }
        if flags & JIB_NEED_INIT != 0 {
            // Nothing was ever written to it, so there is nothing to replay
            // and it covers no interrupted change.
            return Self::uninitialised(source, offset, size, jib_at);
        }
        // The journal's own header first: a damaged one says so.
        let live = vh.last_mounted_journaled();
        let writer = Self::open_region(source, offset, size, live)?;
        // What the reader's replay makes of it: anything but an empty journal
        // is not written (design 3.3).
        match replay {
            JournalState::Clean => {}
            JournalState::NotReplayed { reason } => {
                return Err(refuse(format!("{REPLAY_REASON} ({reason})")));
            }
            _ => return Err(refuse(REPLAY_REASON)),
        }
        if live && writer.header.start != writer.header.end {
            // The reader said Clean, the header says otherwise.
            return Err(refuse(REPLAY_REASON));
        }
        Ok(writer)
    }

    /// The journal of `size` bytes at device byte `base`: its header is
    /// parsed and every limit this writer relies on is checked.
    pub(crate) fn open_region(
        source: &Arc<dyn BlockSource>,
        base: u64,
        size: u64,
        live: bool,
    ) -> Result<Self> {
        let mut raw = [0u8; HEADER_LEN];
        if size < len64(HEADER_LEN) {
            return Err(refuse("the journal is too small to hold a header"));
        }
        source.read_at(base, &mut raw)?;
        Self::from_header(source, base, size, &raw, live)
    }

    /// The journal of an uninitialised region, with the header a first mount
    /// gives it: empty, in blocks of the device's sector size. Reads only.
    fn uninitialised(
        source: &Arc<dyn BlockSource>,
        base: u64,
        size: u64,
        jib_at: u64,
    ) -> Result<Self> {
        let jhdr = u64::from(source.sector_size()).max(JOURNAL_ALIGN);
        if !base.is_multiple_of(jhdr) || !size.is_multiple_of(jhdr) || jhdr > 65536 {
            return Err(refuse(INIT_REASON));
        }
        // No more blocks in a list than the journal has, as macOS checks.
        let blhdr = INIT_BLHDR.min(
            size.checked_div(jhdr)
                .unwrap_or(0)
                .saturating_mul(BLOCK_INFO_LEN),
        );
        let blhdr = blhdr.saturating_sub(blhdr.checked_rem(jhdr).unwrap_or(0));
        if blhdr == 0 {
            return Err(refuse(INIT_REASON));
        }
        let order = Order::Little;
        let mut block = vec![0u8; usize::try_from(jhdr).map_err(|_| refuse(INIT_REASON))?];
        put32(order, &mut block, 0, MAGIC);
        put32(order, &mut block, 4, ENDIAN_MARK);
        put64(order, &mut block, 8, jhdr);
        put64(order, &mut block, 16, jhdr);
        put64(order, &mut block, 24, size);
        put32(order, &mut block, 32, u32::try_from(blhdr).unwrap_or(0));
        put32(order, &mut block, 40, u32::try_from(jhdr).unwrap_or(0));
        put32(order, &mut block, 44, 1);
        let raw: [u8; HEADER_LEN] = block
            .first_chunk()
            .copied()
            .ok_or_else(|| refuse(INIT_REASON))?;
        let header = Header::parse(&raw, size).map_err(|_| refuse(INIT_REASON))?;
        base.checked_add(size)
            .filter(|e| *e <= source.len())
            .ok_or_else(|| refuse(INIT_REASON))?;
        Ok(Self {
            base,
            header,
            block,
            live: false,
            stale: false,
            init: Some(jib_at),
            #[cfg(test)]
            room: None,
        })
    }

    /// [`Self::open_region`] once the header bytes are read.
    fn from_header(
        source: &Arc<dyn BlockSource>,
        base: u64,
        size: u64,
        raw: &[u8; HEADER_LEN],
        live: bool,
    ) -> Result<Self> {
        let header = Header::parse(raw, size).map_err(|e| refusal_damaged("journal header", &e))?;
        if header.old_magic {
            return Err(refuse(
                "the journal uses the old header format: writing to it is not supported",
            ));
        }
        if header.size % JOURNAL_ALIGN != 0 || header.blhdr_size % JOURNAL_ALIGN != 0 {
            return Err(refuse(
                "the journal's size or block list header size is not a multiple of 512: writing to it is not supported",
            ));
        }
        let max_blocks = (header.blhdr_size / BLOCK_INFO_LEN).saturating_sub(1);
        if max_blocks < 2 || max_blocks > u64::from(u16::MAX) {
            return Err(refuse(
                "the journal's block list header has no room for blocks, or too much: writing to it is not supported",
            ));
        }
        let jhdr = usize::try_from(header.jhdr_size)
            .map_err(|_| refuse("the journal's block size is too large"))?;
        let mut block = vec![0u8; jhdr];
        base.checked_add(header.jhdr_size)
            .filter(|e| *e <= source.len())
            .ok_or_else(|| refuse("the journal header block lies outside the volume"))?;
        source.read_at(base, &mut block)?;
        let stale = !live && header.start != header.end;
        Ok(Self {
            base,
            header,
            block,
            live,
            stale,
            init: None,
            #[cfg(test)]
            room: None,
        })
    }

    /// Whether the last mount journaled, so the journal is current.
    pub(crate) fn is_live(&self) -> bool {
        self.live
    }

    /// Whether the journal holds stale transactions, or no header yet, so
    /// [`reset`](Self::reset) must run before `'HFSJ'` is written.
    pub(crate) fn needs_reset(&self) -> bool {
        self.stale || self.init.is_some()
    }

    /// The journal header as the writer last left it, for tests.
    #[cfg(test)]
    pub(crate) fn header(&self) -> Header {
        self.header
    }

    /// Tests: the ring has only `bytes` of room (`None`: all of it).
    #[cfg(test)]
    pub(crate) fn limit_room(&mut self, bytes: Option<u64>) {
        self.room = bytes;
    }

    /// Bytes of ring a transaction may fill.
    pub(crate) fn room(&self) -> u64 {
        #[cfg(test)]
        if let Some(room) = self.room {
            return room.min(self.lap());
        }
        self.lap()
    }

    /// Bytes of ring a transaction can use (the ring's length).
    fn lap(&self) -> u64 {
        self.header.size.saturating_sub(self.header.jhdr_size)
    }

    /// The ring position `n` bytes after `pos` (`n` at most one lap).
    fn advance(&self, pos: u64, n: u64) -> u64 {
        let next = pos.saturating_add(n);
        if next >= self.header.size {
            next.saturating_sub(self.lap())
        } else {
            next
        }
    }

    /// Writes the journal header block with the given pointers.
    fn write_header(
        &self,
        target: &dyn BlockTarget,
        start: u64,
        end: u64,
        sequence: u32,
    ) -> Result<()> {
        let order = self.header.order;
        let mut block = self.block.clone();
        put64(order, &mut block, 8, start);
        put64(order, &mut block, 16, end);
        put32(order, &mut block, 44, sequence);
        put32(order, &mut block, HEADER_CHECKSUM_FIELD.start, 0);
        let sum = block.get(..HEADER_CHECKSUM_LEN).map_or(0, block_checksum);
        put32(order, &mut block, HEADER_CHECKSUM_FIELD.start, sum);
        target.write_at(self.base, &block)
    }

    /// Makes the journal empty (`start = end = jhdr_size`), flushed. The
    /// first write of the first operation on a journal that was stale.
    pub(crate) fn reset(&mut self, target: &dyn BlockTarget) -> Result<()> {
        let at = self.header.jhdr_size;
        self.write_header(target, at, at, self.header.sequence_num)?;
        target.flush()?;
        self.header.start = at;
        self.header.end = at;
        self.stale = false;
        if let Some(jib_at) = self.init {
            // Only now that the header is on disk: a crash before this leaves
            // the journal still to be initialised.
            let mut sector = vec![0u8; self.block.len()];
            target.read_at(jib_at, &mut sector)?;
            let flags = be_u32(&sector, 0).unwrap_or(0) & !JIB_NEED_INIT;
            put32(Order::Big, &mut sector, 0, flags);
            target.write_at(jib_at, &sector)?;
            target.flush()?;
            self.init = None;
        }
        Ok(())
    }

    /// Encodes the transaction that writes `writes` (volume byte, bytes), in
    /// order, the later of two overlapping writes winning. Reads the target
    /// for the bytes around unaligned writes; writes nothing. Fails with
    /// [`Error::NoSpace`] (`"journal too small"`) when the journal cannot
    /// hold it.
    pub(crate) fn plan(
        &self,
        target: &dyn BlockSource,
        writes: &[(u64, Vec<u8>)],
    ) -> Result<Transaction> {
        if self.header.start != self.header.end {
            return Err(refuse(REPLAY_REASON));
        }
        let jh = self.header.jhdr_size;
        let jh_len =
            usize::try_from(jh).map_err(|_| refuse("the journal's block size is too large"))?;
        let device_len = target.len();
        let lap = self.room();
        let too_small = |needed: u64| Error::NoSpace {
            needed,
            free: lap,
            what: "journal too small",
        };

        // 1. Whole blocks, the later write over the earlier.
        let mut blocks: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        for (offset, bytes) in writes {
            if bytes.is_empty() {
                continue;
            }
            let len = len64(bytes.len());
            let out_of_bounds = || Error::OutOfBounds {
                offset: *offset,
                len,
                size: device_len,
            };
            let end = offset
                .checked_add(len)
                .filter(|e| *e <= device_len)
                .ok_or_else(out_of_bounds)?;
            let first = offset.checked_div(jh).ok_or_else(out_of_bounds)?;
            let last = end
                .saturating_sub(1)
                .checked_div(jh)
                .ok_or_else(out_of_bounds)?;
            // Bounded: at most the blocks the write touches, and the
            // transaction stops growing once it cannot fit.
            for index in first..=last {
                let block_at = index.checked_mul(jh).ok_or_else(out_of_bounds)?;
                if !blocks.contains_key(&index) {
                    if len64(blocks.len()).saturating_mul(jh) >= lap {
                        return Err(too_small(
                            len64(blocks.len()).saturating_add(1).saturating_mul(jh),
                        ));
                    }
                    let mut block = vec![0u8; jh_len];
                    target.read_at(block_at, &mut block)?;
                    blocks.insert(index, block);
                }
                let block = blocks.get_mut(&index).ok_or_else(out_of_bounds)?;
                let from = (*offset).max(block_at);
                let to = end.min(block_at.saturating_add(jh));
                let src = usize::try_from(from.saturating_sub(*offset))
                    .ok()
                    .zip(usize::try_from(to.saturating_sub(*offset)).ok())
                    .and_then(|(a, b)| bytes.get(a..b));
                let dst = usize::try_from(from.saturating_sub(block_at))
                    .ok()
                    .zip(usize::try_from(to.saturating_sub(block_at)).ok())
                    .and_then(|(a, b)| block.get_mut(a..b));
                match (src, dst) {
                    (Some(src), Some(dst)) if src.len() == dst.len() => dst.copy_from_slice(src),
                    _ => return Err(out_of_bounds()),
                }
            }
        }

        // 2. Adjacent blocks share an entry.
        let cap_blocks = (MAX_ENTRY.checked_div(jh).unwrap_or(1)).max(1);
        let mut entries: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut last_index: Option<u64> = None;
        for (index, data) in blocks {
            let joined = match (entries.last_mut(), last_index) {
                (Some((_, bytes)), Some(prev))
                    if prev.checked_add(1) == Some(index)
                        && len64(bytes.len()).checked_div(jh).unwrap_or(u64::MAX) < cap_blocks =>
                {
                    bytes.extend_from_slice(&data);
                    true
                }
                _ => false,
            };
            if !joined {
                let at = index.checked_mul(jh).ok_or(Error::OutOfBounds {
                    offset: u64::MAX,
                    len: jh,
                    size: device_len,
                })?;
                entries.push((at, data));
            }
            last_index = Some(index);
        }

        // 3. Block lists.
        let order = self.header.order;
        let blhdr = usize::try_from(self.header.blhdr_size)
            .map_err(|_| refuse("the journal's block list header is too large"))?;
        let max_blocks = (self.header.blhdr_size / BLOCK_INFO_LEN).saturating_sub(1);
        // Entry 0 of a list is not a block.
        let per_list = usize::try_from(max_blocks.saturating_sub(1))
            .unwrap_or(1)
            .max(1);
        let sequence = if self.header.sequence_num == 0 {
            1
        } else {
            self.header.sequence_num
        };
        let mut next_sequence = sequence.wrapping_add(1);
        if next_sequence == 0 {
            next_sequence = 1;
        }
        let data_bytes: u64 = entries.iter().map(|(_, d)| len64(d.len())).sum();
        let list_count = entries.len().div_ceil(per_list);
        let total =
            data_bytes.saturating_add(len64(list_count).saturating_mul(self.header.blhdr_size));
        // The ring must keep `end` apart from `start`, and room for the tail.
        let needed = total.saturating_add(len64(TAIL));
        if needed > lap {
            return Err(too_small(needed));
        }
        let mut ring: Vec<u8> = Vec::with_capacity(usize::try_from(needed).unwrap_or(0));
        for (n, group) in entries.chunks(per_list).enumerate() {
            let mut header = vec![0u8; blhdr];
            let group_bytes: u64 = group.iter().map(|(_, d)| len64(d.len())).sum();
            let used = self.header.blhdr_size.saturating_add(group_bytes);
            put16(
                order,
                &mut header,
                0,
                u16::try_from(max_blocks).unwrap_or(u16::MAX),
            );
            put16(
                order,
                &mut header,
                2,
                u16::try_from(group.len().saturating_add(1)).unwrap_or(u16::MAX),
            );
            put32(
                order,
                &mut header,
                4,
                u32::try_from(used).unwrap_or(u32::MAX),
            );
            let flags = if n == 0 {
                CHECK_CHECKSUMS | FIRST_HEADER
            } else {
                CHECK_CHECKSUMS
            };
            put32(order, &mut header, 12, flags.cast_unsigned());
            // binfo[0]: no block; its `next` field carries the sequence.
            put32(order, &mut header, 28, sequence);
            for (j, (at, data)) in group.iter().enumerate() {
                let info = BLHDR_LEN.saturating_add(j.saturating_mul(16));
                put64(order, &mut header, info, at.checked_div(jh).unwrap_or(0));
                put32(
                    order,
                    &mut header,
                    info.saturating_add(8),
                    u32::try_from(data.len()).unwrap_or(u32::MAX),
                );
                put32(
                    order,
                    &mut header,
                    info.saturating_add(12),
                    block_checksum(data),
                );
            }
            let sum = header.get(..BLHDR_LEN).map_or(0, block_checksum);
            put32(order, &mut header, BLHDR_CHECKSUM_FIELD.start, sum);
            ring.extend_from_slice(&header);
            for (_, data) in group {
                ring.extend_from_slice(data);
            }
        }
        debug_assert_eq!(len64(ring.len()), total);
        ring.extend_from_slice(&[0u8; TAIL]);
        Ok(Transaction {
            ring,
            blocks: entries,
            new_end: self.advance(self.header.end, total),
            next_sequence,
        })
    }

    /// Writes `bytes` into the ring at `pos`, wrapping at the journal's size.
    fn ring_write(&self, target: &dyn BlockTarget, pos: u64, bytes: &[u8]) -> Result<()> {
        let room = usize::try_from(self.header.size.saturating_sub(pos)).unwrap_or(usize::MAX);
        let (head, tail) = bytes.split_at(room.min(bytes.len()));
        target.write_at(self.base.saturating_add(pos), head)?;
        if !tail.is_empty() {
            target.write_at(self.base.saturating_add(self.header.jhdr_size), tail)?;
        }
        Ok(())
    }

    /// Step 1 and 2 of the transaction: the transaction in the journal and
    /// the header pointing at it, both flushed. Afterwards the transaction
    /// is durable and a replay applies it.
    pub(crate) fn write_journal(
        &mut self,
        target: &dyn BlockTarget,
        txn: &Transaction,
    ) -> Result<()> {
        self.ring_write(target, self.header.end, &txn.ring)?;
        target.flush()?;
        self.write_header(target, self.header.end, txn.new_end, txn.next_sequence)?;
        target.flush()
    }

    /// Steps 3 and 4: the blocks to their homes, then the journal empty
    /// again. Call after [`write_journal`](Self::write_journal).
    pub(crate) fn write_home(&mut self, target: &dyn BlockTarget, txn: &Transaction) -> Result<()> {
        for (at, bytes) in &txn.blocks {
            target.write_at(*at, bytes)?;
        }
        target.flush()?;
        self.write_header(target, txn.new_end, txn.new_end, txn.next_sequence)?;
        target.flush()?;
        self.header.start = txn.new_end;
        self.header.end = txn.new_end;
        self.header.sequence_num = txn.next_sequence;
        Ok(())
    }

    /// All four steps for `txn`.
    pub(crate) fn apply(&mut self, target: &dyn BlockTarget, txn: &Transaction) -> Result<()> {
        self.write_journal(target, txn)?;
        self.write_home(target, txn)
    }
}
