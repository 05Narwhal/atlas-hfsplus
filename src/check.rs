// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A structural checker for HFS+ and HFSX volumes: [`check`].
//!
//! It reads the volume the way `fsck_hfs` does and reports what is wrong
//! instead of repairing it. It is the first of the two bars a written volume
//! must pass (the second is `fsck.hfsplus -fn`): the extents overflow, catalog
//! and attributes B-trees go through [`verify_tree`] with their key orders; the
//! catalog is checked for threads, parents, valences, folder counts, node ids
//! and the volume header's counters; and the space is checked for forks that
//! share a block, a bitmap that is not the union of every fork plus the
//! volume's own areas, and the free count.
//!
//! Everything read from the disk is hostile: every loop is bounded by a count
//! the structure itself carries and checked against its size, and a failing
//! read or an impossible value is a problem in the report, never a panic.
//! This is the HFS+ twin of `atlas_hfs::check`.

use std::collections::{HashMap, HashSet};
use std::fmt::Display;
use std::sync::Arc;

use atlas_fs_core::error::{Corruption, Error, Location, Result};
use atlas_fs_core::io::block::{BlockSource, Slice};

use crate::alloc::Run;
use crate::attributes::{self, ATTRIBUTES_FILE_ID};
use crate::btree::BTree;
use crate::btree_write::verify_tree;
use crate::catalog::{
    Catalog, CatalogKey, CatalogRecord, Parsed, ROOT_FOLDER_ID, ROOT_PARENT_ID, parse_raw,
};
use crate::extents::{
    ForkData, ForkMap, ForkSource, ForkType, Geometry, fork_map, parse_extent_record,
};
use crate::fork_write::{EXTENTS_PER_RECORD, compare_extent_keys, parse_extent_key, runs_of};
use crate::volume_header::{VOLUME_HEADER_LEN, VOLUME_HEADER_OFFSET, VolumeHeader, locate};
use crate::write::{ATTR_CLEAN, FLAG_HAS_FOLDER_COUNT, catalog_comparator};
use crate::{CATALOG_FILE_ID, EXTENTS_FILE_ID};

/// Most problems a report lists; the count of the rest is in `omitted`.
pub const MAX_PROBLEMS: usize = 100;

/// What [`check`] found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CheckReport {
    /// One line per problem, the first [`MAX_PROBLEMS`] of them.
    pub problems: Vec<String>,
    /// Problems found past the cap.
    pub omitted: u64,
    /// Files in the catalog.
    pub files: u64,
    /// Folders in the catalog, the root not counted.
    pub folders: u64,
    /// Allocation blocks the forks and the special files hold.
    pub used_blocks: u32,
    /// What the space check found, when the check got that far.
    space: Option<(u64, SpaceFaults)>,
    /// A B-tree or a special file cannot be read, or two owners share a block.
    broken: bool,
}

/// Most stretches of each kind one repair takes; the rest wait for the next.
const MOST_RUNS: usize = 4096;

/// Where the allocation bitmap and the free count disagree with what the
/// volume holds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SpaceFaults {
    /// Marked used in the bitmap, held by no fork and no structure.
    pub lost: Vec<Run>,
    /// Held by a fork or a structure, marked free.
    pub missing: Vec<Run>,
    /// `(header, bitmap)` free counts, when they differ.
    pub free_count: Option<(u32, u32)>,
    /// `missing` does not list every block: there were more stretches than it takes.
    pub missing_cut_short: bool,
}

impl SpaceFaults {
    pub(crate) fn is_empty(&self) -> bool {
        self.lost.is_empty() && self.missing.is_empty() && self.free_count.is_none()
    }
}

/// What a writer learns about a volume before it repairs anything on it.
#[derive(Debug)]
pub(crate) struct Survey {
    pub faults: SpaceFaults,
    /// The first problem that is not about space, or why the space could not
    /// be checked: nothing is freed on such a volume.
    pub damage: Option<String>,
    /// A B-tree or a special file cannot be read, or two owners share a block:
    /// the volume is not to be written.
    pub broken: bool,
}

/// [`check`], sorted into what a repair may fix and what it may not.
pub(crate) fn survey(source: Arc<dyn BlockSource>) -> Survey {
    // What a writer does on a sound volume turns on two things only: whether it
    // may be written at all, and whether the space map agrees with the files. A
    // pass over just those answers for nearly every volume; the whole check,
    // several times slower, is for one where the pass found something.
    let quick = look(Arc::clone(&source), true);
    if !quick.broken && matches!(&quick.space, Some((_, faults)) if faults.is_empty()) {
        return Survey {
            faults: SpaceFaults::default(),
            damage: None,
            broken: false,
        };
    }
    survey_whole(source)
}

/// [`survey`] by the whole check.
pub(crate) fn survey_whole(source: Arc<dyn BlockSource>) -> Survey {
    let mut report = check(source);
    let broken = report.broken;
    match report.space.take() {
        Some((0, faults)) => Survey {
            faults,
            damage: None,
            broken,
        },
        other => Survey {
            faults: other.map(|(_, faults)| faults).unwrap_or_default(),
            damage: Some(
                report
                    .problems
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| "the check could not finish".to_owned()),
            ),
            broken,
        },
    }
}

/// Adds `block` to the stretches in `runs`; blocks come in ascending order.
/// `false` when the list is full and the block is left out.
fn extend(runs: &mut Vec<Run>, block: u32) -> bool {
    if let Some(last) = runs.last_mut()
        && last.start.saturating_add(last.count) == block
    {
        last.count = last.count.saturating_add(1);
    } else if runs.len() < MOST_RUNS {
        runs.push(Run {
            start: block,
            count: 1,
        });
    } else {
        return false;
    }
    true
}

impl CheckReport {
    /// True when nothing was found.
    pub fn is_clean(&self) -> bool {
        self.problems.is_empty() && self.omitted == 0
    }

    fn add(&mut self, problem: impl Into<String>) {
        if self.problems.len() < MAX_PROBLEMS {
            self.problems.push(problem.into());
        } else {
            self.omitted = self.omitted.saturating_add(1);
        }
    }
}

impl std::fmt::Display for CheckReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.is_clean() {
            return write!(
                f,
                "clean: {} files, {} folders, {} blocks used",
                self.files, self.folders, self.used_blocks
            );
        }
        for problem in &self.problems {
            writeln!(f, "{problem}")?;
        }
        if self.omitted > 0 {
            writeln!(f, "... and {} more", self.omitted)?;
        }
        Ok(())
    }
}

/// Checks the HFS+ or HFSX volume in `source` (the whole volume, boot blocks
/// first, or one wrapped in an HFS wrapper). Never panics, whatever the bytes
/// are.
///
/// `source` is an `Arc` rather than a plain reference because the B-tree
/// readers hold their source.
pub fn check(source: Arc<dyn BlockSource>) -> CheckReport {
    look(source, false)
}

/// [`check`], or with `space_only` what the space map and the writability turn
/// on: the trees, every fork's blocks and the bitmap. Its problems are not a
/// report then.
fn look(source: Arc<dyn BlockSource>, space_only: bool) -> CheckReport {
    let mut report = CheckReport::default();
    if let Err(e) = run(&source, &mut report, space_only) {
        report.add(format!("the check stopped on an error: {e}"));
    }
    report
}

/// A name for messages: the code units as text.
fn show(units: &[u16]) -> String {
    let mut out = String::new();
    crate::unicode::compose(units, &mut out);
    out
}

fn units_of(name_be: &[u8]) -> Vec<u16> {
    name_be
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| u16::from_be_bytes(*p))
        .collect()
}

/// The value of a result, or a problem in the report.
fn guard<T>(report: &mut CheckReport, what: &str, result: Result<T>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(e) => {
            report.add(format!("{what}: {e}"));
            report.broken = true;
            None
        }
    }
}

/// A bit per allocation block.
struct Bits(Vec<u64>);

impl Bits {
    fn new(blocks: u32) -> Self {
        Self(vec![0; usize::try_from(blocks.div_ceil(64)).unwrap_or(0)])
    }

    /// Sets `block`; true when it was already set.
    fn set(&mut self, block: u32) -> bool {
        let word = usize::try_from(block >> 6).unwrap_or(usize::MAX);
        let mask = 1u64 << (block & 63);
        match self.0.get_mut(word) {
            Some(w) => {
                let was = *w & mask != 0;
                *w |= mask;
                was
            }
            None => false,
        }
    }

    /// The 64 bits from `block`, a multiple of 64; block `block` is bit 0.
    fn word(&self, block: u32) -> u64 {
        usize::try_from(block >> 6)
            .ok()
            .and_then(|w| self.0.get(w))
            .copied()
            .unwrap_or(0)
    }

    fn get(&self, block: u32) -> bool {
        let word = usize::try_from(block >> 6).unwrap_or(usize::MAX);
        self.0
            .get(word)
            .is_some_and(|w| w & (1u64 << (block & 63)) != 0)
    }
}

fn run(source: &Arc<dyn BlockSource>, report: &mut CheckReport, space_only: bool) -> Result<()> {
    let located = match locate(&**source) {
        Ok(located) => located,
        Err(e) => {
            report.add(format!("no volume header: {e}"));
            return Ok(());
        }
    };
    let volume: Arc<dyn BlockSource> = if located.offset == 0 && located.len == source.len() {
        Arc::clone(source)
    } else {
        Arc::new(Slice::new(Arc::clone(source), located.offset, located.len)?)
    };
    let mut raw = [0u8; VOLUME_HEADER_LEN];
    volume.read_at(VOLUME_HEADER_OFFSET, &mut raw)?;
    let vh = match VolumeHeader::parse(&raw) {
        Ok(vh) => vh,
        Err(e) => {
            report.add(format!("the volume header is damaged: {e}"));
            return Ok(());
        }
    };
    if !vh.unmounted_cleanly() || vh.attributes & ATTR_CLEAN == 0 {
        report.add("the volume was not cleanly unmounted (attributes bit 8 is clear)");
    }
    check_alternate(&*volume, &vh, report);

    let geometry = Geometry {
        block_size: vh.block_size,
        total_blocks: vh.total_blocks,
    };
    let bs = u64::from(geometry.block_size);
    let area_len = u64::from(geometry.total_blocks).saturating_mul(bs);
    if area_len > volume.len() {
        report.add("the volume is shorter than its block count says");
        return Ok(());
    }

    // The extents overflow tree.
    let Some(xt_map) = guard(
        report,
        "extents overflow file",
        fork_map(
            geometry,
            EXTENTS_FILE_ID,
            ForkType::Data,
            &vh.extents_file,
            None,
        ),
    ) else {
        return Ok(());
    };
    let Some(extents) = guard(
        report,
        "extents overflow B-tree",
        BTree::open(
            Arc::new(ForkSource::new(
                Arc::clone(&volume),
                Arc::new(xt_map.clone()),
            )),
            "extents overflow B-tree",
        ),
    ) else {
        return Ok(());
    };
    let extents_ok = guard(
        report,
        "extents overflow B-tree",
        verify_tree(&extents, compare_extent_keys),
    )
    .is_some();

    // The catalog tree.
    let Some(ct_map) = guard(
        report,
        "catalog file",
        fork_map(
            geometry,
            CATALOG_FILE_ID,
            ForkType::Data,
            &vh.catalog_file,
            if extents_ok { Some(&extents) } else { None },
        ),
    ) else {
        return Ok(());
    };
    let Some(catalog) = guard(
        report,
        "catalog B-tree",
        BTree::open(
            Arc::new(ForkSource::new(
                Arc::clone(&volume),
                Arc::new(ct_map.clone()),
            )),
            "catalog B-tree",
        ),
    ) else {
        return Ok(());
    };
    let Some(compare) = guard(
        report,
        "catalog B-tree",
        Catalog::new(catalog.clone(), vh.is_hfsx()).map(|c| c.compare()),
    ) else {
        return Ok(());
    };
    let catalog_ok = guard(
        report,
        "catalog B-tree",
        verify_tree(&catalog, catalog_comparator(compare)),
    )
    .is_some();

    let mut forks = Forks::new(geometry);
    forks.add_map(
        &"extents overflow file",
        EXTENTS_FILE_ID,
        ForkType::Data,
        &xt_map,
        report,
    );
    forks.add_map(
        &"catalog file",
        CATALOG_FILE_ID,
        ForkType::Data,
        &ct_map,
        report,
    );
    let special = |report: &mut CheckReport, what: &str, id: u32, fork: &ForkData| {
        if !extents_ok && fork.total_blocks > count_in(&fork.extents) {
            return None;
        }
        guard(
            report,
            what,
            fork_map(geometry, id, ForkType::Data, fork, Some(&extents)),
        )
    };
    let alloc_map = special(
        report,
        "allocation file",
        crate::allocation::ALLOCATION_FILE_ID,
        &vh.allocation_file,
    );
    if let Some(map) = &alloc_map {
        forks.add_map(
            &"allocation file",
            crate::allocation::ALLOCATION_FILE_ID,
            ForkType::Data,
            map,
            report,
        );
    }
    let mut attributes: Option<BTree> = None;
    if (vh.attributes_file.total_blocks != 0 || vh.attributes_file.logical_size != 0)
        && let Some(map) = special(
            report,
            "attributes file",
            ATTRIBUTES_FILE_ID,
            &vh.attributes_file,
        )
    {
        forks.add_map(
            &"attributes file",
            ATTRIBUTES_FILE_ID,
            ForkType::Data,
            &map,
            report,
        );
        attributes = guard(
            report,
            "attributes B-tree",
            BTree::open(
                Arc::new(ForkSource::new(Arc::clone(&volume), Arc::new(map))),
                "attributes B-tree",
            ),
        );
    }
    if (vh.startup_file.total_blocks != 0 || vh.startup_file.logical_size != 0)
        && let Some(map) = special(report, "startup file", 7, &vh.startup_file)
    {
        forks.add_map(&"startup file", 7, ForkType::Data, &map, report);
    }
    check_journal(&*volume, &vh, &mut forks, report);

    let mut attribute_owners: HashSet<u32> = HashSet::new();
    if let Some(tree) = &attributes {
        guard(
            report,
            "attributes B-tree",
            verify_tree(tree, attribute_order),
        );
        if let Err(e) = walk_attributes(tree, &mut forks, &mut attribute_owners, report) {
            report.add(format!("attributes B-tree: {e}"));
            report.broken = true;
        }
    }
    if space_only && catalog_ok && extents_ok {
        claim_catalog(&catalog, &extents, geometry, &mut forks, report)?;
    } else if catalog_ok && extents_ok {
        walk_catalog(
            &catalog,
            &extents,
            &vh,
            geometry,
            &mut forks,
            &attribute_owners,
            report,
        )?;
    }
    forks.check_overflow_records(&extents, extents_ok, report)?;
    match &alloc_map {
        Some(map) => check_space(&volume, map, &vh, &forks, report)?,
        None => report.add("the allocation bitmap cannot be checked without the allocation file"),
    }
    Ok(())
}

/// Blocks in the extents of `record`.
fn count_in(record: &crate::extents::ExtentRecord) -> u32 {
    record
        .iter()
        .fold(0u32, |sum, e| sum.saturating_add(e.block_count))
}

/// The attributes tree's key order (`hfs_attrkeycompare`): file id, name as
/// binary code units, start block.
fn attribute_order(a: &[u8], b: &[u8]) -> Result<std::cmp::Ordering> {
    fn parse(key: &[u8]) -> Result<attributes::AttrKey<'_>> {
        attributes::parse_key(key).map_err(|kind| {
            Error::Corrupt(Corruption::new(
                "attributes B-tree",
                Location::Unspecified,
                kind,
            ))
        })
    }
    let (a, b) = (parse(a)?, parse(b)?);
    Ok(a.file_id
        .cmp(&b.file_id)
        .then_with(|| units_of(a.name_be).cmp(&units_of(b.name_be)))
        .then_with(|| a.start_block.cmp(&b.start_block)))
}

/// The alternate volume header: valid, and describing the same special files.
fn check_alternate(volume: &dyn BlockSource, vh: &VolumeHeader, report: &mut CheckReport) {
    let Some(offset) = volume
        .len()
        .checked_sub(1024)
        .filter(|&o| o >= VOLUME_HEADER_OFFSET.saturating_add(512))
    else {
        report.add("the volume is too small for an alternate volume header");
        return;
    };
    let mut raw = [0u8; VOLUME_HEADER_LEN];
    if let Err(e) = volume.read_at(offset, &mut raw) {
        report.add(format!("the alternate volume header cannot be read: {e}"));
        return;
    }
    let alt = match VolumeHeader::parse(&raw) {
        Ok(alt) => alt,
        Err(e) => {
            report.add(format!("the alternate volume header is damaged: {e}"));
            return;
        }
    };
    if alt.total_blocks != vh.total_blocks
        || alt.block_size != vh.block_size
        || alt.allocation_file != vh.allocation_file
        || alt.extents_file != vh.extents_file
        || alt.catalog_file != vh.catalog_file
    {
        report.add("the alternate volume header describes other special files");
    }
}

/// The journal info block and the journal, when the volume has them.
fn check_journal(
    volume: &dyn BlockSource,
    vh: &VolumeHeader,
    forks: &mut Forks,
    report: &mut CheckReport,
) {
    if vh.journal_info_block == 0 {
        return;
    }
    let bs = u64::from(vh.block_size);
    let info_run = Run {
        start: vh.journal_info_block,
        count: 1,
    };
    forks.journal_info_runs = vec![info_run];
    forks.claim(&"journal info block", 0, &[info_run], report);
    let mut info = [0u8; 52];
    let at = u64::from(vh.journal_info_block).saturating_mul(bs);
    if volume.read_at(at, &mut info).is_err() {
        return;
    }
    let flags = crate::bytes::be_u32(&info, 0).unwrap_or(0);
    let offset = crate::bytes::be_u64(&info, 36).unwrap_or(0);
    let size = crate::bytes::be_u64(&info, 44).unwrap_or(0);
    if flags & 1 != 0 && size > 0 && bs > 0 {
        let first = offset.checked_div(bs).unwrap_or(0);
        let last = offset.saturating_add(size).div_ceil(bs);
        if let (Ok(start), Ok(count)) = (
            u32::try_from(first),
            u32::try_from(last.saturating_sub(first)),
        ) {
            let run = Run { start, count };
            forks.journal_runs = vec![run];
            forks.claim(&"journal", 0, &[run], report);
        }
    }
}

/// Every fork's blocks, claimed one by one.
struct Forks {
    geometry: Geometry,
    claimed: Bits,
    /// `(first block, count, owner id)` of every claim, for describing a
    /// conflict.
    claims: Vec<(u32, u32, u32)>,
    used: u32,
    /// `(file id, fork type byte, fork-relative start block)` of every
    /// overflow record the forks need, with the record's runs.
    overflow: HashMap<(u32, u8, u32), Vec<(u32, u32)>>,
    conflicts: u32,
    /// The blocks of the journal info block and of the journal, as the
    /// volume header says. The hidden root files `.journal_info_block` and
    /// `.journal` of a journaled volume own the same blocks: that is no
    /// conflict.
    journal_info_runs: Vec<Run>,
    journal_runs: Vec<Run>,
}

impl Forks {
    fn new(geometry: Geometry) -> Self {
        Self {
            geometry,
            claimed: Bits::new(geometry.total_blocks),
            claims: Vec::new(),
            used: 0,
            overflow: HashMap::new(),
            conflicts: 0,
            journal_info_runs: Vec::new(),
            journal_runs: Vec::new(),
        }
    }

    /// Whether the data fork `runs` of the file `name` in `parent` is the
    /// journal info block or the journal, which `check_journal` has claimed.
    fn is_journal_file(&self, parent: u32, name: &[u16], runs: &[Run]) -> bool {
        if parent != ROOT_FOLDER_ID {
            return false;
        }
        let name = show(name);
        let want = match name.as_str() {
            ".journal_info_block" => &self.journal_info_runs,
            ".journal" => &self.journal_runs,
            _ => return false,
        };
        !want.is_empty() && want.as_slice() == runs
    }

    /// Claims `runs` for `who` (`id` names the owner in a conflict message).
    fn claim(&mut self, who: &dyn Display, id: u32, runs: &[Run], report: &mut CheckReport) {
        for run in runs {
            if run.count == 0 {
                continue;
            }
            let end = run.start.saturating_add(run.count);
            if end > self.geometry.total_blocks {
                report.add(format!("{who} has blocks past the end of the volume"));
            }
            let mut clash: Option<u32> = None;
            let mut block = run.start;
            // Bounded by the run's count, itself bounded by the volume.
            while block < end.min(self.geometry.total_blocks) {
                if self.claimed.set(block) {
                    clash.get_or_insert(block);
                } else {
                    self.used = self.used.saturating_add(1);
                }
                block = block.saturating_add(1);
            }
            if let Some(block) = clash {
                self.conflicts = self.conflicts.saturating_add(1);
                let first = self
                    .claims
                    .iter()
                    .find(|&&(s, c, _)| block >= s && block < s.saturating_add(c))
                    .map_or_else(|| "?".to_owned(), |&(_, _, owner)| owner_name(owner));
                report.add(format!("block {block} is used by {who} and by {first}"));
                report.broken = true;
            }
            self.claims.push((run.start, run.count, id));
        }
    }

    /// Claims the runs of `map` for `who` and notes the overflow records it
    /// needs.
    fn add_map(
        &mut self,
        who: &dyn Display,
        id: u32,
        fork: ForkType,
        map: &ForkMap,
        report: &mut CheckReport,
    ) {
        let runs = runs_of(map);
        let fork_byte = match fork {
            ForkType::Data => 0u8,
            ForkType::Resource => 0xFF,
        };
        let mut mapped: u32 = 0;
        for (i, chunk) in runs.chunks(EXTENTS_PER_RECORD).enumerate() {
            if i > 0 {
                self.overflow.insert(
                    (id, fork_byte, mapped),
                    chunk.iter().map(|r| (r.start, r.count)).collect(),
                );
            }
            for run in chunk {
                mapped = mapped.saturating_add(run.count);
            }
        }
        self.claim(who, id, &runs, report);
    }

    /// Every record of the extents tree belongs to a fork that needs it, and
    /// says what the fork says.
    fn check_overflow_records(
        &self,
        extents: &BTree,
        extents_ok: bool,
        report: &mut CheckReport,
    ) -> Result<()> {
        if !extents_ok {
            return Ok(());
        }
        let limit = u64::from(extents.header().leaf_records).saturating_add(1);
        let mut seen: u64 = 0;
        let mut cursor = extents.first()?;
        while let Some(record) = cursor.next_record()? {
            seen = seen.saturating_add(1);
            if seen > limit {
                report.add("the extents overflow tree has more records than its header says");
                break;
            }
            let Ok((file_id, fork_type, start)) = parse_extent_key(record.key) else {
                report.add("an extents overflow record has a short key");
                continue;
            };
            match self.overflow.get(&(file_id, fork_type, start)) {
                None => report.add(format!(
                    "extents overflow record of file {file_id} (fork {fork_type:#04x}, from block {start}) belongs to no fork"
                )),
                Some(runs) => {
                    let stored = parse_extent_record(record.data);
                    let want: Vec<(u32, u32)> = stored
                        .iter()
                        .flatten()
                        .take_while(|e| e.block_count != 0)
                        .map(|e| (e.start_block, e.block_count))
                        .collect();
                    if &want != runs {
                        report.add(format!(
                            "extents overflow record of file {file_id} from block {start} disagrees with the fork"
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

fn owner_name(id: u32) -> String {
    match id {
        0 => "the journal".to_owned(),
        3 => "the extents overflow file".to_owned(),
        4 => "the catalog file".to_owned(),
        6 => "the allocation file".to_owned(),
        7 => "the startup file".to_owned(),
        8 => "the attributes file".to_owned(),
        other => format!("file {other}"),
    }
}

/// Claims the blocks of attribute forks: every fork record's first eight
/// extents and every extents record.
fn walk_attributes(
    tree: &BTree,
    forks: &mut Forks,
    owners: &mut HashSet<u32>,
    report: &mut CheckReport,
) -> Result<()> {
    let limit = u64::from(tree.header().leaf_records).saturating_add(1);
    let mut seen: u64 = 0;
    let mut cursor = tree.first()?;
    while let Some(record) = cursor.next_record()? {
        seen = seen.saturating_add(1);
        if seen > limit {
            report.add("the attributes tree has more records than its header says");
            break;
        }
        let Ok(key) = attributes::parse_key(record.key) else {
            report.add("an attribute record has a malformed key");
            continue;
        };
        owners.insert(key.file_id);
        let ty = crate::bytes::be_u32(record.data, 0).unwrap_or(0);
        let record_extents = match ty {
            0x10 => continue,
            0x20 => record
                .data
                .get(8..)
                .and_then(ForkData::parse)
                .map(|f| f.extents),
            0x30 => record.data.get(8..).and_then(parse_extent_record),
            _ => None,
        };
        // A record this cannot read may hold blocks nothing else claims.
        if record_extents.is_none() {
            report.add(format!(
                "an attribute record of file {} is of an unknown kind or cut short",
                key.file_id
            ));
        }
        if let Some(extents) = record_extents {
            let runs: Vec<Run> = extents
                .iter()
                .take_while(|e| e.block_count != 0)
                .map(|e| Run {
                    start: e.start_block,
                    count: e.block_count,
                })
                .collect();
            forks.claim(
                &format!("an attribute of file {}", key.file_id),
                key.file_id,
                &runs,
                report,
            );
        }
    }
    Ok(())
}

struct FolderInfo {
    parent: u32,
    name: Vec<u16>,
    valence: u32,
    flags: u16,
    folder_count: u32,
}

struct FileInfo {
    parent: u32,
    name: Vec<u16>,
    data: ForkData,
    resource: ForkData,
}

struct ThreadInfo {
    is_folder: bool,
    parent: u32,
    name: Vec<u16>,
}

/// Walks the catalog: items, threads, parents, valences, folder counts, ids
/// and counters; then claims every file's blocks.
fn walk_catalog(
    catalog: &BTree,
    extents: &BTree,
    vh: &VolumeHeader,
    geometry: Geometry,
    forks: &mut Forks,
    attribute_owners: &HashSet<u32>,
    report: &mut CheckReport,
) -> Result<()> {
    let mut folders: HashMap<u32, FolderInfo> = HashMap::new();
    let mut files: HashMap<u32, FileInfo> = HashMap::new();
    let mut threads: HashMap<u32, ThreadInfo> = HashMap::new();

    let limit = u64::from(catalog.header().leaf_records).saturating_add(1);
    let mut seen: u64 = 0;
    let mut cursor = catalog.first()?;
    while let Some(record) = cursor.next_record()? {
        seen = seen.saturating_add(1);
        if seen > limit {
            report.add("the catalog has more records than its header says");
            break;
        }
        let Some(key) = CatalogKey::parse(record.key) else {
            report.add("a catalog record has a malformed key");
            continue;
        };
        let name = units_of(key.name_be);
        let parsed = match parse_raw(record.data) {
            Ok(parsed) => parsed,
            Err(e) => {
                report.add(format!(
                    "the catalog record of {:?} in folder {} is damaged: {e:?}",
                    show(&name),
                    key.parent_id
                ));
                continue;
            }
        };
        match parsed {
            Parsed::Record(CatalogRecord::Folder(f)) => {
                if name.is_empty() {
                    report.add(format!("folder {} has a key with no name", f.folder_id));
                }
                let info = FolderInfo {
                    parent: key.parent_id,
                    name,
                    valence: f.valence,
                    flags: f.flags,
                    folder_count: f.folder_count,
                };
                if folders.insert(f.folder_id, info).is_some() || files.contains_key(&f.folder_id) {
                    report.add(format!("catalog id {} is used by two items", f.folder_id));
                }
            }
            Parsed::Record(CatalogRecord::File(f)) => {
                if name.is_empty() {
                    report.add(format!("file {} has a key with no name", f.file_id));
                }
                let info = FileInfo {
                    parent: key.parent_id,
                    name,
                    data: f.data_fork,
                    resource: f.resource_fork,
                };
                if files.insert(f.file_id, info).is_some() || folders.contains_key(&f.file_id) {
                    report.add(format!("catalog id {} is used by two items", f.file_id));
                }
            }
            Parsed::Thread(t) => {
                if !name.is_empty() {
                    report.add(format!("thread {} has a key with a name", key.parent_id));
                }
                let info = ThreadInfo {
                    is_folder: t.kind == crate::catalog::ThreadKind::Folder,
                    parent: t.parent_id,
                    name: t.name,
                };
                if threads.insert(key.parent_id, info).is_some() {
                    report.add(format!("catalog id {} has two threads", key.parent_id));
                }
            }
        }
    }

    // The root.
    match folders.get(&ROOT_FOLDER_ID) {
        None => report.add("the root folder has no record"),
        Some(root) if root.parent != ROOT_PARENT_ID => {
            report.add("the root folder's key is not under parent id 1");
        }
        Some(_) => {}
    }

    // Parents, threads, ids.
    let mut valence: HashMap<u32, u64> = HashMap::new();
    let mut child_folders: HashMap<u32, u32> = HashMap::new();
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    for (&id, f) in &folders {
        if id >= vh.next_catalog_id {
            report.add(format!(
                "folder {id} is at or past the next catalog id ({})",
                vh.next_catalog_id
            ));
        }
        if id != ROOT_FOLDER_ID {
            if folders.contains_key(&f.parent) {
                let count = valence.entry(f.parent).or_insert(0);
                *count = count.saturating_add(1);
                let count = child_folders.entry(f.parent).or_insert(0);
                *count = count.saturating_add(1);
                children.entry(f.parent).or_default().push(id);
            } else {
                report.add(format!(
                    "folder {id} ({:?}) is in {}, which is not a folder",
                    show(&f.name),
                    f.parent
                ));
            }
        }
        match threads.get(&id) {
            Some(t) if t.is_folder && t.parent == f.parent && t.name == f.name => {}
            Some(_) => report.add(format!(
                "the thread of folder {id} does not match its record"
            )),
            None => report.add(format!("folder {id} ({:?}) has no thread", show(&f.name))),
        }
    }
    for (&id, f) in &files {
        if id >= vh.next_catalog_id {
            report.add(format!(
                "file {id} is at or past the next catalog id ({})",
                vh.next_catalog_id
            ));
        }
        if folders.contains_key(&f.parent) {
            let count = valence.entry(f.parent).or_insert(0);
            *count = count.saturating_add(1);
        } else {
            report.add(format!(
                "file {id} ({:?}) is in {}, which is not a folder",
                show(&f.name),
                f.parent
            ));
        }
        match threads.get(&id) {
            Some(t) if !t.is_folder && t.parent == f.parent && t.name == f.name => {}
            Some(_) => report.add(format!("the thread of file {id} does not match its record")),
            None => report.add(format!("file {id} ({:?}) has no thread", show(&f.name))),
        }
    }
    for &id in threads.keys() {
        if !folders.contains_key(&id) && !files.contains_key(&id) {
            report.add(format!("the thread of id {id} belongs to no item"));
        }
    }
    for &id in attribute_owners {
        if !folders.contains_key(&id) && !files.contains_key(&id) {
            report.add(format!("an attribute belongs to id {id}, which is no item"));
        }
    }

    // Valences and folder counts.
    for (&id, f) in &folders {
        let counted = valence.get(&id).copied().unwrap_or(0);
        if u64::from(f.valence) != counted {
            report.add(format!(
                "folder {id} ({:?}) says it holds {} items but holds {counted}",
                show(&f.name),
                f.valence
            ));
        }
        if f.flags & FLAG_HAS_FOLDER_COUNT != 0 {
            let counted = child_folders.get(&id).copied().unwrap_or(0);
            if f.folder_count != counted {
                report.add(format!(
                    "folder {id} ({:?}) says it holds {} folders but holds {counted}",
                    show(&f.name),
                    f.folder_count
                ));
            }
        }
    }

    // Every folder is reachable from the root (no loops, no orphans).
    let mut reached: HashSet<u32> = HashSet::new();
    let mut queue = vec![ROOT_FOLDER_ID];
    // Bounded: a folder is queued once, and there are `folders.len()` of them.
    while let Some(id) = queue.pop() {
        if !reached.insert(id) {
            continue;
        }
        if let Some(kids) = children.get(&id) {
            queue.extend(kids.iter().copied());
        }
    }
    if folders.contains_key(&ROOT_FOLDER_ID) {
        let lost = folders.keys().filter(|id| !reached.contains(id)).count();
        if lost > 0 {
            report.add(format!("{lost} folders cannot be reached from the root"));
        }
    }

    // Counters (the root is not counted in `folderCount`).
    let folder_total = u64::try_from(folders.len().saturating_sub(1)).unwrap_or(u64::MAX);
    let file_total = u64::try_from(files.len()).unwrap_or(u64::MAX);
    report.files = file_total;
    report.folders = folder_total;
    if u64::from(vh.folder_count) != folder_total {
        report.add(format!(
            "folderCount is {} but the catalog has {folder_total} folders",
            vh.folder_count
        ));
    }
    if u64::from(vh.file_count) != file_total {
        report.add(format!(
            "fileCount is {} but the catalog has {file_total} files",
            vh.file_count
        ));
    }
    // The files' blocks.
    for (&id, f) in &files {
        claim_file(id, f, extents, geometry, forks, report);
    }
    Ok(())
}

/// A file's fork, as a message names it: built only when there is one.
struct ForkName<'a> {
    id: u32,
    name: &'a [u16],
    fork: &'static str,
}

impl Display for ForkName<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "file {} ({:?}) {}", self.id, show(self.name), self.fork)
    }
}

/// Claims the blocks of both forks of the file `id`.
fn claim_file(
    id: u32,
    f: &FileInfo,
    extents: &BTree,
    geometry: Geometry,
    forks: &mut Forks,
    report: &mut CheckReport,
) {
    let bs = u64::from(geometry.block_size);
    for (fork_type, fork, name) in [
        (ForkType::Data, &f.data, "data fork"),
        (ForkType::Resource, &f.resource, "resource fork"),
    ] {
        let who = ForkName {
            id,
            name: &f.name,
            fork: name,
        };
        if fork.logical_size > u64::from(fork.total_blocks).saturating_mul(bs) {
            report.add(format!(
                "{who} is {} bytes but holds only {} blocks",
                fork.logical_size, fork.total_blocks
            ));
        }
        match fork_map(geometry, id, fork_type, fork, Some(extents)) {
            Ok(map)
                if fork_type == ForkType::Data
                    && forks.is_journal_file(f.parent, &f.name, &runs_of(&map)) => {}
            Ok(map) => forks.add_map(&who, id, fork_type, &map, report),
            Err(e) => report.add(format!("{who} cannot be mapped: {e}")),
        }
    }
}

/// [`walk_catalog`] without the folders, threads and names: the files' blocks
/// only, as the records pass. A record it cannot read claims nothing, so its
/// blocks show as lost and the whole check runs.
fn claim_catalog(
    catalog: &BTree,
    extents: &BTree,
    geometry: Geometry,
    forks: &mut Forks,
    report: &mut CheckReport,
) -> Result<()> {
    /// The first two bytes of a file record.
    const FILE_RECORD: [u8; 2] = [0, 2];
    let limit = u64::from(catalog.header().leaf_records).saturating_add(1);
    let mut seen: u64 = 0;
    let mut cursor = catalog.first()?;
    while let Some(record) = cursor.next_record()? {
        seen = seen.saturating_add(1);
        if seen > limit {
            report.add("the catalog has more records than its header says");
            break;
        }
        if !record.data.starts_with(&FILE_RECORD) {
            continue;
        }
        let (Some(key), Ok(Parsed::Record(CatalogRecord::File(f)))) =
            (CatalogKey::parse(record.key), parse_raw(record.data))
        else {
            continue;
        };
        let info = FileInfo {
            parent: key.parent_id,
            // Only the journal's two files, in the root, are told by name.
            name: if key.parent_id == ROOT_FOLDER_ID {
                units_of(key.name_be)
            } else {
                Vec::new()
            },
            data: f.data_fork,
            resource: f.resource_fork,
        };
        claim_file(f.file_id, &info, extents, geometry, forks, report);
    }
    Ok(())
}

/// The bitmap against the claimed blocks, and the free count.
fn check_space(
    volume: &Arc<dyn BlockSource>,
    alloc_map: &ForkMap,
    vh: &VolumeHeader,
    forks: &Forks,
    report: &mut CheckReport,
) -> Result<()> {
    report.used_blocks = forks.used;
    let total = vh.total_blocks;
    let bitmap_len = u64::from(total).div_ceil(8);
    if alloc_map.logical_size() < bitmap_len {
        report.add("the allocation file is too short for the volume's block count");
        return Ok(());
    }
    let bitmap_source = ForkSource::new(Arc::clone(volume), Arc::new(alloc_map.clone()));
    let mut bitmap = vec![0u8; usize::try_from(bitmap_len).unwrap_or(0)];
    bitmap_source.read_at(0, &mut bitmap)?;

    // Blocks the volume's own areas touch must be marked used.
    let bs = u64::from(vh.block_size);
    let mut structural = Bits::new(total);
    let tail = volume.len().saturating_sub(1024);
    for (lo, hi) in [
        (0, VOLUME_HEADER_OFFSET.saturating_add(512)),
        (tail, volume.len()),
    ] {
        if bs == 0 {
            continue;
        }
        let first = lo.checked_div(bs).unwrap_or(0);
        let last = hi.div_ceil(bs).min(u64::from(total));
        let mut block = first;
        // Bounded by the block count.
        while block < last {
            if let Ok(b) = u32::try_from(block) {
                structural.set(b);
            }
            block = block.saturating_add(1);
        }
    }

    // The end of the volume as the header counts it is never freed, wherever
    // the alternate header really is.
    let end_of_area = u64::from(total)
        .saturating_mul(bs)
        .saturating_sub(1024)
        .checked_div(bs)
        .unwrap_or(0);
    let others = u64::try_from(report.problems.len())
        .unwrap_or(u64::MAX)
        .saturating_add(report.omitted);
    let mut faults = SpaceFaults::default();
    let mut free: u32 = 0;
    let mut wrong: u32 = 0;
    let mut next: u32 = 0;
    // Bounded: `next` only grows.
    while next < total {
        let block = next;
        // 64 blocks that agree are counted at once; a disk has hundreds of
        // millions of them.
        if block & 63 == 0 && total.saturating_sub(block) >= 64 {
            let at = usize::try_from(block >> 3).unwrap_or(usize::MAX);
            let on_disk = bitmap
                .get(at..)
                .and_then(<[u8]>::first_chunk::<8>)
                .map(|b| u64::from_be_bytes(*b).reverse_bits());
            let wanted = forks.claimed.word(block) | structural.word(block);
            if on_disk == Some(wanted) {
                free = free.saturating_add(wanted.count_zeros());
                next = block.saturating_add(64);
                continue;
            }
        }
        next = block.saturating_add(1);
        let used_in_bitmap = bitmap
            .get(usize::try_from(block >> 3).unwrap_or(usize::MAX))
            .is_some_and(|b| b & (0x80 >> (block & 7)) != 0);
        if !used_in_bitmap {
            free = free.saturating_add(1);
        }
        let wanted = forks.claimed.get(block) || structural.get(block);
        if used_in_bitmap != wanted {
            if wanted {
                faults.missing_cut_short |= !extend(&mut faults.missing, block);
            } else if u64::from(block) < end_of_area {
                // What does not fit waits for the next mount.
                let _ = extend(&mut faults.lost, block);
            }
            wrong = wrong.saturating_add(1);
            if wrong <= 10 {
                report.add(if wanted {
                    format!("block {block} is in use but the bitmap marks it free")
                } else {
                    format!("block {block} is marked used in the bitmap but no fork holds it")
                });
            }
        }
    }
    if wrong > 10 {
        report.add(format!(
            "... {} more blocks disagree with the bitmap",
            wrong.saturating_sub(10)
        ));
    }
    if vh.free_blocks != free {
        report.add(format!(
            "freeBlocks is {} but the bitmap has {free} free blocks",
            vh.free_blocks
        ));
        faults.free_count = Some((vh.free_blocks, free));
    }
    report.space = Some((others, faults));
    Ok(())
}
