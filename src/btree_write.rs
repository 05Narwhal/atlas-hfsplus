// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The B-tree writer, shared by classic HFS and HFS+ / HFSX.
//!
//! Three parts:
//!
//! * **Encoders** for nodes, records, the header record and the header node,
//!   in the key layout the tree's header describes ([`KeyRules`]).
//! * [`TreeWriter`], which edits an existing tree in memory: insert, delete
//!   and replace with node splits, node frees, root growth and collapse, and
//!   node allocation from the header node's map record and the map-node
//!   chain. Nothing reaches the disk by itself: the caller takes
//!   [`TreeWriter::dirty_nodes`], writes them in the order given, and says so
//!   with [`TreeWriter::mark_clean`].
//! * [`verify_tree`], which checks a tree on disk against every rule the
//!   writer keeps (and `fsck_hfs` checks).
//!
//! The writer reads every node through the same validation as the reader
//! ([`Node`] parsing) before it touches it, and every public edit is atomic:
//! an error leaves nodes, header and counters as they were.
//!
//! Index keys always equal the first key of their child. A tree is never
//! rebalanced: an emptied node is freed, an under-full node stays.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;
use std::sync::Arc;

use atlas_fs_core::error::{CorruptKind, Corruption, Error, Location, Result};
use atlas_fs_core::io::block::{BlockSource, BlockTarget, check_range};

use super::btree::{
    BTree, HEADER_RECORD_LEN, HeaderRecord, KeyRules, MAP_RECORD, MAX_DEPTH, NODE_DESCRIPTOR_LEN,
    Node, NodeKind,
};
use super::bytes::be_u32;
use super::extents::ForkMap;

/// Bytes of the header node's user data record, between the header record
/// and the map record.
const USER_RECORD_LEN: usize = 128;

/// Byte offset of the map record in a header node built by
/// [`encode_header_node`].
pub const MAP_RECORD_AT: usize = NODE_DESCRIPTOR_LEN + HEADER_RECORD_LEN + USER_RECORD_LEN;

/// Asked for more room when a tree has no free node left: `min_bytes` more
/// than the tree file has now. Returns the tree file's new length in bytes.
pub type Grow<'a> = &'a mut dyn FnMut(u64) -> Result<u64>;

/// Called by [`TreeWriter::scan`] with each record's key and data.
pub type Visit<'a> = &'a mut dyn FnMut(&[u8], &[u8]) -> ControlFlow<()>;

/// A growth hook for a tree that cannot grow: always `NoSpace`
/// ("catalog full").
pub fn no_growth(min_bytes: u64) -> Result<u64> {
    Err(Error::NoSpace {
        needed: min_bytes,
        free: 0,
        what: "catalog full",
    })
}

fn corrupt(structure: &'static str, location: Location, kind: CorruptKind) -> Error {
    Error::Corrupt(Corruption::new(structure, location, kind))
}

fn len64(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

fn no_fit() -> Error {
    Error::unsupported("records do not fit in a B-tree node")
}

fn no_room(what: &'static str) -> Error {
    Error::NoSpace {
        needed: 1,
        free: 0,
        what,
    }
}

// ---------------------------------------------------------------------
// Encoders.
// ---------------------------------------------------------------------

/// Writes `bytes` at `at`, or `None` when they do not fit.
fn put(buf: &mut [u8], at: usize, bytes: &[u8]) -> Option<()> {
    let end = at.checked_add(bytes.len())?;
    buf.get_mut(at..end)?.copy_from_slice(bytes);
    Some(())
}

/// Bytes available for records in a node of `size` bytes that holds `count`
/// records: the node less the descriptor and the `count + 1` offsets.
pub fn node_capacity(size: usize, count: usize) -> Option<usize> {
    let table = count.checked_add(1)?.checked_mul(2)?;
    size.checked_sub(NODE_DESCRIPTOR_LEN)?.checked_sub(table)
}

fn put_offset(buf: &mut [u8], size: usize, index: usize, value: usize) -> Option<()> {
    let value = u16::try_from(value).ok()?;
    let back = index.checked_add(1)?.checked_mul(2)?;
    put(buf, size.checked_sub(back)?, &value.to_be_bytes())
}

/// A node of `size` bytes: the descriptor, `records` back to back from
/// offset 14, and the offset table with its free-space entry. Fails when the
/// records do not fit.
pub fn encode_node(
    size: usize,
    kind: NodeKind,
    height: u8,
    forward: u32,
    backward: u32,
    records: &[&[u8]],
) -> Result<Vec<u8>> {
    let count = u16::try_from(records.len()).map_err(|_| no_fit())?;
    let mut room = node_capacity(size, records.len()).ok_or_else(no_fit)?;
    let mut buf = vec![0u8; size];
    put(&mut buf, 0, &forward.to_be_bytes()).ok_or_else(no_fit)?;
    put(&mut buf, 4, &backward.to_be_bytes()).ok_or_else(no_fit)?;
    put(&mut buf, 8, &[kind.to_byte(), height]).ok_or_else(no_fit)?;
    put(&mut buf, 10, &count.to_be_bytes()).ok_or_else(no_fit)?;
    let mut at = NODE_DESCRIPTOR_LEN;
    for (i, record) in records.iter().enumerate() {
        room = room.checked_sub(record.len()).ok_or_else(no_fit)?;
        put(&mut buf, at, record).ok_or_else(no_fit)?;
        put_offset(&mut buf, size, i, at).ok_or_else(no_fit)?;
        at = at.checked_add(record.len()).ok_or_else(no_fit)?;
    }
    put_offset(&mut buf, size, records.len(), at).ok_or_else(no_fit)?;
    Ok(buf)
}

/// The key length field followed by `key`; fails when `key` is longer than
/// the tree allows.
fn key_field(rules: &KeyRules, key: &[u8]) -> Result<Vec<u8>> {
    let too_long = || Error::unsupported("key longer than the tree's maximum key length");
    let len = u16::try_from(key.len())
        .ok()
        .filter(|&l| l <= rules.max_key_length)
        .ok_or_else(too_long)?;
    let mut out = Vec::with_capacity(key.len().saturating_add(3));
    if rules.big_keys {
        out.extend_from_slice(&len.to_be_bytes());
    } else {
        out.push(u8::try_from(len).map_err(|_| too_long())?);
    }
    out.extend_from_slice(key);
    Ok(out)
}

fn pad_even(record: &mut Vec<u8>) {
    if record.len() & 1 == 1 {
        record.push(0);
    }
}

/// A leaf record: the key length field, the key, a pad byte when the data
/// would start at an odd offset, then `data`. The record itself is not
/// padded at its end (the writer pads what it inserts).
pub fn leaf_record(rules: &KeyRules, key: &[u8], data: &[u8]) -> Result<Vec<u8>> {
    let mut record = key_field(rules, key)?;
    pad_even(&mut record);
    record.extend_from_slice(data);
    Ok(record)
}

/// An index record pointing at `child`. Without variable index keys the key
/// field is zero-filled to `max_key_length` bytes.
pub fn index_record(rules: &KeyRules, key: &[u8], child: u32) -> Result<Vec<u8>> {
    let mut record = key_field(rules, key)?;
    if !rules.variable_index_keys {
        // Every index key of such a tree has the maximum length, in its
        // length field too (`fsck_hfs` rejects the node otherwise).
        if rules.big_keys {
            put(&mut record, 0, &rules.max_key_length.to_be_bytes()).ok_or_else(no_fit)?;
        } else {
            let max = u8::try_from(rules.max_key_length).map_err(|_| no_fit())?;
            put(&mut record, 0, &[max]).ok_or_else(no_fit)?;
        }
        let len_field = if rules.big_keys { 2usize } else { 1 };
        let occupied = len_field
            .checked_add(usize::from(rules.max_key_length))
            .ok_or_else(no_fit)?;
        if record.len() < occupied {
            record.resize(occupied, 0);
        }
    }
    pad_even(&mut record);
    record.extend_from_slice(&child.to_be_bytes());
    Ok(record)
}

/// The 106 bytes of a header record. Fields the struct does not carry
/// (`clumpSize`, reserved) are zero.
pub fn encode_header_record(h: &HeaderRecord) -> Vec<u8> {
    let mut b = vec![0u8; HEADER_RECORD_LEN];
    let fields: [(usize, &[u8]); 11] = [
        (0, &h.depth.to_be_bytes()),
        (2, &h.root_node.to_be_bytes()),
        (6, &h.leaf_records.to_be_bytes()),
        (10, &h.first_leaf.to_be_bytes()),
        (14, &h.last_leaf.to_be_bytes()),
        (18, &h.node_size.to_be_bytes()),
        (20, &h.max_key_length.to_be_bytes()),
        (22, &h.total_nodes.to_be_bytes()),
        (26, &h.free_nodes.to_be_bytes()),
        (36, &[h.btree_type, h.key_compare_type]),
        (38, &h.attributes.to_be_bytes()),
    ];
    for (at, bytes) in fields {
        // The buffer is 106 bytes; every field lies inside it.
        let _ = put(&mut b, at, bytes);
    }
    b
}

/// Node 0: the header record, a 128-byte user data record, and a map record
/// that fills the rest of the node. The map marks nodes `0..total_nodes` as
/// in use, as far as it reaches.
pub fn encode_header_node(h: &HeaderRecord) -> Result<Vec<u8>> {
    let size = usize::from(h.node_size);
    let map_len = size
        .checked_sub(MAP_RECORD_AT)
        .and_then(|n| n.checked_sub(8))
        .filter(|&n| n > 0)
        .ok_or_else(no_fit)?;
    let mut map = vec![0u8; map_len];
    let used = usize::try_from(h.total_nodes)
        .unwrap_or(usize::MAX)
        .min(map_len.saturating_mul(8));
    for n in 0..used {
        if let Some(byte) = map.get_mut(n >> 3) {
            *byte |= 0x80 >> (n & 7);
        }
    }
    let header = encode_header_record(h);
    let user = [0u8; USER_RECORD_LEN];
    encode_node(size, NodeKind::Header, 0, 0, 0, &[&header, &user, &map])
}

/// Sets or clears the use bit of node `number` in the map record of a node
/// built by [`encode_header_node`]. Fails when the bit lies outside the node.
pub fn set_map_bit(header_node: &mut [u8], number: usize, used: bool) -> Result<()> {
    let at = MAP_RECORD_AT.checked_add(number >> 3).ok_or_else(no_fit)?;
    let byte = header_node.get_mut(at).ok_or_else(no_fit)?;
    let bit = 0x80u8 >> (number & 7);
    if used {
        *byte |= bit;
    } else {
        *byte &= !bit;
    }
    Ok(())
}

/// The bytes of an empty tree file of `total_nodes` nodes: the header node
/// (only node 0 in use, `depth` 0) and zeroed free nodes. Used to format a
/// tree and by tests.
pub fn encode_empty_tree(
    node_size: u16,
    total_nodes: u32,
    max_key_length: u16,
    attributes: u32,
    key_compare_type: u8,
) -> Result<Vec<u8>> {
    let h = HeaderRecord {
        depth: 0,
        root_node: 0,
        leaf_records: 0,
        first_leaf: 0,
        last_leaf: 0,
        node_size,
        max_key_length,
        total_nodes,
        free_nodes: total_nodes.saturating_sub(1),
        btree_type: 0,
        key_compare_type,
        attributes,
    };
    let mut out = encode_header_node(&h)?;
    for n in 1..usize::try_from(total_nodes).unwrap_or(usize::MAX) {
        set_map_bit(&mut out, n, false)?;
    }
    let total = usize::try_from(total_nodes)
        .ok()
        .and_then(|n| n.checked_mul(usize::from(node_size)))
        .ok_or_else(no_fit)?;
    out.resize(total, 0);
    Ok(out)
}

// ---------------------------------------------------------------------
// The node map.
// ---------------------------------------------------------------------

/// Where one piece of the node bitmap sits: `len` bytes at `start` in node
/// `node` (the header node's record 2, or a map node's record 0).
#[derive(Debug, Clone, Copy)]
struct MapSeg {
    node: u32,
    start: usize,
    len: usize,
}

/// The pieces of the node bitmap: the header node's map record, then the
/// records of the map nodes chained by forward links. Stops once the pieces
/// cover `total_nodes` bits. A link that repeats, or a map node of the wrong
/// kind, is an error.
fn map_segments(
    structure: &'static str,
    total_nodes: u32,
    header_node: &Node,
    read: &mut dyn FnMut(u32) -> Result<Node>,
) -> Result<Vec<MapSeg>> {
    let other = |node: u32, what: &'static str| {
        corrupt(structure, Location::Node(node), CorruptKind::Other(what))
    };
    let span = header_node
        .record_span(MAP_RECORD)
        .ok_or_else(|| other(0, "header node has no map record"))?;
    let mut segs = vec![MapSeg {
        node: 0,
        start: span.start,
        len: span.len(),
    }];
    let mut bits = len64(span.len()).saturating_mul(8);
    let mut seen: HashSet<u32> = HashSet::new();
    seen.insert(0);
    let mut next = header_node.forward();
    let mut hops: u32 = 0;
    // Bounded by `total_nodes` hops, and by the bits needed.
    while next != 0 && bits < u64::from(total_nodes) {
        if hops >= total_nodes || !seen.insert(next) {
            return Err(corrupt(
                structure,
                Location::Node(next),
                CorruptKind::Loop {
                    what: "map node chain",
                },
            ));
        }
        hops = hops.saturating_add(1);
        let node = read(next)?;
        if node.kind() != NodeKind::Map {
            return Err(other(
                next,
                "map chain reaches a node that is not a map node",
            ));
        }
        let span = node
            .record_span(0)
            .ok_or_else(|| other(next, "map node has no record"))?;
        bits = bits.saturating_add(len64(span.len()).saturating_mul(8));
        segs.push(MapSeg {
            node: next,
            start: span.start,
            len: span.len(),
        });
        next = node.forward();
    }
    Ok(segs)
}

fn seg_bits(segs: &[MapSeg]) -> u64 {
    segs.iter().fold(0u64, |acc, s| {
        acc.saturating_add(len64(s.len).saturating_mul(8))
    })
}

/// Checks a header the writer is willing to work with (stricter than the
/// reader: the whole tree must lie inside the fork).
fn validate_header(h: &HeaderRecord, file_len: u64, structure: &'static str) -> Result<()> {
    let at = Location::Node(0);
    let invalid = |field: &'static str, value: u64| {
        corrupt(structure, at, CorruptKind::InvalidValue { field, value })
    };
    if h.total_nodes == 0 {
        return Err(invalid("total nodes", 0));
    }
    let size = u64::from(h.node_size);
    let bytes = u64::from(h.total_nodes).checked_mul(size).ok_or_else(|| {
        corrupt(
            structure,
            at,
            CorruptKind::Overflow {
                field: "tree length",
            },
        )
    })?;
    if bytes > file_len {
        return Err(corrupt(
            structure,
            at,
            CorruptKind::OutOfRange {
                field: "total nodes",
                value: u64::from(h.total_nodes),
                limit_name: "nodes in the fork",
                limit: file_len.checked_div(size).unwrap_or(0),
            },
        ));
    }
    if h.depth > MAX_DEPTH {
        return Err(corrupt(
            structure,
            at,
            CorruptKind::LimitExceeded {
                what: "tree depth",
                limit: u64::from(MAX_DEPTH),
            },
        ));
    }
    if (h.root_node == 0) != (h.depth == 0) {
        return Err(invalid("tree depth", u64::from(h.depth)));
    }
    if h.root_node != 0 {
        for (field, value) in [
            ("root node", h.root_node),
            ("first leaf node", h.first_leaf),
            ("last leaf node", h.last_leaf),
        ] {
            if value == 0 || value >= h.total_nodes {
                return Err(invalid(field, u64::from(value)));
            }
        }
    }
    if h.free_nodes >= h.total_nodes {
        return Err(invalid("free nodes", u64::from(h.free_nodes)));
    }
    let rules = h.rules();
    let len_field: usize = if rules.big_keys { 2 } else { 1 };
    if h.max_key_length == 0 || (!rules.big_keys && h.max_key_length > 255) {
        return Err(invalid("max key length", u64::from(h.max_key_length)));
    }
    // Two of the biggest index records must fit a node, or no node can split.
    let index_max = len_field
        .saturating_add(usize::from(h.max_key_length))
        .saturating_add(1)
        .saturating_add(4)
        .saturating_add(2);
    let needed = index_max
        .saturating_mul(2)
        .saturating_add(NODE_DESCRIPTOR_LEN)
        .saturating_add(2);
    if needed > usize::from(h.node_size) {
        return Err(invalid("max key length", u64::from(h.max_key_length)));
    }
    Ok(())
}

// ---------------------------------------------------------------------
// The writer.
// ---------------------------------------------------------------------

/// The content of a cached node.
#[derive(Clone)]
enum Body {
    Live(Node),
    /// A freed node: written as zeros, never read back as a tree node.
    Zero,
}

#[derive(Clone)]
struct Slot {
    body: Body,
    /// Changed since the last `mark_clean`.
    dirty: bool,
    /// Allocated since the last `mark_clean`.
    fresh: bool,
}

/// One node of a descent: which node, and the record position in it (the
/// child chosen in an index node; the insertion point in a leaf).
#[derive(Debug, Clone, Copy)]
struct Step {
    node: u32,
    pos: u16,
}

/// A saved state of a [`TreeWriter`], for [`TreeWriter::rollback`].
#[derive(Debug, Clone, Copy)]
pub struct TreeCheckpoint {
    epoch: u64,
    undo_len: usize,
    header: HeaderRecord,
    file_len: u64,
    /// Pieces of the node map at the time (a map node added since is
    /// forgotten again).
    segs_len: usize,
}

enum Plan {
    Fit,
    Empty,
    Split(usize),
}

/// Edits a B-tree in memory. See the module documentation.
///
/// `cmp(a, b)` orders two keys (the bytes after the key length field).
pub struct TreeWriter<C> {
    file: Arc<dyn BlockSource>,
    /// The tree file's length as the writer knows it (grown by the hook).
    file_len: u64,
    header: HeaderRecord,
    /// The header as last written into node 0.
    synced: HeaderRecord,
    rules: KeyRules,
    structure: &'static str,
    cmp: C,
    cache: HashMap<u32, Slot>,
    /// Previous slot of every node changed since the last `mark_clean`.
    undo: Vec<(u32, Option<Slot>)>,
    epoch: u64,
    segs: Vec<MapSeg>,
    zero: Box<[u8]>,
}

impl<C> TreeWriter<C>
where
    C: Fn(&[u8], &[u8]) -> Result<Ordering>,
{
    /// A writer over `tree`, which the reader has already opened. Fails when
    /// the header or the node map is not one the writer will work with.
    pub fn open(tree: &BTree, cmp: C) -> Result<Self> {
        let structure = tree.structure();
        let header = *tree.header();
        let file = Arc::clone(tree.file());
        validate_header(&header, file.len(), structure)?;
        let node_size = usize::from(header.node_size);
        let mut writer = Self {
            file_len: file.len(),
            file,
            header,
            synced: header,
            rules: header.rules(),
            structure,
            cmp,
            cache: HashMap::new(),
            undo: Vec::new(),
            epoch: 0,
            segs: Vec::new(),
            zero: vec![0u8; node_size].into_boxed_slice(),
        };
        writer.load(0)?;
        let header_node = writer.live(0)?.clone();
        if header_node.kind() != NodeKind::Header
            || header_node.record_span(0).map(|s| s.start) != Some(NODE_DESCRIPTOR_LEN)
        {
            return Err(writer.err(0, CorruptKind::Other("node 0 is not a header node")));
        }
        let mut read = |n: u32| -> Result<Node> {
            writer.load(n)?;
            writer.live(n).cloned()
        };
        let segs = map_segments(structure, header.total_nodes, &header_node, &mut read)?;
        if seg_bits(&segs) < u64::from(header.total_nodes) {
            return Err(writer.err(0, CorruptKind::Other("node map does not cover the tree")));
        }
        writer.segs = segs;
        Ok(writer)
    }

    /// The header as the writer has it now (not yet on disk).
    pub fn header(&self) -> &HeaderRecord {
        &self.header
    }

    /// Node size in bytes.
    pub fn node_size(&self) -> usize {
        usize::from(self.header.node_size)
    }

    /// The tree file's length in bytes as the writer knows it: it grows when
    /// the growth hook gave more room.
    pub fn len(&self) -> u64 {
        self.file_len
    }

    /// True when the tree file has no bytes.
    pub fn is_empty(&self) -> bool {
        self.file_len == 0
    }

    /// Replaces the fork nodes are read from, for a tree file that has grown.
    pub fn set_source(&mut self, file: Arc<dyn BlockSource>) {
        self.file = file;
    }

    // ---- errors and cache ----

    fn err(&self, node: u32, kind: CorruptKind) -> Error {
        corrupt(self.structure, Location::Node(node), kind)
    }

    fn other(&self, node: u32, what: &'static str) -> Error {
        self.err(node, CorruptKind::Other(what))
    }

    /// Makes sure node `n` is in the cache, reading and validating it.
    fn load(&mut self, n: u32) -> Result<()> {
        if self.cache.contains_key(&n) {
            return Ok(());
        }
        let total = self.header.total_nodes;
        if n >= total {
            return Err(self.err(
                n,
                CorruptKind::OutOfRange {
                    field: "node number",
                    value: u64::from(n),
                    limit_name: "total nodes",
                    limit: u64::from(total),
                },
            ));
        }
        let size = u64::from(self.header.node_size);
        let start = u64::from(n)
            .checked_mul(size)
            .ok_or_else(|| self.err(n, CorruptKind::Overflow { field: "node end" }))?;
        let end = start
            .checked_add(size)
            .ok_or_else(|| self.err(n, CorruptKind::Overflow { field: "node end" }))?;
        let available = self.file.len();
        if end > available {
            return Err(self.err(
                n,
                CorruptKind::OutOfRange {
                    field: "node end",
                    value: end,
                    limit_name: "fork length",
                    limit: available,
                },
            ));
        }
        let mut buf = vec![0u8; usize::from(self.header.node_size)].into_boxed_slice();
        self.file.read_at(start, &mut buf)?;
        let node = Node::parse(n, buf, self.rules, self.structure)?;
        self.cache.insert(
            n,
            Slot {
                body: Body::Live(node),
                dirty: false,
                fresh: false,
            },
        );
        Ok(())
    }

    /// A node that is in the cache and not freed.
    fn live(&self, n: u32) -> Result<&Node> {
        match self.cache.get(&n) {
            Some(Slot {
                body: Body::Live(node),
                ..
            }) => Ok(node),
            Some(_) => Err(self.other(n, "link to a freed node")),
            None => Err(self.other(n, "node is not loaded")),
        }
    }

    /// Replaces node `n`, remembering what was there for `rollback`.
    fn store(&mut self, n: u32, body: Body, fresh: bool) {
        let previous = self.cache.remove(&n);
        let was_fresh = previous.as_ref().is_some_and(|s| s.fresh);
        self.undo.push((n, previous));
        self.cache.insert(
            n,
            Slot {
                body,
                dirty: true,
                fresh: fresh || was_fresh,
            },
        );
    }

    /// Edits a copy of node `n`'s bytes with `edit`, validates the result and
    /// stores it.
    fn rewrite(&mut self, n: u32, edit: impl FnOnce(&mut [u8]) -> Result<()>) -> Result<()> {
        self.load(n)?;
        let mut buf = self.live(n)?.buf().to_vec().into_boxed_slice();
        edit(&mut buf)?;
        let node = Node::parse(n, buf, self.rules, self.structure)?;
        self.store(n, Body::Live(node), false);
        Ok(())
    }

    /// Sets the forward and/or backward link of node `n`.
    fn set_links(&mut self, n: u32, forward: Option<u32>, backward: Option<u32>) -> Result<()> {
        let structure = self.structure;
        let bad = move || {
            corrupt(
                structure,
                Location::Node(n),
                CorruptKind::Other("node link cannot be written"),
            )
        };
        self.rewrite(n, |buf| {
            if let Some(f) = forward {
                put(buf, 0, &f.to_be_bytes()).ok_or_else(bad)?;
            }
            if let Some(b) = backward {
                put(buf, 4, &b.to_be_bytes()).ok_or_else(bad)?;
            }
            Ok(())
        })
    }

    // ---- checkpoint ----

    /// Saves the state for [`Self::rollback`].
    pub fn checkpoint(&self) -> TreeCheckpoint {
        TreeCheckpoint {
            epoch: self.epoch,
            undo_len: self.undo.len(),
            header: self.header,
            file_len: self.file_len,
            segs_len: self.segs.len(),
        }
    }

    /// Restores every node, the header and the file length to `cp`. A
    /// checkpoint from before the last [`Self::mark_clean`] does nothing.
    pub fn rollback(&mut self, cp: TreeCheckpoint) {
        if cp.epoch != self.epoch || cp.undo_len > self.undo.len() {
            return;
        }
        while self.undo.len() > cp.undo_len {
            let Some((n, previous)) = self.undo.pop() else {
                break;
            };
            match previous {
                Some(slot) => {
                    self.cache.insert(n, slot);
                }
                None => {
                    self.cache.remove(&n);
                }
            }
        }
        self.header = cp.header;
        self.synced = cp.header;
        self.file_len = cp.file_len;
        self.segs.truncate(cp.segs_len);
    }

    /// The changed nodes as `(byte offset in the tree file, bytes)`: new
    /// nodes first, then changed existing nodes, the header node last. Write
    /// them in this order (design §3.4: a node is on disk before the node
    /// that points at it).
    pub fn dirty_nodes(&self) -> Vec<(u64, &[u8])> {
        let size = u64::from(self.header.node_size);
        let mut fresh: Vec<u32> = Vec::new();
        let mut changed: Vec<u32> = Vec::new();
        let mut header_dirty = false;
        for (&n, slot) in &self.cache {
            if !slot.dirty {
                continue;
            }
            if n == 0 {
                header_dirty = true;
            } else if slot.fresh {
                fresh.push(n);
            } else {
                changed.push(n);
            }
        }
        fresh.sort_unstable();
        changed.sort_unstable();
        if header_dirty {
            changed.push(0);
        }
        let mut out = Vec::with_capacity(fresh.len().saturating_add(changed.len()));
        for n in fresh.into_iter().chain(changed) {
            let Some(slot) = self.cache.get(&n) else {
                continue;
            };
            let bytes: &[u8] = match &slot.body {
                Body::Live(node) => node.buf(),
                Body::Zero => &self.zero,
            };
            out.push((u64::from(n).saturating_mul(size), bytes));
        }
        out
    }

    /// Bytes in the nodes changed since the last `mark_clean`.
    pub fn dirty_len(&self) -> u64 {
        let changed = self.cache.values().filter(|slot| slot.dirty).count();
        u64::try_from(changed)
            .unwrap_or(u64::MAX)
            .saturating_mul(u64::from(self.header.node_size))
    }

    /// Says the dirty nodes are written. Older checkpoints stop being valid.
    pub fn mark_clean(&mut self) {
        for slot in self.cache.values_mut() {
            slot.dirty = false;
            slot.fresh = false;
        }
        self.undo.clear();
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Runs one public edit atomically.
    fn op<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let cp = self.checkpoint();
        let result = f(self).and_then(|v| self.finish().map(|()| v));
        if result.is_err() {
            self.rollback(cp);
        }
        result
    }

    /// Writes the header record into node 0 when it changed.
    fn finish(&mut self) -> Result<()> {
        if self.header == self.synced {
            return Ok(());
        }
        let h = self.header;
        let structure = self.structure;
        let bad = move || {
            corrupt(
                structure,
                Location::Node(0),
                CorruptKind::Other("header record cannot be written"),
            )
        };
        self.rewrite(0, |buf| {
            let start = NODE_DESCRIPTOR_LEN;
            let fields: [(usize, &[u8]); 7] = [
                (0, &h.depth.to_be_bytes()),
                (2, &h.root_node.to_be_bytes()),
                (6, &h.leaf_records.to_be_bytes()),
                (10, &h.first_leaf.to_be_bytes()),
                (14, &h.last_leaf.to_be_bytes()),
                (22, &h.total_nodes.to_be_bytes()),
                (26, &h.free_nodes.to_be_bytes()),
            ];
            for (at, bytes) in fields {
                put(buf, start.saturating_add(at), bytes).ok_or_else(bad)?;
            }
            Ok(())
        })?;
        self.synced = h;
        Ok(())
    }

    // ---- reading ----

    /// The data of the record with `key` (pad byte included), as the tree
    /// stands now with every unwritten change.
    pub fn get(&mut self, key: &[u8]) -> Result<Option<Vec<u8>>> {
        if self.header.root_node == 0 {
            return Ok(None);
        }
        let (path, found) = self.descend(key)?;
        if !found {
            return Ok(None);
        }
        let Some(step) = path.last() else {
            return Ok(None);
        };
        let rec = self.live(step.node)?.record(step.pos)?;
        Ok(Some(rec.data.to_vec()))
    }

    /// Calls `visit(key, data)` for every record in key order, until it
    /// returns `Break`. Bounded by the node count.
    pub fn scan(&mut self, visit: Visit<'_>) -> Result<()> {
        if self.header.root_node == 0 {
            return Ok(());
        }
        let total = self.header.total_nodes;
        let mut n = self.header.first_leaf;
        let mut hops: u32 = 0;
        while n != 0 {
            if hops >= total {
                return Err(self.err(
                    n,
                    CorruptKind::LimitExceeded {
                        what: "leaf chain",
                        limit: u64::from(total),
                    },
                ));
            }
            hops = hops.saturating_add(1);
            self.load(n)?;
            let node = self.live(n)?;
            if node.kind() != NodeKind::Leaf {
                return Err(self.other(n, "leaf chain reaches a node that is not a leaf"));
            }
            for i in 0..node.len() {
                let rec = node.record(i)?;
                if visit(rec.key, rec.data).is_break() {
                    return Ok(());
                }
            }
            n = node.forward();
        }
        Ok(())
    }

    /// Like [`Self::scan`], but starts at the first record not less than
    /// `key` (the bytes after the key length field). Bounded by the node
    /// count.
    pub fn scan_from(&mut self, key: &[u8], visit: Visit<'_>) -> Result<()> {
        if self.header.root_node == 0 {
            return Ok(());
        }
        let (path, _) = self.descend(key)?;
        let step = path
            .last()
            .copied()
            .ok_or_else(|| self.other(0, "descent gave no path"))?;
        let total = self.header.total_nodes;
        let (mut n, mut first) = (step.node, step.pos);
        let mut hops: u32 = 0;
        while n != 0 {
            if hops >= total {
                return Err(self.err(
                    n,
                    CorruptKind::LimitExceeded {
                        what: "leaf chain",
                        limit: u64::from(total),
                    },
                ));
            }
            hops = hops.saturating_add(1);
            self.load(n)?;
            let node = self.live(n)?;
            if node.kind() != NodeKind::Leaf {
                return Err(self.other(n, "leaf chain reaches a node that is not a leaf"));
            }
            for i in first..node.len() {
                let rec = node.record(i)?;
                if visit(rec.key, rec.data).is_break() {
                    return Ok(());
                }
            }
            n = node.forward();
            first = 0;
        }
        Ok(())
    }

    /// Descends to the leaf for `key`. Returns the path (one step per level,
    /// root first) and whether the leaf has a record equal to `key` at the
    /// last step's position. The tree must not be empty.
    fn descend(&mut self, key: &[u8]) -> Result<(Vec<Step>, bool)> {
        let depth = self.header.depth;
        let total = self.header.total_nodes;
        if depth == 0 || depth > MAX_DEPTH || self.header.root_node == 0 {
            return Err(self.other(0, "tree has no root"));
        }
        let mut path = Vec::with_capacity(usize::from(depth));
        let mut current = self.header.root_node;
        // Bounded: the height falls by one per turn, from at most MAX_DEPTH.
        for height in (1..=depth).rev() {
            self.load(current)?;
            let node = self.live(current)?;
            self.check_level(node, height)?;
            if height == 1 {
                let (pos, found) = lower_bound(node, &self.cmp, key)?;
                path.push(Step { node: current, pos });
                return Ok((path, found));
            }
            let pos = upper_bound(node, &self.cmp, key)?.saturating_sub(1);
            let child = child_of(node, pos)?;
            if child == 0 || child >= total {
                return Err(self.err(
                    current,
                    CorruptKind::OutOfRange {
                        field: "child node number",
                        value: u64::from(child),
                        limit_name: "total nodes",
                        limit: u64::from(total),
                    },
                ));
            }
            path.push(Step { node: current, pos });
            current = child;
        }
        Err(self.other(current, "descent did not reach a leaf"))
    }

    fn check_level(&self, node: &Node, height: u16) -> Result<()> {
        let n = node.number();
        if u16::from(node.height()) != height {
            return Err(self.err(
                n,
                CorruptKind::InvalidValue {
                    field: "node height",
                    value: u64::from(node.height()),
                },
            ));
        }
        let want = if height == 1 {
            NodeKind::Leaf
        } else {
            NodeKind::Index
        };
        if node.kind() != want {
            return Err(self.err(
                n,
                CorruptKind::InvalidValue {
                    field: "node kind",
                    value: u64::from(node.kind().to_byte()),
                },
            ));
        }
        if want == NodeKind::Index && node.is_empty() {
            return Err(self.other(n, "index node has no records"));
        }
        Ok(())
    }

    // ---- public edits ----

    /// Adds a record. `key` is the key bytes after the length field; `data`
    /// the payload. Fails with `AlreadyExists` when the tree has a key equal
    /// to `key`. The record is padded to an even length.
    pub fn insert(&mut self, key: &[u8], data: &[u8], grow: Grow<'_>) -> Result<()> {
        let record = self.leaf_record_for(key, data)?;
        self.op(|w| {
            let leaf_records = w
                .header
                .leaf_records
                .checked_add(1)
                .ok_or_else(|| w.other(0, "leaf record count overflows"))?;
            if w.header.root_node == 0 {
                let n = w.alloc_node(grow)?;
                let size = w.node_size();
                let buf = encode_node(size, NodeKind::Leaf, 1, 0, 0, &[&record])?;
                let node = Node::parse(n, buf.into_boxed_slice(), w.rules, w.structure)?;
                w.store(n, Body::Live(node), true);
                w.header.root_node = n;
                w.header.first_leaf = n;
                w.header.last_leaf = n;
                w.header.depth = 1;
            } else {
                let (path, found) = w.descend(key)?;
                if found {
                    return Err(Error::AlreadyExists { name: hex(key) });
                }
                let (level, pos) = leaf_position(&path)?;
                w.apply(&path, level, pos, 0, &[record], grow)?;
            }
            w.header.leaf_records = leaf_records;
            Ok(())
        })
    }

    /// Removes the record with `key`. `NotFound` when there is none.
    pub fn delete(&mut self, key: &[u8]) -> Result<()> {
        if self.header.root_node == 0 {
            return Err(Error::NotFound { node: 0 });
        }
        self.op(|w| {
            let (path, found) = w.descend(key)?;
            if !found {
                return Err(Error::NotFound { node: 0 });
            }
            let leaf_records = w
                .header
                .leaf_records
                .checked_sub(1)
                .ok_or_else(|| w.other(0, "leaf record count is already zero"))?;
            let (level, pos) = leaf_position(&path)?;
            w.apply(&path, level, pos, 1, &[], &mut no_growth)?;
            w.header.leaf_records = leaf_records;
            w.collapse_root()
        })
    }

    /// Rewrites the record with `key` as `new_key` and `data`. `new_key`
    /// must compare equal to `key` (a case-only rename, a changed counter);
    /// when the record grows past its node the node splits. `NotFound` when
    /// there is no record with `key`.
    pub fn replace(
        &mut self,
        key: &[u8],
        new_key: &[u8],
        data: &[u8],
        grow: Grow<'_>,
    ) -> Result<()> {
        let record = self.leaf_record_for(new_key, data)?;
        if (self.cmp)(new_key, key)? != Ordering::Equal {
            return Err(Error::unsupported(
                "replace would change the position of the key",
            ));
        }
        if self.header.root_node == 0 {
            return Err(Error::NotFound { node: 0 });
        }
        self.op(|w| {
            let (path, found) = w.descend(key)?;
            if !found {
                return Err(Error::NotFound { node: 0 });
            }
            let (level, pos) = leaf_position(&path)?;
            w.apply(&path, level, pos, 1, &[record], grow)
        })
    }

    /// A padded leaf record, checked against the node size.
    fn leaf_record_for(&self, key: &[u8], data: &[u8]) -> Result<Vec<u8>> {
        let mut record = leaf_record(&self.rules, key, data)?;
        pad_even(&mut record);
        // Two records must fit a node, or it could not split.
        let half = self
            .node_size()
            .saturating_sub(NODE_DESCRIPTOR_LEN)
            .saturating_sub(4)
            .checked_div(2)
            .unwrap_or(0);
        if record.len().saturating_add(2) > half {
            return Err(Error::unsupported("record too large for the tree's nodes"));
        }
        Ok(record)
    }

    // ---- structure edits ----

    /// Replaces `remove` records of the node at `level` of `path` starting at
    /// `at` with `add`, splitting, freeing and updating the parents as
    /// needed.
    fn apply(
        &mut self,
        path: &[Step],
        level: usize,
        at: u16,
        remove: u16,
        add: &[Vec<u8>],
        grow: Grow<'_>,
    ) -> Result<()> {
        let n = path
            .get(level)
            .ok_or_else(|| self.other(0, "path is shorter than the tree"))?
            .node;
        self.load(n)?;
        let size = self.node_size();
        let (plan, kind, height, fwd, bwd) = {
            let node = self.live(n)?;
            let list = edit_list(node, at, remove, add)?;
            let plan = if list.is_empty() {
                Plan::Empty
            } else if fits(size, &list) {
                Plan::Fit
            } else {
                Plan::Split(choose_split(size, &list).ok_or_else(no_fit)?)
            };
            (
                plan,
                node.kind(),
                node.height(),
                node.forward(),
                node.backward(),
            )
        };
        match plan {
            Plan::Fit => {
                let buf = {
                    let node = self.live(n)?;
                    let list = edit_list(node, at, remove, add)?;
                    encode_node(size, kind, height, fwd, bwd, &list)?
                };
                let node = Node::parse(n, buf.into_boxed_slice(), self.rules, self.structure)?;
                self.store(n, Body::Live(node), false);
                if at == 0 {
                    self.fix_parent_key(path, level, grow)?;
                }
                Ok(())
            }
            Plan::Empty => {
                self.free_node(n)?;
                match level.checked_sub(1) {
                    None => {
                        self.header.root_node = 0;
                        self.header.depth = 0;
                        self.header.first_leaf = 0;
                        self.header.last_leaf = 0;
                        Ok(())
                    }
                    Some(parent) => {
                        let pos = path
                            .get(parent)
                            .ok_or_else(|| self.other(n, "path is shorter than the tree"))?
                            .pos;
                        self.apply(path, parent, pos, 1, &[], grow)
                    }
                }
            }
            Plan::Split(k) => {
                let right = self.alloc_node(grow)?;
                let (left_buf, right_buf) = {
                    let node = self.live(n)?;
                    let list = edit_list(node, at, remove, add)?;
                    let (l, r) = list.split_at_checked(k).ok_or_else(no_fit)?;
                    (
                        encode_node(size, kind, height, right, bwd, l)?,
                        encode_node(size, kind, height, fwd, n, r)?,
                    )
                };
                let left_node =
                    Node::parse(n, left_buf.into_boxed_slice(), self.rules, self.structure)?;
                let right_node = Node::parse(
                    right,
                    right_buf.into_boxed_slice(),
                    self.rules,
                    self.structure,
                )?;
                let left_key = left_node.record(0)?.key.to_vec();
                let right_key = right_node.record(0)?.key.to_vec();
                self.store(n, Body::Live(left_node), false);
                self.store(right, Body::Live(right_node), true);
                if fwd != 0 {
                    if fwd == n || fwd == right {
                        return Err(self.err(
                            n,
                            CorruptKind::Loop {
                                what: "sibling chain",
                            },
                        ));
                    }
                    self.set_links(fwd, None, Some(right))?;
                }
                if kind == NodeKind::Leaf && self.header.last_leaf == n {
                    self.header.last_leaf = right;
                }
                let records = [
                    index_record(&self.rules, &left_key, n)?,
                    index_record(&self.rules, &right_key, right)?,
                ];
                match level.checked_sub(1) {
                    None => self.grow_root(height, &records, grow),
                    Some(parent) => {
                        let pos = path
                            .get(parent)
                            .ok_or_else(|| self.other(n, "path is shorter than the tree"))?
                            .pos;
                        self.apply(path, parent, pos, 1, &records, grow)
                    }
                }
            }
        }
    }

    /// The first record of the node at `level` may have changed: make the
    /// parent's key equal it.
    fn fix_parent_key(&mut self, path: &[Step], level: usize, grow: Grow<'_>) -> Result<()> {
        let Some(parent) = level.checked_sub(1) else {
            return Ok(());
        };
        let (Some(here), Some(above)) = (path.get(level), path.get(parent)) else {
            return Err(self.other(0, "path is shorter than the tree"));
        };
        let first = self.live(here.node)?.record(0)?.key.to_vec();
        self.load(above.node)?;
        let same = self.live(above.node)?.record(above.pos)?.key == first.as_slice();
        if same {
            return Ok(());
        }
        let record = index_record(&self.rules, &first, here.node)?;
        self.apply(path, parent, above.pos, 1, &[record], grow)
    }

    /// Adds a level: a new root over the old root's two halves.
    fn grow_root(&mut self, old_height: u8, records: &[Vec<u8>; 2], grow: Grow<'_>) -> Result<()> {
        let depth = self
            .header
            .depth
            .checked_add(1)
            .filter(|&d| d <= MAX_DEPTH)
            .ok_or_else(|| {
                self.err(
                    0,
                    CorruptKind::LimitExceeded {
                        what: "tree depth",
                        limit: u64::from(MAX_DEPTH),
                    },
                )
            })?;
        let height = old_height
            .checked_add(1)
            .ok_or_else(|| self.other(0, "node height overflows"))?;
        let root = self.alloc_node(grow)?;
        let list: Vec<&[u8]> = records.iter().map(Vec::as_slice).collect();
        let buf = encode_node(self.node_size(), NodeKind::Index, height, 0, 0, &list)?;
        let node = Node::parse(root, buf.into_boxed_slice(), self.rules, self.structure)?;
        self.store(root, Body::Live(node), true);
        self.header.root_node = root;
        self.header.depth = depth;
        Ok(())
    }

    /// While the root is an index node with one child, the child becomes the
    /// root.
    fn collapse_root(&mut self) -> Result<()> {
        // Bounded by the tree depth.
        for _ in 0..=MAX_DEPTH {
            if self.header.root_node == 0 || self.header.depth <= 1 {
                return Ok(());
            }
            let root = self.header.root_node;
            self.load(root)?;
            let node = self.live(root)?;
            if node.kind() != NodeKind::Index || node.len() != 1 {
                return Ok(());
            }
            let child = child_of(node, 0)?;
            if child == 0 || child >= self.header.total_nodes || child == root {
                return Err(self.err(
                    root,
                    CorruptKind::OutOfRange {
                        field: "child node number",
                        value: u64::from(child),
                        limit_name: "total nodes",
                        limit: u64::from(self.header.total_nodes),
                    },
                ));
            }
            self.free_node(root)?;
            self.header.root_node = child;
            self.header.depth = self
                .header
                .depth
                .checked_sub(1)
                .ok_or_else(|| self.other(0, "tree depth underflows"))?;
        }
        Err(self.other(0, "root collapse did not end"))
    }

    // ---- the node map ----

    /// (node, byte index in that node's buffer, bit mask) of node `n`'s use bit.
    fn bit_location(&self, n: u32) -> Result<(u32, usize, u8)> {
        let mut byte = usize::try_from(n >> 3).unwrap_or(usize::MAX);
        let mask = 0x80u8 >> (n & 7);
        for seg in &self.segs {
            if byte < seg.len {
                let at = seg
                    .start
                    .checked_add(byte)
                    .ok_or_else(|| self.other(n, "map bit offset overflows"))?;
                return Ok((seg.node, at, mask));
            }
            byte = byte.saturating_sub(seg.len);
        }
        Err(self.other(n, "node is past the end of the node map"))
    }

    /// Marks node `n` used or free in the map. Fails when the bit already
    /// has that value.
    fn set_map_bit(&mut self, n: u32, used: bool) -> Result<()> {
        let (node, at, mask) = self.bit_location(n)?;
        let wrong = if used {
            "allocating a node the map marks used"
        } else {
            "freeing a node the map marks free"
        };
        let structure = self.structure;
        self.rewrite(node, |buf| {
            let bad = || corrupt(structure, Location::Node(n), CorruptKind::Other(wrong));
            let byte = buf.get_mut(at).ok_or_else(bad)?;
            if (*byte & mask != 0) == used {
                return Err(bad());
            }
            if used {
                *byte |= mask;
            } else {
                *byte &= !mask;
            }
            Ok(())
        })
    }

    /// The lowest node number the map shows free, if any below `total_nodes`.
    fn find_free_node(&mut self) -> Result<Option<u32>> {
        let total = u64::from(self.header.total_nodes);
        let mut base: u64 = 0;
        for i in 0..self.segs.len() {
            let Some(seg) = self.segs.get(i).copied() else {
                break;
            };
            self.load(seg.node)?;
            let node = self.live(seg.node)?;
            let end = seg
                .start
                .checked_add(seg.len)
                .ok_or_else(|| self.other(seg.node, "map record overflows"))?;
            let bytes = node
                .buf()
                .get(seg.start..end)
                .ok_or_else(|| self.other(seg.node, "map record is outside its node"))?;
            for (j, &b) in bytes.iter().enumerate() {
                if b == 0xFF {
                    continue;
                }
                let bit = base
                    .saturating_add(len64(j).saturating_mul(8))
                    .saturating_add(u64::from(b.leading_ones()));
                return Ok(if bit < total {
                    u32::try_from(bit).ok()
                } else {
                    None
                });
            }
            base = base.saturating_add(len64(seg.len).saturating_mul(8));
            if base >= total {
                break;
            }
        }
        Ok(None)
    }

    /// Takes a free node: marks it used and counts it. Grows the tree when
    /// there is none (which may first take a node for a new map node).
    fn alloc_node(&mut self, grow: Grow<'_>) -> Result<u32> {
        let mut found = self.find_free_node()?;
        // Bounded: one growth can go to a map node, the next gives free
        // nodes or fails.
        for _ in 0..3 {
            if found.is_some() {
                break;
            }
            self.grow_tree(grow)?;
            found = self.find_free_node()?;
        }
        let n = found.ok_or_else(|| no_room("catalog full"))?;
        if n == 0 {
            return Err(self.other(0, "the map marks the header node free"));
        }
        let free = self.header.free_nodes.checked_sub(1).ok_or_else(|| {
            self.other(n, "free node count is zero but the map shows a free node")
        })?;
        self.set_map_bit(n, true)?;
        self.header.free_nodes = free;
        Ok(n)
    }

    /// Frees node `n`: unlinks it from its siblings, zeroes it and clears its
    /// map bit.
    fn free_node(&mut self, n: u32) -> Result<()> {
        let (kind, fwd, bwd) = {
            let node = self.live(n)?;
            (node.kind(), node.forward(), node.backward())
        };
        if fwd == n || bwd == n {
            return Err(self.err(
                n,
                CorruptKind::Loop {
                    what: "sibling chain",
                },
            ));
        }
        if bwd != 0 {
            self.set_links(bwd, Some(fwd), None)?;
        }
        if fwd != 0 {
            self.set_links(fwd, None, Some(bwd))?;
        }
        if kind == NodeKind::Leaf {
            if self.header.first_leaf == n {
                self.header.first_leaf = fwd;
            }
            if self.header.last_leaf == n {
                self.header.last_leaf = bwd;
            }
        }
        self.set_map_bit(n, false)?;
        let free = self
            .header
            .free_nodes
            .checked_add(1)
            .filter(|&f| f < self.header.total_nodes)
            .ok_or_else(|| self.other(n, "free node count overflows"))?;
        self.store(n, Body::Zero, false);
        self.header.free_nodes = free;
        Ok(())
    }

    /// Makes room for more nodes: first the unused tail of the tree file,
    /// then through `grow`. Clears the map bits of the new nodes. When the
    /// node map cannot cover another node, the first new node becomes a map
    /// node (see [`Self::add_map_node`]).
    fn grow_tree(&mut self, grow: Grow<'_>) -> Result<()> {
        let capacity =
            u32::try_from(seg_bits(&self.segs).min(u64::from(u32::MAX))).unwrap_or(u32::MAX);
        let total = self.header.total_nodes;
        let size = u64::from(self.header.node_size);
        let mut nodes = self.file_len.checked_div(size).unwrap_or(0);
        if nodes <= u64::from(total) {
            let new_len = grow(size)?;
            if new_len < self.file_len {
                return Err(Error::unsupported("the tree file got shorter"));
            }
            self.file_len = new_len;
            nodes = new_len.checked_div(size).unwrap_or(0);
        }
        if total >= capacity {
            return self.add_map_node(nodes);
        }
        let new_total = u32::try_from(nodes.min(u64::from(capacity))).unwrap_or(capacity);
        if new_total <= total {
            return Err(no_room("catalog full"));
        }
        self.clear_bits(total, new_total)?;
        let added = new_total.saturating_sub(total);
        self.header.free_nodes = self
            .header
            .free_nodes
            .checked_add(added)
            .ok_or_else(|| self.other(0, "free node count overflows"))?;
        self.header.total_nodes = new_total;
        Ok(())
    }

    /// Turns node `total_nodes` (the first node past the tree) into a map
    /// node: kind 2, height 0, one record that fills the node, linked behind
    /// the last piece of the map (the header node or the last map node). Its
    /// own bit is the first bit it holds, and it is set. The tree then spans
    /// every node of the file the new map covers; those are free. `nodes` is
    /// how many whole nodes the tree file has.
    fn add_map_node(&mut self, nodes: u64) -> Result<()> {
        let total = self.header.total_nodes;
        let capacity = seg_bits(&self.segs);
        if u64::from(total) != capacity || nodes <= u64::from(total) {
            return Err(no_room("catalog full"));
        }
        let size = self.node_size();
        let record_len = node_capacity(size, 1)
            .filter(|&n| n > 0)
            .ok_or_else(no_fit)?;
        let last = *self
            .segs
            .last()
            .ok_or_else(|| self.other(0, "the node map has no pieces"))?;
        self.load(last.node)?;
        if self.live(last.node)?.forward() != 0 {
            // A map node already follows (unused by the tree's own count);
            // linking over it would lose it.
            return Err(no_room("catalog full"));
        }
        let mut map = vec![0u8; record_len];
        // The map node's own bit: it is the first node it covers.
        if let Some(first) = map.first_mut() {
            *first = 0x80;
        }
        let buf = encode_node(size, NodeKind::Map, 0, 0, last.node, &[&map])?;
        let node = Node::parse(total, buf.into_boxed_slice(), self.rules, self.structure)?;
        let span = node
            .record_span(0)
            .ok_or_else(|| self.other(total, "map node has no record"))?;
        let new_capacity = capacity.saturating_add(len64(span.len()).saturating_mul(8));
        let new_total = u32::try_from(nodes.min(new_capacity).min(u64::from(u32::MAX)))
            .map_err(|_| no_room("catalog full"))?;
        // The map node is used, every other new node is free.
        let free = self
            .header
            .free_nodes
            .checked_add(new_total.saturating_sub(total).saturating_sub(1))
            .ok_or_else(|| self.other(0, "free node count overflows"))?;
        self.set_links(last.node, Some(total), None)?;
        self.store(total, Body::Live(node), true);
        self.segs.push(MapSeg {
            node: total,
            start: span.start,
            len: span.len(),
        });
        self.header.total_nodes = new_total;
        self.header.free_nodes = free;
        Ok(())
    }

    /// Clears the use bits of nodes `from..to`.
    fn clear_bits(&mut self, from: u32, to: u32) -> Result<()> {
        let (from, to) = (u64::from(from), u64::from(to));
        let structure = self.structure;
        let mut base: u64 = 0;
        for i in 0..self.segs.len() {
            let Some(seg) = self.segs.get(i).copied() else {
                break;
            };
            let seg_end = base.saturating_add(len64(seg.len).saturating_mul(8));
            let lo = from.max(base);
            let hi = to.min(seg_end);
            if lo < hi {
                self.rewrite(seg.node, |buf| {
                    // Bounded by the bits of one map record.
                    for bit in lo..hi {
                        let rel = bit.saturating_sub(base);
                        let byte = usize::try_from(rel >> 3)
                            .ok()
                            .and_then(|b| seg.start.checked_add(b))
                            .and_then(|at| buf.get_mut(at))
                            .ok_or_else(|| {
                                corrupt(
                                    structure,
                                    Location::Node(seg.node),
                                    CorruptKind::Other("map bit outside its node"),
                                )
                            })?;
                        *byte &= !(0x80u8 >> (rel & 7));
                    }
                    Ok(())
                })?;
            }
            base = seg_end;
        }
        Ok(())
    }
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn leaf_position(path: &[Step]) -> Result<(usize, u16)> {
    let level = path.len().checked_sub(1).ok_or_else(no_fit)?;
    let step = path.get(level).ok_or_else(no_fit)?;
    Ok((level, step.pos))
}

/// The child node number of record `pos` of an index node.
fn child_of(node: &Node, pos: u16) -> Result<u32> {
    let rec = node.record(pos)?;
    be_u32(rec.data, 0).ok_or_else(|| {
        corrupt(
            "B-tree",
            Location::Record {
                node: node.number(),
                record: pos,
            },
            CorruptKind::Truncated {
                needed: 4,
                available: len64(rec.data.len()),
            },
        )
    })
}

/// Index of the first record whose key is >= `key`, and whether it equals.
fn lower_bound<C>(node: &Node, cmp: &C, key: &[u8]) -> Result<(u16, bool)>
where
    C: Fn(&[u8], &[u8]) -> Result<Ordering>,
{
    let (mut lo, mut hi) = (0u16, node.len());
    while lo < hi {
        let mid = lo.midpoint(hi);
        if cmp(node.record(mid)?.key, key)? == Ordering::Less {
            lo = mid.saturating_add(1);
        } else {
            hi = mid;
        }
    }
    let found = if lo < node.len() {
        cmp(node.record(lo)?.key, key)? == Ordering::Equal
    } else {
        false
    };
    Ok((lo, found))
}

/// Index of the first record whose key is > `key`.
fn upper_bound<C>(node: &Node, cmp: &C, key: &[u8]) -> Result<u16>
where
    C: Fn(&[u8], &[u8]) -> Result<Ordering>,
{
    let (mut lo, mut hi) = (0u16, node.len());
    while lo < hi {
        let mid = lo.midpoint(hi);
        if cmp(node.record(mid)?.key, key)? == Ordering::Greater {
            hi = mid;
        } else {
            lo = mid.saturating_add(1);
        }
    }
    Ok(lo)
}

/// The records of `node` with `remove` of them from `at` replaced by `add`.
fn edit_list<'a>(
    node: &'a Node,
    at: u16,
    remove: u16,
    add: &'a [Vec<u8>],
) -> Result<Vec<&'a [u8]>> {
    let count = node.len();
    let end = at
        .checked_add(remove)
        .filter(|&e| e <= count)
        .ok_or_else(|| {
            corrupt(
                "B-tree",
                Location::Node(node.number()),
                CorruptKind::OutOfRange {
                    field: "record position",
                    value: u64::from(at).saturating_add(u64::from(remove)),
                    limit_name: "record count",
                    limit: u64::from(count),
                },
            )
        })?;
    let mut out = Vec::with_capacity(usize::from(count).saturating_add(add.len()));
    for i in 0..at {
        out.push(node.raw_record(i)?);
    }
    for record in add {
        out.push(record.as_slice());
    }
    for i in end..count {
        out.push(node.raw_record(i)?);
    }
    Ok(out)
}

fn fits(size: usize, list: &[&[u8]]) -> bool {
    let bytes = list.iter().fold(0usize, |a, r| a.saturating_add(r.len()));
    node_capacity(size, list.len()).is_some_and(|cap| bytes <= cap)
}

/// The split index nearest the byte midpoint where both halves fit a node.
fn choose_split(size: usize, list: &[&[u8]]) -> Option<usize> {
    let n = list.len();
    if n < 2 {
        return None;
    }
    let total = list.iter().fold(0usize, |a, r| a.saturating_add(r.len()));
    let mut left = 0usize;
    let mut best: Option<(usize, usize)> = None;
    for k in 1..n {
        left = left.saturating_add(list.get(k.saturating_sub(1))?.len());
        let right = total.saturating_sub(left);
        let left_ok = node_capacity(size, k).is_some_and(|cap| left <= cap);
        let right_ok = node_capacity(size, n.saturating_sub(k)).is_some_and(|cap| right <= cap);
        if left_ok && right_ok {
            let diff = left.abs_diff(right);
            if best.is_none_or(|(d, _)| diff < d) {
                best = Some((diff, k));
            }
        }
    }
    best.map(|(_, k)| k)
}

// ---------------------------------------------------------------------
// Writing a fork.
// ---------------------------------------------------------------------

/// Writes `bytes` at fork-relative `offset` through the runs of `map` into
/// `target` (addressed like the volume's allocation blocks: block `b` at
/// byte `b * block_size`). Fails, writing nothing, when the range is not
/// inside the fork's logical size or not mapped.
pub fn write_fork_bytes(
    target: &dyn BlockTarget,
    map: &ForkMap,
    offset: u64,
    bytes: &[u8],
) -> Result<()> {
    check_range(offset, bytes.len(), map.logical_size())?;
    let unmapped = || Error::OutOfBounds {
        offset,
        len: len64(bytes.len()),
        size: map.logical_size(),
    };
    // Check the whole range first, so a failure writes nothing.
    let mut pos = offset;
    let mut left = bytes.len();
    // Bounded: every turn consumes at least one byte.
    while left > 0 {
        let (_, avail) = map.locate(pos).ok_or_else(unmapped)?;
        let n = usize::try_from(avail).unwrap_or(usize::MAX).min(left);
        pos = pos.saturating_add(len64(n));
        left = left.saturating_sub(n);
    }
    let mut pos = offset;
    let mut rest = bytes;
    while !rest.is_empty() {
        let (physical, avail) = map.locate(pos).ok_or_else(unmapped)?;
        let n = usize::try_from(avail).unwrap_or(usize::MAX).min(rest.len());
        let (head, tail) = rest.split_at_checked(n).ok_or_else(unmapped)?;
        target.write_at(physical, head)?;
        pos = pos.saturating_add(len64(n));
        rest = tail;
    }
    Ok(())
}

/// Writes the nodes [`TreeWriter::dirty_nodes`] returned, in order, through
/// the tree file's `map`.
pub fn write_dirty_nodes(
    target: &dyn BlockTarget,
    map: &ForkMap,
    nodes: &[(u64, &[u8])],
) -> Result<()> {
    for &(offset, bytes) in nodes {
        write_fork_bytes(target, map, offset, bytes)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------
// The checker.
// ---------------------------------------------------------------------

/// What [`verify_tree`] counted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TreeStats {
    /// Levels (0 for an empty tree).
    pub depth: u16,
    /// Records in all leaves.
    pub leaf_records: u32,
    /// Leaf nodes.
    pub leaf_nodes: u32,
    /// Index nodes.
    pub index_nodes: u32,
    /// Map nodes after the header node.
    pub map_nodes: u32,
    /// Free nodes.
    pub free_nodes: u32,
    /// Nodes in the tree file.
    pub total_nodes: u32,
}

/// Checks the tree against everything the writer keeps: node kinds and
/// heights, sibling chains both ways, strictly ascending keys, every index
/// key equal to the first key of its child, `leafRecords`, `freeNodes`, the
/// node map and the first and last leaf against the nodes reachable from the
/// root, and the tree's depth. The first violation is an error.
pub fn verify_tree<C>(tree: &BTree, cmp: C) -> Result<TreeStats>
where
    C: Fn(&[u8], &[u8]) -> Result<Ordering>,
{
    let h = *tree.header();
    let structure = tree.structure();
    validate_header(&h, tree.file().len(), structure)?;
    let bad = |node: u32, what: &'static str| {
        corrupt(structure, Location::Node(node), CorruptKind::Other(what))
    };
    let mut stats = TreeStats {
        depth: h.depth,
        total_nodes: h.total_nodes,
        ..TreeStats::default()
    };
    let mut visited: HashSet<u32> = HashSet::new();
    let mut leaf_records: u64 = 0;
    let mut leaf_chain: Vec<u32> = Vec::new();

    if h.root_node == 0 {
        if h.first_leaf != 0 || h.last_leaf != 0 || h.leaf_records != 0 {
            return Err(bad(0, "empty tree has leaf links or records"));
        }
    } else {
        let mut level_nodes: Vec<u32> = vec![h.root_node];
        let mut expected: Vec<Option<Vec<u8>>> = vec![None];
        // Bounded by the depth, at most MAX_DEPTH (validated above).
        for level in (1..=h.depth).rev() {
            let mut next_nodes: Vec<u32> = Vec::new();
            let mut next_expected: Vec<Option<Vec<u8>>> = Vec::new();
            let mut previous: Vec<u8> = Vec::new();
            let mut have_previous = false;
            for (i, &n) in level_nodes.iter().enumerate() {
                if !visited.insert(n) || len64(visited.len()) > u64::from(h.total_nodes) {
                    return Err(corrupt(
                        structure,
                        Location::Node(n),
                        CorruptKind::Loop {
                            what: "tree reaches a node twice",
                        },
                    ));
                }
                let node = tree.read_node(n)?;
                let want = if level == 1 {
                    NodeKind::Leaf
                } else {
                    NodeKind::Index
                };
                if u16::from(node.height()) != level || node.kind() != want {
                    return Err(bad(n, "wrong node height or kind for its level"));
                }
                if node.is_empty() {
                    return Err(bad(n, "node has no records"));
                }
                let want_back = match i.checked_sub(1) {
                    Some(p) => level_nodes.get(p).copied().unwrap_or(0),
                    None => 0,
                };
                let want_fwd = level_nodes.get(i.saturating_add(1)).copied().unwrap_or(0);
                if node.backward() != want_back || node.forward() != want_fwd {
                    return Err(bad(n, "sibling links disagree with the tree"));
                }
                for r in 0..node.len() {
                    let rec = node.record(r)?;
                    if have_previous && cmp(&previous, rec.key)? != Ordering::Less {
                        return Err(bad(n, "keys are not strictly ascending"));
                    }
                    if r == 0
                        && let Some(Some(parent_key)) = expected.get(i)
                        && cmp(parent_key, rec.key)? != Ordering::Equal
                    {
                        return Err(bad(n, "index key differs from the child's first key"));
                    }
                    previous.clear();
                    previous.extend_from_slice(rec.key);
                    have_previous = true;
                    if level > 1 {
                        let child =
                            be_u32(rec.data, 0).ok_or_else(|| bad(n, "short index record"))?;
                        if child == 0 || child >= h.total_nodes {
                            return Err(bad(n, "child node number out of range"));
                        }
                        next_nodes.push(child);
                        next_expected.push(Some(rec.key.to_vec()));
                    }
                }
                if level == 1 {
                    leaf_records = leaf_records.saturating_add(u64::from(node.len()));
                    stats.leaf_nodes = stats.leaf_nodes.saturating_add(1);
                } else {
                    stats.index_nodes = stats.index_nodes.saturating_add(1);
                }
            }
            if level == 1 {
                leaf_chain = level_nodes;
                break;
            }
            level_nodes = next_nodes;
            expected = next_expected;
        }
        if leaf_chain.first().copied() != Some(h.first_leaf) {
            return Err(bad(0, "first leaf node is not the first leaf"));
        }
        if leaf_chain.last().copied() != Some(h.last_leaf) {
            return Err(bad(0, "last leaf node is not the last leaf"));
        }
        if leaf_records != u64::from(h.leaf_records) {
            return Err(bad(0, "leaf record count disagrees with the leaves"));
        }
    }
    stats.leaf_records = h.leaf_records;

    // The node map.
    let header_node = tree.read_node(0)?;
    if header_node.kind() != NodeKind::Header {
        return Err(bad(0, "node 0 is not a header node"));
    }
    let mut read = |n: u32| tree.read_node(n);
    let segs = map_segments(structure, h.total_nodes, &header_node, &mut read)?;
    if seg_bits(&segs) < u64::from(h.total_nodes) {
        return Err(bad(0, "node map does not cover the tree"));
    }
    let mut bits: Vec<u8> = Vec::new();
    let mut used: HashSet<u32> = visited;
    used.insert(0);
    for seg in &segs {
        let node = tree.read_node(seg.node)?;
        let end = seg
            .start
            .checked_add(seg.len)
            .ok_or_else(|| bad(seg.node, "map record overflows"))?;
        bits.extend_from_slice(
            node.buf()
                .get(seg.start..end)
                .ok_or_else(|| bad(seg.node, "map record is outside its node"))?,
        );
        if seg.node != 0 {
            used.insert(seg.node);
            stats.map_nodes = stats.map_nodes.saturating_add(1);
        }
    }
    // Bounded by total_nodes, which validate_header tied to the fork length.
    for n in 0..h.total_nodes {
        let byte = usize::try_from(n >> 3)
            .ok()
            .and_then(|i| bits.get(i))
            .copied()
            .ok_or_else(|| bad(n, "node is past the end of the node map"))?;
        let marked = byte & (0x80u8 >> (n & 7)) != 0;
        if marked != used.contains(&n) {
            return Err(bad(n, "node map disagrees with the tree"));
        }
    }
    let free = h
        .total_nodes
        .saturating_sub(u32::try_from(used.len()).unwrap_or(u32::MAX));
    if free != h.free_nodes {
        return Err(bad(0, "free node count disagrees with the node map"));
    }
    stats.free_nodes = free;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::btree::{BIG_KEYS_MASK, VARIABLE_INDEX_KEYS_MASK};
    use crate::extents::{ExtentDescriptor, ForkSource, Geometry};
    use atlas_fs_core::io::block::{MemTarget, Slice};

    const SIZE: u16 = 512;
    const MAX_KEY: u16 = 8;

    type Cmp = fn(&[u8], &[u8]) -> Result<Ordering>;

    /// Compares the first four bytes: index keys are padded to the maximum
    /// key length, so a comparator must ignore what follows the key proper.
    fn plain(a: &[u8], b: &[u8]) -> Result<Ordering> {
        let head = |s: &[u8]| s.get(..4).map(<[u8]>::to_vec).unwrap_or_else(|| s.to_vec());
        Ok(head(a).cmp(&head(b)))
    }

    /// Compares ASCII keys without regard to case.
    fn folded(a: &[u8], b: &[u8]) -> Result<Ordering> {
        let low = |s: &[u8]| s.to_ascii_lowercase();
        Ok(low(a).cmp(&low(b)))
    }

    #[derive(Clone, Copy, Debug)]
    enum Layout {
        /// HFS+ catalog style: u16 key lengths, variable index keys.
        Plus,
        /// u16 key lengths, index keys padded to the maximum.
        PlusFixed,
        /// Classic HFS: u8 key lengths, index keys padded to the maximum.
        Classic,
    }

    const LAYOUTS: [Layout; 3] = [Layout::Plus, Layout::PlusFixed, Layout::Classic];

    impl Layout {
        fn attrs(self) -> u32 {
            match self {
                Layout::Plus => BIG_KEYS_MASK | VARIABLE_INDEX_KEYS_MASK,
                Layout::PlusFixed => BIG_KEYS_MASK,
                Layout::Classic => 0,
            }
        }
    }

    fn key(k: u32) -> [u8; 4] {
        k.to_be_bytes()
    }

    fn data(k: u32) -> Vec<u8> {
        k.to_be_bytes().repeat(9)
    }

    struct H {
        target: Arc<MemTarget>,
        w: TreeWriter<Cmp>,
    }

    impl H {
        fn new(layout: Layout, total: u32) -> Self {
            let bytes = encode_empty_tree(SIZE, total, MAX_KEY, layout.attrs(), 0).unwrap();
            Self::from_bytes(bytes)
        }

        fn from_bytes(bytes: Vec<u8>) -> Self {
            let target = Arc::new(MemTarget::new(bytes));
            let tree = BTree::open(target.clone(), "test tree").unwrap();
            let w = TreeWriter::open(&tree, plain as Cmp).unwrap();
            Self { target, w }
        }

        fn put(&mut self, k: u32) -> Result<()> {
            self.w.insert(&key(k), &data(k), &mut no_growth)
        }

        fn del(&mut self, k: u32) -> Result<()> {
            self.w.delete(&key(k))
        }

        fn depth(&self) -> u16 {
            self.w.header().depth
        }

        fn commit(&mut self) {
            for (offset, bytes) in self.w.dirty_nodes() {
                self.target.write_at(offset, bytes).unwrap();
            }
            self.w.mark_clean();
        }

        fn reader(&self) -> BTree {
            BTree::open(self.target.clone(), "test tree").unwrap()
        }

        /// Commits, then verifies what is on disk.
        fn check(&mut self) -> TreeStats {
            self.commit();
            verify_tree(&self.reader(), plain).unwrap()
        }

        /// The keys the writer sees, in order, with their data checked.
        fn keys(&mut self) -> Vec<u32> {
            let mut out = Vec::new();
            self.w
                .scan(&mut |k, d| {
                    let v = u32::from_be_bytes(k.try_into().unwrap());
                    assert_eq!(d, &data(v)[..], "data of {v}");
                    out.push(v);
                    ControlFlow::Continue(())
                })
                .unwrap();
            out
        }

        /// The keys on disk, read through the reader.
        fn disk_keys(&self) -> Vec<u32> {
            let mut cursor = self.reader().first().unwrap();
            let mut out = Vec::new();
            while let Some(r) = cursor.next_record().unwrap() {
                out.push(u32::from_be_bytes(r.key.try_into().unwrap()));
            }
            out
        }

        /// The writer's view and the disk's equal the model, and the tree
        /// verifies.
        fn assert_model(&mut self, model: &BTreeSet<u32>) -> TreeStats {
            let want: Vec<u32> = model.iter().copied().collect();
            assert_eq!(self.keys(), want, "writer view");
            let stats = self.check();
            assert_eq!(self.disk_keys(), want, "disk");
            assert_eq!(stats.leaf_records as usize, want.len());
            stats
        }
    }

    /// A pseudo-random permutation of `1..=n` (times 10).
    fn shuffled(n: u32, seed: u64) -> Vec<u32> {
        let mut v: Vec<u32> = (1..=n).map(|i| i * 10).collect();
        let mut s = seed;
        for i in (1..v.len()).rev() {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let j = ((s >> 33) as usize) % (i + 1);
            v.swap(i, j);
        }
        v
    }

    #[test]
    fn empty_tree_opens_and_verifies() {
        for layout in LAYOUTS {
            let mut h = H::new(layout, 16);
            let stats = h.check();
            assert_eq!(stats.depth, 0);
            assert_eq!(stats.free_nodes, 15);
            assert_eq!(stats.total_nodes, 16);
            assert!(h.w.get(&key(1)).unwrap().is_none());
            assert!(matches!(h.del(1), Err(Error::NotFound { .. })));
        }
    }

    #[test]
    fn insert_and_delete_in_random_order() {
        for (i, layout) in LAYOUTS.into_iter().enumerate() {
            let mut h = H::new(layout, 400);
            let mut model = BTreeSet::new();
            for (n, k) in shuffled(300, 7 + i as u64).into_iter().enumerate() {
                h.put(k).unwrap();
                model.insert(k);
                if n % 40 == 0 {
                    h.assert_model(&model);
                }
            }
            let stats = h.assert_model(&model);
            assert!(stats.depth >= 2, "{layout:?}");
            // A duplicate is refused and changes nothing.
            assert!(matches!(h.put(150), Err(Error::AlreadyExists { .. })));
            assert!(h.w.dirty_nodes().is_empty());
            assert_eq!(h.w.get(&key(150)).unwrap().unwrap(), data(150));
            for (n, k) in shuffled(300, 99 + i as u64).into_iter().enumerate() {
                h.del(k).unwrap();
                model.remove(&k);
                if n % 40 == 0 {
                    h.assert_model(&model);
                }
            }
            let stats = h.assert_model(&model);
            assert_eq!((stats.depth, stats.free_nodes), (0, 399), "{layout:?}");
            let hd = h.w.header();
            assert_eq!(
                (hd.root_node, hd.first_leaf, hd.last_leaf, hd.leaf_records),
                (0, 0, 0, 0)
            );
        }
    }

    /// Records a leaf holds when full, found by filling until it splits.
    fn leaf_capacity(layout: Layout) -> u32 {
        let mut h = H::new(layout, 64);
        for i in 1.. {
            h.put(i * 10).unwrap();
            if h.depth() == 2 {
                return i - 1;
            }
        }
        panic!("a leaf never filled")
    }

    #[test]
    fn split_at_every_leaf_position() {
        for layout in LAYOUTS {
            let c = leaf_capacity(layout);
            assert!(c >= 8, "{layout:?}: {c}");
            for p in 0..=c {
                let mut h = H::new(layout, 64);
                let mut model: BTreeSet<u32> = (1..=c).map(|i| i * 10).collect();
                for &k in &model {
                    h.put(k).unwrap();
                }
                assert_eq!(h.depth(), 1);
                h.check();
                let new = p * 10 + 5;
                h.put(new).unwrap();
                model.insert(new);
                assert_eq!(h.depth(), 2, "{layout:?} position {p}");
                let stats = h.assert_model(&model);
                assert_eq!((stats.leaf_nodes, stats.index_nodes), (2, 1));
                // The halves are near the byte midpoint.
                let reader = h.reader();
                let hd = *reader.header();
                let left = reader.read_node(hd.first_leaf).unwrap().len();
                let right = reader.read_node(hd.last_leaf).unwrap().len();
                assert!(left.abs_diff(right) <= 2, "{layout:?} {p}: {left} {right}");
                assert_eq!(u32::from(left) + u32::from(right), c + 1);
            }
        }
    }

    /// Ascending keys until the root index is full; the tree has depth 2.
    fn full_root(layout: Layout) -> H {
        let mut h = H::new(layout, 600);
        for i in 1.. {
            h.put(i * 10).unwrap();
            if h.depth() == 3 {
                // One key too many: start again with one fewer.
                let mut h = H::new(layout, 600);
                for j in 1..i {
                    h.put(j * 10).unwrap();
                }
                assert_eq!(h.depth(), 2);
                h.check();
                return h;
            }
        }
        panic!("the root never filled")
    }

    #[test]
    fn split_at_every_index_position() {
        for layout in LAYOUTS {
            let base = full_root(layout);
            let root = base.reader().read_node(base.w.header().root_node).unwrap();
            let children: Vec<u32> = (0..root.len())
                .map(|i| u32::from_be_bytes(root.record(i).unwrap().data[..4].try_into().unwrap()))
                .collect();
            assert!(children.len() >= 8, "{layout:?}");
            let existing: BTreeSet<u32> = base.disk_keys().into_iter().collect();
            for (p, &child) in children.iter().enumerate() {
                // Same tree again, then keys inside leaf `p` until it splits.
                let mut h = H::from_bytes(base.target.snapshot());
                let leaf = h.reader().read_node(child).unwrap();
                let lo = u32::from_be_bytes(leaf.record(0).unwrap().key.try_into().unwrap());
                let hi = u32::from_be_bytes(
                    leaf.record(leaf.len() - 1).unwrap().key.try_into().unwrap(),
                );
                let mut model = existing.clone();
                for k in (lo..=hi + 9).filter(|k| k % 10 != 0) {
                    h.put(k).unwrap();
                    model.insert(k);
                    if h.depth() == 3 {
                        break;
                    }
                }
                assert_eq!(h.depth(), 3, "{layout:?} child {p}");
                let stats = h.assert_model(&model);
                assert_eq!(stats.index_nodes, 3, "{layout:?} child {p}");
            }
        }
    }

    #[test]
    fn delete_that_empties_the_first_and_last_leaf() {
        for layout in LAYOUTS {
            for first in [true, false] {
                let mut h = H::new(layout, 200);
                let mut model: BTreeSet<u32> = (1..=80).map(|i| i * 10).collect();
                for &k in &model {
                    h.put(k).unwrap();
                }
                h.check();
                let reader = h.reader();
                let hd = *reader.header();
                let target = if first { hd.first_leaf } else { hd.last_leaf };
                let leaf = reader.read_node(target).unwrap();
                let keys: Vec<u32> = (0..leaf.len())
                    .map(|i| u32::from_be_bytes(leaf.record(i).unwrap().key.try_into().unwrap()))
                    .collect();
                let neighbour = if first {
                    leaf.forward()
                } else {
                    leaf.backward()
                };
                assert_ne!(neighbour, 0);
                for k in keys {
                    h.del(k).unwrap();
                    model.remove(&k);
                    h.assert_model(&model);
                }
                let after = *h.w.header();
                if first {
                    assert_eq!(after.first_leaf, neighbour, "{layout:?}");
                    assert_eq!(after.last_leaf, hd.last_leaf);
                } else {
                    assert_eq!(after.last_leaf, neighbour, "{layout:?}");
                    assert_eq!(after.first_leaf, hd.first_leaf);
                }
                // The freed node is zeroed on disk.
                let size = usize::from(SIZE);
                let bytes = h.target.snapshot();
                let at = target as usize * size;
                assert!(bytes[at..at + size].iter().all(|&b| b == 0));
            }
        }
    }

    #[test]
    fn root_grows_to_depth_three_and_collapses_to_empty() {
        for layout in LAYOUTS {
            let mut h = H::new(layout, 600);
            let mut model = BTreeSet::new();
            let mut depths = vec![h.depth()];
            let mut i = 0;
            while h.depth() < 3 {
                i += 1;
                h.put(i * 10).unwrap();
                model.insert(i * 10);
                if h.depth() != *depths.last().unwrap() {
                    depths.push(h.depth());
                    h.assert_model(&model);
                }
            }
            assert_eq!(depths, [0, 1, 2, 3], "{layout:?}");
            h.assert_model(&model);
            let mut depths = vec![h.depth()];
            for k in (1..=i).map(|j| j * 10) {
                h.del(k).unwrap();
                model.remove(&k);
                if h.depth() != *depths.last().unwrap() {
                    depths.push(h.depth());
                    h.assert_model(&model);
                }
            }
            assert_eq!(depths, [3, 2, 1, 0], "{layout:?}");
            let stats = h.assert_model(&model);
            assert_eq!(stats.free_nodes, 599);
        }
    }

    #[test]
    fn index_keys_follow_the_first_key_of_their_child() {
        for layout in LAYOUTS {
            let mut h = H::new(layout, 300);
            let mut model = BTreeSet::new();
            for k in (200..=400).map(|i| i * 10) {
                h.put(k).unwrap();
                model.insert(k);
            }
            assert!(h.depth() >= 2);
            // Smaller and smaller keys land at record 0 of the first leaf.
            for k in (1..=60).rev().map(|i| i * 10) {
                h.put(k).unwrap();
                model.insert(k);
                let root = h.w.header().root_node;
                h.check();
                let node = h.reader().read_node(root).unwrap();
                assert_eq!(&node.record(0).unwrap().key[..4], &key(k)[..], "{layout:?}");
            }
            // Deleting the smallest key moves the keys up the tree again.
            for _ in 0..70 {
                let first = *model.iter().next().unwrap();
                h.del(first).unwrap();
                model.remove(&first);
                let next = *model.iter().next().unwrap();
                let root = h.w.header().root_node;
                h.assert_model(&model);
                let node = h.reader().read_node(root).unwrap();
                if node.kind() == NodeKind::Index {
                    assert_eq!(&node.record(0).unwrap().key[..4], &key(next)[..]);
                }
            }
        }
    }

    #[test]
    fn replace_rewrites_in_place_and_splits_when_it_grows() {
        let attrs = BIG_KEYS_MASK | VARIABLE_INDEX_KEYS_MASK;
        let bytes = encode_empty_tree(SIZE, 300, 8, attrs, 0).unwrap();
        let target = Arc::new(MemTarget::new(bytes));
        let tree = BTree::open(target.clone(), "test tree").unwrap();
        let mut w = TreeWriter::open(&tree, folded as Cmp).unwrap();
        let name = |i: u32| format!("name{i:03}").into_bytes();
        for i in 0..60 {
            w.insert(&name(i), &[1, 2, 3, 4], &mut no_growth).unwrap();
        }
        let commit = |w: &mut TreeWriter<Cmp>| {
            for (offset, bytes) in w.dirty_nodes() {
                target.write_at(offset, bytes).unwrap();
            }
            w.mark_clean();
        };
        commit(&mut w);
        // A case-only rename of record 0 rewrites the index keys above it.
        w.replace(&name(0), b"NAME000", &[9, 9, 9, 9], &mut no_growth)
            .unwrap();
        commit(&mut w);
        let reader = BTree::open(target.clone(), "test tree").unwrap();
        verify_tree(&reader, folded).unwrap();
        let mut c = reader.first().unwrap();
        let first = c.next_record().unwrap().unwrap();
        assert_eq!(
            (first.key, first.data),
            (&b"NAME000"[..], &[9u8, 9, 9, 9][..])
        );
        let root = reader.read_node(reader.header().root_node).unwrap();
        if root.kind() == NodeKind::Index {
            assert_eq!(root.record(0).unwrap().key, b"NAME000");
        }
        // Growing every record forces splits.
        let big = vec![7u8; 60];
        for i in 0..60 {
            w.replace(&name(i), &name(i), &big, &mut no_growth).unwrap();
        }
        commit(&mut w);
        let reader = BTree::open(target.clone(), "test tree").unwrap();
        let stats = verify_tree(&reader, folded).unwrap();
        assert_eq!(stats.leaf_records, 60);
        assert_eq!(w.get(b"NAME017").unwrap().unwrap(), big);
        // A key that would move, or one that is not there, is refused.
        assert!(
            w.replace(b"name001", b"name002", &big, &mut no_growth)
                .is_err()
        );
        assert!(matches!(
            w.replace(b"zzz", b"zzz", &big, &mut no_growth),
            Err(Error::NotFound { .. })
        ));
        assert!(w.dirty_nodes().is_empty());
    }

    #[test]
    fn growth_hook_runs_when_no_node_is_free() {
        let layout = Layout::Plus;
        let bytes = encode_empty_tree(SIZE, 3, MAX_KEY, layout.attrs(), 0).unwrap();
        let mut image = bytes.clone();
        image.resize(60 * usize::from(SIZE), 0);
        let target = Arc::new(MemTarget::new(image));
        let open = |len: u64| {
            let slice = Slice::new(target.clone(), 0, len).unwrap();
            BTree::open(Arc::new(slice), "test tree").unwrap()
        };
        let mut w = TreeWriter::open(&open(bytes.len() as u64), plain as Cmp).unwrap();
        let mut len = bytes.len() as u64;
        let mut calls = 0;
        let mut grow = |min: u64| {
            assert_eq!(min, u64::from(SIZE));
            calls += 1;
            len += 8 * u64::from(SIZE);
            Ok(len)
        };
        for k in (1..=120).map(|i| i * 10) {
            w.insert(&key(k), &data(k), &mut grow).unwrap();
        }
        assert!(calls >= 2, "calls {calls}");
        assert_eq!(w.len(), len);
        let hd = *w.header();
        assert_eq!(u64::from(hd.total_nodes) * u64::from(SIZE), len);
        for (offset, bytes) in w.dirty_nodes() {
            target.write_at(offset, bytes).unwrap();
        }
        let stats = verify_tree(&open(len), plain).unwrap();
        assert_eq!(stats.leaf_records, 120);
    }

    /// A tree whose map says every one of `total` nodes is in use.
    fn full_tree_image(total: u32, nodes_in_file: u32) -> Vec<u8> {
        let h = HeaderRecord {
            depth: 0,
            root_node: 0,
            leaf_records: 0,
            first_leaf: 0,
            last_leaf: 0,
            node_size: SIZE,
            max_key_length: MAX_KEY,
            total_nodes: total,
            free_nodes: 0,
            btree_type: 0,
            key_compare_type: 0,
            attributes: BIG_KEYS_MASK | VARIABLE_INDEX_KEYS_MASK,
        };
        let mut out = encode_header_node(&h).unwrap();
        out.resize(nodes_in_file as usize * usize::from(SIZE), 0);
        out
    }

    /// A tree (empty, or with leaves) in a target that has room for `nodes`
    /// nodes, opened over the first `len` bytes.
    fn open_in(target: &Arc<MemTarget>, len: u64) -> BTree {
        let slice = Slice::new(target.clone(), 0, len).unwrap();
        BTree::open(Arc::new(slice), "test tree").unwrap()
    }

    #[test]
    fn a_full_map_takes_a_map_node_and_the_tree_goes_on() {
        // 2048 nodes is all the header node's map record holds.
        let mut image = full_tree_image(2048, 2048);
        image.resize(2060 * usize::from(SIZE), 0);
        let target = Arc::new(MemTarget::new(image));
        let len = 2048 * u64::from(SIZE);
        let mut w = TreeWriter::open(&open_in(&target, len), plain as Cmp).unwrap();
        let mut asked = Vec::new();
        let mut grown = len;
        let mut grow = |min: u64| {
            asked.push(min);
            grown += 4 * u64::from(SIZE);
            Ok(grown)
        };
        w.insert(&key(10), &data(10), &mut grow).unwrap();
        // The hook is asked for one node, as always (the map node takes it
        // when the map is full).
        assert_eq!(asked, vec![u64::from(SIZE)]);
        let hd = *w.header();
        // Node 2048 is the map node, 2049 the leaf; two more nodes are free.
        assert_eq!(
            (hd.total_nodes, hd.free_nodes, hd.root_node),
            (2052, 2, 2049)
        );
        for (offset, bytes) in w.dirty_nodes() {
            target.write_at(offset, bytes).unwrap();
        }
        w.mark_clean();
        let len = grown;
        // The map node on disk: kind 2, height 0, linked from the header node.
        let raw = target.snapshot();
        let at = 2048 * usize::from(SIZE);
        assert_eq!((raw[at + 8], raw[at + 9]), (2, 0));
        assert_eq!(&raw[0..4], &2048u32.to_be_bytes());
        assert_eq!(&raw[at..at + 4], &[0, 0, 0, 0]);
        // A reopened writer reads the chain and keeps going.
        let mut w = TreeWriter::open(&open_in(&target, len), plain as Cmp).unwrap();
        for k in 2..8 {
            w.insert(&key(k * 10), &data(k * 10), &mut no_growth)
                .unwrap();
        }
        w.delete(&key(10)).unwrap();
        assert_eq!(w.header().leaf_records, 6);
    }

    #[test]
    fn a_tree_grows_past_the_header_map_and_back() {
        let layout = Layout::Plus;
        let mut image = encode_empty_tree(SIZE, 3, MAX_KEY, layout.attrs(), 0).unwrap();
        image.resize(7000 * usize::from(SIZE), 0);
        let target = Arc::new(MemTarget::new(image));
        let mut len = 3 * u64::from(SIZE);
        let mut w = TreeWriter::open(&open_in(&target, len), plain as Cmp).unwrap();
        let mut grow = |_: u64| {
            len += 64 * u64::from(SIZE);
            Ok(len)
        };
        let keys = shuffled(40_000, 7);
        let mut done = 0;
        for &k in &keys {
            w.insert(&key(k), &data(k), &mut grow).unwrap();
            done += 1;
            if w.header().total_nodes > 2300 {
                break;
            }
        }
        assert!(w.header().total_nodes > 2300, "keys {done}");
        let end = w.len();
        for (offset, bytes) in w.dirty_nodes() {
            target.write_at(offset, bytes).unwrap();
        }
        w.mark_clean();
        let stats = verify_tree(&open_in(&target, end), plain).unwrap();
        assert_eq!(stats.map_nodes, 1);
        assert_eq!(stats.leaf_records as usize, done);
        // Reopen, delete every key (nodes in both map pieces are freed), and
        // the tree is empty with only the header and the map node in use.
        let mut w = TreeWriter::open(&open_in(&target, end), plain as Cmp).unwrap();
        for &k in &keys[..done] {
            w.delete(&key(k)).unwrap();
        }
        for (offset, bytes) in w.dirty_nodes() {
            target.write_at(offset, bytes).unwrap();
        }
        let stats = verify_tree(&open_in(&target, end), plain).unwrap();
        assert_eq!((stats.leaf_records, stats.depth), (0, 0));
        assert_eq!(stats.free_nodes, stats.total_nodes - 2);
    }

    #[test]
    fn a_map_node_that_cannot_be_had_leaves_the_tree_as_it_was() {
        let mut h = H::from_bytes(full_tree_image(2048, 2048));
        let before = *h.w.header();
        // The hook gives nothing: no node for the map node.
        let result =
            h.w.insert(&key(1), &data(1), &mut |_| Ok(2048 * u64::from(SIZE)));
        assert!(matches!(
            result,
            Err(Error::NoSpace {
                what: "catalog full",
                ..
            })
        ));
        assert!(h.w.dirty_nodes().is_empty());
        assert_eq!(*h.w.header(), before);
        // A failed attempt after a map node was taken is rolled back too: the
        // map node's piece is forgotten with the checkpoint.
        let mut image = full_tree_image(2048, 2048);
        image.resize(2100 * usize::from(SIZE), 0);
        let target = Arc::new(MemTarget::new(image));
        let len = 2048 * u64::from(SIZE);
        let mut w = TreeWriter::open(&open_in(&target, len), plain as Cmp).unwrap();
        let cp = w.checkpoint();
        w.insert(&key(1), &data(1), &mut |_| Ok(2060 * u64::from(SIZE)))
            .unwrap();
        assert_eq!(w.header().total_nodes, 2060);
        w.rollback(cp);
        assert_eq!(w.header().total_nodes, 2048);
        assert!(w.dirty_nodes().is_empty());
        // Taking the map node again works the same way.
        w.insert(&key(2), &data(2), &mut |_| Ok(2060 * u64::from(SIZE)))
            .unwrap();
        for (offset, bytes) in w.dirty_nodes() {
            target.write_at(offset, bytes).unwrap();
        }
        let reopened =
            TreeWriter::open(&open_in(&target, 2060 * u64::from(SIZE)), plain as Cmp).unwrap();
        assert_eq!(reopened.header().total_nodes, 2060);
    }

    #[test]
    fn rollback_after_a_failed_split_leaves_nothing() {
        // Header, one leaf and one free node: a split needs a second free
        // node for the new root and there is none.
        let layout = Layout::Plus;
        let c = leaf_capacity(layout);
        let mut h = H::new(layout, 3);
        for i in 1..=c {
            h.put(i * 10).unwrap();
        }
        h.commit();
        let before = *h.w.header();
        let result = h.put(5);
        assert!(matches!(
            result,
            Err(Error::NoSpace {
                what: "catalog full",
                ..
            })
        ));
        assert!(h.w.dirty_nodes().is_empty());
        assert_eq!(*h.w.header(), before);
        assert!(h.w.get(&key(5)).unwrap().is_none());
        let model: BTreeSet<u32> = (1..=c).map(|i| i * 10).collect();
        h.assert_model(&model);

        // An explicit checkpoint undoes a run of successful edits.
        let mut h = H::new(layout, 100);
        for i in 1..=20 {
            h.put(i * 10).unwrap();
        }
        h.commit();
        let before = *h.w.header();
        let cp = h.w.checkpoint();
        for i in 21..=120 {
            h.put(i * 10).unwrap();
        }
        h.del(30).unwrap();
        assert_ne!(*h.w.header(), before);
        h.w.rollback(cp);
        assert!(h.w.dirty_nodes().is_empty());
        assert_eq!(*h.w.header(), before);
        let model: BTreeSet<u32> = (1..=20).map(|i| i * 10).collect();
        h.assert_model(&model);
        // The writer still works after a rollback.
        h.put(5).unwrap();
        h.check();
    }

    fn tampered(base: &H, edit: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
        let mut bytes = base.target.snapshot();
        edit(&mut bytes);
        bytes
    }

    #[test]
    fn corrupt_nodes_give_errors_not_panics() {
        let layout = Layout::Plus;
        let mut base = H::new(layout, 200);
        for k in (1..=80).map(|i| i * 10) {
            base.put(k).unwrap();
        }
        base.commit();
        let hd = *base.w.header();
        let size = usize::from(SIZE);
        let first = hd.first_leaf as usize * size;

        // A leaf with an impossible record count.
        let bytes = tampered(&base, |b| {
            b[first + 10..first + 12].copy_from_slice(&[0xFF, 0xFF]);
        });
        let mut h = H::from_bytes(bytes);
        assert!(matches!(h.put(15), Err(Error::Corrupt(_))));
        assert!(matches!(h.del(10), Err(Error::Corrupt(_))));
        assert!(h.w.get(&key(10)).is_err());
        assert!(h.w.scan(&mut |_, _| ControlFlow::Continue(())).is_err());
        assert!(h.w.dirty_nodes().is_empty());
        // Keys in other leaves still work.
        h.put(795).unwrap();

        // A leaf link that points back at the leaf.
        let bytes = tampered(&base, |b| {
            b[first..first + 4].copy_from_slice(&hd.first_leaf.to_be_bytes());
        });
        let mut h = H::from_bytes(bytes);
        let mut result = Ok(());
        for k in 1..=40 {
            result = result.and(h.put(k * 10 + 1));
        }
        assert!(result.is_err());
        assert!(h.w.scan(&mut |_, _| ControlFlow::Continue(())).is_err());

        // The root's child numbers past the end of the tree.
        let root = hd.root_node as usize * size;
        let bytes = tampered(&base, |b| {
            // Record 0 of a variable-key index node: u16 length, 4 key bytes, child.
            b[root + 14 + 6..root + 14 + 10].copy_from_slice(&0xFFFF_FFF0u32.to_be_bytes());
        });
        let mut h = H::from_bytes(bytes);
        assert!(matches!(h.put(5), Err(Error::Corrupt(_))));
        assert!(matches!(h.del(10), Err(Error::Corrupt(_))));

        // A header that claims more nodes than the fork has.
        let bytes = tampered(&base, |b| {
            b[14 + 22..14 + 26].copy_from_slice(&5000u32.to_be_bytes());
        });
        let target = Arc::new(MemTarget::new(bytes));
        let tree = BTree::open(target, "test tree").unwrap();
        assert!(matches!(
            TreeWriter::open(&tree, plain as Cmp),
            Err(Error::Corrupt(_))
        ));

        // A map-node chain that loops: 3000 nodes need a second map piece.
        let mut image = full_tree_image(3000, 3000);
        image[0..4].copy_from_slice(&1u32.to_be_bytes());
        let node1 = encode_node(size, NodeKind::Map, 0, 1, 0, &[&[0u8; 100]]).unwrap();
        image[size..2 * size].copy_from_slice(&node1);
        let tree = BTree::open(Arc::new(MemTarget::new(image)), "test tree").unwrap();
        assert!(matches!(
            TreeWriter::open(&tree, plain as Cmp),
            Err(Error::Corrupt(_))
        ));
    }

    #[test]
    fn verify_tree_finds_damage() {
        let mut base = H::new(Layout::Plus, 200);
        for k in (1..=80).map(|i| i * 10) {
            base.put(k).unwrap();
        }
        base.commit();
        let good = verify_tree(&base.reader(), plain).unwrap();
        assert_eq!(good.leaf_records, 80);
        let hd = *base.w.header();
        let size = usize::from(SIZE);
        let root = hd.root_node as usize * size;
        let first = hd.first_leaf as usize * size;
        type Edit = Box<dyn Fn(&mut Vec<u8>)>;
        let damage: Vec<(&str, Edit)> = vec![
            ("index key", Box::new(move |b| b[root + 14 + 5] ^= 1)),
            ("leaf count", Box::new(|b| b[14 + 6 + 3] ^= 1)),
            ("free nodes", Box::new(|b| b[14 + 26 + 3] ^= 1)),
            ("map bit", Box::new(|b| b[MAP_RECORD_AT + 20] ^= 0x10)),
            ("forward link", Box::new(move |b| b[first + 3] ^= 4)),
            ("last leaf", Box::new(|b| b[14 + 14 + 3] ^= 1)),
            ("depth", Box::new(|b| b[14 + 1] += 1)),
            ("node kind", Box::new(move |b| b[first + 8] = 0)),
        ];
        for (what, edit) in damage {
            let bytes = tampered(&base, |b| edit(b));
            let target = Arc::new(MemTarget::new(bytes));
            let result = BTree::open(target, "test tree").and_then(|t| verify_tree(&t, plain));
            assert!(result.is_err(), "{what} was not found");
        }
    }

    #[test]
    fn writes_across_the_runs_of_a_fork() {
        let geometry = Geometry {
            block_size: 512,
            total_blocks: 20,
        };
        let runs = vec![
            ExtentDescriptor {
                start_block: 10,
                block_count: 2,
            },
            ExtentDescriptor {
                start_block: 3,
                block_count: 3,
            },
        ];
        let map = ForkMap::from_runs(7, 2560, runs, geometry).unwrap();
        let target = Arc::new(MemTarget::new(vec![0u8; 20 * 512]));
        let payload: Vec<u8> = (0..1500u32).map(|i| (i % 251) as u8).collect();
        write_fork_bytes(&*target, &map, 600, &payload).unwrap();
        let source = ForkSource::new(target.clone(), Arc::new(map.clone()));
        let mut back = vec![0u8; payload.len()];
        source.read_at(600, &mut back).unwrap();
        assert_eq!(back, payload);
        // Bytes outside the runs stayed zero.
        let image = target.snapshot();
        assert!(image[..3 * 512].iter().all(|&b| b == 0));
        // Past the logical size nothing is written.
        let before = target.snapshot();
        assert!(write_fork_bytes(&*target, &map, 2000, &payload).is_err());
        assert_eq!(target.snapshot(), before);
    }
}
