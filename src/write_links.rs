// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Renaming and removing one name of a file that has hard links (TN1150
//! "Hard Links").
//!
//! Every name is a link record (`hlnk`/`hfs+`) whose `special` is the
//! number of the target `iNode<n>` in the hidden private folder; the
//! target's `special` counts the names. Removing a name removes its record
//! and lowers the count; the last name takes the target and its data with it.
//! Mac OS X 10.5 and later also chains the names (flag `0x20`): the target
//! keeps the first link's ID at byte 4 of its record, and each link the one
//! before and after it where an ordinary file keeps its owner and group.
//! `fsck.hfsplus` checks that chain, and Linux's driver writes none.
//!
//! Directory hard links (Time Machine) are not changed.

use std::collections::HashMap;

use super::*;
use crate::links::{FILE_TARGET_PREFIX, LinkKind, TargetName};

/// `kHFSHasLinkChainMask` in a catalog record's `flags`.
const FLAG_HAS_LINK_CHAIN: u16 = 0x0020;
/// Byte offsets in a file record.
const AT_FIRST_LINK: usize = 4;
const AT_ATTRIBUTES_DATE: usize = 20;
const AT_PREVIOUS_LINK: usize = 32;
const AT_NEXT_LINK: usize = 36;
const AT_LINK_COUNT: usize = 44;
const FILE_RECORD_BYTES: usize = 248;

const DIR_LINK_REASON: &str =
    "folder hard links (Time Machine backups) are not changed by Disk Atlas";
const DAMAGED_REASON: &str = "this file's hard link records are damaged: run First Aid";

/// Why the file `rec` cannot be changed, going by its own flags.
fn file_reason(rec: &FileRecord) -> Option<&'static str> {
    if rec.flags & FLAG_LOCKED != 0 {
        Some(LOCKED_REASON)
    } else {
        item_flags_reason(&rec.bsd)
    }
}

/// Whether the record named `units` in folder `parent` is the target of file
/// hard links, `private` being the folder that holds them.
pub(super) fn is_link_target(
    private: Option<u32>,
    parent: u32,
    units: &[u16],
    rec: &FileRecord,
) -> bool {
    private == Some(parent)
        && link_of(rec).is_none()
        && units.len() > FILE_TARGET_PREFIX.len()
        && units
            .iter()
            .zip(FILE_TARGET_PREFIX)
            .all(|(&u, &b)| u == u16::from(b))
}

/// A name of a linked file.
struct Name {
    link: FileItem,
    reference: u32,
}

impl Volume {
    /// The item called `name` in `parent`.
    fn named(&mut self, parent: NodeId, name: &str) -> Result<Item> {
        let folder = self.folder(parent)?;
        let mut units = Vec::new();
        // A longer name cannot be in the catalog, so it names nothing.
        if name.chars().nth(MAX_NAME_UNITS).is_none() {
            decompose(name, &mut units);
        }
        let missing = Error::NotFound { node: parent.0 };
        if units.is_empty() || units.len() > MAX_NAME_UNITS {
            return Err(missing);
        }
        let id = match self.get_parsed(&catalog_key(folder.id, &units))? {
            Some(Parsed::Record(CatalogRecord::Folder(f))) => f.folder_id,
            Some(Parsed::Record(CatalogRecord::File(f))) => f.file_id,
            Some(Parsed::Thread(_)) | None => return Err(missing),
        };
        // Through the thread, for the name as the catalog spells it.
        let item = self.item(NodeId(u64::from(id)))?;
        if item.key().0 != folder.id {
            return Err(corrupt_kind(CorruptKind::Other(
                "a thread names another folder than its record is in",
            )));
        }
        Ok(item)
    }

    /// `item` as a name of a linked file: `Err(item)` when it is not a link.
    fn as_name(item: Item) -> Result<std::result::Result<Name, Item>> {
        let Item::File(file) = item else {
            return Ok(Err(item));
        };
        match link_of(&file.rec) {
            None => Ok(Err(Item::File(file))),
            Some(link) if link.kind == LinkKind::Directory => Err(refuse(DIR_LINK_REASON)),
            Some(link) => Ok(Ok(Name {
                reference: link.reference,
                link: file,
            })),
        }
    }

    /// The target of the links numbered `reference`.
    fn link_target(&mut self, reference: u32) -> Result<FileItem> {
        let private = match self.get_parsed(&catalog_key(ROOT_FOLDER_ID, &FILE_PRIVATE_FOLDER))? {
            Some(Parsed::Record(CatalogRecord::Folder(f))) => f.folder_id,
            _ => return Err(refuse(DAMAGED_REASON)),
        };
        let name =
            TargetName::new(FILE_TARGET_PREFIX, reference).ok_or_else(|| refuse(DAMAGED_REASON))?;
        match self.get_parsed(&catalog_key(private, name.units()))? {
            Some(Parsed::Record(CatalogRecord::File(rec))) if link_of(&rec).is_none() => {
                Ok(FileItem {
                    id: rec.file_id,
                    key_parent: private,
                    key_units: name.units().to_vec(),
                    rec,
                })
            }
            _ => Err(refuse(DAMAGED_REASON)),
        }
    }

    /// Refuses a name that must not be renamed or removed, and gives its
    /// target. The link record's own owner, group and flags say nothing: the
    /// target's are the file's.
    fn check_link(&mut self, name: &Name) -> Result<FileItem> {
        let link = &name.link;
        if self.in_private_tree(link.key_parent)? {
            return Err(refuse(PRIVATE_REASON));
        }
        if link.key_parent == ROOT_FOLDER_ID && is_system_name(&link.key_units) {
            return Err(refuse(SYSTEM_REASON));
        }
        let folder = self.folder(NodeId(u64::from(link.key_parent)))?;
        if let Some(reason) = folder_removes_reason(&folder.rec.bsd) {
            return Err(refuse(reason));
        }
        let target = self.link_target(name.reference)?;
        match file_reason(&target.rec) {
            Some(reason) => Err(refuse(reason)),
            None => Ok(target),
        }
    }

    /// How many link records name `iNode<reference>`. The catalog is read
    /// once for all references, and again after an operation was undone.
    fn names_of(&mut self, reference: u32) -> Result<u32> {
        if self.link_census.is_none() {
            let mut census: HashMap<u32, u32> = HashMap::new();
            self.catalog
                .scan_from(&catalog_key(0, &[]), &mut |_, data| {
                    if let Ok(Parsed::Record(CatalogRecord::File(f))) = parse_raw(data)
                        && let Some(link) = link_of(&f)
                        && link.kind == LinkKind::File
                    {
                        let count = census.entry(link.reference).or_insert(0);
                        *count = count.saturating_add(1);
                    }
                    ControlFlow::Continue(())
                })?;
            self.link_census = Some(census);
        }
        Ok(self
            .link_census
            .as_ref()
            .and_then(|c| c.get(&reference).copied())
            .unwrap_or(0))
    }

    /// The record bytes of the file item `file`.
    fn record_bytes(&mut self, file: &FileItem) -> Result<Vec<u8>> {
        self.catalog
            .get(&catalog_key(file.key_parent, &file.key_units))?
            .filter(|d| d.len() >= FILE_RECORD_BYTES)
            .ok_or_else(|| refuse(DAMAGED_REASON))
    }

    /// Writes each `(offset, value)` into the record of `file`, keeping every
    /// other byte as it is.
    fn patch(&mut self, file: &FileItem, fields: &[(usize, u32)]) -> Result<()> {
        let mut data = self.record_bytes(file)?;
        for &(at, value) in fields {
            put(&mut data, at, &value.to_be_bytes());
        }
        let key = catalog_key(file.key_parent, &file.key_units);
        self.replace_record(&key, &key, &data)
    }

    /// The link `id` of the chain of `reference`.
    fn chained_link(&mut self, id: u32, reference: u32) -> Result<FileItem> {
        let Item::File(file) = self.item(NodeId(u64::from(id)))? else {
            return Err(refuse(DAMAGED_REASON));
        };
        let same = link_of(&file.rec)
            .is_some_and(|l| l.kind == LinkKind::File && l.reference == reference);
        if same && file.rec.flags & FLAG_HAS_LINK_CHAIN != 0 {
            Ok(file)
        } else {
            Err(refuse(DAMAGED_REASON))
        }
    }

    pub(super) fn do_remove_name(&mut self, parent: NodeId, name: &str) -> Result<()> {
        let name = match Self::as_name(self.named(parent, name)?)? {
            Ok(name) => name,
            Err(item) => return self.do_remove(item.node()),
        };
        let target = self.check_link(&name)?;
        let Name { link, reference } = name;
        // The count decides whether the data goes, so it has to be right.
        let count = target.rec.bsd.special;
        if count == 0 || self.names_of(reference)? != count {
            return Err(refuse("this file's count of names is wrong: run First Aid"));
        }
        // A link record with data of its own would free blocks of who knows
        // what.
        if link.rec.data_fork.total_blocks != 0 || link.rec.resource_fork.total_blocks != 0 {
            return Err(refuse(DAMAGED_REASON));
        }
        // The chain's neighbours, checked before anything changes.
        let chained = target.rec.flags & FLAG_HAS_LINK_CHAIN != 0;
        if chained != (link.rec.flags & FLAG_HAS_LINK_CHAIN != 0) {
            return Err(refuse(DAMAGED_REASON));
        }
        let (previous_id, next_id) = if chained {
            (link.rec.bsd.owner_id, link.rec.bsd.group_id)
        } else {
            (0, 0)
        };
        if previous_id == link.id || next_id == link.id {
            return Err(refuse(DAMAGED_REASON));
        }
        let previous = match previous_id {
            0 => None,
            id => Some(self.chained_link(id, reference)?),
        };
        let next = match next_id {
            0 => None,
            id => Some(self.chained_link(id, reference)?),
        };
        if previous
            .as_ref()
            .is_some_and(|p| p.rec.bsd.group_id != link.id)
            || next.as_ref().is_some_and(|n| n.rec.bsd.owner_id != link.id)
        {
            return Err(refuse(DAMAGED_REASON));
        }
        if chained && previous.is_none() {
            let data = self.record_bytes(&target)?;
            if crate::bytes::be_u32(&data, AT_FIRST_LINK) != Some(link.id) {
                return Err(refuse(DAMAGED_REASON));
            }
        }

        self.remove_item(Item::File(link))?;
        if count == 1 {
            let target = self.item(NodeId(u64::from(target.id)))?;
            self.remove_item(target)?;
        } else {
            let now = self.now();
            let mut fields = vec![
                (AT_LINK_COUNT, count.saturating_sub(1)),
                (AT_ATTRIBUTES_DATE, now),
            ];
            if chained && previous.is_none() {
                fields.push((AT_FIRST_LINK, next_id));
            }
            self.patch(&target, &fields)?;
            if let Some(previous) = &previous {
                self.patch(previous, &[(AT_NEXT_LINK, next_id)])?;
            }
            if let Some(next) = &next {
                self.patch(next, &[(AT_PREVIOUS_LINK, previous_id)])?;
            }
        }
        if let Some(census) = self.link_census.as_mut() {
            census.insert(reference, count.saturating_sub(1));
        }
        Ok(())
    }

    /// Whether [`Self::do_rename_name`] would change nothing. Makes the
    /// refusals first.
    pub(super) fn rename_name_is_noop(
        &mut self,
        parent: NodeId,
        name: &str,
        new_parent: NodeId,
        new_name: &str,
    ) -> Result<bool> {
        match Self::as_name(self.named(parent, name)?)? {
            Ok(name) => {
                self.check_link(&name)?;
                let dest = self.folder(new_parent)?;
                let units = self.encode_name(dest.id, new_name)?;
                Ok(name.link.key_parent == dest.id && name.link.key_units == units)
            }
            Err(item) => self.rename_is_noop(item.node(), new_parent, new_name),
        }
    }

    pub(super) fn do_rename_name(
        &mut self,
        parent: NodeId,
        name: &str,
        new_parent: NodeId,
        new_name: &str,
    ) -> Result<()> {
        match Self::as_name(self.named(parent, name)?)? {
            Ok(name) => {
                self.check_link(&name)?;
                // The chain goes by the link's ID, not its place: moving the
                // record is all there is to it.
                self.move_item(Item::File(name.link), new_parent, new_name)
            }
            Err(item) => self.do_rename(item.node(), new_parent, new_name),
        }
    }
}
