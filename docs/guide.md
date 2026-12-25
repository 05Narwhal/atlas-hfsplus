## Opening a volume

[`mount`] opens an HFS+ or HFSX volume and returns an [`HfsPlus`]. It only reads.

The source is the volume itself: a partition of a disk, or an image that holds only the volume. A volume embedded in a classic HFS wrapper is found inside it. To find the partition in a whole disk image, read its partition table with `atlas-partition` first. A FileVault 2 volume is inside Core Storage; unlock it with `atlas-corestorage` first.

```rust,no_run
use std::path::Path;
use std::sync::Arc;

use atlas_fs_core::fs::FileSystem;
use atlas_fs_core::io::file::FileSource;

# fn main() -> Result<(), atlas_fs_core::error::Error> {
let source = Arc::new(FileSource::open(Path::new("volume.img"))?);
let volume = atlas_hfsplus::mount(source)?;
let info = volume.info();
println!("{} ({:?}), {:?} free", info.name, info.format, info.free_bytes);
println!("journal: {:?}", volume.journal());
# Ok(())
# }
```

### What opening does

- Finds the volume, bare or inside a wrapper.
- Replays a dirty journal in memory (see *Journals*).
- Reads the volume header and opens the extents overflow, catalog and attributes B-trees.
- Finds the folders that hold hard link targets.

`mount` fails when the volume header, a B-tree header or the root folder's record is damaged. Damage deeper in a tree is an error from the call that meets it.

`info().format` is `HFS+` or `HFSX`. A node id is the file or folder's catalog id (CNID). The volume's UUID, the one macOS shows, comes from `volume_uuid`.

## Reading files and folders

[`HfsPlus`] implements [`FileSystem`](atlas_fs_core::fs::FileSystem). Folders are read in batches. A file's content is a [`BlockSource`](atlas_fs_core::io::block::BlockSource) you read at any offset.

```rust,no_run
use atlas_fs_core::error::Result;
use atlas_fs_core::fs::{DirBatch, DirProgress, FileSystem, NodeKind, Stream};
use atlas_fs_core::io::block::BlockSource;

fn print_root(fs: &dyn FileSystem) -> Result<()> {
    let mut listing = fs.read_dir(fs.root())?;
    let mut batch = DirBatch::new();
    loop {
        batch.clear();
        let progress = listing.next_batch(&mut batch, 256)?;
        for entry in batch.iter() {
            println!("{} {:?}", entry.name, entry.size);
            if entry.kind == NodeKind::File {
                let content = fs.open(entry.node, Stream::Data)?;
                let mut head = vec![0; content.len().min(16) as usize];
                content.read_at(0, &mut head)?;
            }
        }
        if progress == DirProgress::Done {
            return Ok(());
        }
    }
}
```

| Question | Call |
|---|---|
| Find one name in a folder | `lookup` |
| Size, dates, kind, owner, mode, Finder codes | `metadata` |
| Extended attributes | `xattrs`, `read_xattr` |
| The resource fork | `open(node, Stream::Resource)` |
| Where a fork's blocks are | `extents` |
| How many names a file has | `link_count` |
| A map of used space | `allocation_map` |
| Every entry of the volume, for an index | `scan` |

### Names

Names are stored in Apple's decomposed Unicode form and shown composed, so a name you see can be looked up again. HFS+ and case-insensitive HFSX ignore case; case-sensitive HFSX does not. A name that starts with a dot is marked hidden, as are files the Finder marks invisible.

### Scanning a whole volume

`scan` reads the attributes and catalog B-trees front to back instead of walking folder by folder. Hard links and compressed files cost no extra search, so it stays fast on large volumes.

## Forks, attributes and compression

### Resource forks

A file has a data fork and a resource fork. `open(node, Stream::Resource)` gives the second one; a file with an empty resource fork has none (`Error::NoSuchStream`). `metadata` gives its size in `resource_size`.

### Extended attributes

`xattrs` lists a file's or folder's attributes, inline ones and large ones kept in their own extents. `read_xattr` reads a value up to the limit you pass. Access control lists are one of these attributes: you get the raw bytes, and the crate does not interpret them.

```rust,no_run
use atlas_fs_core::error::Result;
use atlas_fs_core::fs::{FileSystem, NodeId};

fn print_attributes(fs: &dyn FileSystem, node: NodeId) -> Result<()> {
    for attribute in fs.xattrs(node)? {
        println!("{}: {} bytes", attribute.name, attribute.size);
    }
    Ok(())
}
```

### Compressed files (decmpfs)

macOS compresses many system and application files. They read as their plain content through `Stream::Data`: zlib, LZVN, LZFSE and stored chunks, whether the data sits in the attribute or in the resource fork. The entry carries `EntryFlags::COMPRESSED`, and the attribute and resource fork that hold the data are not shown. LZBITMAP and unknown types are `Error::Unsupported`.

The decoder is public in [`compression`], because APFS uses the same format.

## Hard links and symbolic links

### File hard links

On disk, each name of a linked file is a small link record that points at one hidden file. The reader follows them: each name shows the real file's size, dates and content, and `link_count` says how many names there are.

### Folder hard links

Time Machine backups link whole folders. They are followed the same way and read as folders. They are never changed.

### Symbolic links

A symbolic link is `NodeKind::Symlink`, with the stored target in `link_target` (up to 1,024 bytes). The crate never follows it.

## Journals

Most Mac volumes are journaled. A volume that was not ejected cleanly can hold changes in its journal that never reached their place.

When you mount, the crate replays such a journal **in memory**, as macOS would by writing. Reads then show the replayed volume. Nothing is written.

[`HfsPlus::journal`] says what happened:

| State | Meaning |
|---|---|
| `Clean` | There was nothing to replay. |
| `Replayed` | What you read includes the journal's changes. |
| `NotReplayed` | The journal could not be replayed (damaged, or on another device). You read the volume as it is, with the reason. |

A volume last written by a system that does not journal keeps a stale journal; it is left alone, as macOS leaves it. The replay is in [`journal`] and is bounded: at most one lap of the ring and [`journal::MAX_BLOCKS`] blocks.

## Writing

[`write::mount_writable`] takes a [`BlockTarget`](atlas_fs_core::io::block::BlockTarget). The mount writes nothing; it first refuses, with a reason, a volume that should not be written. The result implements [`FileSystem`](atlas_fs_core::fs::FileSystem) and [`FileSystemWrite`](atlas_fs_core::fs::FileSystemWrite) and can be used from any thread.

```rust,no_run
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;

use atlas_fs_core::fs::{FileSystem, FileSystemWrite, NewTimes};
use atlas_fs_core::io::file::FileTarget;
use atlas_hfsplus::write::{WriteOptions, mount_writable};

# fn main() -> Result<(), atlas_fs_core::error::Error> {
let target = Arc::new(FileTarget::open(Path::new("volume.img"))?);
let volume = mount_writable(target, WriteOptions::default())?;

let times = NewTimes::default();
let folder = volume.create_dir(volume.root(), "Reports", &times)?;
let text = b"Hello from atlas-hfsplus\n";
volume.create_file(folder, "hello.txt", &mut &text[..], text.len() as u64, &times, &mut |_| {
    ControlFlow::Continue(())
})?;
volume.close()?;
# Ok(())
# }
```

### Operations

| Operation | Call | Notes |
|---|---|---|
| New folder | `create_dir`, `create_dir_as` | the second sets owner and mode |
| New file | `create_file` | data fork only |
| Replace a file's content | `overwrite` | not for compressed or hard-linked files |
| Rename and move | `rename` | |
| Remove | `remove` | a folder must be empty |
| Rename or remove one name of a hard-linked file | `rename_name`, `remove_name` | the data goes with the last name |
| Would this name be accepted? | `check_name` | up to 255 units; no `:` |
| What is allowed on this item? | `write_support` | gives the reason when not |

The writer does not set attributes or dates on existing files, write extended attributes or resource forks, make symbolic or hard links, or create compressed files.

### When changes reach the disk

Each call is committed before it returns. `batch` holds up to 256 new items and commits them together. It commits earlier before a file of 32 MiB or more, or when the journal would not hold more.

**Always call `close`.** It marks the volume cleanly unmounted and writes the alternate volume header.

- **Journaled volumes:** file data goes to free blocks first, then one journal transaction holds the bitmap, the B-tree nodes and the volume header. A crash leaves the old state or the new one. Cuts were tested at 764 points.
- **Other volumes:** writes go in an order where a crash can leak blocks but never free a block that is still used.

A journal that was formatted but never used by a Mac gets its header with the first write.

### What is refused

The mount fails with `Error::ReadOnly` when the volume:

- is locked, hardware or software;
- was not unmounted cleanly and has no current journal, or is marked inconsistent;
- is inside an HFS wrapper, or is longer than its device;
- has a journal that needs replaying, is damaged, is on another device or has the old header format;
- marks free a block that a system file uses, or has a B-tree the writer cannot edit;
- is short of catalog ids.

Single items are refused too: the root folder, the hidden hard link folders and the journal files, locked files, and items with the `immutable` or `append-only` flags (as macOS would). Folder hard links are not changed.

After a commit fails part way, every later call is refused; open the volume again.

### How much it has been checked

Writing is tested on generated images, on volumes made by `mkfs.hfsplus` and on volumes the Linux driver filled, judged with `fsck.hfsplus`. No Mac has checked a volume this crate wrote. Keep a backup of anything that matters.

## Checking and repair

[`check::check`] reads a volume the way `fsck_hfs` does and lists what is wrong. It never writes, and it does not replay a journal first.

```rust,no_run
use std::path::Path;
use std::sync::Arc;

use atlas_fs_core::io::file::FileSource;

# fn main() -> Result<(), atlas_fs_core::error::Error> {
let source = Arc::new(FileSource::open(Path::new("volume.img"))?);
let report = atlas_hfsplus::check::check(source);
for problem in &report.problems {
    println!("{problem}");
}
println!("{} files, {} folders, clean: {}", report.files, report.folders, report.is_clean());
# Ok(())
# }
```

It checks the three B-trees and their key order, catalog threads, parents, folder counts and node ids, the volume header's counters, that no two forks share a block, that the bitmap matches everything that holds blocks, and the free count. A report lists at most [`check::MAX_PROBLEMS`] problems and counts the rest in `omitted`.

### Repair inside a write

There is no separate repair command. A writable mount can put the space map right as part of its first write, if you give it a [`RepairJournal`](atlas_fs_core::repair::RepairJournal) with [`write::WriteOptions::with_repair`]. The journal keeps the old bytes first. It does what `fsck.hfsplus -fp` does without asking:

- frees blocks that nothing holds;
- marks used the blocks files hold but the bitmap calls free;
- corrects the free count.

Nothing is freed when anything else is wrong. A volume whose used blocks are marked free and cannot be repaired is refused. Without a journal nothing changes and nothing extra is read.

## Building blocks

Other Apple formats reuse parts of HFS+, so these modules are public:

| Module | What it holds | Used by |
|---|---|---|
| [`btree`], [`btree_write`] | Read and edit B-trees of the TN1150 kind | `atlas-hfs` |
| [`alloc`], [`allocation`] | The block bitmap allocator and map | `atlas-hfs` |
| [`extents`], [`fork_write`] | Fork mapping and writing | `atlas-hfs` |
| [`compression`] | decmpfs decoding and LZFSE | `atlas-apfs`, `atlas-dmg` |
| [`unicode`] | Apple's name decomposition and comparison | |
| [`catalog`], [`attributes`], [`volume_header`], [`links`] | The on-disk records | |

The catalog, extents and attributes trees are read with your own comparator, so [`btree`] knows nothing about their keys.

The feature `test-util` exposes the synthetic test volumes this crate's tests use. It is not part of the stable API.

## Safety and limits

- **No `unsafe`.** The crate forbids it.
- **On-disk bytes are hostile.** Every length, offset and count read from a disk is checked before use. Damage is an error, never a panic, and no walk is unbounded.
- **Writing is explicit.** `mount` never writes; only [`write::mount_writable`] does, after its checks.
- **Verified on generated images.** Nothing has been checked against a volume a Mac made after writing.
- **Fuzzed.** The parsers and the writer have `cargo-fuzz` targets in `fuzz/`.

[`CAPABILITIES`] is the same information as data: each feature, read and write, and how it is known.
