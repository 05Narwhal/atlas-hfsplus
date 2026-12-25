# atlas-hfsplus

[![crates.io](https://img.shields.io/crates/v/atlas-hfsplus.svg)](https://crates.io/crates/atlas-hfsplus) [![docs](https://img.shields.io/badge/docs-disk--atlas.julianloy.com-blue)](https://disk-atlas.julianloy.com/docs) [![CI](https://github.com/05Narwhal/atlas-hfsplus/actions/workflows/ci.yml/badge.svg)](https://github.com/05Narwhal/atlas-hfsplus/actions/workflows/ci.yml) ![License](https://img.shields.io/crates/l/atlas-hfsplus.svg)

**An HFS+ and HFSX reader and writer, and the B-tree, fork and compression foundation the other Apple readers build on.**

HFS+ is the Mac OS Extended format used on Macs, iPods and Time Machine drives before APFS. HFSX is its case-sensitive variant. `atlas-hfsplus` mounts both from any `BlockSource` and implements `atlas_fs_core::fs::FileSystem`.

## Features

- **Writing**: new files and folders, overwrite, rename and move, remove, through the journal where the volume has one; a checker that reads a volume back.
- Finds the volume **bare or inside a classic HFS wrapper**.
- **Replays a dirty journal in memory** when macOS would; the image is never written.
- Catalog, extents-overflow and attributes **B-trees**, hard links to files and folders, and symbolic links.
- **decmpfs compressed files** (zlib, LZVN, LZFSE) and extended attributes.
- A whole-catalog scan through the shared trait.

## Quick start

```rust,no_run
use std::path::Path;
use std::sync::Arc;

use atlas_fs_core::fs::{DirBatch, DirProgress, FileSystem};
use atlas_fs_core::io::file::FileSource;

let source = Arc::new(FileSource::open(Path::new("volume.img"))?);
let volume = atlas_hfsplus::mount(source)?;
println!("{}", volume.info().name);

let mut stream = volume.read_dir(volume.root())?;
let mut batch = DirBatch::new();
while stream.next_batch(&mut batch, 256)? == DirProgress::More {}
for entry in batch.iter() {
    println!("{}", entry.name);
}
```

## How it works

`mount` locates the volume (bare or wrapped), replays its journal, reads the volume header, opens the three B-trees and finds the hard-link folders. `HfsPlus` then answers `FileSystem` calls from the catalog and reads file content (decompressing decmpfs files) and extended attributes through the same trait.

## Public building blocks

The `btree`, `btree_write`, `alloc`, `extents` (fork mapping), `catalog`, `compression` and `unicode` modules are public because other formats build on them: `atlas-hfs` (classic HFS), `atlas-apfs` (decmpfs) and `atlas-dmg` (LZFSE).

## Safety and robustness

- **No `unsafe`.** The crate is `#![forbid(unsafe_code)]`.
- **On-disk bytes are hostile.** Every length, offset and count read from a disk is validated before use. Damage is returned as an error, never a panic, an unchecked index or an unbounded loop.
- **Lints enforce it.** Clippy's `indexing_slicing`, `arithmetic_side_effects`, `unwrap_used`, `expect_used` and `panic` lints are on for the library code.
- **Writing is explicit.** `mount` never writes; only `write::mount_writable` does, after its checks: a locked or inconsistent volume, one that was not unmounted cleanly and has no current journal, or one inside an HFS wrapper is refused. A journaled volume is written through its journal, which gets its header first if no Mac has initialised it yet. A file with several names (hard links) is renamed and removed one name at a time (`rename_name`, `remove_name`), its data going with the last one; folder hard links (Time Machine) are not changed.
- **Repair inside a write.** With a repair journal (`WriteOptions::with_repair`) the mount checks the whole volume and the first change puts the space map right, as `fsck.hfsplus -fp` does without asking: blocks nothing holds are freed, blocks of files marked free are marked used, and the free count is corrected, after the journal has kept the sectors as they were. Nothing is freed when the check finds anything else wrong, a volume whose used blocks are marked free and cannot be repaired is refused, and without a journal nothing changes and nothing extra is read.
- **Fuzzed.** `cargo-fuzz` targets in `fuzz/` run the parsers and the writer on arbitrary bytes.

## Feature flags

- `test-util`: exposes the synthetic test image builders and fuzz seed inputs this crate's own tests use, for tests of crates built on it. It is not part of the stable API.

## Install

```toml
[dependencies]
atlas-hfsplus = "26.2.0-a"
```

Versions follow `26.MAJOR.MINOR-STAGE`: the year, the major and minor version, and a stage letter (`a` alpha, `b` beta, `s` stable). Cargo treats a stage suffix as a pre-release, so name the version exactly as above.

Minimum supported Rust version: 1.88 (edition 2024).

## Documentation

Guides and reference live at [disk-atlas.julianloy.com/docs](https://disk-atlas.julianloy.com/docs).

## Licence

MPL-2.0 (see [LICENSE](LICENSE)). Releases before 26.1.1-a were published under other licences (MIT OR Apache-2.0, or GPL-3.0-or-later for 26.1.0-a) and stay under them.

<!-- atlas-family -->
## The atlas family

`atlas-hfsplus` is one of the `atlas-*` crates: safe-Rust readers, and for many formats writers, for disks and disk images, built for [Disk Atlas](https://github.com/05Narwhal/DiskAtlas), a fast cross-platform file explorer that reads disks the host OS cannot. Most share the traits in [`atlas-fs-core`](https://github.com/05Narwhal/atlas-fs-core).

| Crate | What it does |
|---|---|
| [`atlas-fs-core`](https://github.com/05Narwhal/atlas-fs-core) | Core traits and types for reading filesystems and disk images: BlockSource, FileSystem, DirStream and one error type |
| [`atlas-affs`](https://github.com/05Narwhal/atlas-affs) | Read and write Amiga OFS and FFS volumes (ADF floppies and HDF hard disk images): hash-table folders, extension blocks, bitmaps, international mode and long names |
| [`atlas-apfs`](https://github.com/05Narwhal/atlas-apfs) | Read and write APFS containers: checkpoints, object maps, volumes, snapshots, sealed volumes, extended attributes and decmpfs compression |
| [`atlas-archive`](https://github.com/05Narwhal/atlas-archive) | Read-only parsers for cpio, ar, CAB, LHA and StuffIt archives, with their decompressors, in safe Rust |
| [`atlas-bitlocker`](https://github.com/05Narwhal/atlas-bitlocker) | Read and write BitLocker encrypted volumes: FVE metadata, password and recovery-password unlock, AES-XTS and AES-CBC sector decryption |
| [`atlas-btrfs`](https://github.com/05Narwhal/atlas-btrfs) | Read and write Btrfs volumes: copy-on-write transactions, subvolumes, inline, regular and sparse extents, zlib, LZO and zstd read and written, four checksum kinds |
| [`atlas-casefold`](https://github.com/05Narwhal/atlas-casefold) | The case-insensitive name fold of Linux casefold folders (ext4 and F2FS, Unicode 12.1): canonical decomposition, full case folding, default ignorables removed |
| [`atlas-corestorage`](https://github.com/05Narwhal/atlas-corestorage) | Read and write Apple Core Storage volumes: FileVault 2 and Mac OS Extended (Journaled, Encrypted) unlock by passphrase or recovery key, the logical-to-physical map, and a decrypting block source for the HFS+ volume inside |
| [`atlas-cramfs`](https://github.com/05Narwhal/atlas-cramfs) | Read cramfs images (both byte orders, any block size, explicit holes, the padded boot-sector form) and rebuild one with changes |
| [`atlas-dc42`](https://github.com/05Narwhal/atlas-dc42) | Read DiskCopy 4.2 floppy disk images |
| [`atlas-dmg`](https://github.com/05Narwhal/atlas-dmg) | Read and write Apple disk images (UDIF .dmg): zlib, bzip2, LZFSE, LZMA and ADC chunks, plus a bounded property list parser |
| [`atlas-dsstore`](https://github.com/05Narwhal/atlas-dsstore) | Read and write the macOS Finder .DS_Store file: its buddy allocator and B-tree, every record kept, and the Trash put-back records |
| [`atlas-erofs`](https://github.com/05Narwhal/atlas-erofs) | Read EROFS images (Android and container read-only filesystem): uncompressed, chunked, LZ4, LZMA, DEFLATE and Zstandard compressed files, xattrs |
| [`atlas-exfat`](https://github.com/05Narwhal/atlas-exfat) | Read and write exFAT volumes: boot sector, allocation bitmap, entry sets, contiguous and chained files |
| [`atlas-ext`](https://github.com/05Narwhal/atlas-ext) | Read and write ext2, ext3 and ext4 volumes: extents and block maps, htree and casefold folders, inline data, extended attributes, metadata checksums and journal replay |
| [`atlas-f2fs`](https://github.com/05Narwhal/atlas-f2fs) | Read and write F2FS volumes straight on the volume (checkpoints, roll-forward recovery, POSIX ACLs, compressed clusters) without a driver or a mount |
| [`atlas-fat`](https://github.com/05Narwhal/atlas-fat) | Read and write FAT12, FAT16 and FAT32 volumes: boot sector, cluster chains, 8.3 and long names |
| [`atlas-hfs`](https://github.com/05Narwhal/atlas-hfs) | Read and write classic HFS (Mac OS Standard) volumes: master directory block, catalog and extents B-trees, forks, Mac text encodings |
| [`atlas-hfsplus`](https://github.com/05Narwhal/atlas-hfsplus) | Read and write HFS+ and HFSX volumes: catalog and extents B-trees, hard links, decmpfs compression, extended attributes and journal replay |
| [`atlas-hop`](https://github.com/05Narwhal/atlas-hop) | Hop: encrypted, resumable peer-to-peer file transfer over QUIC. Pinned mutual TLS, chunk hashes, a resume journal, hardened manifest and name parsing |
| [`atlas-iso9660`](https://github.com/05Narwhal/atlas-iso9660) | Read ISO 9660 (ECMA-119) discs with Joliet and Rock Ridge extensions |
| [`atlas-ldm`](https://github.com/05Narwhal/atlas-ldm) | Windows Dynamic Disks (LDM): read the database, build simple, spanned, striped, mirrored and RAID-5 volumes, write through to the first three |
| [`atlas-littlefs`](https://github.com/05Narwhal/atlas-littlefs) | Read and write littlefs 2.0 and 2.1 images: metadata pairs with their commit logs, CTZ skip-lists, inline files and user attributes |
| [`atlas-luks`](https://github.com/05Narwhal/atlas-luks) | Read and write LUKS1 and LUKS2 encrypted volumes: keyslot unlock with PBKDF2 or Argon2, AES-XTS and AES-CBC sector decryption and encryption |
| [`atlas-lvm`](https://github.com/05Narwhal/atlas-lvm) | Read LVM2 physical volumes and volume groups: labels, metadata areas, the text metadata, linear, striped and mirrored logical volumes; write through linear and striped ones |
| [`atlas-ntfs`](https://github.com/05Narwhal/atlas-ntfs) | Read and write NTFS volumes: MFT records, attribute lists, $I30 indexes, LZNT1 compression, alternate data streams and reparse points |
| [`atlas-optical`](https://github.com/05Narwhal/atlas-optical) | Talk to CD, DVD and Blu-ray drives with MMC commands over SCSI pass-through (Windows, Linux): drive and media discovery, reading, sequential and random writing, closing; with an emulated drive for tests |
| [`atlas-partition`](https://github.com/05Narwhal/atlas-partition) | Read GPT, MBR and Apple Partition Map partition tables, with damage reported instead of hidden |
| [`atlas-picker`](https://github.com/05Narwhal/atlas-picker) | Show Disk Atlas as your app's open, save and folder dialog on Windows, macOS and Linux, with the system dialog as the fallback |
| [`atlas-qcow2`](https://github.com/05Narwhal/atlas-qcow2) | Read and write QEMU qcow2 disk images (versions 2 and 3): backing files, compressed and zero clusters, internal snapshots, allocate-on-write with crash-safe ordering |
| [`atlas-raid`](https://github.com/05Narwhal/atlas-raid) | Read and write Linux MD RAID (mdadm) arrays: superblocks 0.90 and 1.x, RAID 0, 1, 4, 5, 6 and 10 read, degraded too, RAID 0, 1 and 10 written through |
| [`atlas-simg`](https://github.com/05Narwhal/atlas-simg) | Read Android sparse images (simg) as a plain BlockSource: raw, fill and don't-care chunks |
| [`atlas-spaces`](https://github.com/05Narwhal/atlas-spaces) | Windows Storage Spaces: read the pool database and the simple, mirrored, single and dual parity, tiered and thin spaces on its member disks |
| [`atlas-sparsebundle`](https://github.com/05Narwhal/atlas-sparsebundle) | Read and write Apple sparse bundle and sparse image disk images |
| [`atlas-squashfs`](https://github.com/05Narwhal/atlas-squashfs) | Read SquashFS 4 images (gzip, lzma, lzo, xz, lz4, zstd; fragments, xattrs, export table) and rebuild one with changes |
| [`atlas-udf`](https://github.com/05Narwhal/atlas-udf) | Read and write UDF (ECMA-167, OSTA UDF 1.02 to 2.60) discs and images: in-place writing, write-once appending, formatting blank discs |
| [`atlas-vdi`](https://github.com/05Narwhal/atlas-vdi) | Read VirtualBox VDI virtual disks: dynamic and fixed images |
| [`atlas-veracrypt`](https://github.com/05Narwhal/atlas-veracrypt) | Read and write VeraCrypt and TrueCrypt volumes: header unlock (password, PIM, keyfiles), every PRF, cipher and cascade in XTS mode, hidden volumes, and a decrypting block device for the file system inside |
| [`atlas-vhd`](https://github.com/05Narwhal/atlas-vhd) | Read Microsoft VHD and VHDX virtual disks (fixed, dynamic and differencing) and write fixed VHDs |
| [`atlas-vmdk`](https://github.com/05Narwhal/atlas-vmdk) | Read VMware VMDK virtual disks: monolithic sparse, stream-optimized and descriptor-based images |
| [`atlas-wim`](https://github.com/05Narwhal/atlas-wim) | Read Windows Imaging (WIM) files: images, file trees and the XPRESS and LZX decompressors, in safe Rust |
| [`atlas-xfs`](https://github.com/05Narwhal/atlas-xfs) | Read XFS volumes, versions 4 and 5, and write version 5 through its own log: no driver, no mount |
| [`atlas-zfs`](https://github.com/05Narwhal/atlas-zfs) | Find ZFS pools: the vdev labels, the uberblock ring and the vdev tree, with each pool's layout and the devices that are missing. Datasets are not read |

Made by Julian A. Loy · [julianloy.com](https://julianloy.com) · [Documentation](https://disk-atlas.julianloy.com/docs)
## Capabilities

<!-- capabilities:hfsplus -->
**HFS+ and HFSX** (filesystem)

| Feature | Read | Write |
|---|---|---|
| Browse | generated images (`release:HFS+ (HFSX, journaled)`) | - |
| Read data | generated images (`release:HFS+ (HFSX, journaled)`) | - |
| Journal | generated images (`release:HFS+ (HFSX, journaled)`): dirty journal replayed in memory, never written on a read | generated images (`release:HFS+ (HFSX, journaled)`): 764 cut images on journaled volumes: old or new state; a journal never initialised (mkfs -J) gets its header with the first write |
| Compression | implemented: decmpfs: zlib, LZVN, LZFSE | - |
| Extended attributes | generated images (`doc:tools/y5/hfs-native.sh`) | - |
| Resource forks | implemented | - |
| Hard links | generated images (`doc:tools/y5/hfs-native.sh`): to files and folders; files compared with the Linux driver | - |
| Symbolic links | generated images (`doc:tools/y5/hfs-native.sh`) | - |
| Case folding | implemented: HFSX is case-sensitive; HFS+ folds | - |
| ACLs | partial: the ACL is an extended attribute, readable raw and not interpreted | - |
| Encryption | n/a: FileVault 2 is Core Storage (atlas-corestorage) | n/a |
| Create | - | generated images (`release:HFS+ (HFSX, journaled)`) |
| Rename and move | - | generated images (`release:HFS+ (HFSX, journaled)`) |
| Remove | - | generated images (`release:HFS+ (HFSX, journaled)`) |
| Overwrite | - | generated images (`release:HFS+ (HFSX, journaled)`) |
| Check | - | generated images (`release:HFS+ (HFSX, journaled)`): fsck.hfsplus -fn, also on volumes mkfs and the Linux driver made, which that driver then reads and writes (tools/y5/hfs-native.sh); Linux fsck does not replay a journal |
| Crash safety | - | generated images (`release:HFS+ (HFSX, journaled)`) |
| Verify after write | - | implemented (`test:a_copy_that_reads_back_wrong_stops_and_names_the_file`): every file copied in is read back after the commit and compared with the source (done by Disk Atlas, not by this crate); a difference stops the job and names the file; on by default except NTFS on Windows |
| Repair inside a write | - | generated images (`test:lost_blocks_and_a_stale_count_are_put_right_by_the_first_write`): blocks nothing holds are freed, blocks of files marked free are marked used and the free count corrected, as fsck.hfsplus -fp does, with a repair journal that keeps the old bytes first; nothing is freed when anything else is wrong, and a volume whose used blocks are marked free and cannot be repaired is then refused; judged by fsck.hfsplus on volumes mkfs.hfsplus made and the Linux driver filled |

Limits and unsupported features:

- A volume inside an HFS wrapper, and a volume that needs First Aid, are read and not written.
- A file's hard links are renamed and removed one name at a time; none is made, and a linked file's data is not replaced.
- Folder hard links (Time Machine backups) are read and not changed.

Names: up to 255 UTF-16 units, UTF-16, decomposed form on disk; refused: colon is stored as a slash.
<!-- /capabilities:hfsplus -->
