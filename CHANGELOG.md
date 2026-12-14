# Changelog

## 26.1.1-a

- Licence: MPL-2.0 (26.1.0-a was published under GPL-3.0-or-later and stays under it, and is yanked). The version moves to 26.1.1-a so the new licence is on crates.io.

## 26.0.3-a

Writing: create, rename, move, remove and overwrite on HFS+ and HFSX, journal transactions and writing on journaled volumes, stale-journal reset. Opt in through write::mount_writable.

## 26.0.2-a

Crate metadata: the documentation link now points to https://disk-atlas.julianloy.com/docs and the homepage field is removed. No code changes.

## 26.0.1-a

New version scheme (26.MAJOR.MINOR-a|b|s: year, major, minor, alpha, beta or stable). No code changes. Replaces 0.1.0, which is yanked.

## 0.1.0

- Initial release, extracted from Disk Atlas: HFS+ and HFSX volumes (bare or inside an HFS wrapper), journal
  replay in memory, catalog, extents overflow and attributes B-trees, hard links, decmpfs (zlib, LZVN, LZFSE)
  and extended attributes.
