// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Julian A. Loy.
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//! The description is sound and the README table is generated from it (Y5 A1).
//! Rewrite the table with DISK_ATLAS_UPDATE_CAPABILITIES=1.

use atlas_fs_core::capability::{render_table, sync_block, validate};

#[test]
fn the_capabilities_are_sound_and_the_readme_follows_them() {
    let mut tables = Vec::new();
    for caps in atlas_hfsplus::CAPABILITIES {
        assert_eq!(validate(caps), Vec::<String>::new());
        tables.push(render_table(caps));
    }
    let readme = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md");
    sync_block(&readme, "hfsplus", &tables.join("\n")).unwrap();
}
