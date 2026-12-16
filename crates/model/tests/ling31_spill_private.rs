//! The Ling-3.1 prefix spill directory is private to the serving account, through the public store API. CPU only, no pack.

use gb_model::families::bailing_moe_v3::spill::{private_dir, SpillStore, DIR_MODE};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

fn base(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rexl3-ling-spill-it-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn mode(p: &Path) -> u32 {
    std::fs::symlink_metadata(p).unwrap().permissions().mode() & 0o7777
}

#[test]
fn a_new_directory_and_its_missing_parents_are_owner_only() {
    let b = base("new");
    let dir = b.join("a").join("b");
    private_dir(&dir).unwrap();
    assert_eq!(mode(&dir), DIR_MODE);
    assert_eq!(mode(&b.join("a")), DIR_MODE);
    let _ = std::fs::remove_dir_all(&b);
}

#[test]
fn an_existing_open_directory_is_tightened_when_a_store_opens_in_it() {
    let b = base("open");
    let dir = b.join("spill");
    std::fs::create_dir(&dir).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o777)).unwrap();
    let store = SpillStore::open_at(dir.clone(), 1 << 20, 1 << 16).unwrap();
    assert_eq!(mode(&dir), DIR_MODE);
    drop(store);
    let _ = std::fs::remove_dir_all(&b);
}

#[test]
fn a_link_or_a_file_in_place_of_the_directory_is_refused() {
    let b = base("link");
    let target = b.join("target");
    std::fs::create_dir(&target).unwrap();
    std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755)).unwrap();
    let link = b.join("link");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    assert!(private_dir(&link).is_err());
    assert_eq!(mode(&target), 0o755, "nothing is changed through the link");
    let file = b.join("file");
    std::fs::write(&file, b"x").unwrap();
    assert!(private_dir(&file).is_err());
    let _ = std::fs::remove_dir_all(&b);
}
