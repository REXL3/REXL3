//! The state directory guard, run for real under bash: a group's directory is private to the serving account before anything is
//! written into it or run from it, and a directory that cannot be made private is refused.

use gb_cluster::schema::{default_state_dir, Cluster};
use gb_cluster::script;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

const SMOKE: &str = include_str!("../../../docs/examples/cluster.smoke-2node.json");

fn base(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rexl3-state-dir-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    dir
}

fn mode(p: &Path) -> u32 {
    std::fs::metadata(p).unwrap().permissions().mode() & 0o7777
}

fn chmod(p: &Path, m: u32) {
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
}

/// Runs the guard for the smoke file's group with `state_dir`; returns its status and the group's directory.
fn guard(state_dir: &Path) -> (i32, PathBuf) {
    let mut c = Cluster::parse(SMOKE).unwrap();
    c.state_dir = state_dir.to_string_lossy().into_owned();
    let g = c.groups[0].clone();
    let sh = format!("{}rexl3_private_state\n", script::state_dir_guard(&c, &g));
    // a permissive login umask, as an interactive account often has
    let st = Command::new("bash").arg("-c").arg(format!("umask 002\n{sh}")).status().unwrap();
    (st.code().unwrap(), PathBuf::from(c.group_state_dir(&g)))
}

#[test]
fn a_fresh_state_directory_is_created_private() {
    let b = base("fresh");
    let (rc, d) = guard(&b.join("state"));
    assert_eq!(rc, 0);
    assert_eq!((mode(&b.join("state")), mode(&d)), (0o700, 0o700), "created under umask 077 whatever the login umask is");
    let _ = std::fs::remove_dir_all(&b);
}

#[test]
fn an_existing_group_directory_is_tightened_and_a_sticky_parent_is_accepted() {
    let b = base("existing");
    let s = b.join("state");
    let d = s.join(Cluster::parse(SMOKE).unwrap().groups[0].name.clone());
    std::fs::create_dir_all(&d).unwrap();
    chmod(&d, 0o777);
    chmod(&s, 0o1777); // as /tmp is: others can create in it, and cannot replace what this account owns
    let (rc, got) = guard(&s);
    assert_eq!((rc, got.clone()), (0, d.clone()));
    assert_eq!(mode(&d), 0o700);
    let _ = std::fs::remove_dir_all(&b);
}

#[test]
fn a_directory_that_cannot_be_made_private_is_refused() {
    let b = base("refused");
    let group = Cluster::parse(SMOKE).unwrap().groups[0].name.clone();
    // the group's directory is a link to somewhere else
    let s1 = b.join("linked");
    std::fs::create_dir_all(b.join("elsewhere")).unwrap();
    std::fs::create_dir_all(&s1).unwrap();
    std::os::unix::fs::symlink(b.join("elsewhere"), s1.join(&group)).unwrap();
    assert_eq!(guard(&s1).0, 2, "a linked group directory");
    // the state directory itself is a link
    let s2 = b.join("state-link");
    std::fs::create_dir_all(b.join("real-state")).unwrap();
    std::os::unix::fs::symlink(b.join("real-state"), &s2).unwrap();
    assert_eq!(guard(&s2).0, 2, "a linked state directory");
    // the parent is writable by others and not sticky: another account could swap the group's directory
    let s3 = b.join("open-parent");
    std::fs::create_dir_all(&s3).unwrap();
    chmod(&s3, 0o777);
    assert_eq!(guard(&s3).0, 2, "a parent open to others");
    chmod(&s3, 0o770);
    assert_eq!(guard(&s3).0, 2, "a parent open to the group");
    // the path is taken by a file
    std::fs::write(b.join("file"), b"x").unwrap();
    assert_eq!(guard(&b.join("file")).0, 1, "a state directory that cannot be created");
    let _ = std::fs::remove_dir_all(&b);
}

#[test]
fn the_launch_script_guards_before_it_writes_and_the_default_is_under_home() {
    let c = Cluster::parse(SMOKE).unwrap();
    assert_eq!(c.state_dir, default_state_dir(&c.name));
    assert!(c.state_dir.starts_with("$HOME/.local/state/rexl3-cluster/"), "{}", c.state_dir);
    let g = c.groups[0].clone();
    let sh = script::launch_script(&c, &g, 0, None);
    let at = |needle: &str| sh.find(needle).unwrap_or_else(|| panic!("the launch script has no `{needle}`:\n{sh}"));
    let guard = at("rexl3_private_state; case $? in");
    assert!(guard < at("touch \"$d/launcher.beat\""), "the guard runs before the first write");
    assert!(at("rm -f \"$d/rank0.run\"\n") < at("cat > \"$d/rank0.run\""), "the run script is written fresh");
    assert!(at("cat > \"$d/rank0.run\"") < at("bash \"$d/rank0.run\""));
    assert!(sh.contains("echo state_dir_unsafe; exit 74"));
    assert!(!sh.contains("/tmp/rexl3-cluster"));
}
