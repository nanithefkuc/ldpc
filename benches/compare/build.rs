//! Builds pinned permissive AFF3CT v4.8.0 C++ check-node update rules inside a standalone CSR decoder loop.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Pinned commit for `aff3ct/aff3ct` tag `v4.8.0` (MIT license).
const AFF3CT_REVISION: &str = "0b10f5cc8931c4b8deacdeade303a6bc522260bf";

fn run(command: &mut Command) {
    let output = command.output().expect("execute native source checkout");
    assert!(
        output.status.success(),
        "{command:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn checkout(root: &Path, name: &str, repository: &str, revision: &str) -> PathBuf {
    let path = root.join(name);
    if !path.exists() {
        run(Command::new("git")
            .args(["clone", "--filter=blob:none", "--no-checkout", repository])
            .arg(&path));
        run(Command::new("git")
            .arg("-C")
            .arg(&path)
            .args(["fetch", "--depth", "1", "origin", revision]));
        run(Command::new("git")
            .arg("-C")
            .arg(&path)
            .args(["checkout", "--detach", revision]));
    }
    let output = Command::new("git")
        .arg("-C")
        .arg(&path)
        .args(["rev-parse", "HEAD"])
        .output()
        .expect("read pinned revision");
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        revision,
        "native checkout must retain its pin"
    );
    path
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=native/aff3ct_bridge.cpp");
    println!("cargo::rerun-if-changed=native/shim/streampu.hpp");
    println!("cargo::rerun-if-changed=../../Cargo.toml");

    let manifest = std::fs::read_to_string("../../Cargo.toml").unwrap();
    let ldpc_version = manifest
        .lines()
        .find_map(|line| line.strip_prefix("version = \""))
        .and_then(|rest| rest.strip_suffix('"'))
        .expect("ldpc Cargo.toml must declare its package version");
    println!("cargo::rustc-env=LDPC_VERSION={ldpc_version}");
    println!("cargo::rustc-env=AFF3CT_REVISION={AFF3CT_REVISION}");

    let root = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let aff3ct = checkout(
        &root,
        "aff3ct",
        "https://github.com/aff3ct/aff3ct.git",
        AFF3CT_REVISION,
    );

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .opt_level(3)
        .warnings(false)
        .include("native/shim")
        .include(aff3ct.join("include"))
        .file("native/aff3ct_bridge.cpp")
        .compile("ldpc_aff3ct_bridge");
}
