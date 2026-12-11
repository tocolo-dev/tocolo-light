// Compile as a diagnostic bin inside the pinned cargo-anneal source tree.
// Invoke its real Cargo manifest admission policy before installing the Lean bundle.
#[allow(dead_code)]
#[path = "../cargo_config.rs"]
mod cargo_config;

fn main() {
    let manifest = std::env::args_os().nth(1).expect("expected Cargo.toml");
    if let Err(message) = cargo_config::check_cargo_manifest_file(std::path::Path::new(&manifest)) {
        eprintln!("{message}");
        std::process::exit(1);
    }
    println!("Manifest admitted. Capture and proof still required.");
}
