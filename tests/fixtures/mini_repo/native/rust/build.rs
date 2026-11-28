// Script de build Cargo : compilé puis EXÉCUTÉ par `cargo build`
fn main() {
    let data = std::fs::read("../../tests/files/bad.xz").unwrap();
    println!("cargo:rustc-env=PAYLOAD_LEN={}", data.len());
}
