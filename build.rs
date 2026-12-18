fn main() {
    // Linux: find the bundled libnvrtc next to the executable.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
    }
    println!("cargo:rerun-if-changed=kernel");
    println!("cargo:rerun-if-changed=emu");
}
