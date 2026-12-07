fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Cargo runs this single-threaded build script before code generation.
    unsafe {
        std::env::set_var("PROTOC", protoc_bin_vendored::protoc_bin_path()?);
    }
    tonic_build::compile_protos("../proto/sentinel.proto")?;
    tonic_build::compile_protos("../proto/cortex_shadow.proto")?;
    println!("cargo:rerun-if-changed=../proto/cortex_shadow.proto");
    println!("cargo:rerun-if-changed=../proto/sentinel.proto");
    Ok(())
}
