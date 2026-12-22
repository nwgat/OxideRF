use std::{env, path::PathBuf};

fn main() {
    // An optional picture for the About dialog: assets/about.png or .jpg.
    println!("cargo:rustc-check-cfg=cfg(about_image)");
    println!("cargo:rerun-if-changed=assets");
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    if let Some(image) = ["about.png", "about.jpg"]
        .iter()
        .map(|name| root.join("assets").join(name))
        .find(|path| path.is_file())
    {
        println!("cargo:rustc-cfg=about_image");
        println!("cargo:rustc-env=OXIDE_ABOUT_IMAGE={}", image.display());
    }
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if os == "linux" && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu") {
        println!("cargo:rustc-link-arg=-Wl,--wrap=atan2f");
        println!("cargo:rustc-link-arg=-Wl,--wrap=acosf");
    }
    if os == "windows" {
        // The .exe icon shown by Explorer; the window icon is set at runtime.
        #[cfg(windows)]
        {
            let mut resource = winresource::WindowsResource::new();
            resource.set_icon("assets/icon.ico");
            if let Err(err) = resource.compile_for("oxide-rf") {
                println!("cargo:warning=Windows icon resource not embedded: {err}");
            }
        }
        // GPU drivers install OpenCL.dll but not the OpenCL.lib import library
        // needed to link. Look in OPENCL_LIB_DIR, then in a vcpkg installation
        // (`vcpkg install opencl:x64-windows`).
        println!("cargo:rerun-if-env-changed=OPENCL_LIB_DIR");
        println!("cargo:rerun-if-env-changed=VCPKG_ROOT");
        println!("cargo:rerun-if-env-changed=VCPKG_INSTALLATION_ROOT");
        let triplet = if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64") {
            "arm64-windows"
        } else {
            "x64-windows"
        };
        let candidates = env::var_os("OPENCL_LIB_DIR")
            .map(PathBuf::from)
            .into_iter()
            .chain(
                ["VCPKG_ROOT", "VCPKG_INSTALLATION_ROOT"]
                    .into_iter()
                    .filter_map(env::var_os)
                    .map(|root| {
                        PathBuf::from(root)
                            .join("installed")
                            .join(triplet)
                            .join("lib")
                    }),
            );
        match candidates.into_iter().find(|dir| dir.join("OpenCL.lib").is_file()) {
            Some(dir) => println!("cargo:rustc-link-search=native={}", dir.display()),
            None => println!(
                "cargo:warning=OpenCL.lib not found; set OPENCL_LIB_DIR or run `vcpkg install opencl:{triplet}`"
            ),
        }
    }
    if env::var_os("CARGO_FEATURE_VULKAN").is_some() {
        compile_vulkan_shaders(&root);
    }
}

fn compile_vulkan_shaders(root: &std::path::Path) {
    use std::process::Command;
    let shader_dir = root.join("shaders");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("spv");
    std::fs::create_dir_all(&out_dir).expect("Failed to create OUT_DIR/spv");
    println!("cargo:rerun-if-changed={}", shader_dir.display());

    // Prefer glslc (shaderc), fall back to glslangValidator (glslang-tools).
    let use_glslc = Command::new("glslc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    let use_glslang = !use_glslc
        && Command::new("glslangValidator")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
    if !use_glslc && !use_glslang {
        panic!(
            "Building with --features vulkan requires `glslc` (shaderc) or `glslangValidator` (glslang-tools) on PATH"
        );
    }

    // (source_file, output_stem, extra_defines)
    let shaders: &[(&str, &str, &[&str])] = &[
        ("fft_local_begin.comp", "fft_local_begin", &[]),
        ("fft_local_end.comp", "fft_local_end", &[]),
        ("decode_block_means.comp", "block_means_f32", &["FMT_F32"]),
        ("decode_block_means.comp", "block_means_u8", &["FMT_U8"]),
        ("decode_block_means.comp", "block_means_u16", &["FMT_U16"]),
        ("decode_pack_rf.comp", "pack_rf_f32", &["FMT_F32"]),
        ("decode_pack_rf.comp", "pack_rf_u8", &["FMT_U8"]),
        ("decode_pack_rf.comp", "pack_rf_u16", &["FMT_U16"]),
        ("decode_rf_bands.comp", "rf_bands", &[]),
        ("decode_fm_phase.comp", "fm_phase", &[]),
        ("decode_video_bands.comp", "video_bands", &[]),
        ("decode_store_signal.comp", "store_signal", &[]),
        ("decode_sync_histogram.comp", "sync_histogram", &[]),
        ("decode_choose_sync_slice.comp", "choose_sync_slice", &[]),
        ("decode_find_pulses.comp", "find_pulses", &[]),
        ("decode_refine_lines.comp", "refine_lines", &[]),
        ("decode_refine_threshold.comp", "refine_threshold", &[]),
        ("decode_refine_lines_at.comp", "refine_lines_at", &[]),
        ("decode_smooth_forward.comp", "smooth_forward", &[]),
        ("decode_smooth_backward.comp", "smooth_backward", &[]),
        ("decode_dropout_median.comp", "dropout_median", &[]),
        ("decode_dropout_chunks.comp", "dropout_chunks", &[]),
        ("decode_dropout_entries.comp", "dropout_entries", &[]),
        ("decode_dropout_events.comp", "dropout_events", &[]),
        ("decode_repair_dropouts.comp", "repair_dropouts", &[]),
        ("decode_burst_rows.comp", "burst_rows", &[]),
        ("decode_pal_chroma_state.comp", "pal_chroma_state", &[]),
        ("decode_burst_gain_stats.comp", "burst_gain_stats", &[]),
        ("decode_smooth_burst_gain.comp", "smooth_burst_gain", &[]),
        ("decode_tbc_field.comp", "tbc_field", &[]),
        ("decode_vbi_luma.comp", "vbi_luma", &[]),
        ("decode_preview_luma.comp", "preview_luma", &[]),
        ("export_burst.comp", "export_burst", &[]),
        ("export_pal.comp", "export_pal", &[]),
        ("export_pal_full.comp", "export_pal_full", &[]),
        ("export_preview_colour_nv12.comp", "preview_colour_nv12", &[]),
        ("export_preview_full_nv12.comp", "preview_full_nv12", &[]),
    ];

    for (src_name, out_stem, defines) in shaders {
        let src = shader_dir.join(src_name);
        let dst = out_dir.join(format!("{out_stem}.spv"));
        let mut cmd = if use_glslc {
            let mut c = Command::new("glslc");
            c.arg("--target-env=vulkan1.2")
                .arg("-O")
                .arg("-fshader-stage=comp")
                .arg(&src)
                .arg("-o")
                .arg(&dst);
            for def in *defines {
                c.arg(format!("-D{def}"));
            }
            c
        } else {
            let mut c = Command::new("glslangValidator");
            c.arg("-V")
                .arg("--target-env")
                .arg("vulkan1.2")
                .arg("-S")
                .arg("comp")
                .arg(&src)
                .arg("-o")
                .arg(&dst);
            for def in *defines {
                c.arg(format!("-D{def}"));
            }
            c
        };
        let status = cmd
            .status()
            .unwrap_or_else(|e| panic!("Failed to run shader compiler for {src_name}: {e}"));
        if !status.success() {
            panic!("Shader compilation failed for {src_name} -> {out_stem}.spv");
        }
    }
}
