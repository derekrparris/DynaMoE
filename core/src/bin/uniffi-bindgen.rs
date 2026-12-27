fn main() {
    let args: Vec<String> = std::env::args().collect();
    uniffi::uniffi_bindgen_main();
    annotate_swift_declarations(&args);
}

/// The app builds with `SWIFT_DEFAULT_ACTOR_ISOLATION = MainActor`, so every
/// unannotated declaration in the generated bindings is implicitly
/// main-actor isolated. The FFI layer is plain Rust calls over handles and is
/// `@unchecked Sendable`; annotating the generated declarations `nonisolated`
/// lets tokenization and other FFI work run off the main actor instead of
/// warning at every nonisolated caller. Bindgen owns the file and regenerates
/// it on every build, so the annotation has to happen here rather than in the
/// checked-in copy.
fn annotate_swift_declarations(args: &[String]) {
    let is_swift = args.iter().any(|a| a == "swift" || a == "all");
    if !is_swift {
        return;
    }
    let Some(out_dir) = args
        .iter()
        .position(|a| a == "--out-dir")
        .and_then(|index| args.get(index + 1))
    else {
        return;
    };
    let Ok(entries) = std::fs::read_dir(out_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("swift") {
            continue;
        }
        let Ok(source) = std::fs::read_to_string(&path) else {
            continue;
        };
        let mut output = String::with_capacity(source.len() + 4096);
        for line in source.lines() {
            let indented = line
                .chars()
                .next()
                .map(|c| c.is_whitespace())
                .unwrap_or(true);
            // A line is a declaration only when one of the declaration
            // keywords follows its modifiers: generated output puts
            // `public` (and the like) on a line of its own before the
            // declaration, and annotating both that line and the next one
            // produced `nonisolated public nonisolated enum`.
            let declaration = line
                .split_whitespace()
                .any(|token| {
                    matches!(
                        token,
                        "extension"
                            | "struct"
                            | "enum"
                            | "protocol"
                            | "class"
                            | "func"
                            | "typealias"
                            | "let"
                            | "var"
                    )
                });
            let starts_declaration = !indented
                && !line.starts_with("//")
                && !line.starts_with('#')
                && !line.starts_with('}')
                && !line.starts_with('@')
                && !line.starts_with("nonisolated ")
                && declaration;
            if starts_declaration {
                output.push_str("nonisolated ");
            }
            output.push_str(line);
            output.push('\n');
        }
        if let Err(error) = std::fs::write(&path, output) {
            eprintln!(
                "uniffi-bindgen: could not annotate {}: {error}",
                path.display()
            );
        }
    }
}
