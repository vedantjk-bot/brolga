//! Linux: ELF objects, linked by the GNU toolchain or one that takes its options.

use std::{
    collections::BTreeMap,
    ffi::OsString,
    io,
    path::{Path, PathBuf},
};

use cranelift_module::DataDescription;
use cranelift_object::object::{self, BinaryFormat};

use super::{Link, Platform};
use crate::{CompilerError, Symbols, project};

pub(super) struct Linux;

/// Holds the settings record.
const SETTINGS_SECTION: &str = ".brolga.settings";

impl Platform for Linux {
    fn composes_file_names(&self) -> bool {
        false
    }

    fn binary_format(&self) -> BinaryFormat {
        BinaryFormat::Elf
    }

    fn settings_section(&self) -> &'static str {
        SETTINGS_SECTION
    }

    /// The link keeps the record by naming its symbol as undefined, since GNU ld drops a
    /// section under `--gc-sections` even when the object marks it as retained.
    fn place_settings_record(&self, record: &mut DataDescription) {
        record.set_custom_section(SETTINGS_SECTION);
    }

    fn code_section(&self) -> &'static str {
        ".text"
    }

    fn finish_object(&self, _object: &mut object::write::Object<'static>) {}

    /// `--gc-sections` drops runtime and program code that nothing reachable references. Naming
    /// the settings record as undefined keeps it; a binary without one links the same. Stripping
    /// drops the static symbol table and debug sections, and keeps the record's section.
    fn link_arguments(&self, link: &Link<'_>) -> Vec<OsString> {
        let mut arguments: Vec<OsString> = vec![
            link.object.into(),
            link.runtime.into(),
            "-o".into(),
            link.output.into(),
            "-Wl,--gc-sections".into(),
            format!("-Wl,--undefined={}", project::RECORD_SYMBOL).into(),
        ];
        match link.symbols {
            Symbols::Stripped => arguments.push("-Wl,--strip-all".into()),
            Symbols::Kept => {}
        }
        // Listing what is dropped changes only what the linker prints, not what it writes.
        if link.listing.is_some() {
            arguments.push("-Wl,--print-gc-sections".into());
        }
        if link.address_sanitizer {
            arguments.push("-fsanitize=address".into());
        }
        arguments.extend(["-lm", "-ldl", "-lpthread"].map(OsString::from));
        arguments
    }

    /// Every function's section is `.text.subsection`, so the linker's list of what it drops
    /// names none. A copy whose sections are named for their functions links to the same bytes.
    fn listable_object(&self, object: &Path, copy: &Path) -> io::Result<PathBuf> {
        std::fs::write(copy, name_function_sections(std::fs::read(object)?))?;
        Ok(copy.to_owned())
    }

    fn dropped_functions(
        &self,
        _functions: &BTreeMap<String, u64>,
        printed: &str,
        _listing: &Path,
    ) -> Result<Vec<String>, CompilerError> {
        Ok(dropped_sections(printed))
    }

    fn missing_linker(&self) -> &'static str {
        "on Debian or Ubuntu, install the packages gcc and libc6-dev"
    }

    fn explain_link_failure(&self, printed: &str) -> String {
        explain_missing_c_library(printed)
    }
}

/// The ELF object `bytes` with each section that holds a function named `.text.<symbol>`. The
/// new names go in a section name table appended to the file, which the section headers then
/// point at; nothing else moves. An input section's name is not in the executable, and the
/// link places `.text.*` sections by input order whatever their names, so the executable is the
/// same.
fn name_function_sections(mut bytes: Vec<u8>) -> Vec<u8> {
    use object::{Object, ObjectSection, ObjectSymbol, SymbolKind, read::elf::ElfFile64};
    let (names, shstrtab) = {
        let elf = ElfFile64::<object::Endianness>::parse(bytes.as_slice())
            .expect("codegen writes a 64-bit ELF object");
        assert!(elf.is_little_endian(), "the targets are little-endian");
        let mut names: std::collections::BTreeMap<usize, String> =
            std::collections::BTreeMap::new();
        for symbol in elf.symbols() {
            if symbol.kind() == SymbolKind::Text
                && let Some(index) = symbol.section_index()
                && let Ok(name) = symbol.name()
                && elf
                    .section_by_index(index)
                    .is_ok_and(|s| s.name() == Ok(".text.subsection"))
            {
                names.entry(index.0).or_insert_with(|| name.to_owned());
            }
        }
        let shstrndx = usize::from(u16::from_le_bytes([bytes[0x3e], bytes[0x3f]]));
        let shstrtab = elf
            .section_by_index(object::SectionIndex(shstrndx))
            .expect("an object has a section name table")
            .data()
            .expect("the section name table is in the file")
            .to_vec();
        (names, (shstrndx, shstrtab))
    };
    let (shstrndx, mut table) = shstrtab;
    let header = |bytes: &[u8], index: usize| {
        let shoff = u64::from_le_bytes(bytes[0x28..0x30].try_into().expect("8 bytes"));
        let entsize = usize::from(u16::from_le_bytes([bytes[0x3a], bytes[0x3b]]));
        usize::try_from(shoff).expect("an offset in the file") + index * entsize
    };
    for (index, name) in names {
        let offset = u32::try_from(table.len()).expect("a name table under 4 GiB");
        table.extend_from_slice(b".text.");
        table.extend_from_slice(name.as_bytes());
        table.push(0);
        let at = header(&bytes, index);
        bytes[at..at + 4].copy_from_slice(&offset.to_le_bytes());
    }
    let table_offset = bytes.len() as u64;
    let at = header(&bytes, shstrndx);
    bytes[at + 0x18..at + 0x20].copy_from_slice(&table_offset.to_le_bytes());
    bytes[at + 0x20..at + 0x28].copy_from_slice(&(table.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&table);
    bytes
}

/// The functions named in the linker's `--print-gc-sections` lines, from each removed
/// `.text.<symbol>` section. GNU ld writes `removing unused section '.text.f' in file 'o.o'`,
/// gold `removing unused section from '.text.f' in file 'o.o'`, and lld
/// `removing unused section o.o:(.text.f)`.
fn dropped_sections(stderr: &str) -> Vec<String> {
    stderr
        .lines()
        .filter(|line| line.contains("removing unused section"))
        .filter_map(|line| {
            let start = line.find(".text.")? + ".text.".len();
            let rest = &line[start..];
            let end = rest.find(['\'', ')']).unwrap_or(rest.len());
            Some(rest[..end].to_owned())
        })
        .collect()
}

/// The linker's output, led by what to install when it lacks the C library's startup files.
fn explain_missing_c_library(stderr: &str) -> String {
    let no_c_library = ["Scrt1.o", "crt1.o", "crti.o"]
        .iter()
        .any(|file| stderr.contains(&format!("cannot find {file}")));
    if no_c_library {
        format!(
            "the C library's development files are missing; on Debian or Ubuntu, install the \
             package libc6-dev\n{stderr}"
        )
    } else {
        stderr.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each linker's `--print-gc-sections` line names the function of the section it drops.
    #[test]
    fn dropped_functions_are_read_from_each_linkers_lines() {
        let printed = "/usr/bin/ld: removing unused section '.text.jm_a' in file '/t/p.o'\n\
                       /usr/bin/ld.gold: removing unused section from '.text.jm_b' in file 'p.o'\n\
                       ld.lld: removing unused section /t/p.o:(.text.jm_c)\n\
                       /usr/bin/ld: removing unused section '.data.x' in file '/t/p.o'\n\
                       some other line .text.jm_d\n";
        assert_eq!(dropped_sections(printed), ["jm_a", "jm_b", "jm_c"]);
    }

    /// What GNU ld prints with gcc installed and the C library's headers not.
    #[test]
    fn a_link_without_the_c_library_says_what_to_install() {
        let ld = "/usr/bin/ld.bfd: cannot find Scrt1.o: No such file or directory\n";
        let explained = explain_missing_c_library(ld);
        assert!(explained.starts_with("the C library's development files are missing"));
        assert!(explained.ends_with(ld));
        let other = "undefined reference to `jrt_missing'\n";
        assert_eq!(explain_missing_c_library(other), other);
    }

    fn arguments(symbols: Symbols, listing: bool, address_sanitizer: bool) -> Vec<OsString> {
        Linux.link_arguments(&Link {
            object: Path::new("/proc/7/fd/3"),
            runtime: Path::new("/lib/libbrolga_rt.a"),
            output: Path::new("/tmp/brolgac-link-x/executable"),
            symbols,
            listing: listing.then_some(Path::new("/tmp/brolgac-link-x/listing")),
            address_sanitizer,
        })
    }

    #[test]
    fn a_stripped_build_has_these_arguments_in_this_order() {
        assert_eq!(
            arguments(Symbols::Stripped, false, false),
            [
                "/proc/7/fd/3",
                "/lib/libbrolga_rt.a",
                "-o",
                "/tmp/brolgac-link-x/executable",
                "-Wl,--gc-sections",
                "-Wl,--undefined=brolga_project_settings",
                "-Wl,--strip-all",
                "-lm",
                "-ldl",
                "-lpthread",
            ]
        );
    }

    #[test]
    fn kept_symbols_a_listing_and_the_sanitizer_change_only_their_arguments() {
        assert_eq!(
            arguments(Symbols::Kept, true, true),
            [
                "/proc/7/fd/3",
                "/lib/libbrolga_rt.a",
                "-o",
                "/tmp/brolgac-link-x/executable",
                "-Wl,--gc-sections",
                "-Wl,--undefined=brolga_project_settings",
                "-Wl,--print-gc-sections",
                "-fsanitize=address",
                "-lm",
                "-ldl",
                "-lpthread",
            ]
        );
    }
}
