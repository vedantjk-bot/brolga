//! What the system a binary is built for asks of the compiler: what goes into the object file
//! beyond the program, and how that file is linked. Each system has one [`Platform`].

mod linux;
mod macos;

use std::{
    collections::BTreeMap,
    ffi::OsString,
    io,
    path::{Path, PathBuf},
};

use cranelift_module::DataDescription;
use cranelift_object::object::{self, BinaryFormat};

pub(crate) use macos::MacOs;

use crate::{CompilerError, Symbols};

/// Every system whose binaries brolgac can read.
const ALL: [&dyn Platform; 2] = [&linux::Linux, &MacOs];

/// The system the compiler runs on, which is the one it builds for.
pub(crate) fn host() -> &'static dyn Platform {
    #[cfg(target_os = "linux")]
    return &linux::Linux;
    #[cfg(target_os = "macos")]
    return &MacOs;
}

/// The system whose binaries have the format `format`.
pub(crate) fn of_binary(format: BinaryFormat) -> Option<&'static dyn Platform> {
    ALL.into_iter().find(|p| p.binary_format() == format)
}

/// One link of a program's object file and the runtime into an executable.
pub(crate) struct Link<'a> {
    pub object: &'a Path,
    pub runtime: &'a Path,
    pub output: &'a Path,
    pub symbols: Symbols,
    /// Set when the linker is to say which functions it dropped. It is where a linker that
    /// writes a file for this writes it.
    pub listing: Option<&'a Path>,
    /// Whether the executable runs under AddressSanitizer.
    pub address_sanitizer: bool,
}

pub(crate) trait Platform: Sync {
    fn binary_format(&self) -> BinaryFormat;

    /// Whether `java.io.File` gives names in Unicode Normalization Form C there.
    fn composes_file_names(&self) -> bool;

    /// The name of the section of a binary that holds its settings record.
    fn settings_section(&self) -> &'static str;

    /// Puts `record` in that section, where the link keeps it although nothing refers to it.
    fn place_settings_record(&self, record: &mut DataDescription);

    /// The name of the section of a binary that holds its code.
    fn code_section(&self) -> &'static str;

    /// Adds to the finished object file what the system's linker reads there.
    fn finish_object(&self, object: &mut object::write::Object<'static>);

    /// The arguments `cc` gets for `link`, in order.
    fn link_arguments(&self, link: &Link<'_>) -> Vec<OsString>;

    /// The object file to hand to a link that says what it drops. It is `object` itself, or a
    /// copy written to `copy` that links to the same bytes.
    fn listable_object(&self, object: &Path, copy: &Path) -> io::Result<PathBuf>;

    /// The symbols of the functions the link dropped. `functions` is keyed by the symbol of each
    /// function of the program, `printed` is what the linker wrote to standard error, and
    /// `listing` is the path [`Link::listing`] gave.
    fn dropped_functions(
        &self,
        functions: &BTreeMap<String, u64>,
        printed: &str,
        listing: &Path,
    ) -> Result<Vec<String>, CompilerError>;

    /// What to install when `cc` cannot be started.
    fn missing_linker(&self) -> &'static str;

    /// The output of a failed link, led by what to install when something is missing.
    fn explain_link_failure(&self, printed: &str) -> String;
}
