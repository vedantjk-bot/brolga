"""Shared helpers for the corpus tools: manifest loading and cache layout."""

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import tomllib

REPO = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = REPO / "tests" / "corpus" / "manifest.toml"
SCHEMA_VERSION = 2
MAVEN_CENTRAL = "https://repo1.maven.org/maven2"
MAVEN_CENTRAL_COPY = "https://maven-central.storage-download.googleapis.com/maven2"
# The first two are for the JVM javac runs on: C1 alone halves javac's CPU and writes the same
# class files, and a JVM that does not know the flag ignores it instead of refusing to start.
JAVAC_FLAGS = ["-J-XX:+IgnoreUnrecognizedVMOptions", "-J-XX:TieredStopAtLevel=1",
               "-proc:none", "-nowarn", "-Xlint:none", "-encoding", "UTF-8", "-implicit:none"]

# brolgac's exit status when it stops at a construct it does not support.
EXIT_UNSUPPORTED = 3


def load_manifest():
    with open(MANIFEST, "rb") as f:
        manifest = tomllib.load(f)
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise SystemExit(f"manifest schema {manifest['schema_version']} is not {SCHEMA_VERSION}")
    names = [s["name"] for s in manifest["source"]]
    if len(set(names)) != len(names):
        raise SystemExit("manifest source names must be unique")
    check_candidates(manifest)
    for source in manifest["source"]:
        check_runs(source)
    return manifest


def check_candidates(manifest):
    candidates = manifest["candidate_names"]
    checked = {s["name"] for s in manifest["source"] if s["tier"] == "apps"}
    excluded = {s["name"] for s in manifest["excluded"]}
    if len(candidates) != 86 or len(set(candidates)) != 86 or len(excluded) != len(manifest["excluded"]):
        raise SystemExit("manifest candidate names and exclusions must be unique and total 86")
    if checked & excluded or checked | excluded != set(candidates):
        raise SystemExit("manifest checked and excluded apps must be disjoint and cover candidate_names")
    for entry in manifest["excluded"]:
        if not all(entry.get(key) for key in ("repository", "commit", "reason")):
            raise SystemExit(f"{entry['name']}: excluded app needs repository, commit and reason")


RUN_KEYS = {"name", "main", "args", "exit_code", "sources", "assertions", "modes", "stress_args"}
# Build modes a run can ask for beyond the default optimized binary (scripts/corpus_run.py).
RUN_MODES = ("unopt", "jit", "gc-stress")


def check_runs(source):
    """Rejects malformed run entries, so a typo cannot silently drop a program from execution."""
    seen = set()
    for unit in source["unit"]:
        entries = unit.get("runs", []) + unit.get("not_run", [])
        for run_entry in unit.get("runs", []):
            unknown = set(run_entry) - RUN_KEYS
            if unknown or "main" not in run_entry:
                raise SystemExit(f"{source['name']}/{unit['name']}: bad run entry {run_entry}")
            for key in ("args", "stress_args"):
                if not all(isinstance(a, str) for a in run_entry.get(key, [])):
                    raise SystemExit(f"{source['name']}: run {run_entry['name']} {key} must be strings")
            modes = run_entry.get("modes", [])
            if not set(modes) <= set(RUN_MODES) or len(set(modes)) != len(modes):
                raise SystemExit(f"{source['name']}: run {run_entry['name']} modes must be distinct, from {RUN_MODES}")
            if "stress_args" in run_entry and "gc-stress" not in modes:
                raise SystemExit(f"{source['name']}: run {run_entry['name']} has stress_args without gc-stress")
        for skipped in unit.get("not_run", []):
            if set(skipped) != {"name", "reason"}:
                raise SystemExit(f"{source['name']}/{unit['name']}: bad not_run entry {skipped}")
        for entry in entries:
            if entry["name"] in seen:
                raise SystemExit(f"{source['name']}: run name {entry['name']} is used twice")
            seen.add(entry["name"])


def select_sources(manifest, only):
    sources = manifest["source"]
    if not only:
        return sources
    known = {s["name"] for s in sources}
    unknown = sorted(set(only) - known)
    if unknown:
        raise SystemExit(f"unknown source(s): {', '.join(unknown)}")
    return [s for s in sources if s["name"] in only]


def default_cache():
    env = os.environ.get("JCL_CORPUS_CACHE")
    return pathlib.Path(env) if env else REPO / "target" / "corpus-cache"


def source_dir(cache, source):
    return cache / "sources" / source["name"]


def jar_path(cache, jar):
    group, artifact, version = jar["coordinates"].split(":")
    return cache / "jars" / f"{artifact}-{version}.jar"


def binary_path(cache, source):
    return cache / "binaries" / f"{source['name']}.jar"


def verify_inputs(cache, sources, jars):
    """Check every selected input before a compiler or javac job starts, without fetching."""
    needed = set()
    for source in sources:
        repo = source_dir(cache, source)
        if not repo.is_dir():
            raise SystemExit(f"{source['name']}: missing checkout {repo}; run scripts/guards/corpus_fetch.py")
        probe = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                               capture_output=True, text=True)
        if probe.returncode or probe.stdout.strip() != source["commit"]:
            raise SystemExit(f"{source['name']}: checkout HEAD does not match {source['commit']}")
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain",
                                "--untracked-files=all", "--ignored"], capture_output=True, text=True)
        if dirty.returncode or dirty.stdout:
            raise SystemExit(f"{source['name']}: checkout is not clean: {repo}")
        if "binary_sha256" in source:
            verify_digest(binary_path(cache, source), source["binary_sha256"], source["name"])
        for unit in source["unit"]:
            needed.update(unit.get("jars", []))
    for name in sorted(needed):
        jar = jars[name]
        verify_digest(jar_path(cache, jar), jar["sha256"], name)


def verify_digest(path, expected, name):
    if not path.is_file():
        raise SystemExit(f"{name}: missing input {path}; run scripts/guards/corpus_fetch.py")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"{name}: sha256 {actual} does not match {expected}: {path}")


def jar_urls(jar):
    """Where `jar` is: at Maven Central, then in Google's copy of it."""
    group, artifact, version = jar["coordinates"].split(":")
    path = f"{group.replace('.', '/')}/{artifact}/{version}/{artifact}-{version}.jar"
    return f"{MAVEN_CENTRAL}/{path}", f"{MAVEN_CENTRAL_COPY}/{path}"


def jars_by_name(manifest):
    return {j["name"]: j for j in manifest.get("jar", [])}


# Keeps a JVM off /tmp/hsperfdata_<user>, where a JVM starting at the same moment can lock another's
# new file, which then warns on stdout. Every `java` start takes the first form, and a JDK tool whose
# stdout is read takes the second.
NO_PERF_DATA = "-XX:-UsePerfData"
TOOL_NO_PERF_DATA = "-J" + NO_PERF_DATA


def run(cmd, log_path, cwd=None, timeout=None):
    with open(log_path, "w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=cwd, timeout=timeout)
    return proc.returncode


def _jdk_identity():
    """The JDK javac runs on: its home as javac's JVM reports it, its release file, and its module
    image's size and time."""
    if not hasattr(_jdk_identity, "value"):
        proc = subprocess.run(["javac", TOOL_NO_PERF_DATA, "-J-XshowSettings:properties", "-version"],
                              capture_output=True, text=True)
        text = proc.stderr + proc.stdout
        home = next(line.split("=", 1)[1].strip() for line in text.splitlines()
                    if line.strip().startswith("java.home ="))
        modules = pathlib.Path(home, "lib", "modules").stat()
        _jdk_identity.value = (text + pathlib.Path(home, "release").read_text()
                               + f"{modules.st_size} {modules.st_mtime_ns}")
    return _jdk_identity.value


def _tree_hash(path):
    """A digest of a file's bytes, or of every file under a folder with its relative name."""
    digest = hashlib.sha256()
    if path.is_dir():
        for f in sorted(p for p in path.rglob("*") if p.is_file()):
            data = f.read_bytes()
            digest.update(str(f.relative_to(path)).encode() + b"\0" + len(data).to_bytes(8, "little"))
            digest.update(data)
    else:
        digest.update(path.read_bytes())
    return digest.digest()


def _javac_key(cmd):
    """Everything a javac run reads. A path counts by its contents (a file also by its base name,
    which javac records), not by where it lives, so runs in fresh work folders share a key."""
    digest = hashlib.sha256()

    def field(label, data):
        digest.update(label.encode() + len(data).to_bytes(8, "little") + data)

    def path_field(text):
        path = pathlib.Path(text)
        if path.is_dir():
            field("dir", _tree_hash(path))
        elif path.is_file():
            field("file", path.name.encode())
            field("bytes", _tree_hash(path))
        else:
            field("text", text.encode())

    field("jdk", _jdk_identity().encode())
    for name in ["JDK_JAVAC_OPTIONS", "JAVA_TOOL_OPTIONS", "LANG", "LC_ALL", "LC_CTYPE"]:
        field(name, os.environ.get(name, "<unset>").encode())
    for arg in cmd:
        if arg.startswith("@"):
            field("argfile", b"")
            for line in pathlib.Path(arg[1:]).read_text().splitlines():
                path_field(line.strip().strip('"'))
        elif any(pathlib.Path(part).exists() for part in arg.split(os.pathsep)):
            field("paths", b"")
            for part in arg.split(os.pathsep):
                path_field(part)
        else:
            field("arg", arg.encode())
    return digest.hexdigest()


JAVAC_CACHE = REPO / "target" / "corpus-javac-cache"


def cached_javac(cmd, out_dir, log_path):
    """Runs the javac command `cmd`, which writes into the empty folder `out_dir`, or replays the
    same successful run from the cache. Failed runs are not stored, a clean tree has no cache, and
    BROLGAC_TEST_JAVAC_CACHE=off runs javac every time."""
    if os.environ.get("BROLGAC_TEST_JAVAC_CACHE") == "off":
        return run(cmd, log_path)
    entry = JAVAC_CACHE / _javac_key(cmd)
    if (entry / "complete").is_file():
        shutil.copytree(entry / "files", out_dir, dirs_exist_ok=True)
        shutil.copyfile(entry / "log", log_path)
        return 0
    status = run(cmd, log_path)
    if status == 0:
        JAVAC_CACHE.mkdir(parents=True, exist_ok=True)
        staging = pathlib.Path(tempfile.mkdtemp(prefix=".staging-", dir=JAVAC_CACHE))
        shutil.copytree(out_dir, staging / "files")
        shutil.copyfile(log_path, staging / "log")
        (staging / "complete").touch()
        try:
            staging.rename(entry)
        except OSError:
            # Another run stored the same key first.
            shutil.rmtree(staging)
    return status


def java_files_under(folder):
    return sorted(p for p in folder.rglob("*.java") if p.is_file())


def unit_sources(checkout, unit, staged):
    """Expands the unit's include list into the sorted .java files javac compiles."""
    excluded = {checkout / e for e in unit.get("exclude", [])}
    files = []
    for entry in unit["include"]:
        if isinstance(entry, dict):
            src = checkout / entry["path"]
            dst = staged / entry["as"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            files.append(dst)
        elif entry.endswith("/"):
            found = java_files_under(checkout / entry)
            if not found:
                raise SystemExit(f"{checkout / entry}: no .java files")
            files.extend(f for f in found if f not in excluded)
        else:
            path = checkout / entry
            if not path.is_file():
                raise SystemExit(f"{path}: missing")
            files.append(path)
    if len(set(files)) != len(files):
        raise SystemExit(f"unit {unit['name']}: a file is included twice")
    return sorted(files)


def write_argfile(path, files):
    path.write_text("".join(f'"{f}"\n' for f in files))


OUT_MARK = ".brolgac-script-out"


def replace_out(out):
    """Empties `out` for a fresh run and marks it as this kind of script's. An existing `out` is
    removed only when it is empty or carries the mark, so a folder the caller made is kept."""
    if out.exists():
        if any(out.iterdir()) and not (out / OUT_MARK).is_file():
            raise SystemExit(f"{out} is not empty and was not made by this script; remove it or choose "
                             "another --out")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / OUT_MARK).touch()


def compile_stdlib(brolgac, out):
    """Builds our standard library with the compiler's own definition of it (`--build-stdlib`)."""
    classes = out / "work" / "stdlib-classes"
    log = out / "work" / "stdlib-build.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if run([str(brolgac), "--build-stdlib", str(classes)], log) != 0:
        raise SystemExit(f"the stdlib failed to build, see {log}")
    return classes


def library(brolgac, stdlib, out):
    """The library folder `brolgac` compiles against: `stdlib` when one is given, as a release
    ships it, else one built from this checkout. Exits when the compiler cannot use the folder
    given, before any program runs."""
    if stdlib is None:
        return compile_stdlib(brolgac, out)
    stdlib = stdlib.resolve()
    probe = out / "work" / "stdlib-probe"
    probe.mkdir(parents=True)
    source = probe / "Probe.java"
    source.write_text("public class Probe { public static void main(String[] args) {} }\n")
    subprocess.run(["javac", *JAVAC_FLAGS, "-d", str(probe), str(source)], check=True)
    log = probe / "check.log"
    if run([str(brolgac), "--no-project", "--check", "--main", "Probe", "--stdlib", str(stdlib), str(probe)], log) != 0:
        raise SystemExit(f"{brolgac} cannot use the library in {stdlib}:\n{log.read_text().strip()}")
    return stdlib


def build_release(packages):
    """Builds the named workspace packages in release mode and returns the release folder."""
    cmd = ["nice", "-n", "10", "cargo", "build", "--release", "-q"]
    for package in packages:
        cmd += ["-p", package]
    subprocess.run(cmd, cwd=REPO, check=True)
    target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target"))
    return (target / "release").resolve()


def scrub(text, paths):
    """Replaces machine-specific absolute paths so logs quoted in the summary are stable."""
    for path, label in paths:
        text = text.replace(str(path), label)
    return text


def first_lines(text, count):
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[:count]


def check_report(check):
    """The report of a finished `--check --format=json` process, or None when the check did not
    finish. A check exits 3 when a build would be refused, with the same report as at 0."""
    if check.returncode not in (0, EXIT_UNSUPPORTED):
        return None
    report = json.loads(check.stdout)
    # A check that a finding stopped exits 3 too, and prints a build report.
    if check.returncode == EXIT_UNSUPPORTED and "summary" not in report:
        return None
    return report


def describe_kind(kind):
    t = kind["type"]
    if t == "UnsupportedInstruction":
        return f"unsupported instruction {kind['mnemonic']} (0x{kind['opcode']:02x})"
    if t == "UnsupportedConstant":
        constant = kind["constant_kind"]
        detail = constant["kind"] + (f" tag {constant['tag']}" if "tag" in constant else "")
        return f"unsupported constant pool entry ({detail})"
    if t == "UnsupportedBootstrap":
        return f"unsupported bootstrap {kind['owner']}.{kind['name']}{kind['descriptor']}"
    if t == "UnsupportedObjectMethodsTarget":
        return f"unsupported ObjectMethods.bootstrap target {kind['method_name']}"
    if t == "UnsupportedMethodHandleKind":
        return f"unsupported method handle kind {kind['handle_kind']}"
    if t == "UnadaptableLambdaType":
        return f"lambda cannot adapt {kind['from']} to {kind['to']}"
    if t == "LambdaParameterCount":
        return f"lambda {kind['part']} parameter count is {kind['found']}, expected {kind['expected']}"
    if t == "LambdaNonInterface":
        return f"lambda implements {kind['class']}, which is not an interface"
    if t == "LambdaImplementationMismatch":
        handle = f"{kind['handle_kind']} {kind['owner']}.{kind['name']}{kind['descriptor']}"
        return f"lambda handle {handle}: {kind['mismatch']}"
    if t == "UnresolvedClass":
        return f"class {kind['class']}"
    if t == "UnresolvedMethod":
        text = f"{kind['call_kind']} {kind['owner']}.{kind['name']}{kind['descriptor']}"
        return text + missing_suffix(kind)
    if t == "NativeMethod":
        return f"native method {kind['owner']}.{kind['name']}{kind['descriptor']}"
    if t == "UnresolvedField":
        scope = "static" if kind["is_static"] else "instance"
        return f"{scope} field {kind['owner']}.{kind['name']}:{kind['descriptor']}" + missing_suffix(kind)
    if t == "UnsupportedExceptionConstructor":
        return f"exception constructor {kind['owner']}.<init>{kind['descriptor']}"
    if t == "StringConstructionThroughLocal":
        return "new String is stored in a local before its constructor runs"
    if t == "UnstructuredLocking":
        return f"unstructured locking ({kind['fault']})"
    if t == "ObjectUsedBeforeConstructor":
        return f"a new {kind['class']} is used before its constructor runs"
    if t == "WrongSupertype":
        relation = {"Superclass": "has the interface {} as its superclass", "Superinterface": "lists the class {} as an interface"}
        return f"{kind['class']} {relation[kind['edge']].format(kind['supertype'])}"
    if t == "MissingSupertype":
        relation = {"Superclass": "superclass", "Superinterface": "superinterface"}
        return f"missing class {kind['supertype']}, the {relation[kind['edge']]} of {kind['class']}"
    if t == "UnloadableSuperclass":
        parent = f"has the final class {kind['superclass']} as its superclass" if kind["superclass"] else "names no superclass"
        return f"{kind['class']} {parent}"
    if t == "UnprovenAccess":
        member = f".{kind['name']}" if kind["name"] else ""
        return f"{kind['owner']}{member} is out of the using class's reach"
    if t == "DynamicServiceLoad":
        return f"ServiceLoader.load{kind['descriptor']} with a service that is not a class literal"
    if t == "ListedLoggerFinder":
        return "System.getLogger with a System.LoggerFinder provider on the class path"
    if t == "BootstrapSiteMismatch":
        site = kind["site"]
        details = ", ".join(f"{k} {v}" for k, v in sorted(site.items()) if k != "mismatch")
        return f"bootstrap site mismatch {site['mismatch']}: {details}"
    if t == "MissingBootstrapArguments":
        bootstrap = f"{kind['owner']}.{kind['name']}"
        return f"{bootstrap} has {kind['found']} bootstrap arguments, needs {kind['expected']}"
    if t == "ConcatRecipeMismatch":
        part = {"Argument": "arguments", "Constant": "constants"}[kind["part"]]
        return f"concat recipe takes {kind['tags']} {part}, the call site supplies {kind['supplied']}"
    if t == "MalformedDescriptor":
        return f"malformed descriptor {kind['descriptor']}"
    # A kind without a sentence of its own is named, with its fields.
    fields = ", ".join(f"{name} {value}" for name, value in sorted(kind.items()) if name != "type")
    return f"{t} ({fields})" if fields else t


def missing_suffix(kind):
    missing = kind.get("missing_class")
    if missing is None:
        return ""
    return " (missing class)" if missing == kind["owner"] else f" (missing class {missing})"
