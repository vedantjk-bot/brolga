//! Status-derived causes and explanations for compiler findings.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::OnceLock,
};

use brolga_frontend::descriptor::{JvmType, parse_field_descriptor, parse_method_descriptor};
use brolga_frontend::{Finding, FindingKind};
use ristretto_classfile::ClassFile;
use serde_json::{Value, to_string_pretty as json_to_string_pretty, to_value as json_to_value};

const FEATURES: &str = include_str!("../../../tests/status/features.toml");
const JDK_PACKAGES: &str = include_str!("../../../tests/status/jdk-packages.txt");
const FEATURE_STATUSES: [&str; 4] = ["supported", "partial", "missing", "not planned"];
const NEW_ISSUE_URL: &str = "https://github.com/brolgac/brolga/issues/new/choose";
const PAGES: &[(&str, &str)] = include!(concat!(env!("OUT_DIR"), "/explain_pages.rs"));
const MULTI_CAUSE_KINDS: &[&str] = &[
    "UnresolvedClass",
    "UnresolvedMethod",
    "UnresolvedField",
    "MissingSupertype",
];

pub fn explain(name: Option<&str>) -> Result<String, String> {
    let Some(name) = name else {
        let mut names: Vec<&str> = PAGES.iter().map(|(name, _)| *name).collect();
        names.extend(MULTI_CAUSE_KINDS);
        names.sort_unstable();
        return Ok(format!("Available explanations:\n{}\n", names.join("\n")));
    };
    if MULTI_CAUSE_KINDS.contains(&name) {
        let mut causes: Vec<&str> = catalog()
            .iter()
            .filter(|entry| kind_can_have_cause(name, &entry.short))
            .map(|entry| entry.short.as_str())
            .collect();
        causes.extend(
            ["MissingFromLibrary", "MissingDependency", "VersionMismatch"]
                .into_iter()
                .filter(|cause| kind_can_have_cause(name, cause)),
        );
        causes.sort_unstable();
        causes.dedup();
        return Ok(format!("{name} has these causes:\n{}\n", causes.join("\n")));
    }
    let page_name = name.split_once(':').map_or(name, |(_, cause)| cause);
    let valid_prefix = name
        .split_once(':')
        .is_none_or(|(kind, cause)| kind_can_have_cause(kind, cause));
    if let Some((_, page)) = PAGES
        .iter()
        .find(|(candidate, _)| *candidate == page_name && valid_prefix)
    {
        if let Some(lists) = feature_lists(page_name) {
            return Ok(format!("{}\n\n{lists}", page.trim_end()));
        }
        if let Some(entry) = catalog().iter().find(|entry| entry.short == page_name) {
            let line = render_feature_line(entry, page_name == "NativeMethod", None, None);
            if let Some((body, url)) = page.trim_end().rsplit_once('\n')
                && url.starts_with("https://github.com/brolgac/brolga/blob/main/docs/decisions/")
            {
                return Ok(format!("{}\n\n{line}\n\n{url}\n", body.trim_end()));
            }
            return Ok(format!("{}\n\n{line}\n", page.trim_end()));
        }
        return Ok(format!("{page}\n"));
    }
    let mut suggestions: Vec<(&str, usize)> = PAGES
        .iter()
        .map(|(candidate, _)| (*candidate, distance(page_name, candidate)))
        .collect();
    suggestions.extend(
        MULTI_CAUSE_KINDS
            .iter()
            .map(|candidate| (*candidate, distance(page_name, candidate))),
    );
    suggestions.sort_by_key(|(candidate, score)| (*score, *candidate));
    let closest = suggestions
        .iter()
        .take(3)
        .map(|(candidate, _)| *candidate)
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "Unknown explanation `{name}`. Closest names: {closest}"
    ))
}

/// The lists of the pages that show the feature table, which follow the page's own text.
fn feature_lists(page: &str) -> Option<String> {
    match page {
        "Differences" => Some(differences(&feature_table())),
        "LeftOut" => Some(left_out(&feature_table())),
        _ => None,
    }
}

fn feature_table() -> toml::Value {
    toml::from_str(FEATURES).expect("embedded feature table parses")
}

fn table_entries<'a>(data: &'a toml::Value, key: &str) -> &'a [toml::Value] {
    data.get(key)
        .and_then(toml::Value::as_array)
        .unwrap_or_else(|| panic!("feature table lacks the {key} array"))
}

/// The rows that have a status: the language features, then the runtime's.
fn feature_rows(data: &toml::Value) -> impl Iterator<Item = &toml::Value> {
    ["language", "runtime"]
        .into_iter()
        .flat_map(|section| table_entries(data, section))
}

fn text_of<'a>(entry: &'a toml::Value, key: &str) -> &'a str {
    entry
        .get(key)
        .and_then(toml::Value::as_str)
        .unwrap_or_else(|| panic!("feature table entry lacks {key}"))
}

fn status_of(row: &toml::Value) -> &str {
    let status = text_of(row, "status");
    assert!(
        FEATURE_STATUSES.contains(&status),
        "feature table row has unknown status {status}"
    );
    status
}

/// The issues that track a row's missing library area, as `#1, #2`.
fn library_issues(row: &toml::Value) -> Option<String> {
    let issues = row.get("library_issues")?.as_array()?;
    let issues: Vec<String> = issues
        .iter()
        .map(|number| format!("#{}", number.as_integer().expect("an issue is an integer")))
        .collect();
    Some(issues.join(", "))
}

/// What to use in place of a feature that is not planned, in the words of the left-out table of
/// docs/jdk-differences.md.
fn replacement(data: &toml::Value, row: &toml::Value) -> String {
    let is_set = |key| row.get(key).and_then(toml::Value::as_bool) == Some(true);
    if is_set("use_jvm") {
        return "A JVM".to_owned();
    }
    if is_set("gone_from_jdk") {
        return "Nothing. The JDK has disabled or removed it too".to_owned();
    }
    let instead = row
        .get("use_instead")
        .expect("a not planned row says what to use");
    let text = text_of(instead, "text");
    let label = text.strip_suffix('.').unwrap_or(text);
    if instead.get("corpus").is_some() {
        return label.to_owned();
    }
    let name = text_of(instead, "row");
    let target = feature_rows(data)
        .find(|target| text_of(target, "name") == name)
        .expect("a replacement names a row");
    if status_of(target) != "missing" {
        return label.to_owned();
    }
    match library_issues(target) {
        Some(issues) => format!("{label} (planned, {issues})"),
        None => format!("{label} (planned)"),
    }
}

fn left_out(data: &toml::Value) -> String {
    let mut never = "## Not planned, and what to use instead\n\n".to_owned();
    let mut planned = "## Planned, not there yet\n\n".to_owned();
    for row in feature_rows(data) {
        let name = text_of(row, "name");
        match status_of(row) {
            "not planned" => {
                never.push_str(&format!("- {name}: {}", replacement(data, row)));
                if row.get("explain_name").is_some() {
                    let page = text_of(row, "explain_name");
                    never.push_str(&format!(". More: `brolgac --explain {page}`"));
                }
                never.push('\n');
            }
            "missing" => {
                planned.push_str(&format!("- {name}"));
                if let Some(issues) = library_issues(row) {
                    planned.push_str(&format!(": {issues}"));
                }
                planned.push('\n');
            }
            _ => {}
        }
    }
    format!("{never}\n{planned}")
}

fn differences(data: &toml::Value) -> String {
    let mut out = String::new();
    for entry in table_entries(data, "difference") {
        let (row, text) = (text_of(entry, "row"), text_of(entry, "text"));
        out.push_str(&format!("- {row}: {text}"));
        if text_of(entry, "category") == "defect" {
            let issue = entry
                .get("issue")
                .and_then(toml::Value::as_integer)
                .expect("a defect names its issue");
            out.push_str(&format!(" (a defect: #{issue})"));
        }
        out.push('\n');
    }
    let partly: Vec<&str> = feature_rows(data)
        .filter(|row| status_of(row) == "partial")
        .map(|row| text_of(row, "name"))
        .collect();
    out.push_str(&format!(
        "\n## Partly supported\n\nThese have limits of their own, which a program that builds can \
         still meet: {}.\n",
        partly.join("; ")
    ));
    out
}

fn distance(a: &str, b: &str) -> usize {
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    for (i, left) in a.bytes().enumerate() {
        let mut next = vec![i + 1];
        for (j, right) in b.bytes().enumerate() {
            next.push(
                (previous[j + 1] + 1)
                    .min(next[j] + 1)
                    .min(previous[j] + usize::from(left != right)),
            );
        }
        previous = next;
    }
    previous[b.len()]
}

struct Entry {
    name: String,
    short: String,
    status: String,
    gap_answer: String,
    issues: Vec<i64>,
    issue_by: BTreeMap<String, i64>,
    use_jvm: bool,
    gone_from_jdk: bool,
    remedy: Option<String>,
    remedy_planned: bool,
    packages: Vec<String>,
    classes: Vec<String>,
    members: Vec<String>,
    excluded_members: Vec<String>,
}

fn kind_can_have_cause(kind: &str, cause: &str) -> bool {
    if !MULTI_CAUSE_KINDS.contains(&kind) {
        return false;
    }
    if ["MissingFromLibrary", "MissingDependency"].contains(&cause) {
        return true;
    }
    if cause == "VersionMismatch" {
        return ["UnresolvedMethod", "UnresolvedField"].contains(&kind);
    }
    catalog().iter().any(|entry| {
        entry.short == cause
            && (!entry.packages.is_empty()
                || !entry.classes.is_empty()
                || (matches!(kind, "UnresolvedMethod" | "UnresolvedField")
                    && !entry.members.is_empty()))
    })
}

static CATALOG: OnceLock<Vec<Entry>> = OnceLock::new();
static JDK_PACKAGE_SET: OnceLock<BTreeSet<&'static str>> = OnceLock::new();

pub type Parents = BTreeMap<String, (Option<String>, Vec<String>)>;

pub fn hierarchy_from_metadata(metadata: &brolga_frontend::ProgramMetadata) -> Parents {
    metadata
        .classes
        .iter()
        .map(|class| {
            (
                class.name.clone(),
                (class.super_name.clone(), class.interfaces.clone()),
            )
        })
        .collect()
}

/// A failed build uses its input headers to recover the hierarchy for the reported finding.
pub fn hierarchy_from_bytes(binaries: &[Vec<u8>]) -> Parents {
    let mut parents = BTreeMap::new();
    for binary in binaries {
        let Ok(class) = ClassFile::from_slice(binary) else {
            continue;
        };
        let Ok(name) = class.class_name() else {
            continue;
        };
        let pool = &class.constant_pool;
        let super_name = (class.super_class != 0)
            .then(|| {
                pool.try_get_class(class.super_class)
                    .ok()
                    .map(|name| name.to_rust_string())
            })
            .flatten();
        let interfaces = class
            .interfaces
            .iter()
            .filter_map(|index| {
                pool.try_get_class(*index)
                    .ok()
                    .map(|name| name.to_rust_string())
            })
            .collect();
        parents.insert(name.to_rust_string(), (super_name, interfaces));
    }
    parents
}

fn catalog() -> &'static [Entry] {
    CATALOG.get_or_init(|| {
        let data: toml::Value = toml::from_str(FEATURES).expect("embedded feature table parses");
        let statuses: BTreeMap<&str, &str> = ["language", "instructions", "runtime"]
            .into_iter()
            .flat_map(|section| {
                data.get(section)
                    .and_then(toml::Value::as_array)
                    .into_iter()
                    .flatten()
            })
            .filter_map(|row| Some((row.get("name")?.as_str()?, row.get("status")?.as_str()?)))
            .collect();
        ["language", "instructions", "runtime"]
            .into_iter()
            .flat_map(|section| {
                data.get(section)
                    .and_then(toml::Value::as_array)
                    .into_iter()
                    .flatten()
            })
            .filter(|row| {
                row.get("covers").is_some()
                    || row.get("name").and_then(toml::Value::as_str)
                        == Some("JNI (`native` methods)")
            })
            .map(|row| {
                let string = |key: &str| {
                    row.get(key)
                        .and_then(toml::Value::as_str)
                        .unwrap_or_else(|| panic!("feature row lacks {key}"))
                        .to_owned()
                };
                let selectors = |key: &str| {
                    row.get("covers")
                        .and_then(|covers| covers.get(key))
                        .and_then(toml::Value::as_array)
                        .map(|values| {
                            values
                                .iter()
                                .map(|v| {
                                    v.as_str().expect("a coverage selector is text").to_owned()
                                })
                                .collect()
                        })
                        .unwrap_or_default()
                };
                let name = string("name");
                Entry {
                    short: row
                        .get("explain_name")
                        .and_then(toml::Value::as_str)
                        .unwrap_or(&name)
                        .to_owned(),
                    name,
                    status: string("status"),
                    gap_answer: row
                        .get("gap_answer")
                        .and_then(toml::Value::as_str)
                        .unwrap_or_else(|| match row.get("status").and_then(toml::Value::as_str) {
                            Some("not planned") => "on purpose",
                            Some("missing") => "planned",
                            _ => "not decided",
                        })
                        .to_owned(),
                    use_jvm: row
                        .get("use_jvm")
                        .and_then(toml::Value::as_bool)
                        .unwrap_or(false),
                    gone_from_jdk: row
                        .get("gone_from_jdk")
                        .and_then(toml::Value::as_bool)
                        .unwrap_or(false),
                    issues: row
                        .get("library_issues")
                        .and_then(toml::Value::as_array)
                        .map(|values| {
                            values
                                .iter()
                                .map(|value| value.as_integer().expect("an issue is an integer"))
                                .collect()
                        })
                        .unwrap_or_default(),
                    issue_by: row
                        .get("issue_by")
                        .and_then(toml::Value::as_table)
                        .map(|values| {
                            values
                                .iter()
                                .map(|(key, value)| {
                                    (
                                        key.clone(),
                                        value.as_integer().expect("an issue is an integer"),
                                    )
                                })
                                .collect()
                        })
                        .unwrap_or_default(),
                    remedy: row
                        .get("use_instead")
                        .and_then(|v| v.get("text"))
                        .and_then(toml::Value::as_str)
                        .map(str::to_owned),
                    remedy_planned: row
                        .get("use_instead")
                        .and_then(|v| v.get("row"))
                        .and_then(toml::Value::as_str)
                        .and_then(|name| statuses.get(name))
                        .is_some_and(|status| *status == "missing"),
                    packages: selectors("packages"),
                    classes: selectors("classes"),
                    members: selectors("members")
                        .into_iter()
                        .chain(selectors("legacy_members"))
                        .collect(),
                    excluded_members: selectors("excluded_members"),
                }
            })
            .collect()
    })
}

pub(crate) fn is_status_jdk_class(name: &str) -> bool {
    let Some((package, _)) = name.rsplit_once('/') else {
        return false;
    };
    JDK_PACKAGE_SET
        .get_or_init(|| {
            JDK_PACKAGES
                .lines()
                .filter(|line| !line.starts_with('#'))
                .collect()
        })
        .contains(package)
}

fn subject(kind: &FindingKind) -> Option<(&str, Option<&str>, Option<&str>)> {
    match kind {
        FindingKind::UnresolvedClass { class } => Some((class, None, None)),
        FindingKind::MissingSupertype(missing) => Some((&missing.supertype, None, None)),
        FindingKind::UnresolvedMethod {
            owner,
            name,
            missing_class,
            ..
        }
        | FindingKind::UnresolvedField {
            owner,
            name,
            missing_class,
            ..
        } => Some((owner, Some(name), missing_class.as_deref())),
        _ => None,
    }
}

fn feature(kind: &FindingKind, _parents: &Parents) -> Option<&'static Entry> {
    if matches!(kind, FindingKind::NativeMethod { .. }) {
        return catalog().iter().find(|entry| entry.short == "NativeMethod");
    }
    let (owner, member, missing_class) = subject(kind)?;
    selected_feature(owner, member, missing_class)
}

fn selected_feature(
    owner: &str,
    member: Option<&str>,
    missing_class: Option<&str>,
) -> Option<&'static Entry> {
    if missing_class.is_some_and(|class| !is_status_jdk_class(class)) {
        return None;
    }
    if !is_status_jdk_class(owner) && member.is_some() && missing_class.is_none() {
        return None;
    }
    let target = missing_class.unwrap_or(owner);
    feature_parts(target, member, None)
}

fn feature_parts(
    owner: &str,
    member: Option<&str>,
    missing_class: Option<&str>,
) -> Option<&'static Entry> {
    if !is_status_jdk_class(owner) || missing_class.is_some_and(|class| !is_status_jdk_class(class))
    {
        return None;
    }
    let full_member = member.map(|name| format!("{owner}.{name}"));
    catalog()
        .iter()
        .filter_map(|entry| {
            if full_member
                .as_ref()
                .is_some_and(|name| entry.excluded_members.contains(name))
            {
                return None;
            }
            let rank = if full_member
                .as_ref()
                .is_some_and(|name| entry.members.contains(name))
            {
                3
            } else if entry.classes.iter().any(|name| name == owner) {
                2
            } else if entry
                .packages
                .iter()
                .any(|name| owner.starts_with(&format!("{name}/")))
            {
                1
            } else {
                0
            };
            (rank > 0).then_some((rank, entry))
        })
        .max_by_key(|(rank, _)| *rank)
        .map(|(_, entry)| entry)
}

pub fn cause(kind: &FindingKind, parents: &Parents) -> Option<&'static str> {
    let (owner, member, missing_class) = subject(kind)?;
    Some(cause_parts(owner, member, missing_class, parents))
}

pub fn kind_name(kind: &FindingKind, parents: &Parents) -> String {
    let value = json_to_value(kind).expect("a finding kind serializes");
    let base = value["type"].as_str().expect("a finding kind has a type");
    match cause(kind, parents) {
        Some(cause) => format!("{base}:{cause}"),
        None => base.to_owned(),
    }
}

pub fn feature_line(kind: &FindingKind, parents: &Parents) -> Option<String> {
    let entry = feature(kind, parents)?;
    let (owner, member) =
        subject(kind).map_or((None, None), |(owner, member, _)| (Some(owner), member));
    Some(render_feature_line(
        entry,
        matches!(kind, FindingKind::NativeMethod { .. }),
        owner,
        member,
    ))
}

fn render_feature_line(
    entry: &Entry,
    native_method: bool,
    owner: Option<&str>,
    member: Option<&str>,
) -> String {
    let name = entry.name.replace('`', "");
    let issue = owner.and_then(|owner| {
        member
            .and_then(|member| entry.issue_by.get(&format!("{owner}.{member}")))
            .or_else(|| entry.issue_by.get(owner))
    });
    let issues = issue.map_or_else(
        || {
            if owner.is_some() && !entry.issue_by.is_empty() {
                &entry.issues[..1]
            } else {
                entry.issues.as_slice()
            }
        },
        std::slice::from_ref,
    );
    let mut line = match entry.gap_answer.as_str() {
        "on purpose" => format!("{name}: left out on purpose."),
        "planned" => {
            let state = if entry.status == "partial" {
                "partly missing"
            } else {
                "missing"
            };
            let issues = issues
                .iter()
                .map(|number| format!("#{number}"))
                .collect::<Vec<_>>()
                .join(", ");
            format!("{name}: {state}. Planned: {issues}.")
        }
        "not decided" if !issues.is_empty() => format!("{name}: no plan yet. See #{}.", issues[0]),
        "not decided" => format!("{name}: no plan yet. Please report it: {NEW_ISSUE_URL}"),
        _ => panic!("a feature has a known gap answer"),
    };
    if native_method {
        line.push_str(
            " Use a Java implementation, or the planned foreign function API for native code.",
        );
    } else if entry.short == "Finalization" {
        line.push_str(" Use explicit close or try-with-resources, or java.lang.ref.Cleaner.");
    } else if let Some(remedy) = &entry.remedy {
        line.push_str(" Use ");
        let mut chars = remedy.chars();
        if let Some(first) = chars.next() {
            line.extend(first.to_lowercase());
            line.push_str(chars.as_str());
        }
        if entry.remedy_planned {
            if line.ends_with('.') {
                line.pop();
            }
            line.push_str(" (planned).");
        }
    } else if entry.gone_from_jdk {
        line.push_str(" The JDK disabled it too.");
    } else if entry.use_jvm {
        line.push_str(" Use a JVM.");
    }
    line
}

fn gap_json_name(answer: &str) -> &str {
    match answer {
        "on purpose" => "intentional",
        "planned" => "planned",
        "not decided" => "undecided",
        _ => panic!("a feature has a known gap answer"),
    }
}

pub fn format_finding(finding: &Finding, parents: &Parents) -> String {
    let level = if finding.category == brolga_frontend::FindingCategory::Ignored {
        "warning"
    } else {
        "error"
    };
    let place = if matches!(finding.kind, FindingKind::FinalizerNeverRuns { .. }) {
        String::new()
    } else {
        let class = finding.location.class.replace('/', ".");
        let method = &finding.location.method_name;
        let at = if method.is_empty() {
            class
        } else {
            format!("{class}.{method}")
        };
        match finding.location.line {
            Some(line) => format!("{at}, line {line}: "),
            None => format!("{at}: "),
        }
    };
    let message = match &finding.kind {
        FindingKind::UnresolvedClass { class } => {
            format!("{} is not available", class.replace('/', "."))
        }
        FindingKind::UnresolvedMethod {
            owner,
            name,
            descriptor,
            ..
        } => {
            let parameters =
                java_parameters(descriptor).unwrap_or_else(|| "(invalid signature)".to_owned());
            format!(
                "{}.{}{} is not available",
                owner.rsplit('/').next().expect("an owner has a name"),
                name,
                parameters
            )
        }
        FindingKind::UnresolvedField { owner, name, .. } => format!(
            "{}.{} is not available",
            owner.rsplit('/').next().expect("an owner has a name"),
            name
        ),
        _ => human_message(&finding.kind),
    };
    let name = kind_name(&finding.kind, parents);
    let mut out = format!("{level}[{name}]: {place}{message}");
    if let Some(line) = feature_line(&finding.kind, parents) {
        out.push_str("\n  ");
        out.push_str(&line);
    }
    if name.ends_with(":MissingFromLibrary") {
        out.push_str(&format!(
            "\n  {}: no plan yet. Please report it: {NEW_ISSUE_URL}",
            ranked_subject(&finding.kind)
        ));
    }
    out.push_str("\n  More: brolgac --explain ");
    out.push_str(&name);
    out
}

pub fn ranked_subject(kind: &FindingKind) -> String {
    match kind {
        FindingKind::UnresolvedClass { class } => class.replace('/', "."),
        FindingKind::UnresolvedMethod {
            owner,
            name,
            descriptor,
            ..
        } => format!(
            "{}.{}{}",
            owner.replace('/', "."),
            name,
            java_descriptor(descriptor)
        ),
        FindingKind::UnresolvedField { owner, name, .. } => {
            format!("{}.{}", owner.replace('/', "."), name)
        }
        _ => human_message(kind),
    }
}

fn human_message(kind: &FindingKind) -> String {
    match kind {
        FindingKind::UnsupportedBootstrap {
            owner,
            name,
            descriptor,
        } => format!(
            "unsupported bootstrap method {owner}.{name}{}",
            java_descriptor(descriptor)
        ),
        FindingKind::LambdaImplementationMismatch {
            handle_kind,
            owner,
            name,
            descriptor,
            mismatch,
        } => {
            let problem = match mismatch {
                brolga_frontend::ImplementationMismatch::MethodIsStatic => "names a static method",
                brolga_frontend::ImplementationMismatch::MethodIsInstance => {
                    "names an instance method"
                }
                brolga_frontend::ImplementationMismatch::OwnerIsInterface => {
                    "treats an interface as a class"
                }
                brolga_frontend::ImplementationMismatch::OwnerIsClass => {
                    "treats a class as an interface"
                }
                brolga_frontend::ImplementationMismatch::Name => "cannot take that name",
            };
            format!(
                "lambda {handle_kind} handle `{owner}.{name}{}` {problem}",
                java_descriptor(descriptor)
            )
        }
        FindingKind::NativeMethod {
            owner,
            name,
            descriptor,
        } => format!(
            "no implementation for native method {owner}.{name}{}; JNI is not supported",
            java_descriptor(descriptor)
        ),
        FindingKind::UnsupportedExceptionConstructor { owner, descriptor } => format!(
            "unsupported exception constructor {owner}.<init>{}",
            java_descriptor(descriptor)
        ),
        FindingKind::DynamicServiceLoad { descriptor } => format!(
            "ServiceLoader.load{} with a service that is not a class literal; providers are resolved at compile time, so pass a class literal such as Greeter.class",
            java_descriptor(descriptor)
        ),
        FindingKind::DynamicMethodLookup { method } => format!(
            "Lookup.{method} with a class that the program does not name; lookups are resolved at compile time, so pass a class literal such as Greeter.class, or take the class as a parameter of a private or static method whose every call passes one"
        ),
        FindingKind::MethodLookupReference { method } => format!(
            "a method reference to {method}, which the compiler answers only where it is called; call it in a lambda"
        ),
        FindingKind::MissingImplementation {
            class,
            owner,
            name,
            descriptor,
        } => format!(
            "{class} has no method to run for {owner}.{name}{}; the JDK's class library may provide one through a library supertype, and this one does not",
            java_descriptor(descriptor)
        ),
        FindingKind::UnprovenAccess {
            owner,
            name,
            descriptor,
            subtype,
        } => {
            let user = match subtype {
                Some(subtype) => format!("{subtype} may not access its supertype "),
                None => "this class may not access ".to_owned(),
            };
            let member = match (name, descriptor) {
                (Some(name), Some(descriptor)) => {
                    let separator = if descriptor.starts_with('(') { "" } else { ":" };
                    format!(".{name}{separator}{}", java_descriptor(descriptor))
                }
                _ => String::new(),
            };
            format!("{user}{owner}{member}, which was changed after its user was compiled")
        }
        _ => kind.to_string(),
    }
}

fn java_descriptor(descriptor: &str) -> String {
    if descriptor.starts_with('(') {
        java_parameters(descriptor).unwrap_or_else(|| "(invalid signature)".to_owned())
    } else {
        parse_field_descriptor(descriptor)
            .map(|ty| java_type(&ty))
            .unwrap_or_else(|_| "invalid type".to_owned())
    }
}

fn java_parameters(descriptor: &str) -> Option<String> {
    let signature = parse_method_descriptor(descriptor).ok()?;
    let names = signature.params.iter().map(java_type).collect::<Vec<_>>();
    Some(format!("({})", names.join(", ")))
}

fn java_type(ty: &JvmType) -> String {
    match ty {
        JvmType::Boolean => "boolean".to_owned(),
        JvmType::Byte => "byte".to_owned(),
        JvmType::Char => "char".to_owned(),
        JvmType::Short => "short".to_owned(),
        JvmType::Int => "int".to_owned(),
        JvmType::Long => "long".to_owned(),
        JvmType::Float => "float".to_owned(),
        JvmType::Double => "double".to_owned(),
        JvmType::Reference(reference) => {
            let dimensions = reference.bytes().take_while(|byte| *byte == b'[').count();
            let base = &reference[dimensions..];
            let name = match base {
                "Z" if dimensions > 0 => "boolean".to_owned(),
                "B" if dimensions > 0 => "byte".to_owned(),
                "C" if dimensions > 0 => "char".to_owned(),
                "S" if dimensions > 0 => "short".to_owned(),
                "I" if dimensions > 0 => "int".to_owned(),
                "J" if dimensions > 0 => "long".to_owned(),
                "F" if dimensions > 0 => "float".to_owned(),
                "D" if dimensions > 0 => "double".to_owned(),
                _ => base
                    .strip_prefix('L')
                    .and_then(|class| class.strip_suffix(';'))
                    .unwrap_or(base)
                    .rsplit('/')
                    .next()
                    .expect("a reference has a name")
                    .to_owned(),
            };
            format!("{name}{}", "[]".repeat(dimensions))
        }
    }
}

/// Adds the cause beside every serialized finding kind, including nested check findings.
pub fn report_json<T: serde::Serialize + ?Sized>(report: &T, parents: &Parents) -> String {
    let mut value = json_to_value(report).expect("a report serializes");
    add_causes(&mut value, parents);
    let mut json = json_to_string_pretty(&value).expect("a report formats");
    json.push('\n');
    json
}

fn add_causes(value: &mut Value, parents: &Parents) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(|item| add_causes(item, parents)),
        Value::Object(fields) => {
            if fields.contains_key("category")
                && let Some(kind) = fields.get("kind").and_then(Value::as_object)
            {
                let kind_type = kind.get("type").and_then(Value::as_str);
                let owner = kind
                    .get("supertype")
                    .or_else(|| kind.get("class"))
                    .or_else(|| kind.get("owner"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let member = kind.get("name").and_then(Value::as_str);
                let missing = kind.get("missing_class").and_then(Value::as_str);
                let cause = kind_type
                    .filter(|name| MULTI_CAUSE_KINDS.contains(name))
                    .map(|_| cause_parts(owner, member, missing, parents));
                let entry = if kind_type == Some("NativeMethod") {
                    catalog().iter().find(|entry| entry.short == "NativeMethod")
                } else if cause.is_some() {
                    selected_feature(owner, member, missing)
                } else {
                    None
                };
                let line = entry.map(|entry| {
                    render_feature_line(
                        entry,
                        kind_type == Some("NativeMethod"),
                        Some(owner),
                        member,
                    )
                });
                if let Some(cause) = cause {
                    fields.insert("cause".to_owned(), Value::String(cause.to_owned()));
                }
                if let Some(line) = line {
                    fields.insert("feature_line".to_owned(), Value::String(line));
                }
                if let Some(entry) = entry {
                    fields.insert(
                        "gap".to_owned(),
                        Value::String(gap_json_name(&entry.gap_answer).to_owned()),
                    );
                } else if cause == Some("MissingFromLibrary") {
                    fields.insert("gap".to_owned(), Value::String("undecided".to_owned()));
                }
            }
            fields
                .values_mut()
                .for_each(|value| add_causes(value, parents));
        }
        _ => {}
    }
}

fn cause_parts(
    owner: &str,
    member: Option<&str>,
    missing: Option<&str>,
    _parents: &Parents,
) -> &'static str {
    if missing.is_some_and(|class| !is_status_jdk_class(class)) {
        return "MissingDependency";
    }
    if let Some(entry) = selected_feature(owner, member, missing) {
        return entry.short.as_str();
    }
    if is_status_jdk_class(owner) || missing.is_some_and(is_status_jdk_class) {
        "MissingFromLibrary"
    } else if member.is_some() && missing.is_none() {
        "VersionMismatch"
    } else {
        "MissingDependency"
    }
}

#[cfg(test)]
mod tests {
    use brolga_frontend::{CallKind, Finding, FindingLocation, MissingSupertype, SupertypeEdge};

    use super::*;

    fn unresolved(owner: &str, name: &str, missing_class: Option<&str>) -> FindingKind {
        FindingKind::UnresolvedMethod {
            call_kind: CallKind::Virtual,
            owner: owner.to_owned(),
            name: name.to_owned(),
            descriptor: "()V".to_owned(),
            missing_class: missing_class.map(str::to_owned),
        }
    }

    /// The rows of the generated table in docs/jdk-differences.md that starts with `header`,
    /// with each link shown as its text. `just status` writes those tables from the same
    /// feature table, and `status.py --check-evidence` fails when they differ from it.
    fn documented_rows(header: &str) -> Vec<Vec<String>> {
        let page = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/jdk-differences.md"),
        )
        .expect("the differences page reads");
        let mut rows = Vec::new();
        for line in page
            .lines()
            .skip_while(|line| *line != header)
            .skip(2)
            .take_while(|line| line.starts_with('|'))
        {
            let mut plain = String::new();
            let mut rest = line;
            while let Some((before, link)) = rest.split_once("[#") {
                let (number, after) = link.split_once("](").expect("a link has a target");
                plain.push_str(before);
                plain.push('#');
                plain.push_str(number);
                rest = after.split_once(')').expect("a link closes").1;
            }
            plain.push_str(rest);
            let cells = plain.trim_matches('|').split(" | ");
            rows.push(cells.map(|cell| cell.trim().to_owned()).collect());
        }
        assert!(!rows.is_empty(), "no table starts with {header}");
        rows
    }

    #[test]
    fn left_out_lists_what_the_differences_page_lists() {
        let text = explain(Some("LeftOut")).expect("the page");
        let never = documented_rows("| Not planned | Use instead |");
        let planned = documented_rows("| Planned | Issue |");
        for row in never.iter().chain(&planned) {
            let entry = format!("- {}: {}", row[0], row[1]);
            assert!(
                text.lines()
                    .any(|line| line == entry || line.starts_with(&format!("{entry}. More: "))),
                "{entry}\n{text}"
            );
        }
    }

    /// The names of the rows of the feature table that have `status`, read apart from the code
    /// that renders the pages.
    fn names_with_status(status: &str) -> Vec<String> {
        let data: toml::Table = toml::from_str(FEATURES).expect("the feature table parses");
        let mut names: Vec<String> = ["language", "runtime"]
            .iter()
            .flat_map(|section| data[*section].as_array().expect("an array of rows"))
            .filter(|row| row["status"].as_str() == Some(status))
            .map(|row| row["name"].as_str().expect("a row has a name").to_owned())
            .collect();
        assert!(!names.is_empty(), "no row is {status}");
        names.sort();
        names
    }

    /// The names that the bullets under `heading` start with.
    fn names_under(page: &str, heading: &str) -> Vec<String> {
        let mut names: Vec<String> = page
            .lines()
            .skip_while(|line| *line != heading)
            .skip(1)
            .take_while(|line| !line.starts_with('#'))
            .filter_map(|line| line.strip_prefix("- "))
            .map(|entry| {
                entry
                    .split_once(": ")
                    .map_or(entry, |(name, _)| name)
                    .to_owned()
            })
            .collect();
        names.sort();
        names
    }

    #[test]
    fn left_out_has_every_row_that_is_not_planned_or_missing() {
        let text = explain(Some("LeftOut")).expect("the page");
        for (heading, status) in [
            ("## Not planned, and what to use instead", "not planned"),
            ("## Planned, not there yet", "missing"),
        ] {
            assert_eq!(
                names_under(&text, heading),
                names_with_status(status),
                "{text}"
            );
        }
    }

    #[test]
    fn differences_names_every_partly_supported_row() {
        let text = explain(Some("Differences")).expect("the page");
        let (_, after) = text
            .split_once("## Partly supported\n")
            .expect("the page has the section");
        let (_, list) = after.split_once("can still meet: ").expect("a list");
        let mut names: Vec<&str> = list
            .trim_end()
            .strip_suffix('.')
            .expect("the list is a sentence")
            .split("; ")
            .collect();
        names.sort_unstable();
        assert_eq!(names, names_with_status("partial"), "{text}");
    }

    #[test]
    #[should_panic(expected = "unknown status planned")]
    fn an_unknown_status_is_rejected() {
        let data = toml::from_str(
            "runtime = []\n[[language]]\nname = \"Records\"\nstatus = \"planned\"\n",
        )
        .expect("the table parses");
        left_out(&data);
    }

    #[test]
    #[should_panic(expected = "feature table lacks the runtime array")]
    fn a_missing_array_is_rejected() {
        let data = toml::from_str("language = []\n").expect("the table parses");
        left_out(&data);
    }

    #[test]
    fn every_page_left_out_names_exists() {
        let text = explain(Some("LeftOut")).expect("the page");
        let mut named = 0;
        for after in text.split("`brolgac --explain ").skip(1) {
            let name = after.split_once('`').expect("the command closes").0;
            explain(Some(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
            named += 1;
        }
        assert!(named > 0, "{text}");
    }

    #[test]
    fn differences_lists_what_the_differences_page_lists() {
        let text = explain(Some("Differences")).expect("the page");
        let rows = documented_rows("| Feature | Difference | Decision | JDK page |");
        for row in &rows {
            let entry = format!("- {}: {}", row[0], row[1]);
            assert!(
                text.lines().any(|line| line.starts_with(&entry)),
                "{entry}\n{text}"
            );
        }
        let listed = text.lines().filter(|line| line.starts_with("- ")).count();
        assert_eq!(listed, rows.len(), "{text}");
    }

    #[test]
    fn rmi_and_observable_have_narrow_explanations() {
        for (class, expected) in [
            ("java/rmi/registry/LocateRegistry", "RMI"),
            ("java/util/Observable", "Observable"),
            ("java/util/Observer", "Observable"),
            ("java/util/ArrayList", "MissingFromLibrary"),
        ] {
            assert_eq!(
                cause(
                    &FindingKind::UnresolvedClass {
                        class: class.to_owned()
                    },
                    &Parents::new()
                ),
                Some(expected),
                "{class}"
            );
        }
    }

    #[test]
    fn exact_member_beats_class_and_missing_jar_never_gets_jdk_hint() {
        assert_eq!(
            cause(
                &unresolved("java/lang/Class", "getMethod", None),
                &Parents::new()
            ),
            Some("Reflection")
        );
        assert_eq!(
            cause(
                &unresolved("java/lang/Class", "getPackage", None),
                &Parents::new()
            ),
            Some("ClassMetadata")
        );
        assert_eq!(
            cause(
                &unresolved("java/lang/Class", "doesNotExist", None),
                &Parents::new()
            ),
            Some("MissingFromLibrary")
        );
        assert_eq!(
            cause(
                &unresolved("com/sun/net/httpserver/HttpServer", "create", None),
                &Parents::new()
            ),
            Some("MissingFromLibrary")
        );
        assert_eq!(
            cause(
                &unresolved("sun/misc/Signal", "handle", None),
                &Parents::new()
            ),
            Some("MissingFromLibrary")
        );
        assert_eq!(
            cause(
                &unresolved("java/lang/Class", "getMethod", Some("org/example/Widget")),
                &Parents::new()
            ),
            Some("MissingDependency")
        );
        assert!(!is_status_jdk_class("javax/example/Extra"));
    }

    #[test]
    fn selectors_cover_the_operations_named_on_their_pages() {
        let parents = Parents::new();
        for (owner, member, expected) in [
            ("java/lang/Class", "getPackage", "ClassMetadata"),
            (
                "java/util/concurrent/CompletableFuture",
                "delayedExecutor",
                "CompletableFuture",
            ),
            ("java/lang/Class", "getResource", "ResourceURLs"),
            ("java/util/logging/Logger", "getResourceBundle", "Logging"),
            ("java/lang/Package", "getName", "ClassMetadata"),
            ("javax/crypto/KEM", "getInstance", "KEM"),
            ("java/lang/Thread", "stop", "ThreadControl"),
            ("java/lang/Thread", "suspend", "ThreadControl"),
            ("java/lang/Thread", "resume", "ThreadControl"),
        ] {
            assert_eq!(
                cause(&unresolved(owner, member, None), &parents),
                Some(expected)
            );
        }
        for (class, expected) in [
            ("java/util/zip/GZIPInputStream", "Zip"),
            ("java/lang/ref/SoftReference", "References"),
            ("java/nio/file/WatchEvent$Kind", "FileWatching"),
            ("java/sql/Date", "SQL"),
        ] {
            assert_eq!(
                cause(
                    &FindingKind::UnresolvedClass {
                        class: class.to_owned()
                    },
                    &parents
                ),
                Some(expected)
            );
        }
    }

    #[test]
    fn a_full_name_uses_only_a_cause_its_kind_can_have() {
        assert!(explain(Some("UnresolvedMethod:Reflection")).is_ok());
        assert!(explain(Some("UnresolvedMethod:NativeMethod")).is_err());
        assert!(explain(Some("NativeMethod:Reflection")).is_err());
        assert!(explain(Some("UnresolvedClass:ThreadControl")).is_err());
        assert!(explain(Some("MissingSupertype:VersionMismatch")).is_err());
    }

    #[test]
    fn every_printable_cause_name_opens_an_explanation() {
        fn include(printed: &mut BTreeSet<String>, parents: &Parents, kind: FindingKind) {
            let finding = Finding::unsupported(
                kind,
                FindingLocation {
                    class: "Probe".to_owned(),
                    method_name: "main".to_owned(),
                    method_descriptor: "([Ljava/lang/String;)V".to_owned(),
                    bytecode_offset: Some(0),
                    line: Some(1),
                },
            );
            let text = format_finding(&finding, parents);
            let (_, name) = text
                .rsplit_once("More: brolgac --explain ")
                .expect("a finding names its explanation");
            printed.insert(name.to_owned());
        }
        fn include_class(printed: &mut BTreeSet<String>, parents: &Parents, class: String) {
            include(
                printed,
                parents,
                FindingKind::UnresolvedClass {
                    class: class.clone(),
                },
            );
            include(
                printed,
                parents,
                FindingKind::MissingSupertype(MissingSupertype {
                    class: "Probe".to_owned(),
                    supertype: class.clone(),
                    edge: SupertypeEdge::Superclass,
                }),
            );
            include(printed, parents, unresolved(&class, "missing", None));
            include(
                printed,
                parents,
                FindingKind::UnresolvedField {
                    owner: class,
                    name: "missing".to_owned(),
                    descriptor: "I".to_owned(),
                    is_static: false,
                    missing_class: None,
                },
            );
        }
        let parents = Parents::new();
        let mut printed = BTreeSet::new();
        for entry in catalog() {
            for package in &entry.packages {
                include_class(&mut printed, &parents, format!("{package}/CauseProbe"));
            }
            for class in &entry.classes {
                include_class(&mut printed, &parents, class.clone());
            }
            for member in &entry.members {
                let (owner, name) = member.rsplit_once('.').expect("a member names its owner");
                include(&mut printed, &parents, unresolved(owner, name, None));
                include(
                    &mut printed,
                    &parents,
                    FindingKind::UnresolvedField {
                        owner: owner.to_owned(),
                        name: name.to_owned(),
                        descriptor: "I".to_owned(),
                        is_static: false,
                        missing_class: None,
                    },
                );
            }
        }
        include_class(&mut printed, &parents, "example/Missing".to_owned());
        include_class(&mut printed, &parents, "java/lang/NoSuch".to_owned());
        include(
            &mut printed,
            &parents,
            unresolved("example/Widget", "oldMethod", None),
        );
        include(
            &mut printed,
            &parents,
            unresolved("example/Widget", "oldMethod", Some("example/Missing")),
        );
        include(
            &mut printed,
            &parents,
            unresolved("java/lang/Class", "missing", None),
        );
        include(
            &mut printed,
            &parents,
            FindingKind::NativeMethod {
                owner: "Probe".to_owned(),
                name: "run".to_owned(),
                descriptor: "()V".to_owned(),
            },
        );
        for name in printed {
            assert!(explain(Some(&name)).is_ok(), "{name} did not open");
        }
    }

    #[test]
    fn a_present_class_path_member_uses_version_mismatch_even_with_a_jdk_ancestor() {
        let parents = BTreeMap::from([
            (
                "ClassLoading".to_owned(),
                (Some("java/lang/ClassLoader".to_owned()), vec![]),
            ),
            (
                "MyThread".to_owned(),
                (Some("java/lang/Thread".to_owned()), vec![]),
            ),
            (
                "Widget".to_owned(),
                (Some("java/lang/Object".to_owned()), vec![]),
            ),
            (
                "MarkerChild".to_owned(),
                (
                    Some("java/lang/Object".to_owned()),
                    vec!["java/io/Serializable".to_owned()],
                ),
            ),
        ]);
        assert_eq!(
            cause(&unresolved("ClassLoading", "defineClass", None), &parents),
            Some("VersionMismatch")
        );
        assert_eq!(
            cause(&unresolved("MyThread", "stop", None), &parents),
            Some("VersionMismatch")
        );
        assert_eq!(
            cause(&unresolved("MyThread", "notCovered", None), &parents),
            Some("VersionMismatch")
        );
        assert_eq!(
            cause(&unresolved("Widget", "newMethod", None), &parents),
            Some("VersionMismatch")
        );
        assert_eq!(
            cause(&unresolved("MarkerChild", "newMethod", None), &parents),
            Some("VersionMismatch")
        );
        assert_eq!(
            cause(
                &unresolved("Child", "newMethod", Some("java/util/zip/GZIPInputStream")),
                &parents
            ),
            Some("Zip")
        );
        assert_eq!(
            cause(
                &unresolved("Widget", "newMethod", Some("example/Missing")),
                &parents
            ),
            Some("MissingDependency")
        );
        let report: Value = serde_json::from_str(&report_json(
            &serde_json::json!({
                "findings": [{"category": "Unsupported", "kind": {"type": "MissingSupertype",
                    "class": "Demo", "supertype": "java/sql/DriverManager"}}]
            }),
            &parents,
        ))
        .expect("report JSON reads");
        assert_eq!(report["findings"][0]["cause"], "SQL");
    }

    #[test]
    fn replacement_lines_follow_the_merged_status_rows() {
        let finalization = feature_line(
            &unresolved("java/lang/System", "runFinalization", None),
            &Parents::new(),
        )
        .expect("finalization row");
        assert!(
            finalization
                .contains("Use explicit close or try-with-resources, or java.lang.ref.Cleaner."),
            "{finalization}"
        );
        let security = feature_line(
            &unresolved("java/lang/System", "getSecurityManager", None),
            &Parents::new(),
        )
        .expect("security manager row");
        assert!(security.contains("JDK disabled it too"), "{security}");
        assert!(!security.contains("Use a JVM"), "{security}");
        let serialization = feature_line(
            &unresolved("java/io/ObjectInputStream", "readObject", None),
            &Parents::new(),
        )
        .expect("serialization row");
        assert!(
            serialization.contains("data format such as JSON"),
            "{serialization}"
        );
    }

    #[test]
    fn missing_library_answers_match_text_and_json() {
        let cases = [
            (
                "java/util/concurrent/CompletableFuture",
                "delayedExecutor",
                "planned",
                "Planned",
            ),
            ("java/net/URL", "openStream", "planned", "Planned"),
            ("java/lang/Class", "forName", "undecided", "See #104"),
            (
                "java/lang/invoke/MethodHandles$Lookup",
                "defineHiddenClassWithClassData",
                "intentional",
                "on purpose",
            ),
            (
                "javax/xml/crypto/dsig/XMLSignatureFactory",
                "getInstance",
                "undecided",
                "no plan yet",
            ),
            (
                "java/lang/System",
                "getSecurityManager",
                "intentional",
                "on purpose",
            ),
            (
                "java/lang/UnknownLibraryType",
                "unknown",
                "undecided",
                "no plan yet",
            ),
        ];
        for (owner, member, answer, printed_answer) in cases {
            let kind = unresolved(owner, member, None);
            let finding = Finding::unsupported(
                kind,
                FindingLocation {
                    class: "Probe".to_owned(),
                    method_name: "main".to_owned(),
                    method_descriptor: "([Ljava/lang/String;)V".to_owned(),
                    bytecode_offset: Some(0),
                    line: Some(1),
                },
            );
            let report: Value = serde_json::from_str(&report_json(
                std::slice::from_ref(&finding),
                &Parents::new(),
            ))
            .expect("report JSON reads");
            assert_eq!(report[0]["gap"], answer, "{owner}.{member}");
            let printed = format_finding(&finding, &Parents::new());
            assert!(printed.contains(printed_answer), "{printed}");
        }
    }

    #[test]
    fn page_selectors_cover_missing_overloads_and_assign_their_own_issues() {
        for (owner, member, cause, issue) in [
            (
                "java/time/chrono/HijrahDate",
                "now",
                "HijrahCalendar",
                "on purpose",
            ),
            ("java/net/URL", "openStream", "URIAndURL", "#438"),
            (
                "java/util/concurrent/Executors",
                "newSingleThreadScheduledExecutor",
                "ScheduledExecutors",
                "#339",
            ),
            (
                "java/util/concurrent/CompletableFuture",
                "delayedExecutor",
                "CompletableFuture",
                "#339",
            ),
            ("java/lang/Class", "getPackage", "ClassMetadata", "#448"),
            (
                "java/nio/channels/FileChannel",
                "open",
                "NioChannels",
                "#51",
            ),
            (
                "java/nio/file/attribute/AclEntry",
                "newBuilder",
                "FileAttributes",
                "#429",
            ),
            (
                "java/text/BreakIterator",
                "getWordInstance",
                "TextSegmentation",
                "#426",
            ),
            ("javax/crypto/KDF", "getInstance", "KeyDerivation", "#471"),
            ("javax/crypto/Cipher", "getInstance", "Crypto", "#439"),
            (
                "java/lang/ProcessHandle",
                "current",
                "ProcessExecution",
                "#424",
            ),
            (
                "java/util/concurrent/locks/StampedLock",
                "readLock",
                "ConcurrencyExtras",
                "#352",
            ),
        ] {
            let kind = unresolved(owner, member, None);
            assert_eq!(
                super::cause(&kind, &Parents::new()),
                Some(cause),
                "{owner}.{member}"
            );
            let line = feature_line(&kind, &Parents::new()).expect("covered member has a line");
            assert!(line.contains(issue), "{owner}.{member}: {line}");
            if issue.starts_with('#') {
                assert_eq!(line.matches('#').count(), 1, "{owner}.{member}: {line}");
            }
        }
        let lookup = unresolved("java/lang/Class", "forName", None);
        assert_eq!(super::cause(&lookup, &Parents::new()), Some("ClassLookup"));
        assert_eq!(
            super::cause(
                &unresolved("java/lang/ClassLoader", "defineClass", None),
                &Parents::new()
            ),
            Some("RuntimeClassLoading")
        );
        assert_eq!(
            super::cause(
                &unresolved("java/lang/ClassLoader", "loadClass", None),
                &Parents::new()
            ),
            Some("MissingFromLibrary")
        );
        assert_eq!(
            super::cause(
                &unresolved("java/net/URL", "openConnection", None),
                &Parents::new()
            ),
            Some("URIAndURL")
        );
        assert_eq!(
            super::cause(
                &unresolved("java/net/URL", "openSocket", None),
                &Parents::new()
            ),
            Some("MissingFromLibrary")
        );
    }

    #[test]
    fn broad_pages_leave_untracked_calls_unclassified() {
        for (owner, member, cause) in [
            (
                "java/lang/invoke/MethodHandles$Lookup",
                "defineHiddenClass",
                "RuntimeBytecode",
            ),
            (
                "java/lang/invoke/MethodHandles$Lookup",
                "defineHiddenClassWithClassData",
                "RuntimeBytecode",
            ),
            (
                "java/lang/invoke/MethodHandles$Lookup",
                "findVarHandle",
                "MethodHandles",
            ),
            (
                "java/lang/invoke/StringConcatFactory",
                "makeConcatWithConstants",
                "MissingFromLibrary",
            ),
            ("java/lang/invoke/MethodType", "methodType", "MethodHandles"),
            (
                "java/lang/invoke/MethodType",
                "genericMethodType",
                "MethodHandles",
            ),
            (
                "javax/xml/parsers/DocumentBuilderFactory",
                "newInstance",
                "XML",
            ),
            (
                "javax/xml/crypto/dsig/XMLSignatureFactory",
                "getInstance",
                "MissingFromLibrary",
            ),
            ("javax/crypto/Cipher", "getInstance", "Crypto"),
            ("javax/crypto/Mac", "getInstance", "MissingFromLibrary"),
            ("java/lang/ProcessHandle", "current", "ProcessExecution"),
            (
                "java/lang/ProcessHandle",
                "allProcesses",
                "ProcessExecution",
            ),
            ("java/lang/ref/ReferenceQueue", "remove", "References"),
            ("java/lang/ref/Reference", "reachabilityFence", "References"),
            ("java/lang/ref/SoftReference", "<init>", "References"),
            (
                "javax/lang/model/SourceVersion",
                "isIdentifier",
                "LanguageModel",
            ),
            (
                "javax/lang/model/element/TypeElement",
                "getKind",
                "MissingFromLibrary",
            ),
            (
                "javax/lang/model/SourceVersion",
                "latest",
                "MissingFromLibrary",
            ),
            ("javax/naming/Context", "close", "JNDI"),
            ("javax/naming/Context", "lookup", "MissingFromLibrary"),
            (
                "java/net/URL",
                "setURLStreamHandlerFactory",
                "MissingFromLibrary",
            ),
            (
                "java/util/concurrent/ForkJoinWorkerThread",
                "<init>",
                "ForkJoin",
            ),
        ] {
            let kind = unresolved(owner, member, None);
            assert_eq!(
                super::cause(&kind, &Parents::new()),
                Some(cause),
                "{owner}.{member}"
            );
            if cause == "MissingFromLibrary" {
                assert!(
                    feature_line(&kind, &Parents::new()).is_none(),
                    "{owner}.{member}"
                );
            }
        }
    }

    #[test]
    fn feature_pages_append_the_current_gap_line_once() {
        let logging = explain(Some("Logging")).expect("Logging page exists");
        assert_eq!(logging.matches("Planned: ").count(), 1, "{logging}");
        assert!(
            logging.contains(": partly missing. Planned: #"),
            "{logging}"
        );
        let security = explain(Some("SecurityManager")).expect("SecurityManager page exists");
        assert!(
            security.contains("SecurityManager: left out on purpose. The JDK disabled it too.")
        );
        assert!(!security.contains("0003:"));
        let fork_join = explain(Some("ForkJoin")).expect("fork/join page exists");
        assert_eq!(
            fork_join.matches("Planned: #342.").count(),
            1,
            "{fork_join}"
        );
        assert!(fork_join.contains("Fork/join: missing. Planned: #342."));
    }

    #[test]
    fn text_and_json_use_the_same_cause() {
        let kind = unresolved("java/lang/Class", "getMethod", None);
        let finding = Finding::unsupported(
            kind,
            FindingLocation {
                class: "Demo".to_owned(),
                method_name: "main".to_owned(),
                method_descriptor: "([Ljava/lang/String;)V".to_owned(),
                bytecode_offset: Some(4),
                line: Some(8),
            },
        );
        assert!(
            format_finding(&finding, &Parents::new())
                .starts_with("error[UnresolvedMethod:Reflection]: Demo.main, line 8:")
        );
        let report: Value = serde_json::from_str(&report_json(&[finding], &Parents::new()))
            .expect("report JSON reads");
        assert_eq!(report[0]["cause"], "Reflection");
        assert_eq!(report[0]["kind"]["type"], "UnresolvedMethod");
    }

    #[test]
    fn field_descriptors_do_not_change_owner_or_member_names() {
        for (owner, name, descriptor, rendered) in [
            ("Invoice", "ID", "I", "Invoice.ID:int"),
            ("Invoice", "ID", "LV;", "Invoice.ID:V"),
            ("V", "I", "B", "V.I:byte"),
            ("V", "B", "I", "V.B:int"),
        ] {
            let finding = Finding::unsupported(
                FindingKind::UnprovenAccess {
                    owner: owner.to_owned(),
                    name: Some(name.to_owned()),
                    descriptor: Some(descriptor.to_owned()),
                    subtype: None,
                },
                FindingLocation {
                    class: "Bill".to_owned(),
                    method_name: "main".to_owned(),
                    method_descriptor: "([Ljava/lang/String;)V".to_owned(),
                    bytecode_offset: Some(4),
                    line: Some(1),
                },
            );
            let printed = format_finding(&finding, &Parents::new());
            assert!(printed.contains(rendered), "{printed}");
            let report: Value = serde_json::from_str(&report_json(&[finding], &Parents::new()))
                .expect("report JSON reads");
            assert_eq!(report[0]["kind"]["owner"], owner);
            assert_eq!(report[0]["kind"]["name"], name);
            assert_eq!(report[0]["kind"]["descriptor"], descriptor);
            assert!(
                report[0]["message"]
                    .as_str()
                    .expect("message")
                    .contains(name)
            );
        }
    }

    #[test]
    fn text_uses_java_parameters_for_other_method_findings() {
        let finding = Finding::unsupported(
            FindingKind::NativeMethod {
                owner: "Demo".to_owned(),
                name: "call".to_owned(),
                descriptor: "([Ljava/lang/String;)V".to_owned(),
            },
            FindingLocation {
                class: "Demo".to_owned(),
                method_name: "main".to_owned(),
                method_descriptor: "([Ljava/lang/String;)V".to_owned(),
                bytecode_offset: Some(4),
                line: Some(8),
            },
        );
        let printed = format_finding(&finding, &Parents::new());
        assert!(printed.contains("Demo.call(String[])"), "{printed}");
        assert!(!printed.contains("[Ljava/lang/String;"), "{printed}");
        assert!(
            printed.contains("JNI (native methods): left out on purpose"),
            "{printed}"
        );
        let report: Value = serde_json::from_str(&report_json(
            std::slice::from_ref(&finding),
            &Parents::new(),
        ))
        .expect("report JSON reads");
        assert!(
            report[0]["feature_line"]
                .as_str()
                .expect("feature line")
                .contains("JNI (native methods): left out on purpose")
        );
        let ordinary = Finding::unsupported(
            FindingKind::UnresolvedMethod {
                call_kind: CallKind::Virtual,
                owner: "java/lang/Math".to_owned(),
                name: "max".to_owned(),
                descriptor: "(II)I".to_owned(),
                missing_class: None,
            },
            finding.location.clone(),
        );
        assert!(
            format_finding(&ordinary, &Parents::new())
                .contains("Math.max(int, int) is not available")
        );
        let malformed = FindingKind::UnsupportedBootstrap {
            owner: "Demo".to_owned(),
            name: "bootstrap".to_owned(),
            descriptor: "(bad".to_owned(),
        };
        let printed = human_message(&malformed);
        assert!(printed.contains("(invalid signature)"), "{printed}");
    }

    #[test]
    fn one_letter_class_names_stay_classes_beside_arrays_and_primitives() {
        let finding = Finding::unsupported(
            FindingKind::NativeMethod {
                owner: "V".to_owned(),
                name: "show".to_owned(),
                descriptor: "(LI;LB;[LI;[LB;IB[I[B)V".to_owned(),
            },
            FindingLocation {
                class: "V".to_owned(),
                method_name: "main".to_owned(),
                method_descriptor: "([Ljava/lang/String;)V".to_owned(),
                bytecode_offset: Some(4),
                line: Some(1),
            },
        );
        let printed = format_finding(&finding, &Parents::new());
        assert!(
            printed.contains("V.show(I, B, I[], B[], int, byte, int[], byte[])"),
            "{printed}"
        );
        let report: Value = serde_json::from_str(&report_json(&[finding], &Parents::new()))
            .expect("report JSON reads");
        assert_eq!(report[0]["kind"]["descriptor"], "(LI;LB;[LI;[LB;IB[I[B)V");
    }

    /// The finding kinds that tests/public-surface.toml lists, which are all of them.
    fn public_kinds() -> BTreeSet<String> {
        let manifest: toml::Value =
            toml::from_str(include_str!("../../../tests/public-surface.toml"))
                .expect("surface parses");
        let approved = manifest["approved"].as_array().expect("approved entries");
        let kinds: BTreeSet<String> = approved
            .iter()
            .filter(|group| group["sort"].as_str() == Some("json"))
            .flat_map(|group| group["names"].as_array().expect("names"))
            .filter_map(|name| {
                let name = name.as_str().expect("a name is text");
                let kind = name.strip_prefix("FindingKind.")?.split('.').next()?;
                (kind != "type").then(|| kind.to_owned())
            })
            .collect();
        assert!(kinds.contains("UnresolvedMethod"), "{kinds:?}");
        kinds
    }

    /// `--explain` has one namespace, and a page that lists features would hide the finding or the
    /// feature of the same name.
    #[test]
    fn a_page_that_lists_features_shares_its_name_with_no_finding_and_no_feature() {
        for kind in public_kinds() {
            assert!(feature_lists(&kind).is_none(), "{kind} is also a finding");
        }
        for entry in catalog() {
            assert!(
                feature_lists(&entry.short).is_none(),
                "{} is also a feature",
                entry.short
            );
        }
    }

    #[test]
    fn every_public_finding_name_and_feature_cause_has_a_page() {
        let pages: BTreeSet<_> = PAGES.iter().map(|(name, _)| *name).collect();
        for kind in public_kinds() {
            assert!(
                pages.contains(kind.as_str()) || MULTI_CAUSE_KINDS.contains(&kind.as_str()),
                "no page for {kind}"
            );
        }
        for entry in catalog() {
            assert!(
                pages.contains(entry.short.as_str()),
                "no page for {}",
                entry.short
            );
        }
        assert!(pages.contains("MissingDependency"));
        assert!(pages.contains("MissingFromLibrary"));
    }
}
