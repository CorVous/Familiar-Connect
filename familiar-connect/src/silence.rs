//! Leaked-tool-call detection for LLM reply streams (subsystem 06).
//!
//! Models occasionally emit a tool call as plain assistant *text*
//! (`<invoke …`, `silent(…)`, `read_channel(…)`, `<tool_call …`,
//! `CALL:default_api:silent{…}`) instead of calling it. [`StreamGate`] catches that *mid-stream* — before the raw XML
//! reaches Discord or TTS (issue #109) — staying pending while the leading text
//! could still complete a leak token, and latching *speak* once every one is
//! ruled out. The confirmed-leak classification ([`classify_leading_leak`]) is
//! shared with the return-time strip guard in [`crate::tools::agentic`], the
//! single source of truth.
//!
//! Prefix-only: a stray `silent(` mid-reply is content, not a gate.
//!
//! There is no text sentinel for silence. A turn goes quiet by calling a tool
//! (a call that acts is silent unless it passes `silent: false`); `<silent>` in model
//! output is ordinary prose.

use std::sync::LazyLock;

use regex::Regex;

// ---------------------------------------------------------------------------
// Leaked-tool-call detection (shared with the return-time strip guard in
// `tools::agentic`; behaviour-pinned, ported verbatim)
// ---------------------------------------------------------------------------

static LEADING_INVOKE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*<(?:\w+:)?invoke\b").expect("valid regex"));
static INVOKE_NAME_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"<(?:\w+:)?invoke\b[^>]*\bname="([^"]+)""#).expect("valid regex")
});
/// `silent(…)`, and the brace form a local Qwen writes when it puts the call
/// in text: `silent {"reasoning": …}` (often with a newline before the brace).
static CALL_SILENT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*silent\s*[({]").expect("valid regex"));
/// The `silent` tool's arguments written out as the whole reply:
/// `{"reasoning": "…"}`, or an object leading with `"silent": true` (the
/// shared per-turn flag). Keyed on those two names so a reply that merely
/// opens with a brace stays prose.
static JSON_SILENT_ARGS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^\s*\{\s*"(?:reasoning"\s*:|silent"\s*:\s*true\b)"#).expect("valid regex")
});
/// A `<tool_call>` block (Qwen's native call template) that names `silent`.
static TOOL_CALL_SILENT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?s)^\s*<(?:\w+:)?tool_call\b[^>]*>.*?"name"\s*:\s*"silent""#)
        .expect("valid regex")
});
static CALL_TOOL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^\s*(read_channel|shift_focus)\s*\(").expect("valid regex"));
/// Gemini's text rendering of a function call it failed to emit as one:
/// `CALL:default_api:silent{…}` / `callable:default_api:silent{…}`. Captures
/// the tool name. Namespace and tool are identifiers and the arguments open
/// with a brace, so note-style prose (`Call: 10:30 (don't be late)`,
/// `Call: Sarah:Jones (work)`) stays prose.
static API_CALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*call(?:able)?:\s*[a-z_]\w*:([a-z_]\w*)\s*\{").expect("valid regex")
});
/// A lowercased prefix that could still grow into an [`API_CALL_RE`] match:
/// past the `call:` / `callable:` keyword, inside the namespace or tool name,
/// with no opening brace yet.
static API_CALL_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^call(?:able)?:\s*(?:[a-z_]\w*(?::(?:[a-z_]\w*\s*)?)?)?$").expect("valid regex")
});
static TOOL_CALL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*<(?:\w+:)?tool_call\b").expect("valid regex"));
/// A thought-channel marker Gemini leaks ahead of a reply, in either of the
/// two shapes seen live:
///
/// - bracketed: `[thought\n]`, behind at most one stray `?` (`?[thought\n]`;
///   U+FFFD covers the same stray byte decoded lossily). The whitespace before
///   the closing bracket is part of the leak's shape, so a bracketed aside she
///   writes herself (`[thought]`) stays prose.
/// - a line of its own: `thought`, behind up to two stray characters
///   other than whitespace or `[` (`hthought\n`, `<thought>\n`) or the
///   channel token it comes from
///   (`<|channel>thought\n`). The line break is part of the shape, so a reply
///   that opens with the word (`Thought so, umu.`) stays prose.
static LEADING_THOUGHT_MARKER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^\s*(?:[?\x{FFFD}]?\[thought\s+\]|(?:<\|?channel\|?>)?[^\s\[]{0,2}?thought>?[ \t]*\r?\n)\s*",
    )
    .expect("valid regex")
});
/// The bracketed marker's fixed opening, lowercased, for the still-streaming
/// check.
const THOUGHT_MARKER_OPEN: &str = "[thought";
/// The stray characters seen (or decoded) in front of the bracketed marker.
const THOUGHT_MARKER_STRAYS: [char; 2] = ['?', '\u{FFFD}'];
/// The marker word of the line-of-its-own shape.
const THOUGHT_WORD: &str = "thought";
/// Channel tokens the line-of-its-own marker can arrive behind, lowercased.
const THOUGHT_CHANNEL_TOKENS: [&str; 4] = ["<|channel|>", "<|channel>", "<channel|>", "<channel>"];
/// How many stray characters may precede the line-of-its-own marker.
const THOUGHT_LINE_MAX_STRAYS: usize = 2;

/// `content` without a leading leaked thought marker (`?[thought\n]`,
/// `hthought\n`).
///
/// The marker is never part of what she says: a reply behind it is the reply,
/// and a leaked tool call behind it is still a leaked tool call.
#[must_use]
pub fn strip_leading_thought_marker(content: &str) -> &str {
    LEADING_THOUGHT_MARKER_RE
        .find(content)
        .filter(|m| !is_thought_word_line(m.as_str()))
        .map_or(content, |m| &content[m.end()..])
}

/// Words that read as two strays in front of `thought`: a first line that is
/// only one of these is something she wrote (`Methought`), not the marker.
const THOUGHT_WORDS: [&str; 4] = ["methought", "bethought", "rethought", "unthought"];

/// Is the matched marker line really one of [`THOUGHT_WORDS`] on its own?
fn is_thought_word_line(marker: &str) -> bool {
    let word = marker.trim().trim_end_matches('>');
    THOUGHT_WORDS.iter().any(|w| word.eq_ignore_ascii_case(w))
}

/// Could `stripped` (left-trimmed, non-empty) still grow into a leading
/// thought marker? True while the marker could still complete in either
/// shape: for the bracketed one, a prefix of `[thought ` plus whitespace, with
/// or without the stray leading character, before the closing bracket; for
/// the line of its own, a first line with no line break yet that could still
/// read as the marker.
fn thought_marker_prefix_possible(stripped: &str) -> bool {
    let lc = stripped.to_ascii_lowercase();
    let after_stray = lc.strip_prefix(THOUGHT_MARKER_STRAYS);
    let bracketed = std::iter::once(lc.as_str())
        .chain(after_stray)
        .any(|candidate| {
            THOUGHT_MARKER_OPEN.starts_with(candidate)
                || candidate
                    .strip_prefix(THOUGHT_MARKER_OPEN)
                    .is_some_and(|rest| rest.chars().all(char::is_whitespace))
        });
    bracketed || thought_line_prefix_possible(&lc)
}

/// Could `lc` (lowercased, left-trimmed) still grow into the line-of-its-own
/// marker? Only while no line break has arrived: once one has,
/// [`LEADING_THOUGHT_MARKER_RE`] has either matched or ruled it out.
fn thought_line_prefix_possible(lc: &str) -> bool {
    if lc.contains('\n') {
        return false;
    }
    if THOUGHT_CHANNEL_TOKENS
        .iter()
        .any(|token| token.starts_with(lc))
    {
        return true;
    }
    let after_token = THOUGHT_CHANNEL_TOKENS
        .iter()
        .find_map(|token| lc.strip_prefix(token));
    std::iter::once(lc).chain(after_token).any(|candidate| {
        // Skip 0..=2 stray characters (never whitespace, never an opening
        // bracket: that is the bracketed shape), then the rest must be a
        // prefix of the word, or the word and only its closing tail.
        candidate
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(candidate.len()))
            .take(THOUGHT_LINE_MAX_STRAYS + 1)
            .take_while(|&i| {
                !candidate[..i]
                    .chars()
                    .any(|c| c.is_whitespace() || c == '[')
            })
            .any(|i| {
                let rest = &candidate[i..];
                THOUGHT_WORD.starts_with(rest)
                    || rest.strip_prefix(THOUGHT_WORD).is_some_and(|tail| {
                        let tail = tail.strip_prefix('>').unwrap_or(tail);
                        tail.chars().all(|c| matches!(c, ' ' | '\t' | '\r'))
                    })
            })
    })
}

/// Drops a leaked thought marker from the start of one streamed message.
///
/// For a path that hands deltas straight on (voice): the start of the message
/// is held back until a marker is either complete (dropped) or ruled out
/// (released untouched); after that every delta passes through. One filter per
/// assistant message — a turn that calls tools starts a fresh one for each
/// message the model writes.
#[derive(Debug, Default)]
pub struct ThoughtMarkerFilter {
    held: String,
    passed: bool,
}

impl ThoughtMarkerFilter {
    /// A filter for the start of a new message.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one streamed delta; returns the text to hand on (possibly empty
    /// while the start of the message is still being judged).
    pub fn feed(&mut self, delta: &str) -> String {
        if self.passed {
            return delta.to_owned();
        }
        self.held.push_str(delta);
        let trimmed = self.held.trim_start();
        if trimmed.is_empty() || thought_marker_prefix_possible(trimmed) {
            return String::new();
        }
        self.passed = true;
        let held = std::mem::take(&mut self.held);
        strip_leading_thought_marker(&held).to_owned()
    }

    /// The message ended: release whatever is still held (a marker that never
    /// closed is text after all) and reset for the next message.
    pub fn finish(&mut self) -> String {
        self.passed = false;
        std::mem::take(&mut self.held)
    }
}

/// Whether `content` leads with a leaked `<tool_call …>` block.
///
/// The template form the streaming gate suppresses but
/// [`classify_leading_leak`] leaves to it; for text that is delivered outside
/// the streaming gate's verdict.
#[must_use]
pub fn leads_with_tool_call_block(content: &str) -> bool {
    TOOL_CALL_RE.is_match(content)
}

/// A tool-call invocation the model leaked into plain assistant text,
/// classified by shape. Single source of truth for the return-time strip guard
/// ([`crate::tools::agentic`]) and the streaming [`StreamGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LeadingLeak {
    /// A leaked `<invoke>…</invoke>` block (optionally namespaced). `silent` is
    /// true when it names the `silent` tool.
    Invoke { silent: bool },
    /// A leaked function-call-style `silent(…)` string — honoured as silence.
    CallSilent,
    /// A leaked function-call-style `read_channel(…)` / `shift_focus(…)` string.
    CallTool,
    /// A leaked `CALL:<namespace>:<tool>{…}` string — the text form Gemini
    /// falls back to when it fails to emit a structured call. `silent` is true
    /// when it names the `silent` tool.
    ApiCall { silent: bool },
    /// The `silent` tool's JSON arguments leaked as the reply itself
    /// (`{"reasoning": …}`) — honoured as silence.
    JsonSilentArgs,
    /// A leaked `<tool_call>…</tool_call>` block, the template form a local
    /// model writes when its call is not parsed. `silent` is true when the
    /// block names the `silent` tool.
    ToolCallBlock { silent: bool },
}

/// Classify a leaked tool call that *leads* `content`; `None` when `content`
/// does not begin with a recognised leak token. A stray mention mid-prose is
/// content, so only a leading match counts.
pub(crate) fn classify_leading_leak(content: &str) -> Option<LeadingLeak> {
    if LEADING_INVOKE_RE.is_match(content) {
        let silent = INVOKE_NAME_RE
            .captures_iter(content)
            .any(|c| &c[1] == "silent");
        Some(LeadingLeak::Invoke { silent })
    } else if CALL_SILENT_RE.is_match(content) {
        Some(LeadingLeak::CallSilent)
    } else if CALL_TOOL_RE.is_match(content) {
        Some(LeadingLeak::CallTool)
    } else if JSON_SILENT_ARGS_RE.is_match(content) {
        Some(LeadingLeak::JsonSilentArgs)
    } else if TOOL_CALL_RE.is_match(content) {
        Some(LeadingLeak::ToolCallBlock {
            silent: TOOL_CALL_SILENT_RE.is_match(content),
        })
    } else {
        API_CALL_RE.captures(content).map(|c| LeadingLeak::ApiCall {
            silent: c[1].eq_ignore_ascii_case("silent"),
        })
    }
}

// ---------------------------------------------------------------------------
// Streaming leak + silent gate (voice path)
// ---------------------------------------------------------------------------

/// The latched decision of a [`StreamGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamDecision {
    /// Not enough leading text yet to decide.
    Pending,
    /// Genuine prose — open the speak path.
    Speak,
    /// The reply led with a leaked `silent` call — stay silent.
    Silent,
    /// The reply led with a leaked non-silent tool call — suppress to empty.
    Suppress,
}

/// Streaming gate for the reply paths that stream straight out (voice TTS, the
/// tool-less text path).
///
/// A naive prefix check latches *speak* the moment a leading `<invoke …`
/// diverges at the second char — so a leaked tool-call block reaches TTS before
/// the return-time guard runs (issue #109). `StreamGate` stays *pending* while
/// the leading text could still complete a leak token (handling a token split
/// across delta boundaries), latches *silent* / *suppress* on a confirmed leak,
/// and only latches *speak* once every leak token is ruled out.
#[derive(Debug, Default)]
pub struct StreamGate {
    buf: String,
    decided: Option<StreamDecision>,
}

impl StreamGate {
    /// A fresh, undecided gate.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The latched decision, or `None` while pending.
    #[must_use]
    pub const fn decided(&self) -> Option<StreamDecision> {
        self.decided
    }

    const fn latch(&mut self, decision: StreamDecision) -> StreamDecision {
        self.decided = Some(decision);
        decision
    }

    /// Feed one streamed delta; returns the (possibly newly latched) decision.
    /// The decision **latches** — later calls return it and ignore their
    /// argument.
    pub fn feed(&mut self, delta: &str) -> StreamDecision {
        if let Some(decided) = self.decided {
            return decided;
        }
        self.buf.push_str(delta);
        let trimmed = self.buf.trim_start();
        if trimmed.is_empty() {
            return StreamDecision::Pending;
        }
        // A leaked thought marker is not content: judge what follows it, and
        // wait while the marker itself is still arriving.
        let stripped = strip_leading_thought_marker(trimmed);
        if stripped.is_empty() || thought_marker_prefix_possible(trimmed) {
            return StreamDecision::Pending;
        }
        // Confirmed leaked tool call (shared classifier). A leaked `<invoke …`
        // latches before its `name="…"` attribute has fully streamed; for the
        // voice path suppress and silent are the same outcome (no audio, no
        // persisted turn), so an as-yet-unnamed invoke latches suppress.
        // A `<tool_call …>` block latches the same way: its tool name streams
        // after the opening tag, so mid-stream it is suppress, and the
        // return-time strip settles whether it was `silent`.
        if let Some(leak) = classify_leading_leak(stripped) {
            let decision = match leak {
                LeadingLeak::Invoke { silent: true }
                | LeadingLeak::ApiCall { silent: true }
                | LeadingLeak::ToolCallBlock { silent: true }
                | LeadingLeak::CallSilent
                | LeadingLeak::JsonSilentArgs => StreamDecision::Silent,
                LeadingLeak::Invoke { silent: false }
                | LeadingLeak::ApiCall { silent: false }
                | LeadingLeak::ToolCallBlock { silent: false }
                | LeadingLeak::CallTool => StreamDecision::Suppress,
            };
            return self.latch(decision);
        }
        // Undecided: stay pending while the prefix could still complete a leak
        // token, otherwise it is genuine prose.
        if leak_prefix_possible(stripped) {
            StreamDecision::Pending
        } else {
            self.latch(StreamDecision::Speak)
        }
    }
}

/// Could `stripped` (left-trimmed, non-empty) still grow into a confirmed leak
/// token? Conservative by design: it must never rule out a genuine leak prefix
/// (that would let a leak reach TTS); ruling out prose a few chars late only
/// costs a little time-to-first-audio.
fn leak_prefix_possible(stripped: &str) -> bool {
    if let Some(after) = stripped.strip_prefix('{') {
        return json_silent_args_prefix_possible(after);
    }
    stripped
        .strip_prefix('<')
        .map_or_else(|| call_prefix_possible(stripped), xml_prefix_possible)
}

/// Whether `after` (the text after a leading `{`) could still complete
/// [`JSON_SILENT_ARGS_RE`]: a first key of `reasoning`, or `silent` with the
/// value `true`. Anything else that opens with a brace is prose.
fn json_silent_args_prefix_possible(after: &str) -> bool {
    let after = after.trim_start();
    if after.is_empty() {
        return true;
    }
    let Some(key) = after.strip_prefix('"') else {
        return false;
    };
    // Still typing the key.
    if "reasoning".starts_with(key) || "silent".starts_with(key) {
        return true;
    }
    // `"reasoning"` then optional space: the colon completes the match.
    if let Some(rest) = key.strip_prefix("reasoning\"") {
        return rest.trim_start().is_empty();
    }
    // `"silent"` then `: true`, still arriving.
    let Some(rest) = key.strip_prefix("silent\"") else {
        return false;
    };
    let rest = rest.trim_start();
    rest.is_empty()
        || rest
            .strip_prefix(':')
            .is_some_and(|v| "true".starts_with(v.trim_start()))
}

/// XML-family prefixes: `<[ns:]invoke`, `<[ns:]tool_call`.
fn xml_prefix_possible(after: &str) -> bool {
    local_name_possible(after, "invoke") || local_name_possible(after, "tool_call")
}

/// Whether `after` (the text after a leading `<`) could still complete
/// `<[ns:]local…` for the given local name.
fn local_name_possible(after: &str, local: &str) -> bool {
    if prefix_compatible(after, local) {
        return true;
    }
    if let Some((ns, rest)) = after.split_once(':') {
        return is_xml_name(ns) && prefix_compatible(rest, local);
    }
    // Namespace still being typed (no colon yet): any XML-name-so-far could be
    // a namespace that will be followed by `:local`.
    is_xml_name(after)
}

/// Call-style prefixes: `silent(`, `read_channel(`, `shift_focus(`, and the
/// `call:<namespace>:<tool>{` / `callable:…` form.
fn call_prefix_possible(stripped: &str) -> bool {
    let lc = stripped.to_ascii_lowercase();
    ["silent", "read_channel", "shift_focus"]
        .iter()
        .any(|name| call_name_possible(&lc, name))
        || api_call_prefix_possible(&lc)
}

/// Whether the lowercased `lc` could still complete `call:<namespace>:<tool>{`
/// or its `callable:` spelling: still typing the keyword, or past it and inside
/// the namespace or tool name.
fn api_call_prefix_possible(lc: &str) -> bool {
    "callable:".starts_with(lc) || API_CALL_PREFIX_RE.is_match(lc)
}

/// Whether the lowercased `lc` could still complete `name` (optionally followed
/// by whitespace before the `(`).
fn call_name_possible(lc: &str, name: &str) -> bool {
    if name.starts_with(lc) {
        return true;
    }
    lc.strip_prefix(name)
        .is_some_and(|rest| rest.chars().all(char::is_whitespace))
}

/// `a` is a prefix of `b`, or `b` a prefix of `a` — either can still grow into
/// the other.
fn prefix_compatible(a: &str, b: &str) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

/// A non-empty XML-name-so-far: starts with a letter/underscore, then
/// letters/digits/`_`/`-`. Bounds the namespace hypothesis so digit- or
/// symbol-leading content (`<3`, `<smiles>`) is ruled out promptly.
fn is_xml_name(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

#[cfg(test)]
mod tests {
    use super::{
        LeadingLeak, StreamDecision, StreamGate, ThoughtMarkerFilter, classify_leading_leak,
        strip_leading_thought_marker,
    };

    /// Feed a delta sequence through a fresh gate and return the final decision.
    fn gate_run(deltas: &[&str]) -> StreamDecision {
        let mut g = StreamGate::new();
        let mut last = StreamDecision::Pending;
        for d in deltas {
            last = g.feed(d);
        }
        last
    }

    // -- classify_leading_leak (shared with the return-time strip guard) -----

    #[test]
    fn classify_invoke_silent_vs_nonsilent() {
        assert_eq!(
            classify_leading_leak("<invoke name=\"silent\">x</invoke>"),
            Some(LeadingLeak::Invoke { silent: true })
        );
        assert_eq!(
            classify_leading_leak("<invoke name=\"read_channel\">x</invoke>"),
            Some(LeadingLeak::Invoke { silent: false })
        );
        assert_eq!(
            classify_leading_leak("<ns:invoke name=\"silent\">x</ns:invoke>"),
            Some(LeadingLeak::Invoke { silent: true })
        );
    }

    #[test]
    fn classify_call_style_and_none() {
        assert_eq!(
            classify_leading_leak("Silent(reasoning=\"x\")"),
            Some(LeadingLeak::CallSilent)
        );
        assert_eq!(
            classify_leading_leak("read_channel(limit=10)"),
            Some(LeadingLeak::CallTool)
        );
        assert_eq!(classify_leading_leak("Let me invoke my wit."), None);
    }

    /// The two text forms Gemini has produced in place of a structured call.
    #[test]
    fn classify_api_call_text_forms() {
        assert_eq!(
            classify_leading_leak("CALL:default_api:silent{reasoning:the bit can rest.}"),
            Some(LeadingLeak::ApiCall { silent: true })
        );
        assert_eq!(
            classify_leading_leak(" callable:default_api:silent{reasoning:x"),
            Some(LeadingLeak::ApiCall { silent: true })
        );
        assert_eq!(
            classify_leading_leak("call:default_api:shift_focus{channel_id:\"42\"}"),
            Some(LeadingLeak::ApiCall { silent: false })
        );
        // Only a leading call counts, and only with the namespaced shape.
        assert_eq!(
            classify_leading_leak("She wrote CALL:default_api:silent{x} again."),
            None
        );
        assert_eq!(classify_leading_leak("Call: me later {maybe}"), None);
        assert_eq!(classify_leading_leak("Callable: yes, any time."), None);
    }

    /// Notes that lead with `Call:` and carry a time, a number or a name are
    /// prose: the namespace and tool must be identifiers, opened by a brace.
    #[test]
    fn classify_call_led_notes_are_prose() {
        for prose in [
            "Call: 10:30 (don't be late)",
            "Call:555:1234(home)",
            "CALL: 911:now {seriously}",
            "Call: Sarah:Jones (work)",
            "call:default_api:silent(reasoning=x)",
        ] {
            assert_eq!(classify_leading_leak(prose), None, "{prose}");
            assert_eq!(gate_run(&[prose]), StreamDecision::Speak, "{prose}");
        }
    }

    /// A whole reply that is only a prefix of the call shape never resolves;
    /// the gate reports Pending and the caller treats the reply as speech.
    #[test]
    fn gate_reply_that_is_only_a_call_prefix_stays_pending() {
        for prose in ["Call", "Callable", "Call:", "Call: Sarah", "call:mom"] {
            assert_eq!(gate_run(&[prose]), StreamDecision::Pending, "{prose}");
        }
    }

    // -- leaked thought marker ----------------------------------------------

    #[test]
    fn thought_marker_is_stripped_only_when_it_leads() {
        assert_eq!(strip_leading_thought_marker("?[thought\n]Hello."), "Hello.");
        assert_eq!(
            strip_leading_thought_marker("[thought\n]\nHello."),
            "Hello."
        );
        assert_eq!(
            strip_leading_thought_marker("  \u{FFFD}[Thought ] Hello."),
            "Hello."
        );
        assert_eq!(strip_leading_thought_marker("?[thought\n]"), "");
        for prose in [
            "Hello there.",
            "A [thought\n] mid-sentence stays.",
            "?? [thought\n] after two stray characters stays.",
            "[thoughtful] of you.",
            // Her own bracketed aside, and a marker shape never seen leaked.
            "[thought] Hm, umu.",
            "[thoughts ] Hm, umu.",
            "x[thought\n]Hello.",
        ] {
            assert_eq!(strip_leading_thought_marker(prose), prose);
        }
    }

    /// The line-of-its-own shape seen live on 2026-11-21:
    /// `hthought\nYielding the last piece of pancake…`.
    #[test]
    fn thought_line_marker_is_stripped_only_when_it_leads() {
        let live = "hthought\nYielding the last piece of pancake to the bunny's father, umu.";
        assert_eq!(
            strip_leading_thought_marker(live),
            "Yielding the last piece of pancake to the bunny's father, umu."
        );
        for (leak, reply) in [
            ("thought\nHello.", "Hello."),
            ("Thought\r\n\nHello.", "Hello."),
            ("  ?thought \nHello.", "Hello."),
            ("<thought>\nHello.", "Hello."),
            ("<|channel>thought\nHello.", "Hello."),
            ("<|channel|>thought\nHello.", "Hello."),
            ("\u{d560}thought\nHello.", "Hello."),
            ("hthought\n", ""),
        ] {
            assert_eq!(strip_leading_thought_marker(leak), reply, "{leak:?}");
        }
        for prose in [
            "Thought so, umu.",
            "thought.\nHello.",
            "thoughts\nHello.",
            "A thought\nmid-reply stays.",
            "Afterthought\nHello.",
            "abcthought\nHello.",
            "h thought\nHello.",
            "Hello.\nthought\nHello.",
            "hthought",
            "thought\r\r\nHello.",
            "<|channel>\nHello.",
            "Methought\nthe bunny was asleep, umu.",
            "BETHOUGHT \nHello.",
        ] {
            assert_eq!(strip_leading_thought_marker(prose), prose, "{prose:?}");
        }
    }

    #[test]
    fn gate_thought_line_marker_then_prose_speaks() {
        let reply = "hthought\nYielding the last piece of pancake, umu.";
        let mut g = StreamGate::new();
        let mut decided = StreamDecision::Pending;
        for c in reply.chars() {
            decided = g.feed(&c.to_string());
            if decided != StreamDecision::Pending {
                break;
            }
        }
        assert_eq!(decided, StreamDecision::Speak);
        assert_eq!(
            gate_run(&["hthou", "ght\n", "Hello."]),
            StreamDecision::Speak
        );
        assert_eq!(
            gate_run(&["hthought\nCALL:default_api:silent{reasoning: x"]),
            StreamDecision::Silent
        );
        // A reply of two characters could still be the strays in front of the
        // marker, so it waits for a third; ordinary openings are judged after
        // at most a couple of characters.
        assert_eq!(gate_run(&["Hm"]), StreamDecision::Pending);
        assert_eq!(gate_run(&["Hm, umu."]), StreamDecision::Speak);
        assert_eq!(gate_run(&["Thought so, umu."]), StreamDecision::Speak);
    }

    #[test]
    fn filter_drops_a_line_marker_however_it_is_split() {
        let reply = "hthought\nYielding the last piece of pancake, umu.";
        let want = "Yielding the last piece of pancake, umu.";
        assert_eq!(filter_run(&[reply]), want);
        assert_eq!(
            filter_run(&[
                "h",
                "thou",
                "ght",
                "\n",
                "Yielding",
                " the last piece of pancake, umu."
            ]),
            want
        );
        let by_char: Vec<String> = reply.chars().map(String::from).collect();
        let by_char: Vec<&str> = by_char.iter().map(String::as_str).collect();
        assert_eq!(filter_run(&by_char), want);
        let mut f = ThoughtMarkerFilter::new();
        for part in ["<|chan", "nel>", "thought", "\n"] {
            assert_eq!(f.feed(part), "", "{part:?}");
        }
        assert_eq!(f.feed("Hello."), "Hello.");
        for text in ["Thought so, umu.", "Hm.", "hthought", "Ok"] {
            assert_eq!(filter_run(&[text]), text, "{text}");
            let by_char: Vec<String> = text.chars().map(String::from).collect();
            let by_char: Vec<&str> = by_char.iter().map(String::as_str).collect();
            assert_eq!(filter_run(&by_char), text, "{text} by char");
        }
    }

    /// The burst seen live: the marker, then a `silent` call written as text.
    #[test]
    fn gate_thought_marker_then_leaked_silent_call_is_silent() {
        let leak = "?[thought\n]CALL:default_api:silent{reasoning: nobody addressed her}";
        assert_eq!(gate_run(&[leak]), StreamDecision::Silent);
        assert_eq!(
            gate_run(&[
                "?[thou",
                "ght\n",
                "]CALL:default_",
                "api:silent{reasoning: x"
            ]),
            StreamDecision::Silent
        );
        let mut g = StreamGate::new();
        let mut decided = StreamDecision::Pending;
        for c in leak.chars() {
            let d = g.feed(&c.to_string());
            assert_ne!(d, StreamDecision::Speak, "opened on a prefix");
            decided = d;
        }
        assert_eq!(decided, StreamDecision::Silent);
    }

    /// The marker ahead of an ordinary reply: the gate waits out the marker
    /// and opens on the reply.
    #[test]
    fn gate_thought_marker_then_prose_speaks() {
        let mut g = StreamGate::new();
        assert_eq!(g.feed("?[thought"), StreamDecision::Pending);
        assert_eq!(g.feed("\n]"), StreamDecision::Pending);
        assert_eq!(
            g.feed("Then keep your matches away."),
            StreamDecision::Speak
        );
    }

    /// Run `deltas` through a fresh [`ThoughtMarkerFilter`], end of message
    /// included; returns what it handed on.
    fn filter_run(deltas: &[&str]) -> String {
        let mut f = ThoughtMarkerFilter::new();
        let mut out: String = deltas.iter().map(|d| f.feed(d)).collect();
        out.push_str(&f.finish());
        out
    }

    #[test]
    fn filter_drops_a_leading_marker_however_it_is_split() {
        let reply = "?[thought\n]Then keep your matches away.";
        assert_eq!(filter_run(&[reply]), "Then keep your matches away.");
        assert_eq!(
            filter_run(&[
                "?",
                "[thou",
                "ght",
                "\n",
                "]",
                "Then keep",
                " your matches away."
            ]),
            "Then keep your matches away."
        );
        let by_char: Vec<String> = reply.chars().map(String::from).collect();
        let by_char: Vec<&str> = by_char.iter().map(String::as_str).collect();
        assert_eq!(filter_run(&by_char), "Then keep your matches away.");
        // Nothing of the marker is handed on while it is still arriving.
        let mut f = ThoughtMarkerFilter::new();
        for part in ["?", "[thought", "\n", "]"] {
            assert_eq!(f.feed(part), "", "{part:?}");
        }
        assert_eq!(f.feed("Hello."), "Hello.");
    }

    #[test]
    fn filter_leaves_everything_else_untouched() {
        for text in [
            "Hello there.",
            "  leading space kept.",
            "? What was that",
            "[the harpy laughs] Hm.",
            "[thought] her own aside.",
            "?",
            "[thought",
            "Mid-reply ?[thought\n] stays.",
        ] {
            assert_eq!(filter_run(&[text]), text, "{text}");
            let by_char: Vec<String> = text.chars().map(String::from).collect();
            let by_char: Vec<&str> = by_char.iter().map(String::as_str).collect();
            assert_eq!(filter_run(&by_char), text, "{text} by char");
        }
    }

    /// One filter serves a whole turn: after `finish` it judges the start of
    /// the next message afresh.
    #[test]
    fn filter_judges_each_message_afresh() {
        let mut f = ThoughtMarkerFilter::new();
        assert_eq!(f.feed("?[thought\n]One."), "One.");
        assert_eq!(f.finish(), "");
        assert_eq!(f.feed("?[thought\n]"), "");
        assert_eq!(f.feed("Two."), "Two.");
        assert_eq!(f.finish(), "");
    }

    #[test]
    fn gate_bracket_led_prose_speaks() {
        assert_eq!(gate_run(&["[the harpy laughs]"]), StreamDecision::Speak);
        assert_eq!(gate_run(&["?! what was that"]), StreamDecision::Speak);
        assert_eq!(gate_run(&["[thoughtful pause] Hm."]), StreamDecision::Speak);
        assert_eq!(
            gate_run(&["[thought] her own aside."]),
            StreamDecision::Speak
        );
        assert_eq!(gate_run(&["I", " see."]), StreamDecision::Speak);
    }

    // -- StreamGate ----------------------------------------------------------

    #[test]
    fn gate_leaked_invoke_read_channel_split_across_deltas_suppresses() {
        // The exact issue #109 scenario: a leaked `<invoke …` streamed as
        // CONTENT, split across delta boundaries, must never open the gate. It
        // stays pending until the opening tag completes, then latches suppress.
        let mut g = StreamGate::new();
        assert_eq!(g.feed("<in"), StreamDecision::Pending);
        assert_eq!(
            g.feed("voke name=\"read_channel\">"),
            StreamDecision::Suppress
        );
        // Latches: a later delta cannot re-open it.
        assert_eq!(
            g.feed("<param>10</param></invoke>"),
            StreamDecision::Suppress
        );
    }

    #[test]
    fn gate_leaked_namespaced_invoke_suppresses() {
        assert_eq!(
            gate_run(&["<invoke name=\"read_channel\">"]),
            StreamDecision::Suppress
        );
    }

    #[test]
    fn gate_leaked_call_silent_is_silent() {
        assert_eq!(
            gate_run(&["silent(", "reasoning=x)"]),
            StreamDecision::Silent
        );
    }

    #[test]
    fn gate_leaked_call_tool_suppresses() {
        assert_eq!(
            gate_run(&["read_channel(limit=10)"]),
            StreamDecision::Suppress
        );
    }

    #[test]
    fn gate_leaked_api_call_silent_is_silent() {
        assert_eq!(
            gate_run(&["CALL:default_api:silent{reasoning:the bit can rest.}"]),
            StreamDecision::Silent
        );
        assert_eq!(
            gate_run(&[" call", "able:default", "_api:sil", "ent{reasoning:x"]),
            StreamDecision::Silent
        );
    }

    #[test]
    fn gate_leaked_api_call_tool_suppresses() {
        assert_eq!(
            gate_run(&["CALL:default_api:shift_focus{channel_id:\"42\"}"]),
            StreamDecision::Suppress
        );
    }

    #[test]
    fn gate_char_by_char_leaked_api_call_never_speaks() {
        for leak in [
            "CALL:default_api:silent{reasoning: the bit can rest}",
            "callable:default_api:silent{reasoning: the bit can rest}",
        ] {
            let mut g = StreamGate::new();
            let mut decided = StreamDecision::Pending;
            for c in leak.chars() {
                let d = g.feed(&c.to_string());
                assert_ne!(d, StreamDecision::Speak, "opened on prefix of {leak}");
                decided = d;
            }
            assert_eq!(decided, StreamDecision::Silent);
        }
    }

    #[test]
    fn gate_call_led_prose_speaks() {
        assert_eq!(
            gate_run(&["Call me when the kettle is on."]),
            StreamDecision::Speak
        );
        assert_eq!(
            gate_run(&["Callable at any hour, that one."]),
            StreamDecision::Speak
        );
        assert_eq!(
            gate_run(&["Call: the harpy answers, eventually."]),
            StreamDecision::Speak
        );
        assert_eq!(gate_run(&["Calm down."]), StreamDecision::Speak);
    }

    #[test]
    fn gate_leaked_tool_call_tag_suppresses() {
        assert_eq!(
            gate_run(&["<tool_call>", "{...}"]),
            StreamDecision::Suppress
        );
    }

    #[test]
    fn gate_normal_prose_speaks() {
        assert_eq!(gate_run(&["Hello there!"]), StreamDecision::Speak);
        assert_eq!(gate_run(&["Sure, one moment."]), StreamDecision::Speak);
    }

    #[test]
    fn gate_mid_prose_invoke_untouched_speaks() {
        // `<invoke>` only gates when it *leads*; a mention mid-reply is content.
        assert_eq!(
            gate_run(&["Let me invoke my legendary wit."]),
            StreamDecision::Speak
        );
    }

    #[test]
    fn gate_false_positive_guards_speak() {
        // Legit `<`-leading content must not be mistaken for a leak.
        assert_eq!(gate_run(&["<3 you all"]), StreamDecision::Speak);
        assert_eq!(gate_run(&["<smiles>"]), StreamDecision::Speak);
        assert_eq!(gate_run(&["*whispers* hello"]), StreamDecision::Speak);
        assert_eq!(gate_run(&["<html> tag talk"]), StreamDecision::Speak);
    }

    #[test]
    fn gate_word_prefixes_resolve_to_speak() {
        // `silence`/`read the …` share a prefix with a call token but diverge.
        assert_eq!(gate_run(&["silence is golden"]), StreamDecision::Speak);
        assert_eq!(gate_run(&["read the docs, please"]), StreamDecision::Speak);
    }

    #[test]
    fn gate_char_by_char_leaked_invoke_never_speaks() {
        // Streamed one char at a time, the gate must never pass through Speak.
        let mut g = StreamGate::new();
        let mut decided = StreamDecision::Pending;
        for c in "<invoke name=\"read_channel\">".chars() {
            let d = g.feed(&c.to_string());
            assert_ne!(d, StreamDecision::Speak, "opened on prefix");
            decided = d;
        }
        assert_eq!(decided, StreamDecision::Suppress);
    }

    #[test]
    fn gate_leading_whitespace_then_leaked_silent_call() {
        let mut g = StreamGate::new();
        assert_eq!(g.feed("   "), StreamDecision::Pending);
        assert_eq!(g.feed("silent(reasoning=x)"), StreamDecision::Silent);
    }
}

/// Leak shapes a local Qwen writes when a `silent` call lands in the text.
#[cfg(test)]
mod local_model_leak_tests {
    use super::*;

    fn gate_run(deltas: &[&str]) -> StreamDecision {
        let mut g = StreamGate::new();
        let mut last = StreamDecision::Pending;
        for d in deltas {
            last = g.feed(d);
        }
        last
    }

    #[test]
    fn classify_brace_form_silent_call() {
        for leak in [
            "silent{\"reasoning\": \"x\"}",
            "silent\n{\n  \"reasoning\": \"not for me\"\n}",
            "  Silent {",
        ] {
            assert_eq!(
                classify_leading_leak(leak),
                Some(LeadingLeak::CallSilent),
                "{leak:?}"
            );
        }
    }

    #[test]
    fn classify_bare_silent_arguments() {
        for leak in [
            "{\"reasoning\": \"Directly addressed.\", \"silent\": true}",
            "{ \"reasoning\":\"x\"}",
            "{\n  \"silent\": true,\n  \"reasoning\": \"x\"\n}",
            "{\"silent\":true}",
        ] {
            assert_eq!(
                classify_leading_leak(leak),
                Some(LeadingLeak::JsonSilentArgs),
                "{leak:?}"
            );
        }
    }

    #[test]
    fn brace_led_prose_and_other_json_stay_content() {
        for prose in [
            "{shrugs} Leave the pot until morning, umu.",
            "{\"channel_id\": \"123\"}",
            "{\"silent\": false, \"reasoning\": \"x\"}",
            "{\"silently\": true}",
            "{\"reasoning_notes\": 1}",
            "Silent nights suit me, umu.",
            "Silence {is} golden.",
        ] {
            assert_eq!(classify_leading_leak(prose), None, "{prose:?}");
        }
    }

    #[test]
    fn classify_tool_call_block_names_the_tool() {
        assert_eq!(
            classify_leading_leak(
                "<tool_call>\n{\"name\": \"silent\", \"arguments\": {\"reasoning\": \"x\"}}\n</tool_call>"
            ),
            Some(LeadingLeak::ToolCallBlock { silent: true })
        );
        assert_eq!(
            classify_leading_leak("<tool_call>{\"name\": \"read_channel\"}</tool_call>"),
            Some(LeadingLeak::ToolCallBlock { silent: false })
        );
        // The name has not streamed yet.
        assert_eq!(
            classify_leading_leak("<tool_call>"),
            Some(LeadingLeak::ToolCallBlock { silent: false })
        );
    }

    #[test]
    fn gate_brace_form_split_across_deltas_is_silent() {
        assert_eq!(
            gate_run(&["sil", "ent", "\n", "{", "\"reasoning\""]),
            StreamDecision::Silent
        );
        // Still a prefix of the call: no decision yet.
        assert_eq!(gate_run(&["silent", "\n"]), StreamDecision::Pending);
    }

    #[test]
    fn gate_bare_arguments_split_across_deltas_is_silent() {
        assert_eq!(
            gate_run(&["{", "\"reas", "oning\"", ": \"x\"}"]),
            StreamDecision::Silent
        );
        assert_eq!(
            gate_run(&["{\n  \"sil", "ent\" ", ": tr", "ue}"]),
            StreamDecision::Silent
        );
        for pending in [
            &["{"][..],
            &["{", " \"rea"],
            &["{\"reasoning\""],
            &["{\"silent\"", " :"],
            &["{\"silent\": tr"],
        ] {
            assert_eq!(gate_run(pending), StreamDecision::Pending, "{pending:?}");
        }
    }

    #[test]
    fn gate_brace_led_prose_speaks() {
        assert_eq!(gate_run(&["{", "shrugs} Fine."]), StreamDecision::Speak);
        assert_eq!(gate_run(&["{\"channel_id\""]), StreamDecision::Speak);
        assert_eq!(gate_run(&["{\"silent\": f"]), StreamDecision::Speak);
        assert_eq!(gate_run(&["{\"silently"]), StreamDecision::Speak);
        assert_eq!(
            gate_run(&["Silent", " nights suit me."]),
            StreamDecision::Speak
        );
    }

    #[test]
    fn gate_tool_call_block_is_never_spoken() {
        // The gate latches on the first delta that settles the shape: a block
        // whose name arrives later stays Suppress, one that names `silent` in
        // the same delta is Silent. Either way nothing is spoken; the
        // return-time strip settles what the turn records.
        assert_eq!(gate_run(&["<tool", "_call>"]), StreamDecision::Suppress);
        assert_eq!(
            gate_run(&["<tool_call>", "{\"name\": \"silent\"}"]),
            StreamDecision::Suppress
        );
        assert_eq!(
            gate_run(&["<tool_call>{\"name\": \"silent\"}"]),
            StreamDecision::Silent
        );
    }
}
