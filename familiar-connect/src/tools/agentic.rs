//! Agentic tool-execution loop (subsystem 08). Named `agentic` because
//! `loop` is a Rust keyword.
//!
//! Drives [`LlmClient::stream_completion`] through one or more iterations: stream
//! deltas, accumulate `content` + `tool_calls`, execute tools, append results,
//! re-call. Terminates when the model returns no tool calls or `max_iterations`
//! is reached. A leak guard strips tool-calls the model occasionally emits as
//! plain text (they would otherwise ship to the user / seed a mimicry cascade);
//! a leaked `silent` call is honoured as silence.
//!
//! **Silence is the default of a tool call that acts.** A turn that called such
//! a tool is silent unless some call passed `silent: false`
//! ([`calls_opt_into_speech`]) — the model declares "and say something" the same
//! way it declares any other argument, so a model that only calls tools never
//! has to invent a reply.
//!
//! **A look-first tool is the exception** ([`Tool::look_first`]: `shift_focus`,
//! `read_channel`, `view_image` in the text registry). Its result is what the
//! model must see before it can know whether to answer, so the opt-in would
//! have to be given blind — and a reply written after the look was thrown
//! away. Calling one does not silence the turn ([`calls_default_to_silence`]):
//! text after the result is the reply; `silent()`, an explicit `silent: true`,
//! or writing nothing stays quiet. Text written in the *same* message as a
//! look-first call was said before the look: it is handed to
//! [`AgenticHooks::on_earlier_text`] at once, ahead of the handlers, with the
//! channel the turn stood in then — a remark made before `shift_focus` belongs
//! to the channel being left — and kept in [`AgenticResult::earlier`]. It
//! counts as said only while the turn can still speak: once an earlier call
//! has silenced the turn, text beside a later look stays unsaid too.

use std::collections::BTreeMap;
use std::sync::LazyLock;
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use regex::Regex;
use serde_json::{Value, json};

use crate::llm::{Content, LlmClient, LlmDelta, Message};
use crate::log_style as ls;
use crate::silence::{
    LeadingLeak, classify_leading_leak, leads_with_tool_call_block, strip_leading_thought_marker,
};
use crate::tools::registry::{
    Tool, ToolContext, ToolOutput, ToolRegistry, asks_for_silence, opts_into_speech,
};
use crate::tools::silent::SILENT_RESULT;

// Re-exported here so callers can reach it from the `tools::agentic` path.
pub use crate::tools::registry::serialize_image_result;

/// Library-default iteration cap.
pub const DEFAULT_MAX_ITERATIONS: usize = 5;

/// Text the model wrote in the same message as a look-first call — said
/// *before* it looked, so it belongs to wherever the turn stood at that moment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EarlierText {
    /// The text (leak-guarded, non-blank).
    pub text: String,
    /// The channel `shift_focus` had already moved this turn to when the text
    /// was written; `None` while the turn is still where it was triggered.
    pub shifted_to: Option<i64>,
}

/// Outcome of an [`agentic_loop`] run.
#[derive(Debug, Clone)]
pub struct AgenticResult {
    /// Text written ahead of look-first calls while the turn could still
    /// speak, oldest first. Chronologically it precedes
    /// [`final_content`](Self::final_content) and never repeats in it, and it
    /// stands whatever the turn did afterwards — [`is_silent`](Self::is_silent)
    /// speaks only for the final text.
    pub earlier: Vec<EarlierText>,
    /// Final assistant text (leak-guarded).
    pub final_content: String,
    /// Iterations run.
    pub iterations: usize,
    /// Total tool calls attempted.
    pub tool_calls_made: usize,
    /// The full transcript (a snapshot of `messages` at return).
    pub transcript: Vec<Message>,
    /// Set when the final text stays unsaid: a `silent` tool (or leaked `silent`
    /// call), or a silencing tool call ([`calls_default_to_silence`]) with no
    /// `silent: false` opt-in.
    pub is_silent: bool,
}

/// Streaming / iteration callbacks the responders (06) implement; defaults are
/// no-ops so tests and simple callers pass `None`.
#[async_trait]
pub trait AgenticHooks: Send + Sync {
    /// Awaited per streamed [`LlmDelta`] (responders stream to TTS/Discord).
    async fn on_delta(&self, _delta: &LlmDelta) {}
    /// Awaited after the assistant message is built but before any handler runs
    /// (voice filler-phrase hook), only when tool calls exist.
    async fn on_before_tools(&self, _assistant: &Message) {}
    /// Awaited when the model wrote text in the same message as a look-first
    /// call, before any handler runs — so a `shift_focus` in that message has
    /// not moved the turn yet (the text responder posts it here).
    ///
    /// Return `true` once the text is delivered and recorded; the assistant
    /// message [`on_iteration_end`](Self::on_iteration_end) then receives for
    /// this iteration carries no text, so it is not recorded twice.
    async fn on_earlier_text(&self, _earlier: &EarlierText) -> bool {
        false
    }
    /// Awaited once per non-silent iteration (responders persist intermediate
    /// turns here).
    async fn on_iteration_end(&self, _assistant: &Message, _tool_msgs: &[Message]) {}
}

// ---------------------------------------------------------------------------
// Leak-guard regexes (behavior-pinned; ported verbatim)
// ---------------------------------------------------------------------------

static INVOKE_BLOCK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<(?:\w+:)?invoke\b.*?</(?:\w+:)?invoke>").expect("valid regex")
});
/// A whole leaked `<tool_call>…</tool_call>` block; one the model never
/// closed runs to the end of the text.
static TOOL_CALL_BLOCK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<(?:\w+:)?tool_call\b.*?(?:</(?:\w+:)?tool_call>|\z)").expect("valid regex")
});
static LEADING_THINK_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)^\s*(?:<think>.*?</think>|</think>)\s*").expect("valid regex")
});

/// Strip a leading think-tag artifact or leaked thought marker
/// (`?[thought\n]`); reasoning never ships as text.
fn strip_think_artifacts(content: &str) -> String {
    let untagged = LEADING_THINK_RE.replacen(content, 1, "");
    strip_leading_thought_marker(&untagged).to_owned()
}

/// Strip a leaked tool invocation emitted as plain text.
///
/// Returns `(cleaned, silent_leak)`; `silent_leak` is true when the stripped
/// invocation named the `silent` tool. Only fires when content *leads* with an
/// invocation, so a stray mention mid-prose stays content. Detection is shared
/// with the streaming voice gate via [`classify_leading_leak`].
fn strip_leaked_tool_calls(content: &str) -> (String, bool) {
    match classify_leading_leak(content) {
        Some(LeadingLeak::Invoke { silent }) => {
            let cleaned = INVOKE_BLOCK_RE.replace_all(content, "").trim().to_owned();
            (cleaned, silent)
        }
        Some(LeadingLeak::CallSilent | LeadingLeak::JsonSilentArgs) => (String::new(), true),
        Some(LeadingLeak::ToolCallBlock { silent }) => {
            let cleaned = TOOL_CALL_BLOCK_RE
                .replace_all(content, "")
                .trim()
                .to_owned();
            (cleaned, silent)
        }
        Some(LeadingLeak::CallTool) => (String::new(), false),
        Some(LeadingLeak::ApiCall { silent }) => (String::new(), silent),
        None => (content.to_owned(), false),
    }
}

/// Belt-and-suspenders guard for a streamed reply that bypasses the return-time
/// [`AgenticResult::final_content`] path (the voice path streams `accumulated`
/// straight through). Strips a leading think artifact then a leaked tool-call
/// block so a leak never reaches TTS output or the persisted assistant turn;
/// genuine prose passes through unchanged.
#[must_use]
pub(crate) fn guard_leaked_content(content: &str) -> String {
    let stripped = strip_think_artifacts(content);
    strip_leaked_tool_calls(&stripped).0
}

/// The text a tool-call turn records: the guarded text, and nothing at all
/// when what is left leads with a leaked `<tool_call …>` block (the form the
/// streaming gate suppresses whole and the return-time strip leaves alone).
fn recorded_text(content: &str) -> String {
    let cleaned = guard_leaked_content(content);
    if leads_with_tool_call_block(&cleaned) {
        String::new()
    } else {
        cleaned
    }
}

/// The iteration's tool calls as a JSON array, for the call mirror.
fn tool_calls_wire(tool_calls: &[Value]) -> String {
    Value::Array(tool_calls.to_vec()).to_string()
}

/// The iteration's tool results as a JSON array of `{tool_call_id, content}`,
/// for the call mirror. Image results project to their text part.
fn tool_results_wire(tool_msgs: &[Message]) -> String {
    let rows: Vec<Value> = tool_msgs
        .iter()
        .map(|m| {
            json!({
                "tool_call_id": m.tool_call_id.clone().unwrap_or_default(),
                "content": tool_content_as_text(&m.content),
            })
        })
        .collect();
    Value::Array(rows).to_string()
}

/// Project a tool-message content to plain text for history persistence.
#[must_use]
pub fn tool_content_as_text(content: &Content) -> String {
    match content {
        Content::Text(s) => s.clone(),
        Content::Blocks(blocks) => blocks
            .iter()
            .filter_map(|b| {
                if b.get("type").and_then(Value::as_str) == Some("text") {
                    b.get("text").and_then(Value::as_str)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

/// Whether any call in `tool_calls` (wire shape, arguments still a JSON
/// string) passed `silent: false` — the turn's opt-in to speaking.
///
/// Arguments that do not decode to a JSON object cannot claim the opt-in;
/// silence is the default and stays it.
#[must_use]
pub fn calls_opt_into_speech(tool_calls: &[Value]) -> bool {
    // `silent` is the one call that cannot opt into speech, whatever
    // arguments a model invents for it.
    tool_calls
        .iter()
        .any(|tc| !is_named(tc, "silent") && call_args(tc).as_ref().is_some_and(opts_into_speech))
}

/// Whether a wire-shape tool call names the tool `name`.
fn is_named(tool_call: &Value, name: &str) -> bool {
    tool_call
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
        == Some(name)
}

/// Whether any call in `tool_calls` makes the turn silent by default.
///
/// Every call does, except one to a look-first tool ([`Tool::look_first`]) —
/// and even that one does when it carries an explicit `silent: true`. A name
/// the registry does not know is not look-first.
#[must_use]
pub fn calls_default_to_silence(tool_calls: &[Value], registry: &ToolRegistry) -> bool {
    tool_calls.iter().any(|tc| {
        let look_first = tc
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .and_then(|name| registry.get(name))
            .is_some_and(|tool| tool.look_first);
        !look_first || call_args(tc).as_ref().is_some_and(asks_for_silence)
    })
}

/// A wire-shape tool call's arguments, decoded (`None` when not valid JSON).
fn call_args(tool_call: &Value) -> Option<Value> {
    tool_call
        .get("function")
        .and_then(|f| f.get("arguments"))
        .and_then(Value::as_str)
        .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
}

// ---------------------------------------------------------------------------
// Tool-call accumulation
// ---------------------------------------------------------------------------

struct PendingCall {
    id: String,
    kind: String,
    name: String,
    arguments: String,
}

fn accumulate_tool_calls(pending: &mut BTreeMap<i64, PendingCall>, fragments: &[Value]) {
    for frag in fragments {
        let idx = match frag.get("index") {
            None => 0,
            Some(v) => match v.as_i64() {
                Some(i) => i,
                None => continue,
            },
        };
        let bucket = pending.entry(idx).or_insert_with(|| PendingCall {
            id: String::new(),
            kind: "function".to_owned(),
            name: String::new(),
            arguments: String::new(),
        });
        if let Some(id) = frag.get("id").and_then(Value::as_str) {
            id.clone_into(&mut bucket.id);
        }
        if let Some(t) = frag.get("type").and_then(Value::as_str) {
            t.clone_into(&mut bucket.kind);
        }
        if let Some(f) = frag.get("function") {
            if f.is_object() {
                if let Some(name) = f.get("name").and_then(Value::as_str) {
                    if !name.is_empty() {
                        name.clone_into(&mut bucket.name);
                    }
                }
                if let Some(a) = f.get("arguments").and_then(Value::as_str) {
                    bucket.arguments.push_str(a);
                }
            }
        }
    }
}

fn finalize_tool_calls(pending: &BTreeMap<i64, PendingCall>) -> Vec<Value> {
    pending
        .values()
        .filter(|c| !c.id.is_empty())
        .map(|c| {
            json!({
                "id": c.id,
                "type": c.kind,
                "function": {"name": c.name, "arguments": c.arguments},
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Tool execution
// ---------------------------------------------------------------------------

/// Render an `f64` for the timeout wire string: an integer-valued float keeps
/// a trailing `.0` (`"10.0"`, not Rust's default `"10"`), while a fractional
/// value uses the shortest round-tripping form (`"0.05"`). Scoped to the
/// small positive timeouts tools carry; the extreme magnitudes that would
/// switch to exponent notation are unreachable here.
fn float_wire_str(v: f64) -> String {
    let s = format!("{v}");
    if v.is_finite() && !s.contains(['.', 'e', 'E']) {
        format!("{s}.0")
    } else {
        s
    }
}

fn tool_error_msg(call_id: &str, msg: &str) -> Message {
    Message {
        role: "tool".to_owned(),
        content: Content::Text(json!({ "error": msg }).to_string()),
        name: None,
        tool_calls: None,
        tool_call_id: Some(call_id.to_owned()),
    }
}

async fn execute_tool(tool: &Tool, args: Value, ctx: &ToolContext) -> ToolOutput {
    match tokio::time::timeout(
        Duration::from_secs_f64(tool.timeout_s),
        tool.handler.call(args, ctx),
    )
    .await
    {
        Ok(Ok(out)) => out,
        Ok(Err(e)) => ToolOutput::Text(json!({ "error": format!("{e}") }).to_string()),
        Err(_) => ToolOutput::Text(
            json!({ "error": format!("timeout after {}s", float_wire_str(tool.timeout_s)) })
                .to_string(),
        ),
    }
}

async fn run_tool_call(
    tc: &Value,
    registry: &ToolRegistry,
    ctx: &ToolContext,
    multimodal: bool,
) -> Message {
    let call_id = tc.get("id").and_then(Value::as_str).unwrap_or("");
    let function = tc.get("function");
    let name = function
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let raw_args = function
        .and_then(|f| f.get("arguments"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let raw_args = if raw_args.is_empty() { "{}" } else { raw_args };

    let decoded: Value = if raw_args.trim().is_empty() {
        json!({})
    } else {
        match serde_json::from_str::<Value>(raw_args) {
            Ok(v) => v,
            Err(e) => return tool_error_msg(call_id, &format!("invalid arguments JSON: {e}")),
        }
    };
    if !decoded.is_object() {
        return tool_error_msg(call_id, "invalid arguments JSON: not a JSON object");
    }

    let Some(tool) = registry.get(name) else {
        return tool_error_msg(call_id, &format!("unknown tool: {name}"));
    };

    let output = execute_tool(tool, decoded, ctx).await;
    let content = match output {
        ToolOutput::Text(s) => Content::Text(s),
        ToolOutput::Image(img) => serialize_image_result(&img, multimodal),
    };
    Message {
        role: "tool".to_owned(),
        content,
        name: None,
        tool_calls: None,
        tool_call_id: Some(call_id.to_owned()),
    }
}

/// Call ids whose tool message is the `silent` sentinel.
fn silent_call_ids(tool_msgs: &[Message]) -> Vec<String> {
    tool_msgs
        .iter()
        .filter(|m| matches!(&m.content, Content::Text(s) if s == SILENT_RESULT))
        .filter_map(|m| m.tool_call_id.clone())
        .collect()
}

/// Whether `id` is one of `silent_ids`.
fn matches_call_id(id: Option<&str>, silent_ids: &[String]) -> bool {
    id.is_some_and(|id| silent_ids.iter().any(|s| s == id))
}

/// Whether the wire tool call `tc` is one of the `silent` sentinel calls.
fn is_silent_call(tc: &Value, silent_ids: &[String]) -> bool {
    matches_call_id(tc.get("id").and_then(Value::as_str), silent_ids)
}

// ---------------------------------------------------------------------------
// The loop
// ---------------------------------------------------------------------------

/// Run streaming + tool execution until the model stops calling tools.
///
/// `messages` is mutated in place (assistant + tool turns appended) and a
/// snapshot is returned as [`AgenticResult::transcript`]. `hooks` is an optional
/// callback bundle; `None` for the no-op case.
///
/// # Errors
/// Propagates stream-open / mid-stream errors from `stream_completion`; handler
/// faults are captured as `{"error":...}` tool results (never `Err`).
#[allow(
    clippy::too_many_lines,
    reason = "single cohesive stream→tools→recall loop"
)]
pub async fn agentic_loop(
    llm: &dyn LlmClient,
    messages: &mut Vec<Message>,
    registry: &ToolRegistry,
    ctx: &ToolContext,
    hooks: Option<&dyn AgenticHooks>,
    max_iterations: usize,
) -> anyhow::Result<AgenticResult> {
    let tools_payload: Option<Vec<Value>> = if registry.is_empty() {
        None
    } else {
        Some(registry.as_openai_tools())
    };
    let mut last_content = String::new();
    let mut iterations = 0usize;
    let mut tool_calls_made = 0usize;
    // Silence bookkeeping: a call silences the turn (look-first tools aside —
    // see `calls_default_to_silence`); one `silent: false` anywhere in it opts
    // back into speech, and the opt-in latches.
    let mut silenced_by_call = false;
    let mut speak_opt_in = false;
    let mut earlier: Vec<EarlierText> = Vec::new();

    while iterations < max_iterations {
        iterations += 1;
        let mut content_buf = String::new();
        let mut pending: BTreeMap<i64, PendingCall> = BTreeMap::new();

        let mut stream = llm
            .stream_completion(messages.clone(), tools_payload.clone())
            .await?;
        while let Some(item) = stream.next().await {
            let delta = item?;
            if !delta.content.is_empty() {
                content_buf.push_str(&delta.content);
            }
            if !delta.tool_calls.is_empty() {
                accumulate_tool_calls(&mut pending, &delta.tool_calls);
            }
            if let Some(h) = hooks {
                h.on_delta(&delta).await;
            }
        }

        let content = content_buf;
        let tool_calls = finalize_tool_calls(&pending);
        let assistant_msg = Message {
            role: "assistant".to_owned(),
            content: Content::Text(content.clone()),
            name: None,
            tool_calls: if tool_calls.is_empty() {
                None
            } else {
                Some(tool_calls.clone())
            },
            tool_call_id: None,
        };
        messages.push(assistant_msg.clone());

        // This message's text was said ahead of a look (so it is not also the
        // turn's final text), and a hook delivered and recorded it.
        let mut said_earlier = false;
        let mut delivered = false;
        // This message's text is a leaked `<tool_call …>` block beside a look:
        // the call written out twice, never something to say.
        let mut leaked_beside_look = false;
        if !tool_calls.is_empty() {
            let silencing = calls_default_to_silence(&tool_calls, registry);
            silenced_by_call |= silencing;
            speak_opt_in |= calls_opt_into_speech(&tool_calls);
            // Look-first calls only, and only while the turn can still speak:
            // what she wrote alongside them was said before the look. Handed
            // over now, ahead of the handlers, so a `shift_focus` in this very
            // message has not moved the turn yet.
            if !silencing && (!silenced_by_call || speak_opt_in) {
                let (said, silent_leak) = strip_leaked_tool_calls(&strip_think_artifacts(&content));
                leaked_beside_look = leads_with_tool_call_block(&said);
                if !silent_leak && !leaked_beside_look && !said.trim().is_empty() {
                    let said = EarlierText {
                        text: said,
                        shifted_to: ctx.shifted_to(),
                    };
                    if let Some(h) = hooks {
                        delivered = h.on_earlier_text(&said).await;
                    }
                    earlier.push(said);
                    said_earlier = true;
                }
            }
            if let Some(h) = hooks {
                h.on_before_tools(&assistant_msg).await;
            }
        }
        // What the iteration hooks persist: without the text a hook already
        // recorded as a message of its own, and never the raw text — a leaked
        // thought marker or call written beside a real call must not reach
        // history, where it would be replayed to the model as her own words.
        let recorded_msg = Message {
            content: Content::Text(if delivered {
                String::new()
            } else {
                recorded_text(&content)
            }),
            ..assistant_msg
        };

        let mut tool_msgs: Vec<Message> = Vec::new();
        let multimodal = llm.multimodal();
        for tc in &tool_calls {
            tool_calls_made += 1;
            let tool_msg = run_tool_call(tc, registry, ctx, multimodal).await;
            messages.push(tool_msg.clone());
            tool_msgs.push(tool_msg);
        }
        // Fold this iteration's tool calls + results back into the call that
        // requested them, while `stream` still holds its metrics. The transport
        // mirrors one row per call at drop; without this the row would carry
        // half the story. `tracing_tools` is false with no mirror installed, so
        // an unmirrored tool turn never serializes its results.
        if !tool_calls.is_empty() && stream.traces_tools() {
            stream.note_tool_trace(tool_calls_wire(&tool_calls), tool_results_wire(&tool_msgs));
        }

        // The `silent` tool ends the turn here — no re-prompt. Its own call and
        // its private reasoning stay out of history (persisting them re-seeds
        // the model's rationale for silence next turn), but every OTHER call in
        // the same iteration goes through the normal hook: a `shift_focus` that
        // already committed must leave a trace.
        let silent_ids = silent_call_ids(&tool_msgs);
        if !silent_ids.is_empty() {
            if let Some(h) = hooks {
                let kept_calls: Vec<Value> = tool_calls
                    .iter()
                    .filter(|tc| !is_silent_call(tc, &silent_ids))
                    .cloned()
                    .collect();
                if !kept_calls.is_empty() {
                    let kept_msgs: Vec<Message> = tool_msgs
                        .iter()
                        .filter(|m| !matches_call_id(m.tool_call_id.as_deref(), &silent_ids))
                        .cloned()
                        .collect();
                    let assistant_kept = Message {
                        tool_calls: Some(kept_calls),
                        ..recorded_msg.clone()
                    };
                    h.on_iteration_end(&assistant_kept, &kept_msgs).await;
                }
            }
            return Ok(AgenticResult {
                earlier,
                final_content: String::new(),
                iterations,
                tool_calls_made,
                transcript: messages.clone(),
                is_silent: true,
            });
        }

        if let Some(h) = hooks {
            h.on_iteration_end(&recorded_msg, &tool_msgs).await;
        }

        // Text already said ahead of a look is not the final text as well: a
        // turn cut off at the iteration cap must not say it twice. Nor does a
        // leaked block beside a look become the reply there.
        last_content = if said_earlier || leaked_beside_look {
            String::new()
        } else {
            content
        };
        if tool_calls.is_empty() {
            break;
        }
        if iterations >= max_iterations {
            tracing::warn!(
                "{} {}",
                ls::tag("Tools", ls::LY),
                ls::kv_styled(
                    "hit_max_iterations",
                    &max_iterations.to_string(),
                    ls::W,
                    ls::LY
                ),
            );
            break;
        }
    }

    // Guard the final content: strip a leading think artifact FIRST (so it can't
    // mask a leaked call behind it), then a leaked tool call.
    let stripped = strip_think_artifacts(&last_content);
    let (cleaned, silent_leak) = strip_leaked_tool_calls(&stripped);
    if cleaned != last_content {
        tracing::warn!(
            "{} {} {}",
            ls::tag("Tools", ls::LY),
            ls::kv_styled("leaked_tool_call_stripped", "true", ls::W, ls::LY),
            ls::kv_styled("silent", &silent_leak.to_string(), ls::W, ls::LY),
        );
    }
    let is_silent = (silent_leak && cleaned.is_empty()) || (silenced_by_call && !speak_opt_in);
    Ok(AgenticResult {
        earlier,
        // `is_silent` implies empty content, so a caller cannot speak by
        // reading the text and forgetting the flag.
        final_content: if is_silent { String::new() } else { cleaned },
        iterations,
        tool_calls_made,
        transcript: messages.clone(),
        is_silent,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_wire_str_keeps_trailing_zero() {
        // Integer-valued floats keep the trailing `.0`,
        // where Rust's default `{}` would drop it to `"10"`.
        assert_eq!(float_wire_str(10.0), "10.0");
        assert_eq!(float_wire_str(30.0), "30.0");
        // Fractional values use the shortest round-tripping form.
        assert_eq!(float_wire_str(0.05), "0.05");
        assert_eq!(float_wire_str(0.5), "0.5");
    }

    #[test]
    fn strip_think_bare_closing_tag() {
        assert_eq!(strip_think_artifacts("</think>"), "");
    }

    #[test]
    fn strip_think_keeps_following_text() {
        assert_eq!(strip_think_artifacts("</think>\nUmu."), "Umu.");
    }

    #[test]
    fn strip_think_full_block() {
        assert_eq!(
            strip_think_artifacts("<think>\nweigh\n</think>\nUmu."),
            "Umu."
        );
    }

    #[test]
    fn strip_leaked_thought_marker_keeps_the_reply() {
        assert_eq!(
            strip_think_artifacts("?[thought\n]Then keep your matches away, umu."),
            "Then keep your matches away, umu."
        );
        assert_eq!(
            strip_think_artifacts("<think>hm</think>\n[thought\n]\nUmu."),
            "Umu."
        );
    }

    #[test]
    fn leak_behind_a_thought_marker_is_silent() {
        let leak = "?[thought\n]CALL:default_api:silent{reasoning: nobody addressed her}";
        let (cleaned, silent) = strip_leaked_tool_calls(&strip_think_artifacts(leak));
        assert!(silent);
        assert!(cleaned.is_empty());
    }

    #[test]
    fn strip_think_mid_prose_untouched() {
        let t = "I think </think> is a vulgar rune.";
        assert_eq!(strip_think_artifacts(t), t);
    }

    #[test]
    fn leak_silent_invoke_is_silent() {
        let leak =
            "<invoke name=\"silent\">\n<parameter name=\"reasoning\">quiet</parameter>\n</invoke>";
        let (cleaned, silent) = strip_leaked_tool_calls(leak);
        assert!(silent);
        assert!(cleaned.is_empty());
    }

    #[test]
    fn leak_namespaced_invoke_stripped() {
        let leak = "<ns:invoke name=\"silent\">x</ns:invoke>";
        let (cleaned, silent) = strip_leaked_tool_calls(leak);
        assert!(silent);
        assert!(cleaned.is_empty());
    }

    #[test]
    fn leak_nonsilent_invoke_stripped_not_silent() {
        let leak = "<invoke name=\"view_image\">x</invoke>";
        let (cleaned, silent) = strip_leaked_tool_calls(leak);
        assert!(!silent);
        assert!(cleaned.is_empty());
    }

    #[test]
    fn leak_call_silent_case_insensitive() {
        let (cleaned, silent) = strip_leaked_tool_calls("Silent(reasoning=\"x\")");
        assert!(silent);
        assert!(cleaned.is_empty());
    }

    /// Gemini's text form of a call it failed to emit (posted verbatim before
    /// this guard knew the shape).
    #[test]
    fn leak_api_call_silent_is_silent() {
        let leak = "CALL:default_api:silent{reasoning:The porch bit has already run for many \
                    turns; Ceri didn't ask a question, so I will let the bit rest.}";
        let (cleaned, silent) = strip_leaked_tool_calls(leak);
        assert!(silent);
        assert!(cleaned.is_empty());
        let (cleaned, silent) = strip_leaked_tool_calls(" callable:default_api:silent{reasoning:x");
        assert!(silent);
        assert!(cleaned.is_empty());
    }

    #[test]
    fn leak_api_call_other_tool_stripped_not_silent() {
        let (cleaned, silent) =
            strip_leaked_tool_calls("CALL:default_api:shift_focus{channel_id:\"42\"}");
        assert!(!silent);
        assert!(cleaned.is_empty());
    }

    #[test]
    fn leak_call_read_channel_not_silent() {
        let (cleaned, silent) = strip_leaked_tool_calls("read_channel(limit=10)");
        assert!(!silent);
        assert!(cleaned.is_empty());
    }

    #[test]
    fn word_invoke_mid_prose_untouched() {
        let t = "Let me invoke my legendary wit.";
        let (cleaned, silent) = strip_leaked_tool_calls(t);
        assert!(!silent);
        assert_eq!(cleaned, t);
    }

    #[test]
    fn tool_content_as_text_passthrough_and_blocks() {
        assert_eq!(
            tool_content_as_text(&Content::Text("hello".into())),
            "hello"
        );
        let blocks = Content::Blocks(vec![
            json!({"type": "text", "text": "a cat"}),
            json!({"type": "image_url", "image_url": {"url": "data:..."}}),
        ]);
        assert_eq!(tool_content_as_text(&blocks), "a cat");
    }
}

/// Return-time handling of the leak shapes a local Qwen produces.
#[cfg(test)]
mod local_model_leak_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn brace_form_and_bare_arguments_are_silent_leaks() {
        for leak in [
            "silent\n{\n  \"reasoning\": \"not for me\"\n}",
            "{\"reasoning\": \"Directly addressed; must answer.\", \"silent\": true}",
        ] {
            assert_eq!(
                strip_leaked_tool_calls(leak),
                (String::new(), true),
                "{leak:?}"
            );
            assert_eq!(guard_leaked_content(leak), "");
            assert_eq!(recorded_text(leak), "");
        }
    }

    #[test]
    fn tool_call_block_is_stripped_and_silent_when_it_names_silent() {
        let silent = "<tool_call>\n{\"name\": \"silent\", \"arguments\": {\"reasoning\": \"x\"}}\n</tool_call>";
        assert_eq!(strip_leaked_tool_calls(silent), (String::new(), true));
        let other = "<tool_call>{\"name\": \"read_channel\"}</tool_call>\nLeave the pot, umu.";
        assert_eq!(
            strip_leaked_tool_calls(other),
            ("Leave the pot, umu.".to_owned(), false)
        );
        // Never closed: everything after the tag is the block.
        assert_eq!(
            strip_leaked_tool_calls("<tool_call>{\"name\": \"shift_focus\""),
            (String::new(), false)
        );
        assert_eq!(recorded_text(silent), "");
    }

    #[test]
    fn brace_led_prose_is_untouched() {
        let prose = "{shrugs} Leave the pot until morning, umu.";
        assert_eq!(strip_leaked_tool_calls(prose), (prose.to_owned(), false));
    }

    fn call(name: &str, args: &Value) -> Value {
        json!({ "id": "c1", "type": "function",
                "function": { "name": name, "arguments": args.to_string() } })
    }

    /// `silent(silent: false)` asks to stay quiet and to speak at once; the
    /// tool's own meaning wins.
    #[test]
    fn silent_cannot_opt_the_turn_into_speech() {
        assert!(!calls_opt_into_speech(&[call(
            "silent",
            &json!({"reasoning": "x", "silent": false})
        )]));
        assert!(calls_opt_into_speech(&[call(
            "set_alarm",
            &json!({"silent": false})
        )]));
        assert!(calls_opt_into_speech(&[
            call("silent", &json!({"silent": false})),
            call("set_alarm", &json!({"silent": false})),
        ]));
    }
}
