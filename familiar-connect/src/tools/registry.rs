//! In-process tool registry + the per-call [`ToolContext`] (subsystem 08).
//!
//! A [`ToolRegistry`] is a name-indexed, insertion-ordered bag of [`Tool`]s.
//! Each tool carries a JSON-Schema `parameters` object and an async
//! [`ToolHandler`]. Handlers reach the rest of the system through a
//! [`ToolContext`] — no globals.
//!
//! Two narrow seam traits ([`FocusControl`], [`ChannelReadStore`]) replace the
//! concrete `FocusManager` / `AsyncHistoryStore` types so tests
//! can inject scripted doubles; the production `FocusManager` and
//! `AsyncHistoryStore` implement them.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::bus::protocols::EventBus;
use crate::focus::FocusManager;
use crate::history::StoreError;
use crate::history::async_store::AsyncHistoryStore;
use crate::history::store::HistoryTurn;
use crate::llm::{Content, LlmClient};
use crate::tools::scheduler::AlarmScheduler;

// ---------------------------------------------------------------------------
// ImageResult + ToolOutput
// ---------------------------------------------------------------------------

/// Tool result carrying a JPEG (base64) + text description.
///
/// Always carries both; the agentic loop serialises per the slot's `multimodal`
/// flag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageResult {
    /// Text description (persisted in history at high quality).
    pub description: String,
    /// Base64-encoded JPEG payload.
    pub jpeg_base64: String,
    /// MIME type (default `image/jpeg`).
    pub media_type: String,
}

impl ImageResult {
    /// Construct with `media_type` defaulting to `"image/jpeg"`.
    #[must_use]
    pub fn new(description: impl Into<String>, jpeg_base64: impl Into<String>) -> Self {
        Self {
            description: description.into(),
            jpeg_base64: jpeg_base64.into(),
            media_type: "image/jpeg".to_owned(),
        }
    }
}

/// What a [`ToolHandler`] produces: either a JSON/text string, or an
/// [`ImageResult`] the agentic loop serialises per the client's `multimodal`
/// flag. Replaces an untyped string-or-image union.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolOutput {
    /// Plain string (usually a JSON object the model reads back).
    Text(String),
    /// An image result (description + JPEG); the loop serialises it.
    Image(ImageResult),
}

// ---------------------------------------------------------------------------
// Seam traits: FocusControl + ChannelReadStore
// ---------------------------------------------------------------------------

/// The narrow slice of `FocusManager` the attentional tools touch.
///
/// A tool holds an `Arc<dyn FocusControl>`; the production [`FocusManager`]
/// implements it, and tests inject a scripted double.
#[async_trait]
pub trait FocusControl: Send + Sync {
    /// Is `channel_id` a known text/voice subscription?
    fn is_subscribed(&self, channel_id: i64) -> bool;
    /// Sorted, deduped subscribed channel ids.
    fn subscribed_channels(&self) -> Vec<i64>;
    /// `#name(id)` / `#id` label for a channel.
    fn channel_label(&self, channel_id: i64) -> String;
    /// Current focus channel for `modality` (`"text"` → text pointer).
    fn get_focus(&self, modality: &str) -> Option<i64>;
    /// The catch-up window (also the `shift_focus` preview size).
    fn catch_up_limit(&self) -> usize;
    /// Apply a focus shift immediately (at tool-call time).
    async fn shift_now(&self, channel_id: i64);
}

#[async_trait]
impl FocusControl for FocusManager {
    fn is_subscribed(&self, channel_id: i64) -> bool {
        Self::is_subscribed(self, channel_id)
    }
    fn subscribed_channels(&self) -> Vec<i64> {
        Self::subscribed_channels(self)
    }
    fn channel_label(&self, channel_id: i64) -> String {
        Self::channel_label(self, Some(channel_id))
    }
    fn get_focus(&self, modality: &str) -> Option<i64> {
        Self::get_focus(self, modality)
    }
    fn catch_up_limit(&self) -> usize {
        Self::catch_up_limit(self)
    }
    async fn shift_now(&self, channel_id: i64) {
        Self::shift_now(self, channel_id).await;
    }
}

/// The narrow read slice of the history store the focus tools page over.
///
/// Both methods deliberately omit the `mode` filter; [`AsyncHistoryStore`]
/// implements it, tests inject a recorder.
#[async_trait]
pub trait ChannelReadStore: Send + Sync {
    /// Recent turns in a channel, newest-window, optionally paged with
    /// `before_id`.
    async fn recent(
        &self,
        familiar_id: &str,
        channel_id: i64,
        limit: i64,
        before_id: Option<i64>,
    ) -> Result<Vec<HistoryTurn>, StoreError>;

    /// `before`/`after` turns around a given `turn_id`.
    async fn turns_around(
        &self,
        familiar_id: &str,
        channel_id: i64,
        turn_id: i64,
        before: i64,
        after: i64,
    ) -> Result<Vec<HistoryTurn>, StoreError>;
}

#[async_trait]
impl ChannelReadStore for AsyncHistoryStore {
    async fn recent(
        &self,
        familiar_id: &str,
        channel_id: i64,
        limit: i64,
        before_id: Option<i64>,
    ) -> Result<Vec<HistoryTurn>, StoreError> {
        Self::recent(
            self,
            familiar_id.to_owned(),
            channel_id,
            limit,
            None,
            before_id,
        )
        .await
    }

    async fn turns_around(
        &self,
        familiar_id: &str,
        channel_id: i64,
        turn_id: i64,
        before: i64,
        after: i64,
    ) -> Result<Vec<HistoryTurn>, StoreError> {
        Self::turns_around(
            self,
            familiar_id.to_owned(),
            channel_id,
            turn_id,
            before,
            after,
        )
        .await
    }
}

/// Resolves an `img_id` a turn's own payload no longer carries — the marker
/// persists in history text long after the triggering event is gone.
/// [`AsyncHistoryStore`] implements it; tests inject a map.
#[async_trait]
pub trait ImageUrlResolver: Send + Sync {
    /// The URL behind `img_id` in `channel_id`, or `None` when that channel has
    /// no such image.
    async fn resolve(&self, channel_id: i64, img_id: &str) -> Option<String>;
}

#[async_trait]
impl ImageUrlResolver for AsyncHistoryStore {
    async fn resolve(&self, channel_id: i64, img_id: &str) -> Option<String> {
        match self.image_url(channel_id, img_id).await {
            Ok(url) => url,
            Err(err) => {
                tracing::warn!(target: "familiar_connect.tools", img_id, %err, "image url lookup failed");
                None
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ToolContext
// ---------------------------------------------------------------------------

/// Per-call context handed to tool handlers.
///
/// `history`/`bus` are `Option` so the unit suites can build a context without
/// real subsystems; no shipped
/// handler reads them. `scheduler`/`focus_manager`/`store`/`description_llm`/
/// `caption_llm` default to `None`; `images` defaults empty; `multimodal`
/// defaults `false`.
#[derive(Clone)]
pub struct ToolContext {
    /// The familiar this turn belongs to.
    pub familiar_id: String,
    /// Channel the tool was called from (the alarm wake routes back here).
    pub channel_id: i64,
    /// `"text"` | `"voice"`.
    pub channel_kind: String,
    /// The originating turn id.
    pub turn_id: String,
    /// History store handle (unused by shipped handlers; kept for parity).
    pub history: Option<Arc<AsyncHistoryStore>>,
    /// Event bus handle (unused by shipped handlers; kept for parity).
    pub bus: Option<Arc<dyn EventBus>>,
    /// Live alarm scheduler (`set_alarm` / `cancel_alarm` reach it here).
    pub scheduler: Option<Arc<AlarmScheduler>>,
    /// `img_id` → URL placeholder map injected per-turn (for `view_image`).
    pub images: HashMap<String, String>,
    /// Fallback lookup for `img_id`s absent from `images` (staged history).
    pub image_resolver: Option<Arc<dyn ImageUrlResolver>>,
    /// Turn-local sink the text responder shares with `shift_focus`: the channel
    /// this turn moved to, once it has. The reply lands there, so an image
    /// previewed from there belongs to this turn as much as its own channel's do.
    /// Never the mutable global focus pointer (#170).
    pub shift_target: Option<Arc<Mutex<Option<i64>>>>,
    /// **Substitution** vision client: describes the image for a calling model
    /// that cannot see it. Never consulted when [`multimodal`](Self::multimodal)
    /// is set — the model gets the image itself.
    pub description_llm: Option<Arc<dyn LlmClient>>,
    /// **Persistence** vision client: the durable caption for memory. Cheap by
    /// design; used whenever the calling model can see the image, since the
    /// image never survives into history (#204).
    pub caption_llm: Option<Arc<dyn LlmClient>>,
    /// Whether the calling slot receives images natively. Picks which of the
    /// two clients above runs, and never both.
    pub multimodal: bool,
    /// Attentional focus controller (`shift_focus` / `read_channel`).
    pub focus_manager: Option<Arc<dyn FocusControl>>,
    /// Explicit store ref for the read-only focus tools.
    pub store: Option<Arc<dyn ChannelReadStore>>,
}

impl ToolContext {
    /// A context with the four required fields; everything else default.
    #[must_use]
    pub fn new(
        familiar_id: impl Into<String>,
        channel_id: i64,
        channel_kind: impl Into<String>,
        turn_id: impl Into<String>,
    ) -> Self {
        Self {
            familiar_id: familiar_id.into(),
            channel_id,
            channel_kind: channel_kind.into(),
            turn_id: turn_id.into(),
            history: None,
            bus: None,
            scheduler: None,
            images: HashMap::new(),
            image_resolver: None,
            shift_target: None,
            description_llm: None,
            caption_llm: None,
            multimodal: false,
            focus_manager: None,
            store: None,
        }
    }

    /// Builder: attach the history store.
    #[must_use]
    pub fn with_history(mut self, history: Arc<AsyncHistoryStore>) -> Self {
        self.history = Some(history);
        self
    }

    /// Builder: attach the event bus.
    #[must_use]
    pub fn with_bus(mut self, bus: Arc<dyn EventBus>) -> Self {
        self.bus = Some(bus);
        self
    }

    /// Builder: attach the alarm scheduler.
    #[must_use]
    pub fn with_scheduler(mut self, scheduler: Arc<AlarmScheduler>) -> Self {
        self.scheduler = Some(scheduler);
        self
    }

    /// Builder: attach the per-turn `img_id` → URL map.
    #[must_use]
    pub fn with_images(mut self, images: HashMap<String, String>) -> Self {
        self.images = images;
        self
    }

    /// Builder: attach the fallback `img_id` resolver.
    #[must_use]
    pub fn with_image_resolver(mut self, resolver: Arc<dyn ImageUrlResolver>) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Builder: attach the turn-local `shift_focus` sink.
    #[must_use]
    pub fn with_shift_target(mut self, shift_target: Arc<Mutex<Option<i64>>>) -> Self {
        self.shift_target = Some(shift_target);
        self
    }

    /// The channel `shift_focus` has moved this turn to so far, if it has.
    #[must_use]
    pub fn shifted_to(&self) -> Option<i64> {
        self.shift_target
            .as_ref()
            .and_then(|cell| *cell.lock().expect("shift target mutex"))
    }

    /// The channels this turn spans: the one it was triggered from, then the one
    /// `shift_focus` moved it to when that happened and differs.
    #[must_use]
    pub fn turn_channel_ids(&self) -> Vec<i64> {
        match self.shifted_to() {
            Some(id) if id != self.channel_id => vec![self.channel_id, id],
            _ => vec![self.channel_id],
        }
    }

    /// Builder: attach the substitution vision client.
    #[must_use]
    pub fn with_description_llm(mut self, llm: Arc<dyn LlmClient>) -> Self {
        self.description_llm = Some(llm);
        self
    }

    /// Builder: attach the persistence caption client.
    #[must_use]
    pub fn with_caption_llm(mut self, llm: Arc<dyn LlmClient>) -> Self {
        self.caption_llm = Some(llm);
        self
    }

    /// Builder: declare whether the calling slot sees images natively.
    #[must_use]
    pub const fn with_multimodal(mut self, multimodal: bool) -> Self {
        self.multimodal = multimodal;
        self
    }

    /// Builder: attach the focus controller.
    #[must_use]
    pub fn with_focus_manager(mut self, fm: Arc<dyn FocusControl>) -> Self {
        self.focus_manager = Some(fm);
        self
    }

    /// Builder: attach the read-only store.
    #[must_use]
    pub fn with_store(mut self, store: Arc<dyn ChannelReadStore>) -> Self {
        self.store = Some(store);
        self
    }
}

// ---------------------------------------------------------------------------
// Tool handler + Tool + ToolRegistry
// ---------------------------------------------------------------------------

/// One tool's async behaviour.
///
/// Genuine faults surface as `Err` (the loop wraps them as `{"error": ...}` tool
/// results); domain errors are returned as
/// `Ok(ToolOutput::Text(json!({"error": ...})))` by the handler itself.
#[async_trait]
pub trait ToolHandler: Send + Sync {
    /// Run the tool with decoded `args` and the per-call `ctx`.
    async fn call(&self, args: Value, ctx: &ToolContext) -> anyhow::Result<ToolOutput>;
}

/// Adapts a plain async closure `Fn(Value, ToolContext) -> Future` into a
/// [`ToolHandler`]. `ToolContext` is cloned per call (its fields are all
/// `Arc`/`Clone`), so the closure's future is `'static`.
pub struct FnHandler<F>(pub F);

#[async_trait]
impl<F, Fut> ToolHandler for FnHandler<F>
where
    F: Fn(Value, ToolContext) -> Fut + Send + Sync,
    Fut: Future<Output = anyhow::Result<ToolOutput>> + Send,
{
    async fn call(&self, args: Value, ctx: &ToolContext) -> anyhow::Result<ToolOutput> {
        (self.0)(args, ctx.clone()).await
    }
}

// ---------------------------------------------------------------------------
// Shared `silent` flag
// ---------------------------------------------------------------------------

/// Schema property name of the shared per-turn silence flag every tool carries.
pub const SILENT_ARG: &str = "silent";

/// Model-facing wording for [`SILENT_ARG`]. One string for every tool, so the
/// contract reads identically wherever the model meets it.
const SILENT_ARG_DESCRIPTION: &str = "Silence is the default: calling this tool \
     sends no reply this turn. Pass false to also say something this turn.";

/// Model-facing wording for [`SILENT_ARG`] on a look-first tool
/// ([`Tool::look_first`]), where the default is the other way round.
const LOOK_FIRST_SILENT_ARG_DESCRIPTION: &str = "This tool shows you something \
     before you decide: after its result you can reply in the same turn, or call \
     silent() to say nothing. Anything you write alongside the call is posted \
     first, where you are now. Pass true to stay quiet whatever follows.";

/// Inject [`SILENT_ARG`] into a tool's `parameters` schema.
///
/// [`Tool::new`] applies it, so a new tool cannot forget the flag. Never
/// `required` — omitting it means silent. A non-object schema (or one whose
/// `properties` is not an object) passes through untouched; nothing shipped
/// builds one.
#[must_use]
pub fn with_silent_flag(parameters: Value) -> Value {
    set_silent_flag(parameters, true, SILENT_ARG_DESCRIPTION)
}

/// Write the [`SILENT_ARG`] property with the given default and wording.
fn set_silent_flag(mut parameters: Value, default: bool, description: &str) -> Value {
    if let Some(obj) = parameters.as_object_mut()
        && let Some(props) = obj
            .entry("properties")
            .or_insert_with(|| json!({}))
            .as_object_mut()
    {
        props.insert(
            SILENT_ARG.to_owned(),
            json!({
                "type": "boolean",
                "default": default,
                "description": description,
            }),
        );
    }
    parameters
}

/// Whether a decoded argument object opts the turn into speech
/// (`silent: false`). Anything else — absent, null, `true`, wrong type — is
/// silence, the default.
#[must_use]
pub fn opts_into_speech(args: &Value) -> bool {
    args.get(SILENT_ARG).and_then(Value::as_bool) == Some(false)
}

/// Whether decoded tool `args` carry an explicit `silent: true` — the only way
/// a look-first tool ([`Tool::look_first`]) silences the turn.
#[must_use]
pub fn asks_for_silence(args: &Value) -> bool {
    args.get(SILENT_ARG).and_then(Value::as_bool) == Some(true)
}

/// One callable tool exposed to the model.
#[derive(Clone)]
pub struct Tool {
    /// Function name (the model calls it by this).
    pub name: String,
    /// Human/model-facing description.
    pub description: String,
    /// JSON-Schema `parameters` object.
    pub parameters: Value,
    /// The async handler.
    pub handler: Arc<dyn ToolHandler>,
    /// Per-call wall-clock cap (seconds); default `10.0`.
    pub timeout_s: f64,
    /// The tool exists to show the model something before it decides whether to
    /// speak, so calling it does not silence the turn. See [`Tool::look_first`].
    pub look_first: bool,
}

impl Tool {
    /// Construct a tool with the default `10.0`s timeout. The shared
    /// [`SILENT_ARG`] flag is injected into `parameters` here.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Value,
        handler: Arc<dyn ToolHandler>,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters: with_silent_flag(parameters),
            handler,
            timeout_s: 10.0,
            look_first: false,
        }
    }

    /// Builder: mark the tool **look-first**.
    ///
    /// Any other tool call silences the turn unless it passes `silent: false`,
    /// so a model that only acts never has to invent a reply. A look-first tool
    /// (`shift_focus`, `read_channel`, `view_image`) is the opposite case: its
    /// result is what the model needs to see *before* it can know whether to
    /// answer, and the opt-in would have to be given blind. So calling it leaves
    /// the turn free to speak — text written after the result is the reply, and
    /// `silent()` (or writing nothing) stays quiet. An explicit `silent: true`
    /// on the call still silences the turn. The injected [`SILENT_ARG`] wording
    /// and default are flipped to match.
    #[must_use]
    pub fn look_first(mut self) -> Self {
        self.look_first = true;
        self.parameters =
            set_silent_flag(self.parameters, false, LOOK_FIRST_SILENT_ARG_DESCRIPTION);
        self
    }

    /// Builder: drop the shared [`SILENT_ARG`] flag from this tool's schema.
    ///
    /// For `silent` itself, the one tool the flag says nothing about: offered
    /// there it only invites `silent(silent: false)`, a call that asks to stay
    /// quiet and to speak at once.
    #[must_use]
    pub fn without_silent_flag(mut self) -> Self {
        if let Some(props) = self
            .parameters
            .get_mut("properties")
            .and_then(Value::as_object_mut)
        {
            props.remove(SILENT_ARG);
        }
        self
    }

    /// Builder: override the timeout (seconds).
    #[must_use]
    pub const fn with_timeout_s(mut self, timeout_s: f64) -> Self {
        self.timeout_s = timeout_s;
        self
    }
}

/// Registration error: a duplicate tool name (a programming error).
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ToolError {
    /// A tool with this name is already registered.
    #[error("tool already registered: {0}")]
    Duplicate(String),
}

/// Name-indexed, insertion-ordered bag of [`Tool`].
#[derive(Default)]
pub struct ToolRegistry {
    tools: Vec<Tool>,
    names: HashSet<String>,
}

impl ToolRegistry {
    /// A fresh, empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `tool`; a duplicate name is a [`ToolError::Duplicate`].
    pub fn register(&mut self, tool: Tool) -> Result<(), ToolError> {
        if self.names.contains(&tool.name) {
            return Err(ToolError::Duplicate(tool.name));
        }
        self.names.insert(tool.name.clone());
        self.tools.push(tool);
        Ok(())
    }

    /// The tool named `name`, or `None` (the loop treats `None` as
    /// "unknown tool").
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Tool> {
        self.tools.iter().find(|t| t.name == name)
    }

    /// Replace the model-facing description of the tool named `name`
    /// (config-sourced wording, e.g. `[prompt].silent_description`). An empty
    /// `description` or an unknown name changes nothing.
    pub fn override_description(&mut self, name: &str, description: &str) {
        if description.is_empty() {
            return;
        }
        if let Some(tool) = self.tools.iter_mut().find(|t| t.name == name) {
            description.clone_into(&mut tool.description);
        }
    }

    /// Iterate the tools in insertion order.
    pub fn tools(&self) -> impl Iterator<Item = &Tool> {
        self.tools.iter()
    }

    /// Whether the registry holds no tools.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Serialise to the OpenAI `tools` array shape; empty registry → `[]`.
    #[must_use]
    pub fn as_openai_tools(&self) -> Vec<Value> {
        self.tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                })
            })
            .collect()
    }
}

/// Serialise an [`ImageResult`] for a tool message per the client's `multimodal`
/// capability.
///
/// `multimodal = false` → the description string; `multimodal = true` → a
/// `[text, image_url]` content-block list.
#[must_use]
pub fn serialize_image_result(res: &ImageResult, multimodal: bool) -> Content {
    if !multimodal {
        return Content::Text(res.description.clone());
    }
    Content::Blocks(vec![
        json!({"type": "text", "text": res.description}),
        json!({
            "type": "image_url",
            "image_url": {
                "url": format!("data:{};base64,{}", res.media_type, res.jpeg_base64),
            },
        }),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noop_handler() -> Arc<dyn ToolHandler> {
        Arc::new(FnHandler(|_a: Value, _c: ToolContext| async move {
            Ok(ToolOutput::Text("ok".to_owned()))
        }))
    }

    fn make_tool(name: &str) -> Tool {
        Tool::new(
            name,
            format!("{name} tool"),
            json!({"type": "object", "properties": {}}),
            noop_handler(),
        )
    }

    #[test]
    fn register_and_get_round_trip() {
        let mut registry = ToolRegistry::new();
        registry.register(make_tool("echo")).unwrap();
        assert!(registry.get("echo").is_some());
        assert_eq!(registry.get("echo").unwrap().name, "echo");
    }

    #[test]
    fn get_unknown_name_is_none() {
        let registry = ToolRegistry::new();
        assert!(registry.get("nope").is_none());
    }

    #[test]
    fn duplicate_name_register_is_error() {
        let mut registry = ToolRegistry::new();
        registry.register(make_tool("echo")).unwrap();
        let err = registry.register(make_tool("echo")).unwrap_err();
        assert_eq!(err, ToolError::Duplicate("echo".to_owned()));
        assert!(err.to_string().contains("echo"));
    }

    #[test]
    fn as_openai_tools_shape_matches_function_calling_schema() {
        let mut registry = ToolRegistry::new();
        let params = json!({
            "type": "object",
            "properties": {
                "when": {"type": "string", "format": "date-time"},
                "reason": {"type": "string", "maxLength": 200},
            },
            "required": ["reason"],
        });
        registry
            .register(Tool::new(
                "set_alarm",
                "Schedule a wake.",
                params.clone(),
                noop_handler(),
            ))
            .unwrap();
        let expected = json!([
            {
                "type": "function",
                "function": {
                    "name": "set_alarm",
                    "description": "Schedule a wake.",
                    "parameters": with_silent_flag(params),
                },
            }
        ]);
        assert_eq!(Value::Array(registry.as_openai_tools()), expected);
    }

    // -- shared `silent` flag ------------------------------------------------

    #[test]
    fn tool_new_injects_silent_flag_defaulting_true() {
        let tool = make_tool("echo");
        let flag = &tool.parameters["properties"]["silent"];
        assert_eq!(flag["type"], "boolean");
        assert_eq!(flag["default"], json!(true));
        assert!(
            flag["description"]
                .as_str()
                .unwrap_or_default()
                .contains("Pass false")
        );
    }

    #[test]
    fn look_first_flips_the_silent_flag_default_and_wording() {
        let tool = make_tool("peek").look_first();
        assert!(tool.look_first);
        assert!(!make_tool("echo").look_first);
        let flag = &tool.parameters["properties"]["silent"];
        assert_eq!(flag["type"], "boolean");
        assert_eq!(flag["default"], json!(false));
        let description = flag["description"].as_str().unwrap_or_default();
        assert!(description.contains("Pass true"), "{description}");
        assert!(
            description.contains("reply in the same turn"),
            "{description}"
        );
    }

    #[test]
    fn asks_for_silence_only_on_explicit_true() {
        assert!(asks_for_silence(&json!({"silent": true})));
        assert!(!asks_for_silence(&json!({"silent": false})));
        assert!(!asks_for_silence(&json!({})));
        assert!(!asks_for_silence(&json!({"silent": "true"})));
    }

    #[test]
    fn silent_flag_is_never_required() {
        let tool = Tool::new(
            "echo",
            "",
            json!({"type": "object", "properties": {}, "required": ["x"]}),
            noop_handler(),
        );
        assert_eq!(tool.parameters["required"], json!(["x"]));
    }

    #[test]
    fn with_silent_flag_creates_missing_properties() {
        let out = with_silent_flag(json!({}));
        assert_eq!(out["properties"]["silent"]["type"], "boolean");
    }

    #[test]
    fn with_silent_flag_keeps_sibling_properties() {
        let out = with_silent_flag(json!({
            "type": "object",
            "properties": {"reason": {"type": "string"}},
        }));
        assert_eq!(out["properties"]["reason"]["type"], "string");
        assert_eq!(out["properties"]["silent"]["default"], json!(true));
    }

    #[test]
    fn with_silent_flag_leaves_non_object_schema_alone() {
        assert_eq!(with_silent_flag(json!("nope")), json!("nope"));
    }

    #[test]
    fn opts_into_speech_only_on_explicit_false() {
        assert!(opts_into_speech(&json!({"silent": false})));
        assert!(!opts_into_speech(&json!({"silent": true})));
        assert!(!opts_into_speech(&json!({})));
        assert!(!opts_into_speech(&json!({"silent": null})));
        assert!(!opts_into_speech(&json!({"silent": "false"})));
    }

    #[test]
    fn as_openai_tools_empty_registry_returns_empty() {
        let registry = ToolRegistry::new();
        assert!(registry.as_openai_tools().is_empty());
    }

    #[test]
    fn tools_iteration_returns_all_registered() {
        let mut registry = ToolRegistry::new();
        registry.register(make_tool("a")).unwrap();
        registry.register(make_tool("b")).unwrap();
        let mut names: Vec<&str> = registry.tools().map(|t| t.name.as_str()).collect();
        names.sort_unstable();
        assert_eq!(names, ["a", "b"]);
    }

    #[test]
    fn default_timeout_is_set() {
        assert!(make_tool("echo").timeout_s > 0.0);
    }

    #[test]
    fn image_result_carries_both() {
        let result = ImageResult::new("a cat", "abc123");
        assert_eq!(result.description, "a cat");
        assert_eq!(result.jpeg_base64, "abc123");
        assert_eq!(result.media_type, "image/jpeg");
    }

    #[test]
    fn serialize_image_result_text_only() {
        let res = ImageResult::new("a cat", "abc123");
        assert_eq!(
            serialize_image_result(&res, false),
            Content::Text("a cat".to_owned())
        );
    }

    #[test]
    fn serialize_image_result_multimodal() {
        let res = ImageResult::new("a cat", "abc123");
        let out = serialize_image_result(&res, true);
        let Content::Blocks(blocks) = out else {
            panic!("expected blocks");
        };
        assert_eq!(blocks[0], json!({"type": "text", "text": "a cat"}));
        assert_eq!(blocks[1]["type"], "image_url");
        assert_eq!(
            blocks[1]["image_url"]["url"],
            "data:image/jpeg;base64,abc123"
        );
    }
}
