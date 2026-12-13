//! Registry-builder helpers (subsystem 08).
//!
//! Extracted so tests can compose registries without the full wiring. The focus
//! manager and image-tools/describe knobs are *gates*: the tools reach the live
//! focus manager / store / scheduler through the per-call [`ToolContext`], so the
//! builder only needs to know *whether* to include each tool, so a `bool`
//! gate is enough. The activity engine is passed by value because
//! its catalog shapes the `start_activity` schema at build time.

use std::sync::Arc;

use crate::tools::alarm::{build_alarm_tool, build_cancel_alarm_tool};
use crate::tools::image_policy::ImageUrlPolicy;
use crate::tools::registry::ToolRegistry;
use crate::tools::scheduler::AlarmScheduler;
use crate::tools::start_activity::StartActivityEngine;

// Re-exported so the shipped tool builders are reachable from this module
// path, as tests / wiring expect.
pub use crate::tools::read_channel::build_read_channel_tool;
pub use crate::tools::shift_focus::build_shift_focus_tool;
pub use crate::tools::silent::build_silent_tool;
pub use crate::tools::start_activity::build_start_activity_tool;

/// Voice-tier registry.
///
/// `set_alarm` + `cancel_alarm` + `silent`; `shift_focus` when a focus manager
/// is present. `view_image` / `read_channel` / `start_activity` are never in
/// the voice registry. No tool is look-first here: the voice path speaks
/// sentence by sentence as text streams, and keeps its own "a tool call means
/// silence" latch.
#[must_use]
pub fn build_voice_registry(scheduler: &AlarmScheduler, with_focus_manager: bool) -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    registry
        .register(build_alarm_tool(scheduler))
        .expect("unique tool");
    registry
        .register(build_cancel_alarm_tool(scheduler))
        .expect("unique tool");
    if with_focus_manager {
        registry
            .register(build_shift_focus_tool())
            .expect("unique tool");
    }
    register_silent_last(&mut registry);
    registry
}

/// `silent` goes last in every registry: some models reach for whichever tool
/// closes the list when unsure, and "say nothing" is the safe one to reach for.
fn register_silent_last(registry: &mut ToolRegistry) {
    registry.register(build_silent_tool()).expect("unique tool");
}

/// Text-tier registry.
///
/// `set_alarm` + `cancel_alarm` + `silent`; plus `view_image` (when
/// `image_tools`, gated by `image_url_policy`), `shift_focus` + `read_channel`
/// (when a focus manager is present), and `start_activity` (when an activity
/// engine is provided, with its config-sourced description). The three tools
/// that show her something — `view_image`, `shift_focus`, `read_channel` — are
/// [`Tool::look_first`]: a reply written after their result is posted.
#[must_use]
pub fn build_text_registry(
    scheduler: &AlarmScheduler,
    image_tools: bool,
    describe_constraints: &str,
    image_url_policy: &ImageUrlPolicy,
    with_focus_manager: bool,
    activity_engine: Option<Arc<dyn StartActivityEngine>>,
    start_activity_description: &str,
) -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    registry
        .register(build_alarm_tool(scheduler))
        .expect("unique tool");
    registry
        .register(build_cancel_alarm_tool(scheduler))
        .expect("unique tool");
    if image_tools {
        #[cfg(feature = "images")]
        registry
            .register(
                crate::tools::image::build_view_image_tool(
                    describe_constraints,
                    Arc::new(crate::tools::image_policy::UrlGuard::production(
                        image_url_policy.clone(),
                    )),
                )
                .look_first(),
            )
            .expect("unique tool");
        #[cfg(not(feature = "images"))]
        let _ = (describe_constraints, image_url_policy);
    }
    if with_focus_manager {
        // Look-first in text: she reads the channel, then decides whether to
        // reply. Voice keeps `shift_focus` silent-by-default (see above).
        registry
            .register(build_shift_focus_tool().look_first())
            .expect("unique tool");
        registry
            .register(build_read_channel_tool().look_first())
            .expect("unique tool");
    }
    // text-only by design — absence while voice-connected is refused by the engine
    if let Some(engine) = activity_engine {
        registry
            .register(build_start_activity_tool(
                engine,
                start_activity_description,
            ))
            .expect("unique tool");
    }
    register_silent_last(&mut registry);
    registry
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::in_process::InProcessEventBus;
    use crate::bus::protocols::EventBus;
    use crate::history::async_store::AsyncHistoryStore;
    use crate::history::store::HistoryStore;
    use crate::tools::start_activity::ActivityCatalogEntry;
    use serde_json::{Value, json};
    use std::collections::BTreeSet;

    struct FakeEngine;
    impl StartActivityEngine for FakeEngine {
        fn catalog(&self) -> Vec<ActivityCatalogEntry> {
            vec![ActivityCatalogEntry {
                id: "creek_walk".into(),
                label: "a creek walk".into(),
                active_days: None,
                active_hours: None,
            }]
        }
        fn is_active(&self) -> bool {
            false
        }
        fn defer_start(&self, _type_id: &str, _note: Option<&str>) -> Value {
            json!({"ack": "ok"})
        }
    }

    fn scheduler() -> AlarmScheduler {
        let store = Arc::new(AsyncHistoryStore::new(
            HistoryStore::open(":memory:").unwrap(),
        ));
        let bus: Arc<dyn EventBus> = Arc::new(InProcessEventBus::new());
        AlarmScheduler::new(store, bus, "fam")
    }

    fn policy() -> ImageUrlPolicy {
        ImageUrlPolicy::default()
    }

    fn names(reg: &ToolRegistry) -> BTreeSet<String> {
        reg.tools().map(|t| t.name.clone()).collect()
    }

    #[test]
    fn voice_registry_includes_silent() {
        assert!(names(&build_voice_registry(&scheduler(), false)).contains("silent"));
    }

    #[test]
    fn text_registry_includes_silent() {
        assert!(
            names(&build_text_registry(
                &scheduler(),
                false,
                "",
                &policy(),
                false,
                None,
                ""
            ))
            .contains("silent")
        );
    }

    #[test]
    fn voice_registry_shift_focus_gated_on_fm() {
        assert!(!names(&build_voice_registry(&scheduler(), false)).contains("shift_focus"));
        assert!(names(&build_voice_registry(&scheduler(), true)).contains("shift_focus"));
    }

    #[test]
    fn text_registry_shift_focus_and_read_channel_gated_on_fm() {
        let with = names(&build_text_registry(
            &scheduler(),
            false,
            "",
            &policy(),
            true,
            None,
            "",
        ));
        assert!(with.contains("shift_focus"));
        assert!(with.contains("read_channel"));
        let without = names(&build_text_registry(
            &scheduler(),
            false,
            "",
            &policy(),
            false,
            None,
            "",
        ));
        assert!(!without.contains("shift_focus"));
    }

    #[test]
    fn voice_registry_never_has_start_activity_or_read_channel() {
        let n = names(&build_voice_registry(&scheduler(), true));
        assert!(!n.contains("start_activity"));
        assert!(!n.contains("read_channel"));
        assert!(!n.contains("view_image"));
    }

    #[test]
    fn text_registry_start_activity_gated_on_engine() {
        let with = names(&build_text_registry(
            &scheduler(),
            false,
            "",
            &policy(),
            false,
            Some(Arc::new(FakeEngine)),
            "",
        ));
        assert!(with.contains("start_activity"));
        let without = names(&build_text_registry(
            &scheduler(),
            false,
            "",
            &policy(),
            false,
            None,
            "",
        ));
        assert!(!without.contains("start_activity"));
    }

    /// #151: the roleplay policy is config text threaded through the builder,
    /// not a constant in `start_activity.rs`.
    #[test]
    fn start_activity_description_threads_from_the_builder() {
        let reg = build_text_registry(
            &scheduler(),
            false,
            "",
            &policy(),
            false,
            Some(Arc::new(FakeEngine)),
            "POLICY_MARKER",
        );
        let tool = reg
            .tools()
            .find(|t| t.name == "start_activity")
            .expect("start_activity registered");
        assert_eq!(tool.description, "POLICY_MARKER");
    }

    /// Look-first is a text-tier property of exactly the tools whose result
    /// she has to read before deciding whether to answer.
    #[test]
    fn only_the_text_tools_that_show_something_are_look_first() {
        let look_first = |reg: &ToolRegistry| -> BTreeSet<String> {
            reg.tools()
                .filter(|t| t.look_first)
                .map(|t| t.name.clone())
                .collect()
        };
        let text = build_text_registry(
            &scheduler(),
            true,
            "be brief",
            &policy(),
            true,
            Some(Arc::new(FakeEngine)),
            "go outside",
        );
        let mut expected: BTreeSet<String> = ["read_channel", "shift_focus"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        if cfg!(feature = "images") {
            expected.insert("view_image".to_owned());
        }
        assert_eq!(look_first(&text), expected);
        // Voice speaks as it streams and keeps every tool silent by default.
        assert_eq!(
            look_first(&build_voice_registry(&scheduler(), true)),
            BTreeSet::new()
        );
    }

    /// `silent` closes both tool lists, whatever else is registered.
    #[test]
    fn silent_is_registered_last() {
        let last = |reg: &ToolRegistry| reg.tools().last().map(|t| t.name.clone());
        for with_fm in [false, true] {
            assert_eq!(
                last(&build_voice_registry(&scheduler(), with_fm)).as_deref(),
                Some("silent")
            );
        }
        let full = build_text_registry(
            &scheduler(),
            true,
            "be brief",
            &policy(),
            true,
            Some(Arc::new(FakeEngine)),
            "go outside",
        );
        assert_eq!(last(&full).as_deref(), Some("silent"));
        let bare = build_text_registry(&scheduler(), false, "", &policy(), false, None, "");
        assert_eq!(last(&bare).as_deref(), Some("silent"));
    }

    #[test]
    fn silent_description_override_replaces_only_a_non_empty_wording() {
        let mut reg = build_voice_registry(&scheduler(), true);
        let built_in = reg.get("silent").unwrap().description.clone();
        reg.override_description("silent", "");
        assert_eq!(reg.get("silent").unwrap().description, built_in);
        reg.override_description("no_such_tool", "x");
        reg.override_description("silent", "Stay completely silent this turn.");
        assert_eq!(
            reg.get("silent").unwrap().description,
            "Stay completely silent this turn."
        );
        assert!(
            reg.as_openai_tools()
                .iter()
                .any(|t| t["function"]["description"] == "Stay completely silent this turn.")
        );
    }

    /// Every shipped tool but `silent` carries the shared `silent` flag — the
    /// whole registry, so a new tool cannot ship without it.
    #[test]
    fn every_tool_carries_the_silent_flag() {
        let registries = [
            build_voice_registry(&scheduler(), true),
            build_text_registry(
                &scheduler(),
                true,
                "be brief",
                &policy(),
                true,
                Some(Arc::new(FakeEngine)),
                "go outside",
            ),
        ];
        for reg in &registries {
            for tool in reg.tools() {
                // `silent` itself is the exception: the flag says nothing
                // about it, and offering it invites `silent(silent: false)`.
                if tool.name == "silent" {
                    assert!(tool.parameters["properties"].get("silent").is_none());
                    continue;
                }
                let flag = &tool.parameters["properties"]["silent"];
                assert_eq!(flag["type"], "boolean", "{}", tool.name);
                // Silent by default — except a look-first tool, whose result
                // she reads before deciding.
                assert_eq!(flag["default"], json!(!tool.look_first), "{}", tool.name);
                let required = tool.parameters["required"].as_array();
                assert!(
                    !required.is_some_and(|r| r.iter().any(|v| v == "silent")),
                    "{} marks silent required",
                    tool.name
                );
            }
        }
    }

    #[cfg(feature = "images")]
    #[test]
    fn text_registry_view_image_gated_on_image_tools() {
        let with = names(&build_text_registry(
            &scheduler(),
            true,
            "be brief",
            &policy(),
            false,
            None,
            "",
        ));
        assert!(with.contains("view_image"));
        let without = names(&build_text_registry(
            &scheduler(),
            false,
            "",
            &policy(),
            false,
            None,
            "",
        ));
        assert!(!without.contains("view_image"));
    }
}
