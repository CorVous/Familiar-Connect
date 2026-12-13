//! Tool-calling integration tests for `TextResponder` (subsystem 06).
//!
//! Port note: `HistoryTurn` exposes no `tool_calls_json` / `tool_call_id`
//! accessor, so these assert the persisted **role sequence** (T14's pinned
//! `user, assistant(tool_calls), tool, assistant(text)`) plus turn contents,
//! rather than the raw column strings.

#![allow(clippy::significant_drop_tightening)]

#[path = "responders_support/mod.rs"]
mod support;

use std::sync::{Arc, Mutex};

use familiar_connect::bus::in_process::InProcessEventBus;
use familiar_connect::bus::router::TurnRouter;
use familiar_connect::history::async_store::AsyncHistoryStore;
use familiar_connect::processors::text_responder::TextResponder;
use familiar_connect::tools::registry::{FnHandler, Tool, ToolContext, ToolOutput, ToolRegistry};
use serde_json::{Value, json};

use support::{
    CapturingSend, ScriptedLlm, ScriptedToolLlm, TestFocusManager, discord_text_event, finish,
    make_assembler, simple_ctx_factory, store, tc_delta, text_delta, text_payload,
};

const fn bus() -> InProcessEventBus {
    InProcessEventBus::new()
}

fn responder_with_tools(
    s: Arc<AsyncHistoryStore>,
    llm: Arc<ScriptedToolLlm>,
    send: Arc<CapturingSend>,
    registry: Arc<ToolRegistry>,
) -> TextResponder {
    let assembler = make_assembler(Arc::clone(&s));
    TextResponder::new(assembler, llm, send, s, Arc::new(TurnRouter::new()), "fam")
        .with_tools(registry, simple_ctx_factory())
}

fn args_recording_tool(name: &str, sink: Arc<Mutex<Vec<Value>>>) -> Tool {
    let handler = FnHandler(move |args: Value, _ctx: ToolContext| {
        let sink = Arc::clone(&sink);
        async move {
            sink.lock().unwrap().push(args);
            Ok(ToolOutput::Text(json!({"ok": true}).to_string()))
        }
    });
    Tool::new(name, "", json!({}), Arc::new(handler))
}

#[tokio::test]
async fn runs_agentic_loop_full_turn() {
    let s = store();
    let seen: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let mut reg = ToolRegistry::new();
    reg.register(args_recording_tool("set_alarm", Arc::clone(&seen)))
        .unwrap();
    let llm = Arc::new(ScriptedToolLlm::new(vec![
        vec![
            tc_delta(
                "c1",
                "set_alarm",
                json!({"reason": "ping", "delay_seconds": 30, "silent": false}),
            ),
            finish("tool_calls"),
        ],
        vec![text_delta("Alarm set."), finish("stop")],
    ]));
    let send = Arc::new(CapturingSend::new());
    let r = responder_with_tools(Arc::clone(&s), llm, send.clone(), Arc::new(reg));
    r.handle(
        &discord_text_event(text_payload(42, "set an alarm"), "e-1"),
        &bus(),
    )
    .await
    .unwrap();

    assert_eq!(
        *seen.lock().unwrap(),
        vec![json!({"reason": "ping", "delay_seconds": 30, "silent": false})]
    );
    let calls = send.calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, 42);
    assert_eq!(calls[0].1, "Alarm set.");

    let turns = s.sync().recent("fam", 42, 20, None, None).unwrap();
    let roles: Vec<&str> = turns.iter().map(|t| t.role.as_str()).collect();
    assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);
    assert_eq!(
        serde_json::from_str::<Value>(&turns[2].content).unwrap(),
        json!({"ok": true})
    );
    assert_eq!(turns[3].content, "Alarm set.");
}

#[tokio::test]
async fn empty_completion_retries_once() {
    let s = store();
    let reg = Arc::new(ToolRegistry::new());
    let llm = Arc::new(ScriptedToolLlm::new(vec![
        vec![finish("stop")],
        vec![text_delta("Better."), finish("stop")],
    ]));
    let send = Arc::new(CapturingSend::new());
    let r = responder_with_tools(Arc::clone(&s), Arc::clone(&llm), send.clone(), reg);
    r.handle(&discord_text_event(text_payload(42, "hi"), "e-1"), &bus())
        .await
        .unwrap();
    assert_eq!(llm.call_count(), 2);
    assert_eq!(send.calls().len(), 1);
    assert_eq!(send.calls()[0].1, "Better.");
}

#[tokio::test]
async fn empty_completion_retries_only_once() {
    let s = store();
    let reg = Arc::new(ToolRegistry::new());
    let llm = Arc::new(ScriptedToolLlm::new(vec![
        vec![finish("stop")],
        vec![finish("stop")],
    ]));
    let send = Arc::new(CapturingSend::new());
    let r = responder_with_tools(Arc::clone(&s), Arc::clone(&llm), send.clone(), reg);
    r.handle(&discord_text_event(text_payload(42, "hi"), "e-1"), &bus())
        .await
        .unwrap();
    assert_eq!(llm.call_count(), 2);
    assert!(send.calls().is_empty());
}

#[tokio::test]
async fn images_threaded_into_tool_context() {
    let s = store();
    let captured: Arc<Mutex<Vec<std::collections::HashMap<String, String>>>> =
        Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&captured);
    let handler = FnHandler(move |_args: Value, ctx: ToolContext| {
        let sink = Arc::clone(&sink);
        let images = ctx.images;
        async move {
            sink.lock().unwrap().push(images);
            Ok(ToolOutput::Text(json!({"ok": true}).to_string()))
        }
    });
    let mut reg = ToolRegistry::new();
    reg.register(Tool::new("set_alarm", "", json!({}), Arc::new(handler)))
        .unwrap();
    let llm = Arc::new(ScriptedToolLlm::new(vec![
        vec![
            tc_delta(
                "c1",
                "set_alarm",
                json!({"reason": "ping", "delay_seconds": 10}),
            ),
            finish("tool_calls"),
        ],
        vec![text_delta("Done."), finish("stop")],
    ]));
    let send = Arc::new(CapturingSend::new());
    let r = responder_with_tools(Arc::clone(&s), llm, send, Arc::new(reg));

    let mut payload = text_payload(42, "look");
    payload.images.insert(
        "img_0".to_owned(),
        "http://cdn.example.com/cat.png".to_owned(),
    );
    r.handle(&discord_text_event(payload, "e-1"), &bus())
        .await
        .unwrap();

    let cap = captured.lock().unwrap();
    assert_eq!(cap.len(), 1);
    assert_eq!(
        cap[0].get("img_0").map(String::as_str),
        Some("http://cdn.example.com/cat.png")
    );
}

#[tokio::test]
async fn staged_message_images_are_persisted() {
    let s = store();
    let assembler = make_assembler(Arc::clone(&s));
    let r = TextResponder::new(
        assembler,
        Arc::new(ScriptedLlm::new(&["should not be called"])),
        Arc::new(CapturingSend::new()),
        Arc::clone(&s),
        Arc::new(TurnRouter::new()),
        "fam",
    )
    .with_focus_manager(Arc::new(TestFocusManager::unfocused()));

    let mut payload = text_payload(42, "look [image: img_abc123de (cat.png)]");
    payload.images.insert(
        "img_abc123de".to_owned(),
        "http://cdn.example.com/cat.png".to_owned(),
    );
    r.handle(&discord_text_event(payload, "e-1"), &bus())
        .await
        .unwrap();

    let turn = s.sync().recent("fam", 42, 10, None, None).unwrap();
    assert!(turn[0].consumed_at.is_none());
    assert_eq!(
        s.image_url(42, "img_abc123de").await.unwrap(),
        Some("http://cdn.example.com/cat.png".to_owned())
    );
}

#[tokio::test]
async fn image_tools_only_enters_loop() {
    let s = store();
    let seen: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let mut reg = ToolRegistry::new();
    reg.register(args_recording_tool("view_image", Arc::clone(&seen)))
        .unwrap();
    // tool_calling disabled, image_tools enabled → still enters the loop.
    let llm = Arc::new(
        ScriptedToolLlm::new(vec![
            vec![
                tc_delta(
                    "c1",
                    "view_image",
                    json!({"image_id": "img_0", "silent": false}),
                ),
                finish("tool_calls"),
            ],
            vec![text_delta("Looks like a cat."), finish("stop")],
        ])
        .with_flags(false, true),
    );
    let send = Arc::new(CapturingSend::new());
    let r = responder_with_tools(Arc::clone(&s), llm, send.clone(), Arc::new(reg));
    r.handle(
        &discord_text_event(text_payload(42, "look at img_0"), "e-1"),
        &bus(),
    )
    .await
    .unwrap();
    assert_eq!(seen.lock().unwrap().len(), 1);
    assert_eq!(send.calls()[0].1, "Looks like a cat.");
}

/// The inversion, end to end: a tool call with no `silent` argument suppresses
/// the reply — nothing is sent, and no assistant prose turn is written.
#[tokio::test]
async fn tool_call_without_silent_argument_suppresses_the_reply() {
    let s = store();
    let seen: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let mut reg = ToolRegistry::new();
    reg.register(args_recording_tool("set_alarm", Arc::clone(&seen)))
        .unwrap();
    let llm = Arc::new(ScriptedToolLlm::new(vec![
        vec![
            tc_delta("c1", "set_alarm", json!({"reason": "ping"})),
            finish("tool_calls"),
        ],
        vec![text_delta("Alarm set."), finish("stop")],
    ]));
    let send = Arc::new(CapturingSend::new());
    let r = responder_with_tools(Arc::clone(&s), llm, send.clone(), Arc::new(reg));
    r.handle(
        &discord_text_event(text_payload(42, "set an alarm"), "e-1"),
        &bus(),
    )
    .await
    .unwrap();
    assert_eq!(seen.lock().unwrap().len(), 1, "the tool still runs");
    assert!(send.calls().is_empty());
    // The call itself is still history; only the reply is suppressed.
    let turns = s.sync().recent("fam", 42, 20, None, None).unwrap();
    let roles: Vec<&str> = turns.iter().map(|t| t.role.as_str()).collect();
    assert_eq!(roles, ["user", "assistant", "tool"]);
}

/// The `silent` tool alone: nothing runs, nothing is said, and neither the call
/// nor its private reasoning reaches history.
#[tokio::test]
async fn silent_tool_alone_yields_a_silent_turn() {
    let s = store();
    let mut reg = ToolRegistry::new();
    reg.register(familiar_connect::tools::silent::build_silent_tool())
        .unwrap();
    let llm = Arc::new(ScriptedToolLlm::new(vec![vec![
        tc_delta("c1", "silent", json!({"reasoning": "not for me"})),
        finish("tool_calls"),
    ]]));
    let send = Arc::new(CapturingSend::new());
    let r = responder_with_tools(Arc::clone(&s), llm, send.clone(), Arc::new(reg));
    r.handle(
        &discord_text_event(text_payload(42, "chatter"), "e-1"),
        &bus(),
    )
    .await
    .unwrap();
    assert!(send.calls().is_empty());
    let turns = s.sync().recent("fam", 42, 20, None, None).unwrap();
    let roles: Vec<&str> = turns.iter().map(|t| t.role.as_str()).collect();
    assert_eq!(roles, ["user"]);
    assert!(turns.iter().all(|t| !t.content.contains("not for me")));
}

/// Gemini sometimes returns a `silent` call as plain text with no structured
/// call (`CALL:default_api:silent{…}`). That is still her choosing silence:
/// nothing is posted and the leaked text never reaches history.
#[tokio::test]
async fn silent_call_written_as_text_yields_a_silent_turn() {
    for leak in [
        "CALL:default_api:silent{reasoning:The bit has run for many turns; nobody asked me \
         anything here, so I will let it rest.}",
        " callable:default_api:silent{reasoning:they are reacting to their own username",
        "?[thought\n]CALL:default_api:silent{reasoning:Just a popcorn emoji reaction, nothing \
         addressed to her.}",
    ] {
        let s = store();
        let mut reg = ToolRegistry::new();
        reg.register(familiar_connect::tools::silent::build_silent_tool())
            .unwrap();
        let llm = Arc::new(ScriptedToolLlm::new(vec![vec![
            text_delta(leak),
            finish("stop"),
        ]]));
        let send = Arc::new(CapturingSend::new());
        let r = responder_with_tools(Arc::clone(&s), llm, send.clone(), Arc::new(reg));
        r.handle(
            &discord_text_event(text_payload(42, "chatter"), "e-1"),
            &bus(),
        )
        .await
        .unwrap();
        assert!(send.calls().is_empty(), "{leak}: {:?}", send.calls());
        let turns = s.sync().recent("fam", 42, 20, None, None).unwrap();
        let roles: Vec<&str> = turns.iter().map(|t| t.role.as_str()).collect();
        assert_eq!(roles, ["user"], "{leak}");
        assert!(turns.iter().all(|t| !t.content.contains("default_api")));
    }
}

/// A leaked thought marker (`?[thought\n]`) ahead of a reply is dropped: the
/// reply is posted and recorded without it, so she never sees the marker in
/// her own history.
#[tokio::test]
async fn thought_marker_is_stripped_from_the_posted_and_recorded_reply() {
    let s = store();
    let mut reg = ToolRegistry::new();
    reg.register(familiar_connect::tools::silent::build_silent_tool())
        .unwrap();
    let llm = Arc::new(ScriptedToolLlm::new(vec![vec![
        text_delta("?[thought\n]"),
        text_delta("I have two ears and neither was asleep."),
        finish("stop"),
    ]]));
    let send = Arc::new(CapturingSend::new());
    let r = responder_with_tools(Arc::clone(&s), llm, send.clone(), Arc::new(reg));
    r.handle(
        &discord_text_event(text_payload(42, "hello?"), "e-1"),
        &bus(),
    )
    .await
    .unwrap();
    let reply = "I have two ears and neither was asleep.";
    assert_eq!(send.calls(), vec![(42, reply.to_owned(), None, vec![])]);
    let turns = s.sync().recent("fam", 42, 20, None, None).unwrap();
    let said: Vec<&str> = turns
        .iter()
        .filter(|t| t.role == "assistant")
        .map(|t| t.content.as_str())
        .collect();
    assert_eq!(said, [reply]);
}

/// The marker (or a call written as text) beside a real tool call: the
/// tool-call turn is recorded without it, so it is never replayed to her as
/// her own words.
#[tokio::test]
async fn leaked_text_beside_a_tool_call_is_not_recorded() {
    for written in [
        "?[thought\n]",
        "?[thought\n]CALL:default_api:silent{reasoning: nobody asked}",
    ] {
        let s = store();
        let mut reg = ToolRegistry::new();
        let handler = FnHandler(|_args: Value, _ctx: ToolContext| async move {
            Ok(ToolOutput::Text(json!({"ok": true}).to_string()))
        });
        reg.register(Tool::new("set_alarm", "", json!({}), Arc::new(handler)))
            .unwrap();
        let llm = Arc::new(ScriptedToolLlm::new(vec![
            vec![
                text_delta(written),
                tc_delta(
                    "c1",
                    "set_alarm",
                    json!({"reason": "a", "delay_seconds": 5}),
                ),
                finish("tool_calls"),
            ],
            vec![finish("stop")],
        ]));
        let send = Arc::new(CapturingSend::new());
        let r = responder_with_tools(Arc::clone(&s), llm, send.clone(), Arc::new(reg));
        r.handle(
            &discord_text_event(text_payload(42, "wake me at six"), "e-1"),
            &bus(),
        )
        .await
        .unwrap();
        assert!(send.calls().is_empty(), "{written:?}: {:?}", send.calls());
        let turns = s.sync().recent("fam", 42, 20, None, None).unwrap();
        let call_turns: Vec<&str> = turns
            .iter()
            .filter(|t| t.role == "assistant")
            .map(|t| t.content.as_str())
            .collect();
        assert_eq!(call_turns, [""], "{written:?}");
    }
}

#[tokio::test]
async fn loop_max_iterations_caps_agentic_loop() {
    let s = store();
    let mut reg = ToolRegistry::new();
    let handler = FnHandler(|_args: Value, _ctx: ToolContext| async move {
        Ok(ToolOutput::Text(json!({"ok": true}).to_string()))
    });
    reg.register(Tool::new("set_alarm", "", json!({}), Arc::new(handler)))
        .unwrap();
    // Every iteration asks for another tool call — only the cap stops it.
    let llm = Arc::new(ScriptedToolLlm::new(vec![
        vec![
            tc_delta(
                "c1",
                "set_alarm",
                json!({"reason": "a", "delay_seconds": 5}),
            ),
            finish("tool_calls"),
        ],
        vec![
            tc_delta(
                "c2",
                "set_alarm",
                json!({"reason": "b", "delay_seconds": 5}),
            ),
            finish("tool_calls"),
        ],
    ]));
    let send = Arc::new(CapturingSend::new());
    let assembler = make_assembler(Arc::clone(&s));
    let llm_dyn: Arc<dyn familiar_connect::processors::ResponderLlm> = llm.clone();
    let r = TextResponder::new(
        assembler,
        llm_dyn,
        send,
        s,
        Arc::new(TurnRouter::new()),
        "fam",
    )
    .with_tools(Arc::new(reg), simple_ctx_factory())
    .with_loop_max_iterations(1);
    r.handle(
        &discord_text_event(text_payload(42, "set an alarm"), "e-1"),
        &bus(),
    )
    .await
    .unwrap();
    assert_eq!(llm.call_count(), 1);
}

// ---------------------------------------------------------------------------
// Leak shapes of a local Qwen (a `silent` call that lands in the text)
// ---------------------------------------------------------------------------

/// The call written as text is still her choosing silence: nothing is posted
/// and the leaked text never reaches history, where she would copy it.
#[tokio::test]
async fn local_model_silent_leaks_yield_a_silent_turn() {
    for leak in [
        "silent\n{\n  \"reasoning\": \"Not aimed at me.\"\n}",
        "{\"reasoning\": \"Directly addressed; must answer.\", \"silent\": true}",
        "<tool_call>\n{\"name\": \"silent\", \"arguments\": {\"reasoning\": \"x\"}}\n</tool_call>",
    ] {
        // Whole, and split mid-token as a stream delivers it.
        let (head, tail) = leak.split_at(4);
        for deltas in [vec![leak], vec![head, tail]] {
            let s = store();
            let mut reg = ToolRegistry::new();
            reg.register(familiar_connect::tools::silent::build_silent_tool())
                .unwrap();
            let mut script: Vec<_> = deltas.iter().map(|d| text_delta(d)).collect();
            script.push(finish("stop"));
            let llm = Arc::new(ScriptedToolLlm::new(vec![script]));
            let send = Arc::new(CapturingSend::new());
            let r = responder_with_tools(
                Arc::clone(&s),
                Arc::clone(&llm),
                send.clone(),
                Arc::new(reg),
            );
            r.handle(
                &discord_text_event(text_payload(42, "chatter"), "e-1"),
                &bus(),
            )
            .await
            .unwrap();
            assert!(send.calls().is_empty(), "{leak}: {:?}", send.calls());
            assert_eq!(llm.call_count(), 1, "{leak}: a silent leak is not retried");
            let turns = s.sync().recent("fam", 42, 20, None, None).unwrap();
            let roles: Vec<&str> = turns.iter().map(|t| t.role.as_str()).collect();
            assert_eq!(roles, ["user"], "{leak}");
        }
    }
}

/// A leak written beside a look-first call belongs to that message only: the
/// reply she writes after the result is still posted, and the leak is never
/// recorded.
#[tokio::test]
async fn a_leak_beside_a_look_does_not_silence_the_reply_after_it() {
    for leak in [
        "{\"reasoning\": \"Checking first.\", \"silent\": false}",
        "silent\n{\"reasoning\": \"Checking first.\"}",
    ] {
        let s = store();
        let mut reg = ToolRegistry::new();
        let handler = FnHandler(|_args: Value, _ctx: ToolContext| async move {
            Ok(ToolOutput::Text("three unread".to_owned()))
        });
        reg.register(Tool::new("peek", "", json!({}), Arc::new(handler)).look_first())
            .unwrap();
        let llm = Arc::new(ScriptedToolLlm::new(vec![
            vec![
                text_delta(leak),
                tc_delta("c1", "peek", json!({})),
                finish("tool_calls"),
            ],
            vec![
                text_delta("Three of you, and all shouting."),
                finish("stop"),
            ],
        ]));
        let send = Arc::new(CapturingSend::new());
        let r = responder_with_tools(Arc::clone(&s), llm, send.clone(), Arc::new(reg));
        r.handle(
            &discord_text_event(text_payload(42, "what did I miss"), "e-1"),
            &bus(),
        )
        .await
        .unwrap();
        let posted: Vec<String> = send.calls().into_iter().map(|c| c.1).collect();
        assert_eq!(posted, ["Three of you, and all shouting."], "{leak}");
        let turns = s.sync().recent("fam", 42, 20, None, None).unwrap();
        assert!(
            turns.iter().all(|t| !t.content.contains("Checking first")),
            "{leak}: leak recorded"
        );
    }
}

/// The retry after an empty completion re-sends the conversation as it stood:
/// no request may end on the empty assistant turn the first attempt produced.
#[tokio::test]
async fn empty_completion_retry_does_not_resend_the_empty_reply() {
    let s = store();
    let reg = Arc::new(ToolRegistry::new());
    let llm = Arc::new(ScriptedToolLlm::new(vec![
        vec![finish("stop")],
        vec![text_delta("Better."), finish("stop")],
    ]));
    let send = Arc::new(CapturingSend::new());
    let r = responder_with_tools(Arc::clone(&s), Arc::clone(&llm), send.clone(), reg);
    r.handle(&discord_text_event(text_payload(42, "hi"), "e-1"), &bus())
        .await
        .unwrap();
    let calls = llm.calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].len(), calls[1].len(), "same conversation re-sent");
    assert_ne!(calls[1].last().unwrap().role, "assistant");
    assert_eq!(send.calls()[0].1, "Better.");
}

/// A reply that is only a tool call leaked as text strips to nothing and is
/// retried like an empty one: the leak is not re-sent as her own turn, and
/// the retried reply gets a fresh leak check.
#[tokio::test]
async fn empty_completion_retry_does_not_resend_a_leaked_call() {
    for leak in [
        "<tool_call>\n{\"name\": \"read_channel\", \"arguments\": {}}\n</tool_call>",
        "read_channel(channel_id=\"1\")",
    ] {
        let s = store();
        let reg = Arc::new(ToolRegistry::new());
        let llm = Arc::new(ScriptedToolLlm::new(vec![
            vec![text_delta(leak), finish("stop")],
            vec![text_delta("Better."), finish("stop")],
        ]));
        let send = Arc::new(CapturingSend::new());
        let r = responder_with_tools(Arc::clone(&s), Arc::clone(&llm), send.clone(), reg);
        r.handle(&discord_text_event(text_payload(42, "hi"), "e-1"), &bus())
            .await
            .unwrap();
        let calls = llm.calls();
        assert_eq!(calls.len(), 2, "{leak}");
        assert_eq!(calls[0].len(), calls[1].len(), "{leak}: same conversation");
        assert_ne!(calls[1].last().unwrap().role, "assistant", "{leak}");
        assert_eq!(send.calls().len(), 1, "{leak}");
        assert_eq!(send.calls()[0].1, "Better.", "{leak}");
    }
}
