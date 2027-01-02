#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Entry {
    Seed(Scenario),
    #[cfg(unix)]
    ShellStop,
    #[cfg(unix)]
    ShellOutput,
    #[cfg(unix)]
    SessionHand,
    ShellMemory,
}

macro_rules! scenarios {
    ($($(#[$cfg:meta])* $name:literal => $variant:ident,)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum Scenario {
            $($variant,)*
        }

        pub(crate) const ALL: &[(&str, Entry)] = &[
            $($(#[$cfg])* ($name, Entry::Seed(Scenario::$variant)),)*
            #[cfg(unix)]
            ("shell_stop", Entry::ShellStop),
            #[cfg(unix)]
            ("shell_output", Entry::ShellOutput),
            #[cfg(unix)]
            ("session_hand", Entry::SessionHand),
            ("shell_memory", Entry::ShellMemory),
        ];
    };
}

scenarios! {
    "agents" => Agents,
    "turns" => Turns,
    "runtime" => Runtime,
    "websocket" => Websocket,
    "http_server" => HttpServer,
    #[cfg(unix)]
    "alloc" => Alloc,
    #[cfg(unix)]
    "egress" => Egress,
    "mpp" => Mpp,
    "acp" => Acp,
    "sync" => Sync,
    "streams" => Streams,
    "cell_calls" => CellCalls,
    "log_query" => LogQuery,
    "long_thread" => LongThread,
    "request_close" => RequestClose,
    "host_interrupt" => HostInterrupt,
    "steer_carry" => SteerCarry,
    "antigravity_durable" => AntigravityDurable,
    "event_cursor" => EventCursor,
    "inbox_stress" => InboxStress,
    #[cfg(unix)]
    "capture" => Capture,
    "executor" => Executor,
    #[cfg(target_os = "linux")]
    "dns" => Dns,
    "board" => Board,
    "board_shards" => BoardShards,
    "controlplane" => Controlplane,
    "cost" => Cost,
    "compaction_cache" => CompactionCache,
    "plog" => Plog,
    "secrets" => Secrets,
    "computer_fast" => ComputerFast,
    "mcp_events" => McpEvents,
    "hand_router" => HandRouter,
    "workspace_host" => WorkspaceHost,
    "board_sync" => BoardSync,
    "dispatcher" => Dispatcher,
    "board_steer" => BoardSteer,
    "board_brief" => BoardBrief,
    "workspace_fs" => WorkspaceFs,
    "repo_cache" => RepoCache,
    "workspace_sql" => WorkspaceSql,
    "git_remote" => GitRemote,
    "workspace_stack" => WorkspaceStack,
    "workspace_crash" => WorkspaceCrash,
    "live" => Live,
    "partitions" => Partitions,
    "lease" => Lease,
    "durable" => Durable,
    "scale" => Scale,
    "hand_auto" => HandAuto,
    "naming" => Naming,
    "nested_meta" => NestedMeta,
    "gc_unwind" => GcUnwind,
    "interp_drop" => InterpDrop,
    "credential_pool" => CredentialPool,
    "held_await" => HeldAwait,
    "slog" => Slog,
    "write_set" => WriteSet,
    "scope" => Scope,
    "pg_pool" => PgPool,
    "formats" => Formats,
    "memory" => Memory,
    "audit_parity" => AuditParity,
    "cross_provider_parity" => CrossProviderParity,
    "pi_parity" => PiParity,
    "freehand" => Freehand,
    "grok" => Grok,
    "codex_compaction" => CodexCompaction,
    "queued_prompt" => QueuedPrompt,
    "compaction_trigger" => CompactionTrigger,
    "compaction_ticket" => CompactionTicket,
    "prepared_compaction" => PreparedCompaction,
    "reopen_model" => ReopenModel,
    "fork_boundary" => ForkBoundary,
    "pi_compaction" => PiCompaction,
    "pi_harness_tools" => PiHarnessTools,
    "prompt_pin" => PromptPin,
    "pi_unlisted_tools" => PiUnlistedTools,
    "fork_transient" => ForkTransient,
    "cold_resume_wire" => ColdResumeWire,
    "refusal_fallback" => RefusalFallback,
    "rewind" => Rewind,
    "prompt_cache" => PromptCache,
    "wire_parity" => WireParity,
    "harness_bisect" => HarnessBisect,
    "shard_pack" => ShardPack,
    "words_before_tools" => WordsBeforeTools,
}

pub(crate) fn names() -> impl Iterator<Item = &'static str> {
    ALL.iter().map(|&(name, _)| name)
}
