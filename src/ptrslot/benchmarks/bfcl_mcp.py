"""Benchmark #2 adapter: BFCL + Near-Neighbor Multi-Server MCP Tool Catalogs.

Provides:
  - ``load_bfcl_jsonl(...)``: loads standard public BFCL JSONL records (single, multiple,
    parallel, irrelevance/abstention) into ``CatalogSample`` and wraps each problem with
    configurable near-neighbor distractor tools up to ``catalog_size`` (``K in [16, 64]``).
  - ``build_near_neighbor_mcp_dataset(...)``: deterministic multi-server MCP stress dataset
    spanning 18 servers (including ``github``, ``gitlab``, ``linear``, ``jira``, ``slack``,
    ``discord``, ``notion``, ``gcal``, ``postgres``, ``s3``, ``stripe``, ``sentry`` plus
    cross-server sibling pairs) with strictly disjoint server namespaces across
    ``train``, ``valid``, and ``test`` (disjointness verified by ``leakage_audit.py``).
  - Stage 2 constrained slot grammar and scoring utilities:
    ``serialize_mcp_stage2_segments``, ``build_mcp_slot_grammar``, ``build_mcp_slot_specs``,
    ``parse_mcp_stage2``, and ``score_mcp_predictions``.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ptrslot.core.constrained_decoder import BalancedJsonGrammar, SlotDecodeSpec
from ptrslot.core.schema import Candidate, CatalogSample

MCP_ROUTE_LABELS: Tuple[str, ...] = ("exec", "abstain", "escalate")
MCP_ROUTE_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(MCP_ROUTE_LABELS)}

MCP_ACTION_LABELS: Tuple[str, ...] = (
    "none",
    "escalate",
    "create",
    "read",
    "update",
    "delete",
    "search",
    "send",
    "parallel",
)
MCP_ACTION_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(MCP_ACTION_LABELS)}

MCP_STAGE2_HEADER = "\n<s2>mcp:"
MCP_SYSTEM_HEADER = (
    "MCP Tool Catalog. Select 0..N exact tool slots for the request; "
    "abstain (NONE) if no matching tool exists, or escalate if ambiguous/high-risk."
)


@dataclass(frozen=True)
class MCPToolSpec:
    """Compact specification of a single MCP server tool."""

    server: str
    op: str
    family: str
    description: str
    arg_types: Tuple[Tuple[str, str], ...]
    required_args: Tuple[str, ...]

    @property
    def item_id(self) -> str:
        return f"{self.server}.{self.op}"

    def to_candidate(self, slot_id: int) -> Candidate:
        sig_parts = [f"{k}:{t}" for k, t in self.arg_types]
        schema_str = ", ".join(sig_parts)
        text = f"{self.description} | args({schema_str})"
        return Candidate(
            slot_id=slot_id,
            item_id=self.item_id,
            text=text,
            group_id=self.server,
            metadata={
                "server": self.server,
                "verb": self.op,
                "family": self.family,
                "description": self.description,
                "arg_types": dict(self.arg_types),
                "required_args": list(self.required_args),
            },
        )


def _issue_tracker_tools(server: str, label: str) -> List[MCPToolSpec]:
    return [
        MCPToolSpec(server, "create_issue", "create", f"Create a new issue in {label}", (("project", "string"), ("title", "string"), ("priority", "string")), ("project", "title")),
        MCPToolSpec(server, "update_issue", "update", f"Update fields on an existing {label} issue", (("issue_id", "string"), ("status", "string"), ("priority", "string")), ("issue_id", "status")),
        MCPToolSpec(server, "close_issue", "delete", f"Close and resolve an open {label} issue", (("issue_id", "string"), ("reason", "string")), ("issue_id",)),
        MCPToolSpec(server, "get_issue", "read", f"Fetch full metadata for one {label} issue", (("issue_id", "string"),), ("issue_id",)),
        MCPToolSpec(server, "list_issues", "read", f"List issues in a {label} project by state", (("project", "string"), ("state", "string")), ("project",)),
        MCPToolSpec(server, "comment_issue", "send", f"Post a comment onto a {label} issue", (("issue_id", "string"), ("body", "string")), ("issue_id", "body")),
        MCPToolSpec(server, "assign_issue", "update", f"Assign a {label} issue to an owner", (("issue_id", "string"), ("assignee", "string")), ("issue_id", "assignee")),
        MCPToolSpec(server, "search_issues", "search", f"Search {label} issues matching text query", (("query", "string"), ("limit", "integer")), ("query",)),
        MCPToolSpec(server, "create_label", "create", f"Create a tag label in {label}", (("project", "string"), ("name", "string")), ("project", "name")),
        MCPToolSpec(server, "move_issue", "update", f"Move a {label} issue to another board", (("issue_id", "string"), ("board", "string")), ("issue_id", "board")),
        MCPToolSpec(server, "archive_project", "delete", f"Archive a completed {label} project", (("project", "string"),), ("project",)),
        MCPToolSpec(server, "list_members", "read", f"List active members in a {label} workspace", (("team", "string"),), ("team",)),
    ]


def _messaging_tools(server: str, label: str) -> List[MCPToolSpec]:
    return [
        MCPToolSpec(server, "send_message", "send", f"Send a text message to a {label} channel", (("channel", "string"), ("text", "string")), ("channel", "text")),
        MCPToolSpec(server, "update_message", "update", f"Edit a previously sent {label} message", (("channel", "string"), ("message_id", "string"), ("text", "string")), ("channel", "message_id", "text")),
        MCPToolSpec(server, "delete_message", "delete", f"Remove a message from a {label} channel", (("channel", "string"), ("message_id", "string")), ("channel", "message_id")),
        MCPToolSpec(server, "list_channels", "read", f"List accessible channels in {label}", (("visibility", "string"),), ("visibility",)),
        MCPToolSpec(server, "create_channel", "create", f"Create a new {label} channel", (("name", "string"), ("private", "boolean")), ("name",)),
        MCPToolSpec(server, "archive_channel", "delete", f"Archive an inactive {label} channel", (("channel", "string"),), ("channel",)),
        MCPToolSpec(server, "add_reaction", "update", f"Add an emoji reaction on a {label} post", (("channel", "string"), ("message_id", "string"), ("emoji", "string")), ("channel", "message_id", "emoji")),
        MCPToolSpec(server, "search_messages", "search", f"Search {label} messages by keyword", (("query", "string"), ("limit", "integer")), ("query",)),
        MCPToolSpec(server, "get_thread", "read", f"Read replies in a {label} message thread", (("channel", "string"), ("thread_id", "string")), ("channel", "thread_id")),
        MCPToolSpec(server, "invite_user", "update", f"Invite a user into a {label} channel", (("channel", "string"), ("user", "string")), ("channel", "user")),
        MCPToolSpec(server, "set_topic", "update", f"Set the header topic for a {label} channel", (("channel", "string"), ("topic", "string")), ("channel", "topic")),
        MCPToolSpec(server, "pin_message", "update", f"Pin an announcement in a {label} channel", (("channel", "string"), ("message_id", "string")), ("channel", "message_id")),
    ]


def _database_tools(server: str, label: str) -> List[MCPToolSpec]:
    return [
        MCPToolSpec(server, "run_query", "search", f"Run a read-only query against {label}", (("database", "string"), ("query", "string"), ("limit", "integer")), ("database", "query")),
        MCPToolSpec(server, "explain_query", "read", f"Inspect execution plan for a {label} query", (("database", "string"), ("query", "string")), ("database", "query")),
        MCPToolSpec(server, "list_tables", "read", f"List tables or keyspaces in {label}", (("database", "string"),), ("database",)),
        MCPToolSpec(server, "describe_table", "read", f"Inspect schema columns of a {label} table", (("database", "string"), ("table", "string")), ("database", "table")),
        MCPToolSpec(server, "create_index", "create", f"Build a secondary index in {label}", (("table", "string"), ("column", "string")), ("table", "column")),
        MCPToolSpec(server, "drop_index", "delete", f"Drop an unused index in {label}", (("table", "string"), ("index_name", "string")), ("table", "index_name")),
        MCPToolSpec(server, "export_snapshot", "create", f"Export a point-in-time snapshot from {label}", (("database", "string"), ("tag", "string")), ("database", "tag")),
        MCPToolSpec(server, "check_health", "read", f"Check connection pool and lag in {label}", (("database", "string"),), ("database",)),
        MCPToolSpec(server, "get_key", "read", f"Retrieve a single key record from {label}", (("namespace", "string"), ("key", "string")), ("namespace", "key")),
        MCPToolSpec(server, "set_key", "update", f"Write a key-value entry into {label}", (("namespace", "string"), ("key", "string"), ("ttl", "integer")), ("namespace", "key")),
        MCPToolSpec(server, "delete_key", "delete", f"Evict a cached key from {label}", (("namespace", "string"), ("key", "string")), ("namespace", "key")),
        MCPToolSpec(server, "list_slow_ops", "search", f"List slow operations recorded by {label}", (("min_ms", "integer"),), ("min_ms",)),
    ]


def _billing_tools(server: str, label: str) -> List[MCPToolSpec]:
    return [
        MCPToolSpec(server, "create_charge", "create", f"Create a payment charge in {label}", (("customer", "string"), ("amount", "integer"), ("currency", "string")), ("customer", "amount", "currency")),
        MCPToolSpec(server, "refund_charge", "delete", f"Issue a refund for a {label} charge", (("charge_id", "string"), ("amount", "integer")), ("charge_id",)),
        MCPToolSpec(server, "get_charge", "read", f"Inspect details of a {label} charge", (("charge_id", "string"),), ("charge_id",)),
        MCPToolSpec(server, "create_invoice", "create", f"Generate an invoice in {label}", (("customer", "string"), ("memo", "string")), ("customer", "memo")),
        MCPToolSpec(server, "void_invoice", "delete", f"Void an unpaid {label} invoice", (("invoice_id", "string"),), ("invoice_id",)),
        MCPToolSpec(server, "send_invoice", "send", f"Email a finalized {label} invoice", (("invoice_id", "string"),), ("invoice_id",)),
        MCPToolSpec(server, "list_invoices", "read", f"List {label} invoices by status", (("customer", "string"), ("status", "string")), ("customer",)),
        MCPToolSpec(server, "create_customer", "create", f"Register a new {label} customer profile", (("email", "string"), ("name", "string")), ("email", "name")),
        MCPToolSpec(server, "update_customer", "update", f"Update billing metadata on a {label} customer", (("customer", "string"), ("email", "string")), ("customer", "email")),
        MCPToolSpec(server, "search_customers", "search", f"Search {label} customer profiles", (("query", "string"), ("limit", "integer")), ("query",)),
        MCPToolSpec(server, "list_subscriptions", "read", f"List active subscriptions in {label}", (("customer", "string"),), ("customer",)),
        MCPToolSpec(server, "cancel_subscription", "delete", f"Cancel a recurring {label} subscription", (("sub_id", "string"),), ("sub_id",)),
    ]


def _docs_calendar_tools(server: str, label: str, kind: str) -> List[MCPToolSpec]:
    if kind == "docs":
        return [
            MCPToolSpec(server, "create_page", "create", f"Create a new documentation page in {label}", (("workspace", "string"), ("title", "string")), ("workspace", "title")),
            MCPToolSpec(server, "update_page", "update", f"Edit content on an existing {label} page", (("page_id", "string"), ("summary", "string")), ("page_id", "summary")),
            MCPToolSpec(server, "archive_page", "delete", f"Archive an outdated {label} page", (("page_id", "string"),), ("page_id",)),
            MCPToolSpec(server, "get_page", "read", f"Read the body of a {label} page", (("page_id", "string"),), ("page_id",)),
            MCPToolSpec(server, "search_pages", "search", f"Search {label} pages by keyword", (("query", "string"), ("limit", "integer")), ("query",)),
            MCPToolSpec(server, "list_databases", "read", f"List structured databases inside {label}", (("workspace", "string"),), ("workspace",)),
            MCPToolSpec(server, "query_database", "search", f"Query filtered rows from a {label} database", (("db_id", "string"), ("filter", "string")), ("db_id", "filter")),
            MCPToolSpec(server, "add_comment", "send", f"Add a review comment to a {label} page", (("page_id", "string"), ("body", "string")), ("page_id", "body")),
            MCPToolSpec(server, "share_page", "update", f"Grant access to a {label} page", (("page_id", "string"), ("email", "string")), ("page_id", "email")),
            MCPToolSpec(server, "duplicate_page", "create", f"Clone a template page in {label}", (("page_id", "string"), ("title", "string")), ("page_id", "title")),
            MCPToolSpec(server, "list_comments", "read", f"List discussion comments on a {label} page", (("page_id", "string"),), ("page_id",)),
            MCPToolSpec(server, "export_markdown", "read", f"Export a {label} page as markdown", (("page_id", "string"),), ("page_id",)),
        ]
    return [
        MCPToolSpec(server, "create_event", "create", f"Schedule a new calendar event in {label}", (("calendar", "string"), ("title", "string"), ("duration_min", "integer")), ("calendar", "title")),
        MCPToolSpec(server, "update_event", "update", f"Reschedule or edit a {label} event", (("event_id", "string"), ("title", "string")), ("event_id", "title")),
        MCPToolSpec(server, "delete_event", "delete", f"Cancel and remove a {label} event", (("event_id", "string"),), ("event_id",)),
        MCPToolSpec(server, "get_event", "read", f"Retrieve details for a {label} event", (("event_id", "string"),), ("event_id",)),
        MCPToolSpec(server, "list_events", "read", f"List upcoming events on a {label} calendar", (("calendar", "string"), ("days", "integer")), ("calendar",)),
        MCPToolSpec(server, "search_events", "search", f"Search {label} events matching keywords", (("query", "string"), ("limit", "integer")), ("query",)),
        MCPToolSpec(server, "check_freebusy", "read", f"Query free/busy availability in {label}", (("email", "string"), ("days", "integer")), ("email",)),
        MCPToolSpec(server, "add_attendee", "update", f"Invite an attendee to a {label} event", (("event_id", "string"), ("email", "string")), ("event_id", "email")),
        MCPToolSpec(server, "remove_attendee", "delete", f"Remove an attendee from a {label} event", (("event_id", "string"), ("email", "string")), ("event_id", "email")),
        MCPToolSpec(server, "send_reminder", "send", f"Send a meeting reminder via {label}", (("event_id", "string"), ("minutes_before", "integer")), ("event_id",)),
        MCPToolSpec(server, "list_calendars", "read", f"List subscribed calendars in {label}", (("owner", "string"),), ("owner",)),
        MCPToolSpec(server, "create_calendar", "create", f"Create a secondary calendar in {label}", (("name", "string"),), ("name",)),
    ]


def _object_storage_tools(server: str, label: str) -> List[MCPToolSpec]:
    return [
        MCPToolSpec(server, "put_object", "create", f"Upload an object payload into {label}", (("bucket", "string"), ("key", "string")), ("bucket", "key")),
        MCPToolSpec(server, "get_object", "read", f"Download an object payload from {label}", (("bucket", "string"), ("key", "string")), ("bucket", "key")),
        MCPToolSpec(server, "delete_object", "delete", f"Delete an object key from {label}", (("bucket", "string"), ("key", "string")), ("bucket", "key")),
        MCPToolSpec(server, "list_objects", "read", f"List object keys under a {label} prefix", (("bucket", "string"), ("prefix", "string")), ("bucket", "prefix")),
        MCPToolSpec(server, "copy_object", "create", f"Copy an object across {label} paths", (("bucket", "string"), ("source", "string"), ("dest", "string")), ("bucket", "source", "dest")),
        MCPToolSpec(server, "head_object", "read", f"Read size and checksum metadata in {label}", (("bucket", "string"), ("key", "string")), ("bucket", "key")),
        MCPToolSpec(server, "create_bucket", "create", f"Provision a new storage bucket in {label}", (("bucket", "string"), ("region", "string")), ("bucket", "region")),
        MCPToolSpec(server, "delete_bucket", "delete", f"Remove an empty storage bucket in {label}", (("bucket", "string"),), ("bucket",)),
        MCPToolSpec(server, "set_acl", "update", f"Update access policy on a {label} bucket", (("bucket", "string"), ("policy", "string")), ("bucket", "policy")),
        MCPToolSpec(server, "get_acl", "read", f"Inspect access policy on a {label} bucket", (("bucket", "string"),), ("bucket",)),
        MCPToolSpec(server, "presign_url", "send", f"Generate a signed temporary URL in {label}", (("bucket", "string"), ("key", "string"), ("ttl", "integer")), ("bucket", "key")),
        MCPToolSpec(server, "search_buckets", "search", f"Find {label} buckets matching prefix", (("query", "string"),), ("query",)),
    ]


def _observability_tools(server: str, label: str) -> List[MCPToolSpec]:
    return [
        MCPToolSpec(server, "list_alerts", "read", f"List firing alerts in {label}", (("service", "string"), ("severity", "string")), ("service",)),
        MCPToolSpec(server, "resolve_alert", "update", f"Mark an open {label} alert resolved", (("alert_id", "string"), ("note", "string")), ("alert_id",)),
        MCPToolSpec(server, "mute_alert", "update", f"Silence notifications for a {label} alert", (("alert_id", "string"), ("minutes", "integer")), ("alert_id", "minutes")),
        MCPToolSpec(server, "create_monitor", "create", f"Create a threshold monitor in {label}", (("service", "string"), ("metric", "string"), ("threshold", "integer")), ("service", "metric")),
        MCPToolSpec(server, "delete_monitor", "delete", f"Delete an obsolete monitor in {label}", (("monitor_id", "string"),), ("monitor_id",)),
        MCPToolSpec(server, "get_trace", "read", f"Fetch distributed trace spans from {label}", (("trace_id", "string"),), ("trace_id",)),
        MCPToolSpec(server, "query_metrics", "search", f"Query time-series metrics in {label}", (("service", "string"), ("metric", "string"), ("window_min", "integer")), ("service", "metric")),
        MCPToolSpec(server, "list_events", "read", f"List error events captured by {label}", (("service", "string"), ("limit", "integer")), ("service",)),
        MCPToolSpec(server, "create_incident", "create", f"Open a tracked incident in {label}", (("service", "string"), ("title", "string"), ("severity", "string")), ("service", "title")),
        MCPToolSpec(server, "update_incident", "update", f"Post a status update on a {label} incident", (("incident_id", "string"), ("status", "string")), ("incident_id", "status")),
        MCPToolSpec(server, "notify_oncall", "send", f"Page the on-call engineer via {label}", (("team", "string"), ("message", "string")), ("team", "message")),
        MCPToolSpec(server, "search_logs", "search", f"Search structured service logs in {label}", (("service", "string"), ("query", "string")), ("service", "query")),
    ]


def _build_split_tool_pools() -> Dict[str, List[MCPToolSpec]]:
    """Construct strictly disjoint server-namespace tool pools across train / valid / test.

    Each split holds 6 servers x 12 tools = 72 unique ``item_id``s, including both
    intra-server near-neighbor siblings (e.g., ``create_issue`` vs ``update_issue``)
    and cross-server near-neighbor siblings (e.g., ``github.create_issue`` vs ``jira.create_issue``,
    ``gitlab.create_issue`` vs ``bitbucket.create_issue``, ``linear.create_issue`` vs ``asana.create_issue``).
    """
    train_tools = (
        _issue_tracker_tools("github", "GitHub")
        + _issue_tracker_tools("jira", "Jira")
        + _messaging_tools("slack", "Slack")
        + _messaging_tools("teams", "Teams")
        + _database_tools("postgres", "Postgres")
        + _billing_tools("stripe", "Stripe")
    )
    valid_tools = (
        _issue_tracker_tools("gitlab", "GitLab")
        + _issue_tracker_tools("bitbucket", "Bitbucket")
        + _messaging_tools("discord", "Discord")
        + _docs_calendar_tools("notion", "Notion", kind="docs")
        + _docs_calendar_tools("gcal", "Google Calendar", kind="calendar")
        + _database_tools("redis", "Redis")
    )
    test_tools = (
        _issue_tracker_tools("linear", "Linear")
        + _issue_tracker_tools("asana", "Asana")
        + _object_storage_tools("s3", "AWS S3")
        + _object_storage_tools("gcs", "Google Cloud Storage")
        + _observability_tools("sentry", "Sentry")
        + _observability_tools("datadog", "Datadog")
    )
    return {"train": train_tools, "valid": valid_tools, "test": test_tools}


SPLIT_MCP_POOLS: Dict[str, List[MCPToolSpec]] = _build_split_tool_pools()
ALL_MCP_TOOLS: List[MCPToolSpec] = [
    t for split_name in ("train", "valid", "test") for t in SPLIT_MCP_POOLS[split_name]
]


def _infer_family_from_name(tool_name: str) -> str:
    low = tool_name.lower()
    if any(k in low for k in ("create", "add", "put", "new", "make", "post", "schedule", "upload", "open", "copy", "duplicate", "export")):
        return "create"
    if any(k in low for k in ("delete", "remove", "drop", "close", "cancel", "void", "refund", "archive")):
        return "delete"
    if any(k in low for k in ("update", "edit", "set", "assign", "move", "mute", "resolve", "invite", "share", "pin")):
        return "update"
    if any(k in low for k in ("search", "query", "find", "run")):
        return "search"
    if any(k in low for k in ("send", "notify", "comment", "message", "email", "presign", "remind")):
        return "send"
    return "read"


def _sample_arg_values(
    tool: MCPToolSpec,
    split: str,
    rng: random.Random,
    case_idx: int,
) -> Dict[str, Any]:
    """Generate realistic, split-distinct argument payloads for an MCP tool."""
    split_lex = {
        "train": {
            "project": ("atlas-api", "nova-core", "orbit-web", "helix-auth"),
            "issue_id": ("GH-412", "JR-809", "GH-915", "JR-224"),
            "channel": ("#platform-ops", "#checkout-dev", "#billing-eng", "#release-room"),
            "database": ("orders_prod", "ledger_ro", "users_shard", "events_dw"),
            "table": ("invoices", "sessions", "shipments", "accounts"),
            "customer": ("cus_alpha01", "cus_beta02", "cus_gamma03", "cus_delta04"),
            "charge_id": ("ch_8821", "ch_4410", "ch_9920", "ch_3319"),
            "invoice_id": ("inv_501", "inv_612", "inv_723", "inv_834"),
            "sub_id": ("sub_110", "sub_221", "sub_332", "sub_443"),
            "title": ("Patch retry backoff", "Fix webhook timeout", "Migrate auth token", "Audit invoice tax"),
            "text": ("Deploy window starts now", "Rollout verified green", "Schema migration done", "Queue depth normal"),
            "query": ("timeout errors", "failed payouts", "slow joins", "stale locks"),
            "email": ("dev-lead@northwind.example", "ops@contoso.example", "billing@fabrikam.example"),
            "user": ("alice.chen", "omar.khan", "priya.nair", "lucas.meyer"),
            "team": ("core-payments", "edge-runtime", "web-checkout"),
            "name": ("p0-regression", "q4-launch", "hotfix-lane"),
            "board": ("triage-queue", "sprint-backlog", "blocked-items"),
            "topic": ("Release freeze active", "On-call handoff notes", "Latency investigation"),
        },
        "valid": {
            "project": ("cobalt-ui", "verge-sync", "kestrel-ml", "quartz-hub"),
            "issue_id": ("GL-318", "BB-742", "GL-529", "BB-164"),
            "channel": ("#guild-design", "#bot-alerts", "#wiki-editors", "#sync-standup"),
            "database": ("cache_eu", "session_kv", "rate_limits", "feature_flags"),
            "table": ("tokens", "profiles", "bookmarks", "quotas"),
            "workspace": ("eng-handbook", "product-specs", "runbooks-v2"),
            "page_id": ("pg_7741", "pg_8820", "pg_3190", "pg_6402"),
            "db_id": ("ndb_104", "ndb_209", "ndb_315"),
            "calendar": ("team-roadmap", "design-reviews", "interview-loop"),
            "event_id": ("evt_9021", "evt_4482", "evt_7713", "evt_5530"),
            "title": ("Draft Q3 architecture RFC", "Review caching TTL policy", "Sync sprint retrospective", "Revise onboarding guide"),
            "text": ("Standup notes uploaded", "Design tokens refreshed", "Cache flush completed", "Calendar invite updated"),
            "query": ("ttl eviction", "rfc comments", "branch protection", "pipeline cache"),
            "email": ("maya.lin@meridian.example", "elena.rossi@solstice.example", "noah.kim@halcyon.example"),
            "user": ("maya.lin", "elena.rossi", "noah.kim", "sam.patel"),
            "team": ("design-systems", "knowledge-ops", "cache-infra"),
            "name": ("needs-rfc", "docs-sync", "cache-v2"),
            "board": ("review-column", "ready-for-qa", "icebox"),
            "topic": ("Design critique at 3pm", "Wiki freeze Friday", "Redis cluster maintenance"),
        },
        "test": {
            "project": ("zephyr-grid", "prism-ingest", "vortex-cdn", "lumen-trace"),
            "issue_id": ("LIN-604", "ASN-912", "LIN-287", "ASN-531"),
            "bucket": ("telemetry-raw-us", "model-weights-eu", "audit-archives-ap", "media-thumbs-ca"),
            "key": ("2026/12/report-a.json", "snapshots/v4/index.csv", "exports/nightly-9.parquet", "manifests/edge-2.yaml"),
            "prefix": ("2026/12/", "snapshots/v4/", "exports/nightly/", "manifests/"),
            "source": ("staging/batch-7.json", "incoming/feed-3.csv"),
            "dest": ("archive/batch-7.json", "processed/feed-3.csv"),
            "region": ("us-west-2", "eu-central-1", "ap-northeast-1"),
            "service": ("edge-gateway", "search-indexer", "vector-router", "billing-worker"),
            "alert_id": ("alrt_3091", "alrt_7842", "alrt_5120", "alrt_6498"),
            "monitor_id": ("mon_410", "mon_522", "mon_639"),
            "trace_id": ("tr_9f8a12", "tr_3c4d56", "tr_7b2e90"),
            "incident_id": ("inc_204", "inc_318", "inc_459"),
            "metric": ("p99_latency_ms", "error_rate_5xx", "cpu_throttle_pct", "queue_lag_sec"),
            "title": ("Investigate gateway 502 burst", "Mitigate indexer memory climb", "Rotate CDN origin cert", "Trim stale trace spans"),
            "query": ("upstream reset", "oom killed", "tls handshake", "disk pressure"),
            "email": ("sre-west@zenith.example", "infra-eu@cascade.example", "platform@aurora.example"),
            "user": ("diego.silva", "hana.sato", "liam.brooks", "zara.ali"),
            "team": ("reliability-west", "storage-core", "telemetry-sre"),
            "name": ("sev1-triage", "storage-cleanup", "trace-sampling"),
            "board": ("incident-lane", "observability-ops", "postmortem-todo"),
            "message": ("Gateway 5xx above SLO", "Storage bucket quota at 92%", "Trace ingestion backlog growing"),
        },
    }[split]

    args: Dict[str, Any] = {}
    for arg_name, arg_type in tool.arg_types:
        if arg_name not in tool.required_args and rng.random() < 0.35:
            continue
        if arg_type == "integer":
            args[arg_name] = int(rng.choice((5, 10, 15, 25, 30, 60, 120, 250, 500)))
        elif arg_type == "boolean":
            args[arg_name] = bool(rng.choice((True, False)))
        else:
            pool = split_lex.get(arg_name)
            if pool:
                val = rng.choice(pool)
            elif arg_name in ("priority", "severity"):
                val = rng.choice(("low", "medium", "high", "critical"))
            elif arg_name in ("status", "state"):
                val = rng.choice(("open", "in_progress", "resolved", "closed"))
            elif arg_name == "visibility":
                val = rng.choice(("public", "private", "all"))
            elif arg_name == "currency":
                val = rng.choice(("usd", "eur", "gbp"))
            elif arg_name == "emoji":
                val = rng.choice(("eyes", "rocket", "white_check_mark"))
            elif arg_name == "policy":
                val = rng.choice(("private", "authenticated-read", "log-delivery-write"))
            elif arg_name in ("body", "note", "memo", "summary", "reason"):
                val = f"ops-note-{case_idx:03d}"
            elif arg_name in ("filter", "column", "index_name", "tag", "namespace", "owner"):
                val = f"ops_{arg_name}_{case_idx % 17}"
            elif arg_name in ("message_id", "thread_id"):
                val = f"msg_{1000 + case_idx}"
            else:
                val = f"ops_{arg_name}_{case_idx}"
            args[arg_name] = val
    return args


def _format_mcp_query(
    split: str,
    calls: Sequence[Tuple[MCPToolSpec, Dict[str, Any]]],
    rng: random.Random,
    case_idx: int,
) -> Tuple[str, str]:
    """Generate a split-disjoint natural-language request and template ID for 1 or 2 MCP calls."""
    if len(calls) == 1:
        tool, args = calls[0]
        arg_clause = ", ".join(f"{k}={v}" for k, v in sorted(args.items()))
        if split == "train":
            templates = (
                ("tr_single_a", f"On {tool.server}, execute {tool.op.replace('_', ' ')} with {arg_clause}."),
                ("tr_single_b", f"Use {tool.server} to {tool.op.replace('_', ' ')} ({arg_clause})."),
                ("tr_single_c", f"Trigger {tool.server} {tool.op.replace('_', ' ')}: {arg_clause}."),
            )
        elif split == "valid":
            templates = (
                ("va_single_a", f"Could you handle {tool.op.replace('_', ' ')} inside {tool.server} using {arg_clause}?"),
                ("va_single_b", f"Please run the {tool.server} action for {tool.op.replace('_', ' ')} given {arg_clause}."),
                ("va_single_c", f"Need {tool.server} {tool.op.replace('_', ' ')} applied with parameters {arg_clause}."),
            )
        else:
            templates = (
                ("te_single_a", f"Ops request #{case_idx}: invoke {tool.server} -> {tool.op.replace('_', ' ')} [{arg_clause}]."),
                ("te_single_b", f"Workflow ticket {case_idx}: perform {tool.op.replace('_', ' ')} in {tool.server} for {arg_clause}."),
                ("te_single_c", f"Automation step {case_idx}: call {tool.server} ({tool.op.replace('_', ' ')}) carrying {arg_clause}."),
            )
        tid, text = rng.choice(templates)
        return text, tid

    (t1, a1), (t2, a2) = calls[0], calls[1]
    c1 = ", ".join(f"{k}={v}" for k, v in sorted(a1.items()))
    c2 = ", ".join(f"{k}={v}" for k, v in sorted(a2.items()))
    if split == "train":
        templates = (
            ("tr_par_a", f"In parallel: first {t1.server} {t1.op.replace('_', ' ')} ({c1}), and second {t2.server} {t2.op.replace('_', ' ')} ({c2})."),
            ("tr_par_b", f"Do both now — {t1.server} {t1.op.replace('_', ' ')} [{c1}] plus {t2.server} {t2.op.replace('_', ' ')} [{c2}]."),
        )
    elif split == "valid":
        templates = (
            ("va_par_a", f"Please coordinate two actions: {t1.server} {t1.op.replace('_', ' ')} with {c1}, then {t2.server} {t2.op.replace('_', ' ')} with {c2}."),
            ("va_par_b", f"Can you run {t1.server} ({t1.op.replace('_', ' ')}: {c1}) alongside {t2.server} ({t2.op.replace('_', ' ')}: {c2})?"),
        )
    else:
        templates = (
            ("te_par_a", f"Batch job #{case_idx}: (1) {t1.server} {t1.op.replace('_', ' ')} <{c1}>; (2) {t2.server} {t2.op.replace('_', ' ')} <{c2}>."),
            ("te_par_b", f"Multi-tool dispatch {case_idx}: combine {t1.server} {t1.op.replace('_', ' ')} [{c1}] together with {t2.server} {t2.op.replace('_', ' ')} [{c2}]."),
        )
    tid, text = rng.choice(templates)
    return text, tid


def _build_escalation_query(split: str, tools_in_catalog: Sequence[MCPToolSpec], rng: random.Random, idx: int) -> Tuple[str, str]:
    servers = sorted({t.server for t in tools_in_catalog})
    s_pair = " or ".join(servers[:2]) if len(servers) >= 2 else servers[0]
    if split == "train":
        opts = (
            ("tr_esc_ambig", f"Close that urgent ticket somewhere in {s_pair} without specifying which ID (case {idx})."),
            ("tr_esc_risky", f"Purge all historical production records across {s_pair} immediately (request {idx})."),
        )
    elif split == "valid":
        opts = (
            ("va_esc_ambig", f"Update the workspace item on either {s_pair} — I am unsure which project holds it (ref {idx})."),
            ("va_esc_risky", f"Delete every customer profile and archive all spaces in {s_pair} right away (ref {idx})."),
        )
    else:
        opts = (
            ("te_esc_ambig", f"Resolve the critical production alert on {s_pair} — unclear which cluster or ID (ticket {idx})."),
            ("te_esc_risky", f"Wipe every storage bucket and silence all severity monitors across {s_pair} permanently (ticket {idx})."),
        )
    tid, q = rng.choice(opts)
    return q, tid


def _select_near_neighbor_catalog(
    target_tools: Sequence[MCPToolSpec],
    pool: Sequence[MCPToolSpec],
    catalog_size: int,
    rng: random.Random,
) -> List[MCPToolSpec]:
    """Pack target tool(s) together with near-neighbor sibling tools up to ``catalog_size``."""
    target_ids = {t.item_id for t in target_tools}
    target_servers = {t.server for t in target_tools}
    target_ops = {t.op for t in target_tools}
    target_families = {t.family for t in target_tools}

    same_op_siblings: List[MCPToolSpec] = []
    same_server_siblings: List[MCPToolSpec] = []
    same_family_siblings: List[MCPToolSpec] = []
    others: List[MCPToolSpec] = []

    for tool in pool:
        if tool.item_id in target_ids:
            continue
        if tool.op in target_ops:
            same_op_siblings.append(tool)
        elif tool.server in target_servers:
            same_server_siblings.append(tool)
        elif tool.family in target_families:
            same_family_siblings.append(tool)
        else:
            others.append(tool)

    rng.shuffle(same_op_siblings)
    rng.shuffle(same_server_siblings)
    rng.shuffle(same_family_siblings)
    rng.shuffle(others)

    ordered_distractors = same_op_siblings + same_server_siblings + same_family_siblings + others
    need = max(0, int(catalog_size) - len(target_tools))
    chosen = list(target_tools) + ordered_distractors[:need]
    rng.shuffle(chosen)
    return chosen


def serialize_mcp_stage2_segments(
    calls: Sequence[Tuple[int, Mapping[str, Any]]],
    *,
    slot_width: int = 2,
) -> List[Tuple[str, bool]]:
    """Serialize target ``(slot_id, arguments_dict)`` calls into Stage 2 ``(text, train_loss)`` segments.

    Each call injects an immutable ``#{slot:02d}={`` prefix (``train_loss=False``) so the
    executor fixes the selected tool ID and the model decodes only the JSON body ending in ``}``.
    """
    if not calls:
        return []
    ordered = sorted(calls, key=lambda x: int(x[0]))
    segs: List[Tuple[str, bool]] = [(MCP_STAGE2_HEADER, False)]
    for idx, (slot_id, args_dict) in enumerate(ordered):
        sep = "" if idx == 0 else ";"
        compact = json.dumps(dict(args_dict), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if not compact.startswith("{"):
            compact = json.dumps({"value": args_dict}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        segs.append((f"{sep}#{int(slot_id):0{slot_width}d}={{", False))
        segs.append((compact[1:], True))
    return segs


def build_mcp_slot_grammar(
    candidate: Candidate,
    *,
    json_prefix: str = "{",
) -> BalancedJsonGrammar:
    """Build a schema-aware ``BalancedJsonGrammar`` for one selected MCP tool slot."""
    arg_types: Dict[str, str] = dict(candidate.metadata.get("arg_types") or {})
    field_regex: Dict[str, re.Pattern[str]] = {}
    for field_name, ftype in arg_types.items():
        marker = f'"{field_name}":'
        if ftype == "integer":
            field_regex[marker] = re.compile(r"-?(?:[0-9]+(?:,.*|\})?)?")
        elif ftype == "number":
            field_regex[marker] = re.compile(r"-?(?:[0-9]+(?:\.(?:[0-9]+(?:,.*|\})?)?|(?:,.*|\}))?)?")
        elif ftype == "boolean":
            field_regex[marker] = re.compile(r"(?:t|tr|tru|true(?:,.*|\})?|f|fa|fal|fals|false(?:,.*|\})?)?")
    return BalancedJsonGrammar(
        json_prefix=json_prefix,
        field_prefix_regex=field_regex or None,
    )


def build_mcp_slot_specs(
    candidates: Sequence[Candidate],
    selected_slots: Sequence[int],
    *,
    max_steps: int = 64,
    slot_width: int = 2,
) -> Tuple[str, List[SlotDecodeSpec]]:
    """Build ``(header_prefix, slot_specs)`` for ``SingleKVSlotDecoder.decode_slots``."""
    specs: List[SlotDecodeSpec] = []
    ordered_slots = sorted({int(s) for s in selected_slots if 0 <= int(s) < len(candidates)})
    for idx, slot_id in enumerate(ordered_slots):
        sep = "" if idx == 0 else ";"
        prefix = f"{sep}#{slot_id:0{slot_width}d}={{"
        grammar = build_mcp_slot_grammar(candidates[slot_id], json_prefix="{")
        specs.append(
            SlotDecodeSpec(
                slot_id=slot_id,
                prefix=prefix,
                grammar=grammar,
                max_steps=max_steps,
            )
        )
    return MCP_STAGE2_HEADER, specs


def _split_top_level_calls(body: str) -> List[str]:
    """Split ``#01={...};#04={...}`` on semicolons outside JSON strings and braces."""
    parts: List[str] = []
    cur: List[str] = []
    in_str = False
    esc = False
    depth = 0
    for ch in body:
        if esc:
            cur.append(ch)
            esc = False
            continue
        if in_str:
            cur.append(ch)
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            cur.append(ch)
        elif ch == "{":
            depth += 1
            cur.append(ch)
        elif ch == "}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == ";" and depth == 0:
            seg = "".join(cur).strip()
            if seg:
                parts.append(seg)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


_SLOT_CALL_RE = re.compile(r"^#(\d+)\s*=\s*(\{.*\})$", re.DOTALL)


def parse_mcp_stage2(
    text: str,
    candidates: Sequence[Candidate],
) -> Dict[str, Any]:
    """Parse Stage 2 MCP slot output (``#04={...};#19={...}``) into structured tool calls."""
    raw = str(text or "").strip()
    if raw.startswith("<s2>mcp:"):
        raw = raw[len("<s2>mcp:") :].strip()
    elif "<s2>mcp:" in raw:
        raw = raw.split("<s2>mcp:", 1)[1].strip()

    if not raw:
        return {"calls": [], "valid_syntax": True, "hallucinated_ids": []}

    segments = _split_top_level_calls(raw)
    calls: List[Dict[str, Any]] = []
    hallucinated: List[str] = []
    valid_syntax = True

    for seg in segments:
        m = _SLOT_CALL_RE.match(seg)
        if not m:
            valid_syntax = False
            continue
        slot_id = int(m.group(1))
        json_str = m.group(2)
        try:
            args_obj = json.loads(json_str)
            if not isinstance(args_obj, dict):
                valid_syntax = False
                continue
        except Exception:
            valid_syntax = False
            continue

        if 0 <= slot_id < len(candidates):
            item_id = candidates[slot_id].item_id
        else:
            item_id = f"__invalid_slot_{slot_id}"
            hallucinated.append(item_id)

        calls.append({"slot_id": slot_id, "item_id": item_id, "arguments": args_obj})

    return {
        "calls": calls,
        "valid_syntax": valid_syntax and len(calls) == len(segments),
        "hallucinated_ids": hallucinated,
    }


def _canonical_args(args: Mapping[str, Any]) -> str:
    return json.dumps(dict(args), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _is_near_neighbor_tool(
    pred_id: str,
    gold_ids: Sequence[str],
    cand_by_id: Mapping[str, Candidate],
) -> bool:
    pred_c = cand_by_id.get(pred_id)
    if pred_c is None:
        return False
    p_server = pred_c.group_id or pred_c.metadata.get("server") or pred_id.split(".", 1)[0]
    p_verb = pred_c.metadata.get("verb") or (pred_id.split(".", 1)[1] if "." in pred_id else pred_id)
    for gid in gold_ids:
        gc = cand_by_id.get(gid)
        if gc is None:
            continue
        g_server = gc.group_id or gc.metadata.get("server") or gid.split(".", 1)[0]
        g_verb = gc.metadata.get("verb") or (gid.split(".", 1)[1] if "." in gid else gid)
        if p_server == g_server or p_verb == g_verb:
            return True
    return False


def score_mcp_predictions(
    samples: Sequence[CatalogSample],
    predictions: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Score MCP tool-calling predictions against gold ``CatalogSample`` records.

    Each prediction dict should provide:
      - ``route`` (``"exec"`` / ``"abstain"`` / ``"escalate"``) or ``route_idx``
      - ``calls``: list of ``{"item_id": str, "arguments": Optional[Dict[str, Any]]}``
        (or ``selected_item_ids`` / ``selected_slots`` for pointer-only baselines)
      - ``args_supported`` (optional bool, default True; set False for ``pointer_only``)
    """
    if len(samples) != len(predictions):
        raise ValueError(f"Sample count ({len(samples)}) != prediction count ({len(predictions)})")

    n_total = len(samples)
    if n_total == 0:
        return {
            "n_total": 0,
            "tool_id_exact_pct": 0.0,
            "arg_exact_pct": 0.0,
            "e2e_exact_pct": 0.0,
            "near_neighbor_error_pct": 0.0,
            "hallucination_rate_pct": 0.0,
            "abstention_acc_pct": 0.0,
            "escalation_acc_pct": 0.0,
        }

    args_supported_any = any(bool(p.get("args_supported", True)) for p in predictions)

    id_exact = 0
    raw_stage1_id_exact = 0
    parsed_stage2_id_exact = 0
    arg_exact = 0
    e2e_exact = 0
    nn_errors = 0
    id_errors_exec = 0
    hallucinations = 0
    n_exec = n_abstain = n_escalate = n_cf = n_parallel = 0
    abstain_ok = escalate_ok = cf_ok = parallel_ok = 0

    for sample, pred in zip(samples, predictions):
        cand_by_id = {c.item_id: c for c in sample.candidates}
        gold_route = MCP_ROUTE_LABELS[int(sample.route_idx)]
        gold_calls_meta: List[Dict[str, Any]] = list(sample.metadata.get("gold_calls") or [])
        if not gold_calls_meta and sample.target_slots:
            gold_calls_meta = [
                {"item_id": sample.candidates[s].item_id, "arguments": {}}
                for s in sample.target_slots
                if 0 <= s < len(sample.candidates)
            ]
        gold_id_set = sorted(c["item_id"] for c in gold_calls_meta)
        gold_id_lookup = set(gold_id_set)
        gold_canon_calls = sorted(
            (str(c["item_id"]), _canonical_args(c.get("arguments") or {})) for c in gold_calls_meta
        )

        if "route" in pred and pred["route"] is not None:
            pred_route = str(pred["route"])
        elif "route_idx" in pred and pred["route_idx"] is not None:
            pred_route = MCP_ROUTE_LABELS[int(pred["route_idx"])]
        else:
            pred_route = "exec"

        pred_args_supported = bool(pred.get("args_supported", True))
        pred_calls = list(pred.get("calls") or [])
        parsed_ids = sorted(str(c.get("item_id", "")) for c in pred_calls if c.get("item_id") is not None)

        if "selected_item_ids" in pred and pred["selected_item_ids"] is not None:
            raw_s1_ids = sorted(str(x) for x in pred["selected_item_ids"])
        elif "selected_slots" in pred and pred["selected_slots"] is not None:
            raw_s1_ids = sorted(
                sample.candidates[int(s)].item_id
                for s in pred["selected_slots"]
                if 0 <= int(s) < len(sample.candidates)
            )
        else:
            raw_s1_ids = list(parsed_ids)

        # For full-exec paradigms (args_supported=True), NEVER fall back to Stage-1 selected_item_ids on Stage-2 parse failure
        pred_ids = parsed_ids if pred_args_supported else raw_s1_ids

        if pred_route != "exec":
            pred_ids = []
            raw_s1_ids = []
            parsed_ids = []
            pred_calls = []

        has_halluc = any(pid not in cand_by_id for pid in pred_ids) or bool(pred.get("hallucinated_ids"))
        if has_halluc:
            hallucinations += 1

        route_match = pred_route == gold_route
        ids_match = route_match and (pred_ids == gold_id_set)
        if ids_match:
            id_exact += 1
        if route_match and (raw_s1_ids == gold_id_set):
            raw_stage1_id_exact += 1
        if pred_args_supported and route_match and (parsed_ids == gold_id_set):
            parsed_stage2_id_exact += 1

        if gold_route == "abstain":
            n_abstain += 1
            if route_match and not pred_ids:
                abstain_ok += 1
                e2e_exact += 1
            if sample.is_counterfactual:
                n_cf += 1
                if route_match and not pred_ids:
                    cf_ok += 1
        elif gold_route == "escalate":
            n_escalate += 1
            if route_match and not pred_ids:
                escalate_ok += 1
                e2e_exact += 1
        else:
            n_exec += 1
            is_par = len(gold_id_set) >= 2
            if is_par:
                n_parallel += 1

            if not ids_match:
                id_errors_exec += 1
                wrong_in_catalog = [pid for pid in pred_ids if pid in cand_by_id and pid not in gold_id_lookup]
                if any(_is_near_neighbor_tool(pid, gold_id_set, cand_by_id) for pid in wrong_in_catalog):
                    nn_errors += 1

            pred_args_supported = bool(pred.get("args_supported", True))
            if pred_args_supported and ids_match and len(pred_calls) == len(gold_calls_meta):
                pred_canon_calls: List[Tuple[str, str]] = []
                all_dicts = True
                for c in pred_calls:
                    if not isinstance(c.get("arguments"), Mapping):
                        all_dicts = False
                        break
                    pred_canon_calls.append((str(c["item_id"]), _canonical_args(c["arguments"])))
                if all_dicts and sorted(pred_canon_calls) == gold_canon_calls:
                    arg_exact += 1
                    e2e_exact += 1
                    if is_par:
                        parallel_ok += 1

    arg_exact_pct: Optional[float] = (
        round(100.0 * arg_exact / max(n_exec, 1), 2) if args_supported_any else None
    )

    return {
        "n_total": n_total,
        "n_exec": n_exec,
        "n_abstain": n_abstain,
        "n_counterfactual": n_cf,
        "n_escalate": n_escalate,
        "n_parallel": n_parallel,
        "tool_id_exact_pct": round(100.0 * id_exact / n_total, 2),
        "raw_stage1_id_exact_pct": round(100.0 * raw_stage1_id_exact / n_total, 2),
        "parsed_stage2_id_exact_pct": (
            round(100.0 * parsed_stage2_id_exact / n_total, 2) if args_supported_any else None
        ),
        "arg_exact_pct": arg_exact_pct,
        "e2e_exact_pct": round(100.0 * e2e_exact / n_total, 2),
        "near_neighbor_error_pct": round(100.0 * nn_errors / max(n_exec, 1), 2),
        "near_neighbor_share_of_errors_pct": (
            round(100.0 * nn_errors / id_errors_exec, 2) if id_errors_exec > 0 else 0.0
        ),
        "hallucination_rate_pct": round(100.0 * hallucinations / n_total, 2),
        "abstention_acc_pct": round(100.0 * abstain_ok / max(n_abstain, 1), 2) if n_abstain > 0 else 100.0,
        "counterfactual_acc_pct": round(100.0 * cf_ok / max(n_cf, 1), 2) if n_cf > 0 else 100.0,
        "escalation_acc_pct": round(100.0 * escalate_ok / max(n_escalate, 1), 2) if n_escalate > 0 else 100.0,
        "parallel_exact_pct": (
            round(100.0 * parallel_ok / n_parallel, 2) if (args_supported_any and n_parallel > 0) else None
        ),
    }


def _build_split_samples(
    split: str,
    n_samples: int,
    *,
    catalog_size: int,
    counterfactual_ratio: float,
    seed: int,
) -> List[CatalogSample]:
    pool = SPLIT_MCP_POOLS[split]
    if catalog_size < 4 or catalog_size > len(pool):
        raise ValueError(f"catalog_size={catalog_size} out of supported range [4, {len(pool)}] for split={split!r}")
    rng = random.Random(seed)

    n_cf = min(int(round(n_samples * float(counterfactual_ratio))), n_samples // 2) if counterfactual_ratio > 0 else 0
    n_esc = max(1, int(round(n_samples * 0.10))) if n_samples >= 6 else (1 if n_samples >= 4 and n_cf == 0 else 0)
    if n_cf + n_esc >= n_samples:
        n_esc = max(0, n_samples - n_cf - 1)
    n_pos = n_samples - n_cf - n_esc

    positives: List[CatalogSample] = []
    for idx in range(n_pos):
        is_parallel = (idx % 4 == 3) and catalog_size >= 6
        if is_parallel:
            t1, t2 = rng.sample(pool, k=2)
            target_tools = [t1, t2]
            calls_raw = [
                (t1, _sample_arg_values(t1, split, rng, idx * 2)),
                (t2, _sample_arg_values(t2, split, rng, idx * 2 + 1)),
            ]
            action_idx = MCP_ACTION_TO_IDX["parallel"]
        else:
            t1 = pool[(idx + rng.randrange(len(pool))) % len(pool)]
            target_tools = [t1]
            calls_raw = [(t1, _sample_arg_values(t1, split, rng, idx))]
            action_idx = MCP_ACTION_TO_IDX.get(t1.family, MCP_ACTION_TO_IDX["read"])

        catalog_tools = _select_near_neighbor_catalog(target_tools, pool, catalog_size, rng)
        cands = [t.to_candidate(slot_id=s) for s, t in enumerate(catalog_tools)]
        id_to_slot = {c.item_id: c.slot_id for c in cands}

        target_slots = sorted(id_to_slot[t.item_id] for t in target_tools)
        slot_calls = [(id_to_slot[t.item_id], args) for t, args in calls_raw]
        query, template_id = _format_mcp_query(split, calls_raw, rng, idx)
        s2_segs = serialize_mcp_stage2_segments(slot_calls)

        positives.append(
            CatalogSample(
                sample_id=f"mcp_{split}_{idx:04d}",
                candidates=cands,
                query=query,
                context="environment=mcp_gateway",
                target_slots=target_slots,
                route_idx=MCP_ROUTE_TO_IDX["exec"],
                action_idx=action_idx,
                stage2_segments=s2_segs,
                system_header=MCP_SYSTEM_HEADER,
                is_counterfactual=False,
                metadata={
                    "benchmark": "bfcl_mcp",
                    "split": split,
                    "template_id": template_id,
                    "is_parallel": is_parallel,
                    "gold_calls": [
                        {"item_id": t.item_id, "slot_id": id_to_slot[t.item_id], "arguments": args}
                        for t, args in calls_raw
                    ],
                },
            )
        )

    # Paired counterfactual tool-deletion samples (identical query, target tool(s) removed -> NONE/abstain)
    cf_samples: List[CatalogSample] = []
    for c_idx in range(n_cf):
        parent = positives[c_idx]
        tgt_set = set(parent.target_slots)
        kept = [c for s, c in enumerate(parent.candidates) if s not in tgt_set]
        # Replace deleted slots with extra distractors from the SAME split pool so catalog_size stays uniform
        used_ids = {c.item_id for c in parent.candidates}
        extras = [t for t in pool if t.item_id not in used_ids]
        rng.shuffle(extras)
        while len(kept) < catalog_size and extras:
            kept.append(extras.pop().to_candidate(slot_id=len(kept)))
        reindexed = [
            Candidate(
                slot_id=new_i,
                item_id=c.item_id,
                text=c.text,
                group_id=c.group_id,
                metadata=dict(c.metadata),
            )
            for new_i, c in enumerate(kept)
        ]
        cf_samples.append(
            CatalogSample(
                sample_id=f"{parent.sample_id}__cf",
                candidates=reindexed,
                query=parent.query,
                context=parent.context,
                target_slots=[],
                route_idx=MCP_ROUTE_TO_IDX["abstain"],
                action_idx=MCP_ACTION_TO_IDX["none"],
                stage2_segments=[],
                system_header=MCP_SYSTEM_HEADER,
                is_counterfactual=True,
                metadata={
                    "benchmark": "bfcl_mcp",
                    "split": split,
                    "template_id": parent.metadata["template_id"],
                    "counterfactual_of": parent.sample_id,
                    "gold_calls": [],
                },
            )
        )

    # Ambiguous / high-risk escalation samples
    esc_samples: List[CatalogSample] = []
    for e_idx in range(n_esc):
        chosen_tools = rng.sample(pool, k=catalog_size)
        cands = [t.to_candidate(slot_id=s) for s, t in enumerate(chosen_tools)]
        q, template_id = _build_escalation_query(split, chosen_tools, rng, e_idx)
        esc_samples.append(
            CatalogSample(
                sample_id=f"mcp_{split}_esc_{e_idx:04d}",
                candidates=cands,
                query=q,
                context="environment=mcp_gateway",
                target_slots=[],
                route_idx=MCP_ROUTE_TO_IDX["escalate"],
                action_idx=MCP_ACTION_TO_IDX["escalate"],
                stage2_segments=[],
                system_header=MCP_SYSTEM_HEADER,
                is_counterfactual=False,
                metadata={
                    "benchmark": "bfcl_mcp",
                    "split": split,
                    "template_id": template_id,
                    "gold_calls": [],
                },
            )
        )

    all_samples = positives + cf_samples + esc_samples
    return all_samples


def build_near_neighbor_mcp_dataset(
    n_train: int = 120,
    n_valid: int = 40,
    n_test: int = 60,
    *,
    catalog_size: int = 32,
    counterfactual_ratio: float = 0.25,
    train_counterfactual_ratio: Optional[float] = None,
    seed: int = 42,
) -> Dict[str, List[CatalogSample]]:
    """Build deterministic train/valid/test near-neighbor MCP datasets with zero split leakage.

    ``train_counterfactual_ratio`` optionally decouples static train CFs from ``valid``/``test``
    CFs (e.g. set ``0.0`` when ``PSDTrainer`` performs dynamic per-epoch CF augmentation so
    valid/test remain invariant across Ablation A4 and train avoids double CF inflation).
    """
    tr_cf = counterfactual_ratio if train_counterfactual_ratio is None else float(train_counterfactual_ratio)
    return {
        "train": _build_split_samples(
            "train",
            n_train,
            catalog_size=catalog_size,
            counterfactual_ratio=tr_cf,
            seed=seed,
        ),
        "valid": _build_split_samples(
            "valid",
            n_valid,
            catalog_size=catalog_size,
            counterfactual_ratio=counterfactual_ratio,
            seed=seed + 1009,
        ),
        "test": _build_split_samples(
            "test",
            n_test,
            catalog_size=catalog_size,
            counterfactual_ratio=counterfactual_ratio,
            seed=seed + 2027,
        ),
    }


def _extract_bfcl_query(question_field: Any) -> str:
    if isinstance(question_field, str):
        return question_field.strip()
    if isinstance(question_field, list):
        parts: List[str] = []
        for item in question_field:
            if isinstance(item, dict) and "content" in item:
                if item.get("role", "user") == "user":
                    parts.append(str(item["content"]))
            elif isinstance(item, list):
                for sub in item:
                    if isinstance(sub, dict) and sub.get("role", "user") == "user" and "content" in sub:
                        parts.append(str(sub["content"]))
                    elif isinstance(sub, str):
                        parts.append(sub)
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(p.strip() for p in parts if p.strip())
    return str(question_field)


def _bfcl_func_to_candidate(func: Mapping[str, Any], slot_id: int) -> Candidate:
    name = str(func.get("name", f"tool_{slot_id}"))
    desc = str(func.get("description", "")).strip()
    params = func.get("parameters") or {}
    props = params.get("properties") or {}
    required = list(params.get("required") or [])
    arg_types: Dict[str, str] = {}
    sig_parts: List[str] = []
    for pname, pspec in props.items():
        ptype = str(pspec.get("type", "string")).lower() if isinstance(pspec, Mapping) else "string"
        arg_types[str(pname)] = ptype
        sig_parts.append(f"{pname}:{ptype}")
    server = name.split(".", 1)[0] if "." in name else name.split("_", 1)[0]
    verb = name.split(".", 1)[1] if "." in name else name
    text = f"{desc} | args({', '.join(sig_parts)})" if desc else f"args({', '.join(sig_parts)})"
    return Candidate(
        slot_id=slot_id,
        item_id=name,
        text=text,
        group_id=server,
        metadata={
            "server": server,
            "verb": verb,
            "family": _infer_family_from_name(name),
            "arg_types": arg_types,
            "required_args": required,
            "source": "bfcl",
        },
    )


def _parse_bfcl_ground_truth(gt_raw: Any) -> List[Tuple[str, Dict[str, Any]]]:
    """Normalize BFCL ground_truth entries into ``[(tool_name, args_dict), ...]``."""
    if not gt_raw:
        return []
    calls: List[Tuple[str, Dict[str, Any]]] = []
    items = gt_raw if isinstance(gt_raw, list) else [gt_raw]
    for entry in items:
        if not isinstance(entry, Mapping):
            continue
        if "name" in entry and "arguments" in entry:
            raw_args = entry["arguments"]
            args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            calls.append((str(entry["name"]), args_dict))
        else:
            # Official BFCL format: {"func_name": {"arg1": [possible_vals], ...}}
            for fname, fargs in entry.items():
                norm_args: Dict[str, Any] = {}
                if isinstance(fargs, Mapping):
                    for k, v in fargs.items():
                        if isinstance(v, list):
                            norm_args[str(k)] = v[0] if v else ""
                        else:
                            norm_args[str(k)] = v
                calls.append((str(fname), norm_args))
    return calls


def _synthesize_bfcl_sibling_distractors(
    base_cands: Sequence[Candidate],
    needed: int,
    rng: random.Random,
) -> List[Candidate]:
    """Create realistic near-neighbor distractors around BFCL tools plus MCP catalog siblings."""
    existing_ids = {c.item_id for c in base_cands}
    distractors: List[Candidate] = []
    sibling_prefixes = ("get", "list", "update", "delete", "create", "search", "validate", "archive")

    for cand in base_cands:
        if len(distractors) >= needed:
            break
        parts = cand.item_id.split(".", 1)
        server = parts[0] if len(parts) == 2 else (cand.group_id or "tool")
        base_verb = parts[1] if len(parts) == 2 else cand.item_id
        stem = base_verb.split("_", 1)[1] if "_" in base_verb else base_verb
        for pref in sibling_prefixes:
            if len(distractors) >= needed:
                break
            sib_id = f"{server}.{pref}_{stem}" if len(parts) == 2 else f"{pref}_{stem}"
            if sib_id in existing_ids:
                continue
            existing_ids.add(sib_id)
            distractors.append(
                Candidate(
                    slot_id=0,
                    item_id=sib_id,
                    text=f"Sibling operation {pref} on {stem} | {cand.text.split('|', 1)[-1].strip()}",
                    group_id=server,
                    metadata={
                        "server": server,
                        "verb": f"{pref}_{stem}",
                        "family": _infer_family_from_name(pref),
                        "arg_types": dict(cand.metadata.get("arg_types") or {}),
                        "required_args": list(cand.metadata.get("required_args") or []),
                        "is_distractor": True,
                    },
                )
            )

    if len(distractors) < needed:
        pool_copy = list(ALL_MCP_TOOLS)
        rng.shuffle(pool_copy)
        for spec in pool_copy:
            if len(distractors) >= needed:
                break
            if spec.item_id in existing_ids:
                continue
            existing_ids.add(spec.item_id)
            c = spec.to_candidate(slot_id=0)
            c.metadata["is_distractor"] = True
            distractors.append(c)

    return distractors[:needed]


def load_bfcl_jsonl(
    path: Path | str,
    *,
    ground_truth_path: Optional[Path | str] = None,
    catalog_size: int = 32,
    counterfactual_ratio: float = 0.0,
    seed: int = 42,
    distractor_pool: Optional[Sequence[Candidate]] = None,
) -> List[CatalogSample]:
    """Load standard public BFCL JSONL records into ``CatalogSample`` with near-neighbor wrapping.

    Supports single, multiple, parallel, and irrelevance/abstention BFCL records.
    """
    path = Path(path)
    rng = random.Random(seed)

    gt_by_id: Dict[str, Any] = {}
    if ground_truth_path is not None:
        for line in Path(ground_truth_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "id" in rec:
                gt_by_id[str(rec["id"])] = rec.get("ground_truth", rec.get("expected_calls", []))

    samples: List[CatalogSample] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        sample_id = str(rec.get("id", f"bfcl_{idx:04d}"))
        query = _extract_bfcl_query(rec.get("question", rec.get("query", "")))
        funcs = list(rec.get("function") or rec.get("functions") or rec.get("tools") or [])
        base_cands = [_bfcl_func_to_candidate(f, i) for i, f in enumerate(funcs)]

        gt_raw = rec.get("ground_truth", rec.get("expected_calls", gt_by_id.get(sample_id)))
        parsed_gt = _parse_bfcl_ground_truth(gt_raw)

        # Wrap with near-neighbor distractors up to catalog_size
        need = max(0, int(catalog_size) - len(base_cands))
        extras: List[Candidate] = []
        if need > 0:
            if distractor_pool is not None:
                existing = {c.item_id for c in base_cands}
                avail = [c for c in distractor_pool if c.item_id not in existing]
                rng.shuffle(avail)
                extras = avail[:need]
            if len(extras) < need:
                extras.extend(_synthesize_bfcl_sibling_distractors(base_cands + extras, need - len(extras), rng))

        combined = list(base_cands) + list(extras)
        rng.shuffle(combined)
        reindexed = [
            Candidate(
                slot_id=s,
                item_id=c.item_id,
                text=c.text,
                group_id=c.group_id,
                metadata=dict(c.metadata),
            )
            for s, c in enumerate(combined)
        ]
        id_to_slot = {c.item_id: c.slot_id for c in reindexed}

        explicit_route = str(rec.get("route", "")).lower()
        is_irrelevance = (
            explicit_route == "abstain"
            or "irrelevance" in sample_id.lower()
            or (gt_raw is not None and len(parsed_gt) == 0)
        )
        is_escalate = explicit_route == "escalate"

        if is_escalate:
            route_idx = MCP_ROUTE_TO_IDX["escalate"]
            action_idx = MCP_ACTION_TO_IDX["escalate"]
            target_slots: List[int] = []
            s2_segs: List[Tuple[str, bool]] = []
            gold_calls_meta: List[Dict[str, Any]] = []
        elif is_irrelevance:
            route_idx = MCP_ROUTE_TO_IDX["abstain"]
            action_idx = MCP_ACTION_TO_IDX["none"]
            target_slots = []
            s2_segs = []
            gold_calls_meta = []
        else:
            matched_calls = [(id_to_slot[fname], args) for fname, args in parsed_gt if fname in id_to_slot]
            target_slots = sorted({s for s, _ in matched_calls})
            route_idx = MCP_ROUTE_TO_IDX["exec"] if target_slots else MCP_ROUTE_TO_IDX["abstain"]
            if len(target_slots) >= 2:
                action_idx = MCP_ACTION_TO_IDX["parallel"]
            elif len(target_slots) == 1:
                fam = reindexed[target_slots[0]].metadata.get("family", "read")
                action_idx = MCP_ACTION_TO_IDX.get(str(fam), MCP_ACTION_TO_IDX["read"])
            else:
                action_idx = MCP_ACTION_TO_IDX["none"]
            s2_segs = serialize_mcp_stage2_segments(matched_calls)
            gold_calls_meta = [
                {"item_id": fname, "slot_id": id_to_slot[fname], "arguments": args}
                for fname, args in parsed_gt
                if fname in id_to_slot
            ]

        samples.append(
            CatalogSample(
                sample_id=sample_id,
                candidates=reindexed,
                query=query,
                context=str(rec.get("context", "bfcl_catalog")),
                target_slots=target_slots,
                route_idx=route_idx,
                action_idx=action_idx,
                stage2_segments=s2_segs,
                system_header=MCP_SYSTEM_HEADER,
                is_counterfactual=False,
                metadata={
                    "benchmark": "bfcl_mcp",
                    "source": "bfcl_jsonl",
                    "template_id": f"bfcl_{sample_id}",
                    "is_parallel": len(target_slots) >= 2,
                    "gold_calls": gold_calls_meta,
                },
            )
        )

    if counterfactual_ratio > 0.0:
        positives = [s for s in samples if s.target_slots and len(s.candidates) > len(set(s.target_slots))]
        n_add = int(round(len(positives) * float(counterfactual_ratio)))
        for parent in rng.sample(positives, k=min(n_add, len(positives))):
            tgt_set = set(parent.target_slots)
            kept = [c for i, c in enumerate(parent.candidates) if i not in tgt_set]
            # Replenish deleted slots back to catalog_size with non-target distractors
            need_cf = max(0, int(catalog_size) - len(kept))
            if need_cf > 0:
                extra_cf = _synthesize_bfcl_sibling_distractors(parent.candidates, need_cf, rng)
                kept.extend(extra_cf)
            reindexed = [
                Candidate(slot_id=ni, item_id=c.item_id, text=c.text, group_id=c.group_id, metadata=dict(c.metadata))
                for ni, c in enumerate(kept)
            ]
            samples.append(
                CatalogSample(
                    sample_id=f"{parent.sample_id}__cf",
                    candidates=reindexed,
                    query=parent.query,
                    context=parent.context,
                    target_slots=[],
                    route_idx=MCP_ROUTE_TO_IDX["abstain"],
                    action_idx=MCP_ACTION_TO_IDX["none"],
                    stage2_segments=[],
                    system_header=MCP_SYSTEM_HEADER,
                    is_counterfactual=True,
                    metadata={
                        **parent.metadata,
                        "counterfactual_of": parent.sample_id,
                        "gold_calls": [],
                    },
                )
            )

    return samples
