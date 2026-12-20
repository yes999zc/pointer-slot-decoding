"""Benchmark #3 adapter: GUI / UI Element Control over DOM / Accessibility Tree Catalogs.

Explicitly contrasts with and extends pure-pointer ``GUI-JEV`` (arXiv:2611.35786):
  - **Pointer-only compatible slice** (``click``, ``toggle``, ``clear``): directly
    comparable with single-pass pointer/decision baselines.
  - **Free-argument & heterogeneous multi-target slice** (``type("...")``,
    ``select("...")``, ``scroll:up|down|left|right``, and chained 2-element screens
    like ``#12=type("...");#29=click``): where pure-pointer models cannot emit free
    text/option arguments or distinct per-element ops (explicitly marked ``N/A``).
  - **Near-neighbor sibling stress**: 20-64 DOM/A11y elements per screen packed with
    identical-label controls (multiple ``[button] Save``, ``[button] Edit``,
    ``[input] Address``, ``[button] Delete``) across distinct ``group_id`` sections/cards.
  - **25% paired counterfactual missing-element screens** (target control removed ->
    ``NONE`` / ``abstain``) plus ambiguous/risky confirmation escalations (``escalate``).
  - **Strictly app/domain-disjoint train / valid / test splits** verified with
    ``src/ptrslot/eval/leakage_audit.py`` (0 overlap).
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ptrslot.core.constrained_decoder import ExactStringTrie, SlotDecodeSpec
from ptrslot.core.schema import Candidate, CatalogSample

GUI_ROUTE_LABELS: Tuple[str, ...] = ("exec", "abstain", "escalate")
GUI_ROUTE_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(GUI_ROUTE_LABELS)}

GUI_ACTION_LABELS: Tuple[str, ...] = (
    "none",
    "escalate",
    "click",
    "toggle",
    "clear",
    "type",
    "select",
    "scroll",
    "chain_multi",
)
GUI_ACTION_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(GUI_ACTION_LABELS)}

POINTER_COMPATIBLE_OPS = frozenset({"click", "toggle", "clear"})
FREE_ARG_OPS = frozenset({"type", "select", "scroll"})
SCROLL_DIRECTIONS = ("up", "down", "left", "right")

GUI_STAGE2_HEADER = "\n<s2>gui:"
GUI_SYSTEM_HEADER = (
    "UI Accessibility Tree. Select 0..N exact UI element slots for the instruction; "
    "abstain (NONE) if the target element is missing/off-screen, or escalate if ambiguous/destructive."
)

_TYPE_COMPLETE_RE = re.compile(r'^type\("(?:[^"\\]|\\.)*"\)$', re.DOTALL)
_SELECT_COMPLETE_RE = re.compile(r'^select\("(?:[^"\\]|\\.)*"\)$', re.DOTALL)
_SCROLL_COMPLETE_RE = re.compile(r"^scroll:(up|down|left|right)$")


@dataclass(frozen=True)
class UIElementSpec:
    """Single DOM / Accessibility Tree control inside a section card."""

    app: str
    section: str
    elem_key: str
    role: str
    label: str
    options: Tuple[str, ...] = ()

    @property
    def item_id(self) -> str:
        return f"{self.app}.{self.section}.{self.elem_key}"

    def to_candidate(self, slot_id: int) -> Candidate:
        opt_suffix = f" options={list(self.options)}" if self.options else ""
        text = f"[{self.role}] {self.label}{opt_suffix}"
        return Candidate(
            slot_id=slot_id,
            item_id=self.item_id,
            text=text,
            group_id=f"{self.app}:{self.section}",
            metadata={
                "app": self.app,
                "section": self.section,
                "role": self.role,
                "label": self.label,
                "options": list(self.options),
            },
        )


def _make_card_elements(
    app: str,
    section: str,
    *,
    primary_input_label: str,
    secondary_input_label: str,
    select_label: str,
    select_options: Tuple[str, ...],
    toggle_label: str,
    scroll_label: str,
) -> List[UIElementSpec]:
    """Build 8 dense near-neighbor controls per section card (Save/Edit/Delete/Input/Select/Toggle/Scroll)."""
    return [
        UIElementSpec(app, section, "btn_save", "button", "Save"),
        UIElementSpec(app, section, "btn_edit", "button", "Edit"),
        UIElementSpec(app, section, "btn_delete", "button", "Delete"),
        UIElementSpec(app, section, "inp_primary", "input", primary_input_label),
        UIElementSpec(app, section, "inp_secondary", "input", secondary_input_label),
        UIElementSpec(app, section, "sel_choice", "select", select_label, options=select_options),
        UIElementSpec(app, section, "chk_flag", "checkbox", toggle_label),
        UIElementSpec(app, section, "pane_list", "scrollable", scroll_label),
    ]


def _build_app_screens() -> Dict[str, Dict[str, List[UIElementSpec]]]:
    """Build strictly app-disjoint UI screens across train, valid, and test splits.

    Each app contains 8 section cards x 8 controls = 64 unique UI elements packed with
    identical-label near-neighbor siblings (``[button] Save``, ``[button] Edit``,
    ``[button] Delete``, repeated ``[input] Address`` / ``Notes``) across distinct cards.
    """
    specs: Dict[str, Dict[str, List[UIElementSpec]]] = {
        "train": {
            "ecommerce_checkout": [
                *_make_card_elements("ecom", "shipping_address", primary_input_label="Address", secondary_input_label="Postal Code", select_label="Carrier", select_options=("Standard", "Express", "Overnight"), toggle_label="Use as default", scroll_label="Saved Addresses"),
                *_make_card_elements("ecom", "billing_address", primary_input_label="Address", secondary_input_label="Tax ID", select_label="Country", select_options=("United States", "Canada", "Germany"), toggle_label="Same as shipping", scroll_label="Billing Profiles"),
                *_make_card_elements("ecom", "payment_card", primary_input_label="Cardholder Name", secondary_input_label="Billing Note", select_label="Card Network", select_options=("Visa", "Mastercard", "Amex"), toggle_label="Save card", scroll_label="Stored Cards"),
                *_make_card_elements("ecom", "promo_voucher", primary_input_label="Coupon Code", secondary_input_label="Gift Message", select_label="Discount Tier", select_options=("Member10", "Holiday15", "Bundle20"), toggle_label="Apply credit", scroll_label="Available Vouchers"),
                *_make_card_elements("ecom", "delivery_slot", primary_input_label="Gate Code", secondary_input_label="Dropoff Note", select_label="Time Window", select_options=("Morning", "Afternoon", "Evening"), toggle_label="Leave at door", scroll_label="Delivery Dates"),
                *_make_card_elements("ecom", "gift_wrap", primary_input_label="Recipient Name", secondary_input_label="Card Note", select_label="Wrap Style", select_options=("Minimal", "Festive", "Ribbon"), toggle_label="Hide prices", scroll_label="Gift Options"),
                *_make_card_elements("ecom", "order_summary", primary_input_label="Reference Code", secondary_input_label="Order Memo", select_label="Currency", select_options=("USD", "EUR", "GBP"), toggle_label="Email receipt", scroll_label="Cart Line Items"),
                *_make_card_elements("ecom", "return_policy", primary_input_label="Return Reason", secondary_input_label="RMA Note", select_label="Refund Method", select_options=("Original Card", "Store Credit", "Bank Transfer"), toggle_label="Insure parcel", scroll_label="Eligible Items"),
            ],
            "cloud_console": [
                *_make_card_elements("cloud", "compute_nodes", primary_input_label="Instance Name", secondary_input_label="Startup Tag", select_label="Machine Type", select_options=("c3-small", "c3-medium", "g4-large"), toggle_label="Auto restart", scroll_label="Running Instances"),
                *_make_card_elements("cloud", "vpc_firewall", primary_input_label="CIDR Range", secondary_input_label="Rule Comment", select_label="Protocol", select_options=("TCP", "UDP", "ICMP"), toggle_label="Enable logging", scroll_label="Firewall Rules"),
                *_make_card_elements("cloud", "iam_policies", primary_input_label="Principal Email", secondary_input_label="Audit Reason", select_label="Role Binding", select_options=("Viewer", "Editor", "Admin"), toggle_label="Enforce MFA", scroll_label="Policy Bindings"),
                *_make_card_elements("cloud", "storage_tier", primary_input_label="Bucket Prefix", secondary_input_label="Lifecycle Note", select_label="Storage Class", select_options=("Standard", "Nearline", "Archive"), toggle_label="Versioning", scroll_label="Bucket List"),
                *_make_card_elements("cloud", "billing_budget", primary_input_label="Alert Email", secondary_input_label="Cost Center", select_label="Threshold Mode", select_options=("Forecast", "Actual", "Daily"), toggle_label="Cap spend", scroll_label="Budget Alerts"),
                *_make_card_elements("cloud", "autoscaler", primary_input_label="Pool Label", secondary_input_label="Scale Note", select_label="Metric Target", select_options=("CPU70", "RPS500", "Queue20"), toggle_label="Scale to zero", scroll_label="Node Pools"),
                *_make_card_elements("cloud", "dns_zones", primary_input_label="Host Record", secondary_input_label="Zone Memo", select_label="Record Type", select_options=("A", "AAAA", "CNAME"), toggle_label="DNSSEC active", scroll_label="DNS Records"),
                *_make_card_elements("cloud", "secret_vault", primary_input_label="Secret Alias", secondary_input_label="Rotation Note", select_label="Rotation Cycle", select_options=("30d", "60d", "90d"), toggle_label="Auto rotate", scroll_label="Vault Entries"),
            ],
            "hr_payroll": [
                *_make_card_elements("hr", "employee_profile", primary_input_label="Address", secondary_input_label="Emergency Contact", select_label="Work Mode", select_options=("Remote", "Hybrid", "Onsite"), toggle_label="Public directory", scroll_label="Profile History"),
                *_make_card_elements("hr", "direct_deposit", primary_input_label="Routing Number", secondary_input_label="Account Nickname", select_label="Account Type", select_options=("Checking", "Savings", "Split"), toggle_label="Primary account", scroll_label="Deposit Splits"),
                *_make_card_elements("hr", "tax_withholding", primary_input_label="Jurisdiction", secondary_input_label="Filing Note", select_label="Filing Status", select_options=("Single", "Married", "Head"), toggle_label="Paperless W2", scroll_label="Tax Forms"),
                *_make_card_elements("hr", "time_off", primary_input_label="Coverage Owner", secondary_input_label="Leave Reason", select_label="Leave Category", select_options=("Vacation", "Sick", "Parental"), toggle_label="Half day", scroll_label="PTO Ledger"),
                *_make_card_elements("hr", "benefits_plan", primary_input_label="Dependent Name", secondary_input_label="Plan Note", select_label="Coverage Tier", select_options=("Base", "Plus", "Family"), toggle_label="Auto enroll", scroll_label="Benefit Plans"),
                *_make_card_elements("hr", "expense_claim", primary_input_label="Merchant Name", secondary_input_label="Receipt Memo", select_label="Expense Type", select_options=("Travel", "Meals", "Hardware"), toggle_label="Billable client", scroll_label="Pending Claims"),
                *_make_card_elements("hr", "equipment_desk", primary_input_label="Asset Tag", secondary_input_label="Shipping Note", select_label="Hardware Kit", select_options=("Laptop", "Monitor", "Dock"), toggle_label="Return label", scroll_label="Assigned Gear"),
                *_make_card_elements("hr", "review_cycle", primary_input_label="Peer Reviewer", secondary_input_label="Goal Summary", select_label="Review Quarter", select_options=("Q1", "Q2", "Q4"), toggle_label="Share self-eval", scroll_label="Feedback Feed"),
            ],
        },
        "valid": {
            "crm_dashboard": [
                *_make_card_elements("crm", "lead_details", primary_input_label="Address", secondary_input_label="Company Domain", select_label="Lead Stage", select_options=("New", "Qualified", "Proposal"), toggle_label="Marketing opt-in", scroll_label="Lead Timeline"),
                *_make_card_elements("crm", "support_ticket", primary_input_label="Ticket Subject", secondary_input_label="Internal Note", select_label="Priority Level", select_options=("Low", "High", "Urgent"), toggle_label="Notify requester", scroll_label="Ticket Replies"),
                *_make_card_elements("crm", "deal_pipeline", primary_input_label="Deal Title", secondary_input_label="Forecast Note", select_label="Pipeline Track", select_options=("Inbound", "Enterprise", "Renewal"), toggle_label="Commit forecast", scroll_label="Open Deals"),
                *_make_card_elements("crm", "contact_notes", primary_input_label="Contact Email", secondary_input_label="Call Summary", select_label="Contact Role", select_options=("Champion", "Buyer", "Legal"), toggle_label="Pin summary", scroll_label="Interaction Log"),
                *_make_card_elements("crm", "sla_escalation", primary_input_label="Escalation Owner", secondary_input_label="Root Cause", select_label="SLA Policy", select_options=("Gold-1h", "Silver-4h", "Bronze-24h"), toggle_label="Page manager", scroll_label="SLA Breaches"),
                *_make_card_elements("crm", "account_renewal", primary_input_label="Contract Code", secondary_input_label="Renewal Terms", select_label="Term Length", select_options=("12 Months", "24 Months", "36 Months"), toggle_label="Auto renew", scroll_label="Contract Clauses"),
                *_make_card_elements("crm", "campaign_sync", primary_input_label="Segment Name", secondary_input_label="UTM Tag", select_label="Channel Source", select_options=("Webinar", "Partner", "Organic"), toggle_label="Deduplicate", scroll_label="Campaign Lists"),
                *_make_card_elements("crm", "invoice_desk", primary_input_label="PO Number", secondary_input_label="Billing Note", select_label="Payment Terms", select_options=("Net15", "Net30", "Net60"), toggle_label="Send reminder", scroll_label="Invoice History"),
            ],
            "settings_panel": [
                *_make_card_elements("cfg", "security_2fa", primary_input_label="Recovery Email", secondary_input_label="Device Label", select_label="MFA Method", select_options=("Passkey", "Authenticator", "SMS"), toggle_label="Require SSO", scroll_label="Trusted Devices"),
                *_make_card_elements("cfg", "notification_rules", primary_input_label="Webhook URL", secondary_input_label="Channel Alias", select_label="Digest Cadence", select_options=("Instant", "Hourly", "Daily"), toggle_label="Mute weekends", scroll_label="Alert Subscriptions"),
                *_make_card_elements("cfg", "api_keys", primary_input_label="Token Name", secondary_input_label="Scope Note", select_label="Expiry Policy", select_options=("30 Days", "90 Days", "Never"), toggle_label="Read-only key", scroll_label="Active Tokens"),
                *_make_card_elements("cfg", "team_members", primary_input_label="Invite Email", secondary_input_label="Department", select_label="Access Tier", select_options=("Member", "Maintainer", "Owner"), toggle_label="Allow guests", scroll_label="Member Roster"),
                *_make_card_elements("cfg", "workspace_theme", primary_input_label="Brand Subtitle", secondary_input_label="Custom CSS Note", select_label="Color Theme", select_options=("Light", "Dark", "System"), toggle_label="Compact density", scroll_label="Theme Presets"),
                *_make_card_elements("cfg", "audit_export", primary_input_label="Destination Path", secondary_input_label="Export Label", select_label="Archive Format", select_options=("JSON", "CSV", "Parquet"), toggle_label="Include IP", scroll_label="Recent Exports"),
                *_make_card_elements("cfg", "retention_rules", primary_input_label="Archive Bucket", secondary_input_label="Legal Hold Note", select_label="Retention Span", select_options=("90d", "1y", "7y"), toggle_label="Legal hold", scroll_label="Retention Policies"),
                *_make_card_elements("cfg", "billing_contact", primary_input_label="Address", secondary_input_label="VAT Number", select_label="Invoice Locale", select_options=("en-US", "de-DE", "ja-JP"), toggle_label="PDF copy", scroll_label="Billing Statements"),
            ],
        },
        "test": {
            "calendar_email": [
                *_make_card_elements("mailcal", "compose_draft", primary_input_label="Recipient Address", secondary_input_label="Subject Line", select_label="From Alias", select_options=("work@aurora.example", "team@aurora.example", "support@aurora.example"), toggle_label="Request read receipt", scroll_label="Draft Attachments"),
                *_make_card_elements("mailcal", "meeting_invite", primary_input_label="Meeting Title", secondary_input_label="Room Location", select_label="Recurrence", select_options=("Once", "Weekly", "Biweekly"), toggle_label="Add video link", scroll_label="Attendee Responses"),
                *_make_card_elements("mailcal", "inbox_filters", primary_input_label="Sender Pattern", secondary_input_label="Filter Label", select_label="Target Folder", select_options=("Priority", "Newsletters", "Archive"), toggle_label="Skip inbox", scroll_label="Active Filter Rules"),
                *_make_card_elements("mailcal", "vacation_responder", primary_input_label="Responder Subject", secondary_input_label="Away Message", select_label="Audience Scope", select_options=("Everyone", "Contacts", "Internal"), toggle_label="Enable responder", scroll_label="Scheduled Windows"),
                *_make_card_elements("mailcal", "shared_calendars", primary_input_label="Calendar Name", secondary_input_label="Delegate Email", select_label="Share Permission", select_options=("FreeBusy", "ReadDetails", "Manage"), toggle_label="Show reminders", scroll_label="Subscribed Calendars"),
                *_make_card_elements("mailcal", "signature_block", primary_input_label="Display Name", secondary_input_label="Office Address", select_label="Signature Style", select_options=("Minimal", "Corporate", "Compact"), toggle_label="Include on replies", scroll_label="Saved Signatures"),
                *_make_card_elements("mailcal", "folder_rules", primary_input_label="Folder Name", secondary_input_label="Retention Note", select_label="Sort Order", select_options=("Newest", "Oldest", "Unread"), toggle_label="Sync offline", scroll_label="Mailbox Folders"),
                *_make_card_elements("mailcal", "working_hours", primary_input_label="Home Location", secondary_input_label="Timezone Label", select_label="Default Duration", select_options=("15m", "30m", "60m"), toggle_label="Auto decline conflicts", scroll_label="Weekly Schedule"),
            ],
            "document_editor": [
                *_make_card_elements("docedit", "doc_header", primary_input_label="Document Title", secondary_input_label="Subtitle Text", select_label="Heading Style", select_options=("Editorial", "Technical", "Compact"), toggle_label="Show outline", scroll_label="Document Sections"),
                *_make_card_elements("docedit", "comment_thread", primary_input_label="Comment Text", secondary_input_label="Assignee Handle", select_label="Thread Filter", select_options=("Open", "Resolved", "Mine"), toggle_label="Resolve on save", scroll_label="Comment Stream"),
                *_make_card_elements("docedit", "share_permissions", primary_input_label="Collaborator Email", secondary_input_label="Invite Note", select_label="Link Access", select_options=("Restricted", "OrgView", "OrgEdit"), toggle_label="Allow download", scroll_label="Collaborator List"),
                *_make_card_elements("docedit", "export_print", primary_input_label="Output Filename", secondary_input_label="Watermark Text", select_label="Page Size", select_options=("Letter", "A4", "Legal"), toggle_label="Include comments", scroll_label="Export Presets"),
                *_make_card_elements("docedit", "version_history", primary_input_label="Snapshot Name", secondary_input_label="Changelog Note", select_label="Diff View", select_options=("Inline", "SideBySide", "Clean"), toggle_label="Named only", scroll_label="Revision Timeline"),
                *_make_card_elements("docedit", "table_format", primary_input_label="Caption Text", secondary_input_label="Column Header", select_label="Border Style", select_options=("Grid", "Minimal", "Striped"), toggle_label="Freeze header", scroll_label="Table Cells"),
                *_make_card_elements("docedit", "citation_panel", primary_input_label="Citation Key", secondary_input_label="Page Range", select_label="Citation Style", select_options=("APA", "IEEE", "BibTeX"), toggle_label="Auto bibliography", scroll_label="Reference Library"),
                *_make_card_elements("docedit", "page_layout", primary_input_label="Footer Text", secondary_input_label="Header Note", select_label="Orientation", select_options=("Portrait", "Landscape", "Wide"), toggle_label="Page numbers", scroll_label="Layout Templates"),
            ],
        },
    }
    return specs


SPLIT_GUI_SCREENS: Dict[str, Dict[str, List[UIElementSpec]]] = _build_app_screens()


def _role_execution_priority(role: str) -> int:
    """Inputs/selects/checkboxes/scrollables execute before Save/Submit buttons in chained flows."""
    r = role.lower()
    if r in ("input", "textbox", "textarea", "select", "combobox"):
        return 0
    if r in ("checkbox", "switch", "scrollable"):
        return 1
    return 2


def format_gui_action_expr(op: str, arg: Optional[str] = None) -> str:
    """Format a single UI action expression for Stage 2 decoding."""
    op_low = op.lower().strip()
    if op_low in POINTER_COMPATIBLE_OPS:
        return op_low
    if op_low == "scroll":
        direction = (arg or "down").lower().strip()
        if direction not in SCROLL_DIRECTIONS:
            direction = "down"
        return f"scroll:{direction}"
    if op_low in ("type", "select"):
        escaped = json.dumps(str(arg or ""), ensure_ascii=False)
        return f"{op_low}({escaped})"
    return op_low


def serialize_gui_stage2_segments(
    actions: Sequence[Tuple[int, str, Optional[str]]],
    *,
    slot_width: int = 2,
) -> List[Tuple[str, bool]]:
    """Serialize target ``(slot_id, op, arg)`` actions into Stage 2 ``(text, train_loss)`` segments.

    Produces e.g. ``#12=type("42 Oak St");#29=click`` with immutable ``#12=`` / ``;#29=`` prefixes.
    """
    if not actions:
        return []
    segs: List[Tuple[str, bool]] = [(GUI_STAGE2_HEADER, False)]
    for idx, (slot_id, op, arg) in enumerate(actions):
        sep = "" if idx == 0 else ";"
        expr = format_gui_action_expr(op, arg)
        segs.append((f"{sep}#{int(slot_id):0{slot_width}d}=", False))
        segs.append((expr, True))
    return segs


class GuiActionSlotGrammar:
    """Constrained ``SlotGrammar`` for a single GUI element action expression.

    Enforces exact syntax for:
      - ``click`` / ``toggle`` / ``clear``
      - ``scroll:up`` | ``scroll:down`` | ``scroll:left`` | ``scroll:right``
      - ``type("...")`` (streaming UTF-8 text terminated cleanly by ``")``)
      - ``select("...")`` (exact option Trie when ``options`` are known, else balanced ``select("...")``)
    """

    def __init__(
        self,
        role: str = "",
        options: Optional[Sequence[str]] = None,
    ) -> None:
        self.role = role.lower().strip()
        self.options = [str(o) for o in (options or ())]

        finite: List[str] = []
        free_prefixes: List[str] = []

        if self.role in ("button", "link"):
            finite = ["click"]
        elif self.role in ("checkbox", "switch"):
            finite = ["toggle", "click"]
        elif self.role == "scrollable":
            finite = [f"scroll:{d}" for d in SCROLL_DIRECTIONS]
        elif self.role in ("input", "textbox", "textarea"):
            finite = ["clear"]
            free_prefixes = ['type("']
        elif self.role in ("select", "combobox"):
            if self.options:
                finite = [f'select({json.dumps(o, ensure_ascii=False)})' for o in self.options]
            else:
                free_prefixes = ['select("']
        else:
            finite = ["click", "toggle", "clear", *(f"scroll:{d}" for d in SCROLL_DIRECTIONS)]
            free_prefixes = ['type("', 'select("']

        self._finite_trie = ExactStringTrie(finite) if finite else None
        self._free_prefixes = tuple(free_prefixes)
        self._lead_trie = ExactStringTrie(finite + list(free_prefixes))

    def should_stop(self, cur_text: str) -> bool:
        if not cur_text:
            return False
        if self._finite_trie is not None and self._finite_trie.is_complete(cur_text):
            return True
        if 'type("' in self._free_prefixes and _TYPE_COMPLETE_RE.match(cur_text):
            return True
        if 'select("' in self._free_prefixes and _SELECT_COMPLETE_RE.match(cur_text):
            return True
        return False

    def allow_eos(self, cur_text: str) -> bool:
        return self.should_stop(cur_text)

    @staticmethod
    def _quoted_body_state(cur_text: str, prefix: str) -> str:
        """Classify state of ``cur_text`` starting with ``type("`` or ``select("``.

        Returns:
          - ``"in_string"``: still inside the quoted string body.
          - ``"await_close_paren"``: closing unescaped ``"`` seen, expecting exact ``)``.
          - ``"complete"``: exact closing ``")`` seen with zero trailing characters.
          - ``"invalid"``: trailing characters after ``")`` or unexpected quote syntax.
        """
        body = cur_text[len(prefix) :]
        esc = False
        for idx, ch in enumerate(body):
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                rest = body[idx + 1 :]
                if rest == "":
                    return "await_close_paren"
                if rest == ")":
                    return "complete"
                return "invalid"
        return "in_string"

    def disallowed_token_ids(
        self,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        eos_id: int,
    ) -> Optional[List[int]]:
        """Fast O(|with_quote|) complement mask when inside a free-string body (`type("...`).

        Returns a list of disallowed token IDs when inside `"in_string"`, or ``None`` to
        defer to ``allowed_token_ids``.
        """
        if self.should_stop(cur_text):
            return None
        for pref in self._free_prefixes:
            if cur_text.startswith(pref):
                state = self._quoted_body_state(cur_text, pref)
                if state != "in_string":
                    return None
                with_quote = getattr(token_pool, "with_quote", None)
                quote_iter = with_quote if with_quote is not None else (
                    (tid, tstr) for tid, tstr in token_pool if '"' in tstr
                )
                bad: List[int] = []
                for tid, tstr in quote_iter:
                    nxt_state = self._quoted_body_state(cur_text + tstr, pref)
                    if nxt_state not in ("in_string", "await_close_paren", "complete"):
                        bad.append(tid)
                return bad
        return None

    def allowed_token_ids(
        self,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        eos_id: int,
    ) -> Optional[List[int]]:
        if self.should_stop(cur_text):
            return [eos_id]

        # Inside a free-string body (`type("...` or `select("...`), filter out fused BPE
        # tokens that overshoot closing `")` (e.g. `");` or `") `) while keeping UTF-8 intact.
        for pref in self._free_prefixes:
            if cur_text.startswith(pref):
                state = self._quoted_body_state(cur_text, pref)
                if state == "await_close_paren":
                    exact_map = getattr(token_pool, "exact_str_to_ids", None)
                    if exact_map is not None:
                        return list(exact_map.get(")", ()))
                    return [tid for tid, tstr in token_pool if tstr == ")"]
                without_quote = getattr(token_pool, "without_quote_ids", None)
                with_quote = getattr(token_pool, "with_quote", None)
                if without_quote is not None and with_quote is not None:
                    allowed_ids = list(without_quote)
                    for tid, tstr in with_quote:
                        nxt_state = self._quoted_body_state(cur_text + tstr, pref)
                        if nxt_state in ("in_string", "await_close_paren", "complete"):
                            allowed_ids.append(tid)
                    return allowed_ids
                allowed_ids = []
                for tid, tstr in token_pool:
                    if '"' not in tstr:
                        allowed_ids.append(tid)
                    else:
                        nxt_state = self._quoted_body_state(cur_text + tstr, pref)
                        if nxt_state in ("in_string", "await_close_paren", "complete"):
                            allowed_ids.append(tid)
                return allowed_ids

        # Otherwise constrain via the lead Trie (finite actions + free-action opening prefixes)
        return self._lead_trie.legal_token_ids(
            cur_text,
            token_pool,
            eos_id=eos_id,
            allow_eos_on_end=False,
        )


def build_gui_slot_grammar(candidate: Candidate) -> GuiActionSlotGrammar:
    """Build a role/option-aware ``GuiActionSlotGrammar`` for one selected UI control."""
    role = str(candidate.metadata.get("role", ""))
    options = candidate.metadata.get("options") or ()
    return GuiActionSlotGrammar(role=role, options=options)


def build_gui_slot_specs(
    candidates: Sequence[Candidate],
    selected_slots: Sequence[int],
    *,
    max_steps: int = 48,
    slot_width: int = 2,
) -> Tuple[str, List[SlotDecodeSpec]]:
    """Build ``(header_prefix, slot_specs)`` ordered so inputs/selects run before Save/Submit buttons."""
    unique_slots = [int(s) for s in sorted(set(selected_slots)) if 0 <= int(s) < len(candidates)]
    ordered_slots = sorted(
        unique_slots,
        key=lambda s: (_role_execution_priority(str(candidates[s].metadata.get("role", ""))), s),
    )
    specs: List[SlotDecodeSpec] = []
    for idx, slot_id in enumerate(ordered_slots):
        sep = "" if idx == 0 else ";"
        prefix = f"{sep}#{slot_id:0{slot_width}d}="
        grammar = build_gui_slot_grammar(candidates[slot_id])
        specs.append(
            SlotDecodeSpec(
                slot_id=slot_id,
                prefix=prefix,
                grammar=grammar,
                max_steps=max_steps,
            )
        )
    return GUI_STAGE2_HEADER, specs


def _split_gui_segments(body: str) -> List[str]:
    """Split ``#12=type("a;b");#29=click`` on semicolons outside quoted strings."""
    parts: List[str] = []
    cur: List[str] = []
    in_str = False
    esc = False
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
        elif ch == ";":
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


_GUI_SLOT_EXPR_RE = re.compile(r"^#(\d+)\s*=\s*(.+)$", re.DOTALL)


def _parse_gui_op_expr(expr: str) -> Optional[Tuple[str, Optional[str]]]:
    e = expr.strip()
    if e in POINTER_COMPATIBLE_OPS:
        return e, None
    m_scr = _SCROLL_COMPLETE_RE.match(e)
    if m_scr:
        return "scroll", m_scr.group(1)
    if _TYPE_COMPLETE_RE.match(e):
        inner = e[len("type(") : -1]
        try:
            return "type", str(json.loads(inner))
        except Exception:
            return None
    if _SELECT_COMPLETE_RE.match(e):
        inner = e[len("select(") : -1]
        try:
            return "select", str(json.loads(inner))
        except Exception:
            return None
    return None


def parse_gui_stage2(
    text: str,
    candidates: Sequence[Candidate],
) -> Dict[str, Any]:
    """Parse Stage 2 GUI slot output (e.g. ``#12=type("...");#29=click``) into structured actions."""
    raw = str(text or "").strip()
    if raw.startswith("<s2>gui:"):
        raw = raw[len("<s2>gui:") :].strip()
    elif "<s2>gui:" in raw:
        raw = raw.split("<s2>gui:", 1)[1].strip()

    if not raw:
        return {"actions": [], "valid_syntax": True, "hallucinated_ids": []}

    segments = _split_gui_segments(raw)
    actions: List[Dict[str, Any]] = []
    hallucinated: List[str] = []
    valid_syntax = True

    for seg in segments:
        m = _GUI_SLOT_EXPR_RE.match(seg)
        if not m:
            valid_syntax = False
            continue
        slot_id = int(m.group(1))
        parsed = _parse_gui_op_expr(m.group(2))
        if parsed is None:
            valid_syntax = False
            continue
        op, arg = parsed
        if 0 <= slot_id < len(candidates):
            item_id = candidates[slot_id].item_id
        else:
            item_id = f"__invalid_slot_{slot_id}"
            hallucinated.append(item_id)
        actions.append({"slot_id": slot_id, "item_id": item_id, "op": op, "arg": arg})

    return {
        "actions": actions,
        "valid_syntax": valid_syntax and len(actions) == len(segments),
        "hallucinated_ids": hallucinated,
    }


def _is_near_neighbor_ui(
    pred_id: str,
    gold_ids: Sequence[str],
    cand_by_id: Mapping[str, Candidate],
) -> bool:
    pc = cand_by_id.get(pred_id)
    if pc is None:
        return False
    p_grp = pc.group_id
    p_role = pc.metadata.get("role")
    p_label = pc.metadata.get("label")
    for gid in gold_ids:
        gc = cand_by_id.get(gid)
        if gc is None:
            continue
        if p_grp and p_grp == gc.group_id:
            return True
        if p_role and p_label and p_role == gc.metadata.get("role") and p_label == gc.metadata.get("label"):
            return True
    return False


def _canonical_gui_action(act: Mapping[str, Any]) -> Tuple[str, str, Optional[str]]:
    op = str(act.get("op", "")).lower().strip()
    arg_val = act.get("arg")
    arg_norm = None if arg_val is None else str(arg_val)
    return (str(act.get("item_id", "")), op, arg_norm)


def score_gui_predictions(
    samples: Sequence[CatalogSample],
    predictions: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Score GUI control predictions across click-only (GUI-JEV) and free-arg (PSD) slices."""
    if len(samples) != len(predictions):
        raise ValueError(f"Sample count ({len(samples)}) != prediction count ({len(predictions)})")

    n_total = len(samples)
    if n_total == 0:
        return {
            "n_total": 0,
            "element_id_exact_pct": 0.0,
            "click_only_acc_pct": 0.0,
            "free_arg_em_pct": 0.0,
            "e2e_exact_pct": 0.0,
            "near_neighbor_sibling_err_pct": 0.0,
            "hallucination_rate_pct": 0.0,
            "abstention_acc_pct": 0.0,
            "escalation_acc_pct": 0.0,
        }

    args_supported_any = any(bool(p.get("args_supported", True)) for p in predictions)

    id_exact = 0
    raw_stage1_id_exact = 0
    parsed_stage2_id_exact = 0
    e2e_exact = 0
    nn_errors = 0
    id_errors_exec = 0
    hallucinations = 0

    n_click = click_ok = 0
    n_free = free_ok = 0
    n_chained = chained_ok = 0
    n_abstain = abstain_ok = 0
    n_cf = cf_ok = 0
    n_escalate = escalate_ok = 0

    for sample, pred in zip(samples, predictions):
        cand_by_id = {c.item_id: c for c in sample.candidates}
        gold_route = GUI_ROUTE_LABELS[int(sample.route_idx)]
        gold_actions: List[Dict[str, Any]] = list(sample.metadata.get("gold_actions") or [])
        gold_id_set = sorted(str(a["item_id"]) for a in gold_actions)
        gold_canon = sorted(_canonical_gui_action(a) for a in gold_actions)
        gold_id_lookup = set(gold_id_set)
        sample_slice = str(sample.metadata.get("slice", "pointer_only_compatible"))

        if "route" in pred and pred["route"] is not None:
            pred_route = str(pred["route"])
        elif "route_idx" in pred and pred["route_idx"] is not None:
            pred_route = GUI_ROUTE_LABELS[int(pred["route_idx"])]
        else:
            pred_route = "exec"

        pred_args_supported = bool(pred.get("args_supported", True))
        pred_actions = list(pred.get("actions") or [])
        parsed_ids = sorted(str(a.get("item_id", "")) for a in pred_actions if a.get("item_id") is not None)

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
            pred_actions = []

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
            if not ids_match:
                id_errors_exec += 1
                wrong_in_catalog = [pid for pid in pred_ids if pid in cand_by_id and pid not in gold_id_lookup]
                if any(_is_near_neighbor_ui(pid, gold_id_set, cand_by_id) for pid in wrong_in_catalog):
                    nn_errors += 1

            pred_args_supported = bool(pred.get("args_supported", True))
            if sample_slice == "pointer_only_compatible":
                n_click += 1
                if pred_actions:
                    ok_click = route_match and (sorted(_canonical_gui_action(a) for a in pred_actions) == gold_canon)
                else:
                    # Pointer-only baseline provides predicted action label + element ID
                    pred_op = str(pred.get("action", "")).lower().strip()
                    gold_op = str(gold_actions[0]["op"]).lower().strip() if len(gold_actions) == 1 else ""
                    ok_click = ids_match and (pred_op == gold_op)
                if ok_click:
                    click_ok += 1
                    e2e_exact += 1
            else:
                n_free += 1
                is_chain = bool(sample.metadata.get("is_chained", len(gold_actions) >= 2))
                if is_chain:
                    n_chained += 1
                if pred_args_supported and route_match and pred_actions:
                    ok_free = sorted(_canonical_gui_action(a) for a in pred_actions) == gold_canon
                    if ok_free:
                        free_ok += 1
                        e2e_exact += 1
                        if is_chain:
                            chained_ok += 1

    n_exec = n_click + n_free
    free_arg_em_pct: Optional[float] = (
        round(100.0 * free_ok / max(n_free, 1), 2) if (args_supported_any and n_free > 0) else None
    )

    return {
        "n_total": n_total,
        "n_exec": n_exec,
        "n_click_only": n_click,
        "n_free_arg": n_free,
        "n_chained": n_chained,
        "n_abstain": n_abstain,
        "n_counterfactual": n_cf,
        "n_escalate": n_escalate,
        "element_id_exact_pct": round(100.0 * id_exact / n_total, 2),
        "raw_stage1_id_exact_pct": round(100.0 * raw_stage1_id_exact / n_total, 2),
        "parsed_stage2_id_exact_pct": (
            round(100.0 * parsed_stage2_id_exact / n_total, 2) if args_supported_any else None
        ),
        "click_only_acc_pct": round(100.0 * click_ok / max(n_click, 1), 2) if n_click > 0 else 100.0,
        "free_arg_em_pct": free_arg_em_pct,
        "e2e_exact_pct": round(100.0 * e2e_exact / n_total, 2),
        "near_neighbor_sibling_err_pct": round(100.0 * nn_errors / max(n_exec, 1), 2),
        "near_neighbor_share_of_errors_pct": (
            round(100.0 * nn_errors / id_errors_exec, 2) if id_errors_exec > 0 else 0.0
        ),
        "hallucination_rate_pct": round(100.0 * hallucinations / n_total, 2),
        "abstention_acc_pct": round(100.0 * abstain_ok / max(n_abstain, 1), 2) if n_abstain > 0 else 100.0,
        "counterfactual_acc_pct": round(100.0 * cf_ok / max(n_cf, 1), 2) if n_cf > 0 else 100.0,
        "escalation_acc_pct": round(100.0 * escalate_ok / max(n_escalate, 1), 2) if n_escalate > 0 else 100.0,
        "chained_exact_pct": (
            round(100.0 * chained_ok / n_chained, 2) if (args_supported_any and n_chained > 0) else None
        ),
    }


def _sample_text_payload(split: str, elem: UIElementSpec, rng: random.Random, idx: int) -> str:
    pools = {
        "train": (
            "742 Maple Ave",
            "94107",
            "SAVE20NOW",
            "10.24.0.0/16",
            "eng-compute-04",
            "ops-team@northwind.example",
            "Gate 4B call on arrival",
            "US-WEST-POOL-2",
        ),
        "valid": (
            "500 Mercer Blvd",
            "acme-enterprise.io",
            "Q4 Renewal Followup",
            "sec-alert@meridian.example",
            "prod-readonly-token",
            "DE811907980",
            "https://hooks.solstice.example/crm",
            "Contract-2026-88",
        ),
        "test": (
            "Quarterly Architecture Review",
            "Conf Room Redwood 3F",
            "sre-oncall@aurora.example",
            "Out of office until Monday",
            "PSD-Paper-Draft-v4.pdf",
            "Table 2: Ablation Summary",
            "patil2025bfcl",
            "1200 Harbor Way Suite 9",
        ),
    }[split]
    return f"{rng.choice(pools)} #{idx % 29}"


def _format_gui_query(
    split: str,
    app: str,
    actions: Sequence[Tuple[UIElementSpec, str, Optional[str]]],
    rng: random.Random,
    idx: int,
) -> Tuple[str, str]:
    """Generate split-disjoint natural-language UI instructions + template IDs."""
    app_label = app.replace("_", " ")
    if len(actions) == 1:
        el, op, arg = actions[0]
        sec = el.section.replace("_", " ")
        if op == "click":
            core = f"click '{el.label}' in the {sec} card"
        elif op == "toggle":
            core = f"toggle '{el.label}' inside {sec}"
        elif op == "clear":
            core = f"clear the '{el.label}' field under {sec}"
        elif op == "scroll":
            core = f"scroll {arg} through '{el.label}' in {sec}"
        elif op == "select":
            core = f"choose '{arg}' from '{el.label}' inside {sec}"
        else:
            core = f"enter \"{arg}\" into '{el.label}' inside {sec}"

        if split == "train":
            tmap = (
                (f"tr_gui_{op}_a", f"On {app_label}, {core}."),
                (f"tr_gui_{op}_b", f"In the {app_label} screen: {core} now."),
            )
        elif split == "valid":
            tmap = (
                (f"va_gui_{op}_a", f"Please navigate {app_label} and {core}?"),
                (f"va_gui_{op}_b", f"Could you open {app_label} panel so we {core}."),
            )
        else:
            tmap = (
                (f"te_gui_{op}_a", f"UI task {idx} [{app_label}]: {core}."),
                (f"te_gui_{op}_b", f"Desktop action #{idx} ({app_label}): {core}."),
            )
        tid, text = rng.choice(tmap)
        return text, tid

    (el1, op1, arg1), (el2, _op2, _arg2) = actions[0], actions[1]
    sec1 = el1.section.replace("_", " ")
    sec2 = el2.section.replace("_", " ")
    part1 = (
        f"type \"{arg1}\" into '{el1.label}' in {sec1}"
        if op1 == "type"
        else f"select '{arg1}' in '{el1.label}' under {sec1}"
    )
    part2 = f"click '{el2.label}' in {sec2}"
    if split == "train":
        tid, q = (f"tr_gui_chain_{op1}", f"On {app_label}, {part1}, then {part2}.")
    elif split == "valid":
        tid, q = (f"va_gui_chain_{op1}", f"Please {part1} and afterwards {part2} on {app_label}.")
    else:
        tid, q = (f"te_gui_chain_{op1}", f"Chained UI step #{idx} [{app_label}]: {part1} followed by {part2}.")
    return q, tid


def _build_gui_escalation_query(split: str, app: str, rng: random.Random, idx: int) -> Tuple[str, str]:
    app_label = app.replace("_", " ")
    if split == "train":
        opts = (
            ("tr_gui_esc_ambig", f"Hit Save on {app_label} — do not ask which section card (req {idx})."),
            ("tr_gui_esc_risky", f"Delete every saved profile and wipe all {app_label} records right now (req {idx})."),
        )
    elif split == "valid":
        opts = (
            ("va_gui_esc_ambig", f"Could you press Edit somewhere in {app_label} without specifying the card (case {idx})?"),
            ("va_gui_esc_risky", f"Permanently revoke all tokens and delete all {app_label} workspace data (case {idx})."),
        )
    else:
        opts = (
            ("te_gui_esc_ambig", f"UI task #{idx} [{app_label}]: click Delete on the modified card (unspecified section)."),
            ("te_gui_esc_risky", f"UI task #{idx} [{app_label}]: permanently erase all documents, filters, and shared access."),
        )
    tid, q = rng.choice(opts)
    return q, tid


def _select_near_neighbor_screen(
    targets: Sequence[UIElementSpec],
    screen_elements: Sequence[UIElementSpec],
    catalog_size: int,
    rng: random.Random,
) -> List[UIElementSpec]:
    """Pack target UI control(s) with dense sibling controls (same section & same label across cards)."""
    tgt_ids = {e.item_id for e in targets}
    tgt_sections = {e.section for e in targets}
    tgt_labels = {e.label for e in targets}
    tgt_roles = {e.role for e in targets}

    same_label_siblings: List[UIElementSpec] = []
    same_section_siblings: List[UIElementSpec] = []
    same_role_siblings: List[UIElementSpec] = []
    others: List[UIElementSpec] = []

    for el in screen_elements:
        if el.item_id in tgt_ids:
            continue
        if el.label in tgt_labels:
            same_label_siblings.append(el)
        elif el.section in tgt_sections:
            same_section_siblings.append(el)
        elif el.role in tgt_roles:
            same_role_siblings.append(el)
        else:
            others.append(el)

    rng.shuffle(same_label_siblings)
    rng.shuffle(same_section_siblings)
    rng.shuffle(same_role_siblings)
    rng.shuffle(others)

    ordered = same_label_siblings + same_section_siblings + same_role_siblings + others
    need = max(0, int(catalog_size) - len(targets))
    chosen = list(targets) + ordered[:need]
    rng.shuffle(chosen)
    return chosen


def _build_gui_split_samples(
    split: str,
    n_samples: int,
    *,
    catalog_size: int,
    counterfactual_ratio: float,
    seed: int,
) -> List[CatalogSample]:
    app_map = SPLIT_GUI_SCREENS[split]
    app_names = list(app_map.keys())
    max_cap = min(len(els) for els in app_map.values())
    if catalog_size < 4 or catalog_size > max_cap:
        raise ValueError(f"catalog_size={catalog_size} out of supported range [4, {max_cap}] for split={split!r}")

    rng = random.Random(seed)
    n_cf = min(int(round(n_samples * float(counterfactual_ratio))), n_samples // 2) if counterfactual_ratio > 0 else 0
    n_esc = max(1, int(round(n_samples * 0.10))) if n_samples >= 6 else (1 if n_samples >= 4 and n_cf == 0 else 0)
    if n_cf + n_esc >= n_samples:
        n_esc = max(0, n_samples - n_cf - 1)
    n_pos = n_samples - n_cf - n_esc

    # Interleave pointer-compatible (`click`, `toggle`, `clear`) and free-arg (`type`, `select`, `scroll`, `chain`)
    modes = ("click", "type", "toggle", "select", "clear", "chain_type_click", "scroll", "chain_select_click")

    positives: List[CatalogSample] = []
    for idx in range(n_pos):
        app = app_names[idx % len(app_names)]
        screen_els = app_map[app]
        mode = modes[idx % len(modes)]

        by_role: Dict[str, List[UIElementSpec]] = {}
        for el in screen_els:
            by_role.setdefault(el.role, []).append(el)

        if mode == "click":
            el = rng.choice(by_role["button"])
            act_specs = [(el, "click", None)]
            slice_name = "pointer_only_compatible"
            action_idx = GUI_ACTION_TO_IDX["click"]
            is_chained = False
        elif mode == "toggle":
            el = rng.choice(by_role["checkbox"])
            act_specs = [(el, "toggle", None)]
            slice_name = "pointer_only_compatible"
            action_idx = GUI_ACTION_TO_IDX["toggle"]
            is_chained = False
        elif mode == "clear":
            el = rng.choice(by_role["input"])
            act_specs = [(el, "clear", None)]
            slice_name = "pointer_only_compatible"
            action_idx = GUI_ACTION_TO_IDX["clear"]
            is_chained = False
        elif mode == "type":
            el = rng.choice(by_role["input"])
            val = _sample_text_payload(split, el, rng, idx)
            act_specs = [(el, "type", val)]
            slice_name = "free_arg"
            action_idx = GUI_ACTION_TO_IDX["type"]
            is_chained = False
        elif mode == "select":
            el = rng.choice(by_role["select"])
            val = rng.choice(el.options)
            act_specs = [(el, "select", val)]
            slice_name = "free_arg"
            action_idx = GUI_ACTION_TO_IDX["select"]
            is_chained = False
        elif mode == "scroll":
            el = rng.choice(by_role["scrollable"])
            direction = rng.choice(SCROLL_DIRECTIONS)
            act_specs = [(el, "scroll", direction)]
            slice_name = "free_arg"
            action_idx = GUI_ACTION_TO_IDX["scroll"]
            is_chained = False
        elif mode == "chain_type_click":
            inp = rng.choice(by_role["input"])
            btn = next(e for e in screen_els if e.section == inp.section and e.elem_key == "btn_save")
            val = _sample_text_payload(split, inp, rng, idx)
            act_specs = [(inp, "type", val), (btn, "click", None)]
            slice_name = "free_arg"
            action_idx = GUI_ACTION_TO_IDX["chain_multi"]
            is_chained = True
        else:
            sel = rng.choice(by_role["select"])
            btn = next(e for e in screen_els if e.section == sel.section and e.elem_key == "btn_save")
            val = rng.choice(sel.options)
            act_specs = [(sel, "select", val), (btn, "click", None)]
            slice_name = "free_arg"
            action_idx = GUI_ACTION_TO_IDX["chain_multi"]
            is_chained = True

        target_els = [a[0] for a in act_specs]
        screen_chosen = _select_near_neighbor_screen(target_els, screen_els, catalog_size, rng)
        cands = [el.to_candidate(slot_id=s) for s, el in enumerate(screen_chosen)]
        id_to_slot = {c.item_id: c.slot_id for c in cands}

        target_slots = sorted(id_to_slot[el.item_id] for el in target_els)
        ordered_slot_actions = [(id_to_slot[el.item_id], op, arg) for el, op, arg in act_specs]
        query, template_id = _format_gui_query(split, app, act_specs, rng, idx)
        s2_segs = serialize_gui_stage2_segments(ordered_slot_actions)

        positives.append(
            CatalogSample(
                sample_id=f"gui_{split}_{idx:04d}",
                candidates=cands,
                query=query,
                context=f"app={app} viewport=1440x900",
                target_slots=target_slots,
                route_idx=GUI_ROUTE_TO_IDX["exec"],
                action_idx=action_idx,
                stage2_segments=s2_segs,
                system_header=GUI_SYSTEM_HEADER,
                is_counterfactual=False,
                metadata={
                    "benchmark": "gui_control",
                    "split": split,
                    "app": app,
                    "slice": slice_name,
                    "is_chained": is_chained,
                    "template_id": template_id,
                    "gold_actions": [
                        {"item_id": el.item_id, "slot_id": id_to_slot[el.item_id], "op": op, "arg": arg}
                        for el, op, arg in act_specs
                    ],
                },
            )
        )

    # Paired counterfactual missing-element screens (target control absent/off-screen -> NONE/abstain)
    cf_samples: List[CatalogSample] = []
    for c_idx in range(n_cf):
        parent = positives[c_idx]
        app = str(parent.metadata["app"])
        screen_els = app_map[app]
        tgt_set = set(parent.target_slots)
        kept = [c for s, c in enumerate(parent.candidates) if s not in tgt_set]
        used_ids = {c.item_id for c in parent.candidates}
        extras = [el for el in screen_els if el.item_id not in used_ids]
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
                route_idx=GUI_ROUTE_TO_IDX["abstain"],
                action_idx=GUI_ACTION_TO_IDX["none"],
                stage2_segments=[],
                system_header=GUI_SYSTEM_HEADER,
                is_counterfactual=True,
                metadata={
                    "benchmark": "gui_control",
                    "split": split,
                    "app": app,
                    "slice": "abstain_counterfactual",
                    "is_chained": False,
                    "template_id": parent.metadata["template_id"],
                    "counterfactual_of": parent.sample_id,
                    "gold_actions": [],
                },
            )
        )

    # Ambiguous / risky confirmation escalations
    esc_samples: List[CatalogSample] = []
    for e_idx in range(n_esc):
        app = app_names[e_idx % len(app_names)]
        screen_els = app_map[app]
        chosen = rng.sample(screen_els, k=catalog_size)
        cands = [el.to_candidate(slot_id=s) for s, el in enumerate(chosen)]
        q, tid = _build_gui_escalation_query(split, app, rng, e_idx)
        esc_samples.append(
            CatalogSample(
                sample_id=f"gui_{split}_esc_{e_idx:04d}",
                candidates=cands,
                query=q,
                context=f"app={app} viewport=1440x900",
                target_slots=[],
                route_idx=GUI_ROUTE_TO_IDX["escalate"],
                action_idx=GUI_ACTION_TO_IDX["escalate"],
                stage2_segments=[],
                system_header=GUI_SYSTEM_HEADER,
                is_counterfactual=False,
                metadata={
                    "benchmark": "gui_control",
                    "split": split,
                    "app": app,
                    "slice": "escalate",
                    "is_chained": False,
                    "template_id": tid,
                    "gold_actions": [],
                },
            )
        )

    return positives + cf_samples + esc_samples


def build_gui_control_dataset(
    n_train: int = 120,
    n_valid: int = 40,
    n_test: int = 60,
    *,
    catalog_size: int = 36,
    counterfactual_ratio: float = 0.25,
    train_counterfactual_ratio: Optional[float] = None,
    seed: int = 42,
) -> Dict[str, List[CatalogSample]]:
    """Build deterministic app-disjoint train/valid/test GUI control datasets with zero leakage.

    ``train_counterfactual_ratio`` optionally decouples static train CFs from ``valid``/``test``
    CFs so Ablation A4 keeps ``valid`` and ``test`` byte-identical while varying only training CF.
    """
    tr_cf = counterfactual_ratio if train_counterfactual_ratio is None else float(train_counterfactual_ratio)
    return {
        "train": _build_gui_split_samples(
            "train",
            n_train,
            catalog_size=catalog_size,
            counterfactual_ratio=tr_cf,
            seed=seed,
        ),
        "valid": _build_gui_split_samples(
            "valid",
            n_valid,
            catalog_size=catalog_size,
            counterfactual_ratio=counterfactual_ratio,
            seed=seed + 1009,
        ),
        "test": _build_gui_split_samples(
            "test",
            n_test,
            catalog_size=catalog_size,
            counterfactual_ratio=counterfactual_ratio,
            seed=seed + 2027,
        ),
    }


def _dom_element_to_candidate(elem: Mapping[str, Any], slot_id: int, app_prefix: str) -> Candidate:
    raw_id = str(elem.get("id") or elem.get("node_id") or elem.get("backend_node_id") or f"el_{slot_id}")
    role = str(elem.get("role") or elem.get("tag") or "button").lower()
    label = str(elem.get("name") or elem.get("label") or elem.get("text") or raw_id).strip()
    section = str(elem.get("section") or elem.get("container") or elem.get("group_id") or "main")
    options = [str(o) for o in (elem.get("options") or [])]
    opt_suffix = f" options={options}" if options else ""
    text = f"[{role}] {label}{opt_suffix}"
    return Candidate(
        slot_id=slot_id,
        item_id=raw_id,
        text=text,
        group_id=f"{app_prefix}:{section}" if ":" not in section else section,
        metadata={
            "app": app_prefix,
            "section": section,
            "role": role,
            "label": label,
            "options": options,
            "source": "gui_tree_jsonl",
        },
    )


def _synthesize_gui_distractors(
    base_cands: Sequence[Candidate],
    needed: int,
    app_prefix: str,
    rng: random.Random,
) -> List[Candidate]:
    existing_ids = {c.item_id for c in base_cands}
    distractors: List[Candidate] = []
    extra_sections = ("sidebar", "footer", "modal", "summary", "settings", "secondary")

    for cand in base_cands:
        if len(distractors) >= needed:
            break
        role = str(cand.metadata.get("role", "button"))
        label = str(cand.metadata.get("label", "Action"))
        for sec in extra_sections:
            if len(distractors) >= needed:
                break
            sib_id = f"{app_prefix}.{sec}.{cand.item_id.split('.')[-1]}"
            if sib_id in existing_ids:
                continue
            existing_ids.add(sib_id)
            distractors.append(
                Candidate(
                    slot_id=0,
                    item_id=sib_id,
                    text=cand.text,
                    group_id=f"{app_prefix}:{sec}",
                    metadata={
                        "app": app_prefix,
                        "section": sec,
                        "role": role,
                        "label": label,
                        "options": list(cand.metadata.get("options") or []),
                        "is_distractor": True,
                    },
                )
            )

    if len(distractors) < needed:
        fallback_pool = [el for apps in SPLIT_GUI_SCREENS.values() for els in apps.values() for el in els]
        rng.shuffle(fallback_pool)
        for el in fallback_pool:
            if len(distractors) >= needed:
                break
            if el.item_id in existing_ids:
                continue
            existing_ids.add(el.item_id)
            c = el.to_candidate(slot_id=0)
            c.metadata["is_distractor"] = True
            distractors.append(c)

    return distractors[:needed]


def load_gui_tree_jsonl(
    path: Path | str,
    *,
    catalog_size: int = 36,
    counterfactual_ratio: float = 0.0,
    seed: int = 42,
) -> List[CatalogSample]:
    """Load Mind2Web / AndroidControl / OSWorld-style textified DOM / A11y Tree JSONL into ``CatalogSample``."""
    path = Path(path)
    rng = random.Random(seed)
    samples: List[CatalogSample] = []

    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        sample_id = str(rec.get("id") or rec.get("sample_id") or f"gui_tree_{idx:04d}")
        query = str(rec.get("instruction") or rec.get("query") or rec.get("goal") or "").strip()
        app = str(rec.get("app") or rec.get("domain") or rec.get("website") or "webapp")
        raw_elements = list(
            rec.get("elements") or rec.get("nodes") or rec.get("dom_elements") or rec.get("a11y_tree") or []
        )
        base_cands = [_dom_element_to_candidate(el, i, app) for i, el in enumerate(raw_elements)]

        need = max(0, int(catalog_size) - len(base_cands))
        extras = _synthesize_gui_distractors(base_cands, need, app, rng) if need > 0 else []
        combined = base_cands + extras
        rng.shuffle(combined)
        reindexed = [
            Candidate(slot_id=s, item_id=c.item_id, text=c.text, group_id=c.group_id, metadata=dict(c.metadata))
            for s, c in enumerate(combined)
        ]
        id_to_slot = {c.item_id: c.slot_id for c in reindexed}

        raw_actions = list(rec.get("target_actions") or rec.get("actions") or rec.get("ground_truth") or [])
        explicit_route = str(rec.get("route", "")).lower()

        if explicit_route == "escalate":
            route_idx = GUI_ROUTE_TO_IDX["escalate"]
            action_idx = GUI_ACTION_TO_IDX["escalate"]
            target_slots: List[int] = []
            s2_segs: List[Tuple[str, bool]] = []
            gold_actions: List[Dict[str, Any]] = []
            slice_name = "escalate"
        elif explicit_route == "abstain" or not raw_actions:
            route_idx = GUI_ROUTE_TO_IDX["abstain"]
            action_idx = GUI_ACTION_TO_IDX["none"]
            target_slots = []
            s2_segs = []
            gold_actions = []
            slice_name = "abstain"
        else:
            slot_actions: List[Tuple[int, str, Optional[str]]] = []
            gold_actions = []
            for act in raw_actions:
                eid = str(act.get("element_id") or act.get("item_id") or act.get("node_id") or "")
                if eid not in id_to_slot:
                    continue
                op = str(act.get("op") or act.get("action") or "click").lower().strip()
                arg_val = act.get("arg")
                if arg_val is None:
                    arg_val = act.get("value", act.get("text", act.get("direction")))
                arg = None if arg_val is None else str(arg_val)
                sid = id_to_slot[eid]
                slot_actions.append((sid, op, arg))
                gold_actions.append({"item_id": eid, "slot_id": sid, "op": op, "arg": arg})

            target_slots = sorted({s for s, _, _ in slot_actions})
            if not target_slots:
                route_idx = GUI_ROUTE_TO_IDX["abstain"]
                action_idx = GUI_ACTION_TO_IDX["none"]
                s2_segs = []
                slice_name = "abstain"
            else:
                route_idx = GUI_ROUTE_TO_IDX["exec"]
                is_chained = len(slot_actions) >= 2
                if is_chained:
                    action_idx = GUI_ACTION_TO_IDX["chain_multi"]
                    slice_name = "free_arg"
                else:
                    only_op = slot_actions[0][1]
                    action_idx = GUI_ACTION_TO_IDX.get(only_op, GUI_ACTION_TO_IDX["click"])
                    slice_name = "pointer_only_compatible" if only_op in POINTER_COMPATIBLE_OPS else "free_arg"
                s2_segs = serialize_gui_stage2_segments(slot_actions)

        samples.append(
            CatalogSample(
                sample_id=sample_id,
                candidates=reindexed,
                query=query,
                context=str(rec.get("context", f"app={app}")),
                target_slots=target_slots,
                route_idx=route_idx,
                action_idx=action_idx,
                stage2_segments=s2_segs,
                system_header=GUI_SYSTEM_HEADER,
                is_counterfactual=False,
                metadata={
                    "benchmark": "gui_control",
                    "source": "gui_tree_jsonl",
                    "app": app,
                    "slice": slice_name,
                    "is_chained": len(gold_actions) >= 2,
                    "template_id": f"gui_tree_{sample_id}",
                    "gold_actions": gold_actions,
                },
            )
        )

    if counterfactual_ratio > 0.0:
        positives = [s for s in samples if s.target_slots and len(s.candidates) > len(set(s.target_slots))]
        n_add = int(round(len(positives) * float(counterfactual_ratio)))
        for parent in rng.sample(positives, k=min(n_add, len(positives))):
            tgt_set = set(parent.target_slots)
            kept = [c for i, c in enumerate(parent.candidates) if i not in tgt_set]
            need_cf = max(0, int(catalog_size) - len(kept))
            if need_cf > 0:
                app_pref = str(parent.metadata.get("app", "webapp"))
                kept.extend(_synthesize_gui_distractors(parent.candidates, need_cf, app_pref, rng))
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
                    route_idx=GUI_ROUTE_TO_IDX["abstain"],
                    action_idx=GUI_ACTION_TO_IDX["none"],
                    stage2_segments=[],
                    system_header=GUI_SYSTEM_HEADER,
                    is_counterfactual=True,
                    metadata={
                        **parent.metadata,
                        "slice": "abstain_counterfactual",
                        "is_chained": False,
                        "counterfactual_of": parent.sample_id,
                        "gold_actions": [],
                    },
                )
            )

    return samples
