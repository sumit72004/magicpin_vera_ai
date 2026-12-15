"""Stateful multi-turn conversation handler for Vera.

Handles inbound merchant and customer replies with:
- Auto-reply detection (per-conversation and per-merchant across turns)
- Immediate intent-to-action transitions (no re-qualifying after commitment)
- Explicit opt-out ("stop") and hostility graceful exits
- Off-topic curveball redirection back to the active business thread
- Language preference adaptation (English, Hindi, Hinglish, regional)
- Strict anti-repetition across turns
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional


AUTO_REPLY_PATTERNS = (
    "thank you for contacting",
    "thanks for contacting",
    "thank you for reaching out",
    "thanks for reaching out",
    "our team will respond",
    "team will get back to you",
    "we will get back to you",
    "we'll get back to you",
    "we have received your message",
    "automated assistant",
    "automated reply",
    "auto-reply",
    "autoreply",
    "out of office",
    "currently unavailable",
    "away right now",
    "not available right now",
    "leave a message",
    "will reply shortly",
    "will respond shortly",
    "hamari team tak pahuncha",
    "aapki jaankari ke liye",
    "dhanyavaad! hamari team",
)

STOP_EXACT = {
    "stop",
    "unsubscribe",
    "opt out",
    "opt-out",
    "quit",
    "cancel",
    "no",
    "nope",
    "nahi",
    "band karo",
    "mat bhejo",
}

STOP_PHRASES = (
    "stop messaging",
    "stop sending",
    "don't message",
    "do not message",
    "dont message",
    "remove me",
    "opt out",
    "opt-out",
    "unsubscribe",
    "not interested",
    "no longer interested",
    "band karo",
    "mat bhejo",
    "message mat",
    "nahi chahiye",
    "leave me alone",
)

HOSTILE_PHRASES = (
    "useless",
    "spam",
    "bothering me",
    "annoying",
    "bakwas",
    "faltu",
    "waste of time",
    "scam",
    "fraud",
    "shut up",
    "irritating",
    "rubbish",
    "nonsense",
    "sick of",
)

COMMITMENT_PATTERNS = (
    r"\bok\b.*\blet'?s\s+do\s+it\b",
    r"\blet'?s\s+do\s+it\b",
    r"\blets\s+do\s+it\b",
    r"\bgo\s+ahead\b",
    r"\bproceed\b",
    r"\bconfirm\b",
    r"\bi\s+want\s+to\s+join\b",
    r"\bjudrna\s+hai\b",
    r"\bjudna\s+hai\b",
    r"\bwhat'?s\s+next\b",
    r"\bwhats\s+next\b",
    r"\bsend\s+(it|me|the|abstract|list|draft|post|details)\b",
    r"\bplease\s+(send|draft|update|share|do|proceed|schedule|book)\b",
    r"\byes\b",
    r"\byep\b",
    r"\byeah\b",
    r"\bsure\b",
    r"\bdefinitely\b",
    r"\bsounds\s+good\b",
    r"\bdo\s+it\b",
    r"\bkar\s+do\b",
    r"\bbhejo\b",
    r"\bhaan\b",
    r"\bha\s+ji\b",
    r"\btheek\s+hai\b",
)

OFF_TOPIC_KEYWORDS = (
    "gst",
    "income tax",
    "itr",
    "tax filing",
    "file my tax",
    "ca ",
    "chartered accountant",
    "loan",
    "cricket score",
    "weather",
    "stock market",
    "crypto",
    "passport",
    "aadhaar",
    "pan card",
    "flight",
    "train ticket",
    "recipe for",
    "homework",
    "write a poem",
    "joke",
)

HINGLISH_MARKERS = (
    "haan",
    "nahi",
    "kya",
    "karo",
    "kar do",
    "bhejo",
    "aap",
    "mujhe",
    "chahiye",
    "kitna",
    "kaise",
    "theek",
    "ji",
    "hai",
    "hain",
    "hum",
    "mera",
    "meri",
    "judrna",
    "judna",
)


@dataclass
class ConversationState:
    """Mutable state for a single merchant or customer conversation."""

    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    send_as: str = "vera"
    trigger_id: Optional[str] = None
    trigger_kind: Optional[str] = None
    category: Optional[dict[str, Any]] = None
    merchant: Optional[dict[str, Any]] = None
    trigger: Optional[dict[str, Any]] = None
    customer: Optional[dict[str, Any]] = None
    history: list[dict[str, Any]] = field(default_factory=list)
    sent_bodies: list[str] = field(default_factory=list)
    auto_reply_count: int = 0
    status: str = "active"  # active | waiting | ended | action_confirmed
    last_cta: Optional[str] = None
    suppression_key: Optional[str] = None
    turn_count: int = 0


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _detect_hinglish(message: str, merchant: Optional[dict], customer: Optional[dict]) -> bool:
    """Return True if the user message or profile strongly prefers Hindi/Hinglish."""
    if any("\u0900" <= ch <= "\u097f" for ch in message):
        return True
    tokens = set(re.findall(r"[a-z]+", message.lower()))
    if len(tokens & set(HINGLISH_MARKERS)) >= 2:
        return True
    if customer:
        pref = (customer.get("identity") or {}).get("language_pref", "").lower()
        if "hi" in pref:
            return True
    if merchant:
        langs = [l.lower() for l in (merchant.get("identity") or {}).get("languages", [])]
        if langs and langs[0] == "hi":
            return True
    return False


def _is_auto_reply(message: str, state: ConversationState, merchant_auto_count: int) -> bool:
    norm = _normalize_text(message)
    if any(pat in norm for pat in AUTO_REPLY_PATTERNS):
        return True
    # Identical inbound message repeated 2+ times in same conversation
    inbound_msgs = [_normalize_text(t["body"]) for t in state.history if t.get("from") in ("merchant", "customer")]
    if inbound_msgs.count(norm) >= 2:
        return True
    if merchant_auto_count >= 1 and len(norm) > 20 and norm in inbound_msgs:
        return True
    return False


def _is_stop_or_hostile(message: str) -> tuple[bool, bool]:
    """Return (is_stop, is_hostile)."""
    norm = _normalize_text(message)
    cleaned = re.sub(r"[^\w\s'-]", "", norm).strip()
    is_stop = cleaned in STOP_EXACT or any(p in norm for p in STOP_PHRASES)
    is_hostile = any(p in norm for p in HOSTILE_PHRASES)
    return is_stop, is_hostile


def _is_commitment(message: str, state: ConversationState) -> bool:
    norm = _normalize_text(message)
    if state.last_cta == "multi_choice_slot" and re.fullmatch(r"(?:option\s*)?[12]", norm):
        return True
    return any(re.search(pat, norm) for pat in COMMITMENT_PATTERNS)


def _is_off_topic(message: str) -> Optional[str]:
    norm = _normalize_text(message)
    for kw in OFF_TOPIC_KEYWORDS:
        if kw in norm:
            return kw.strip()
    return None


def _owner_salutation(merchant: Optional[dict], category: Optional[dict]) -> str:
    if not merchant:
        return "there"
    ident = merchant.get("identity") or {}
    first = (ident.get("owner_first_name") or "").strip()
    name = (ident.get("name") or "").strip()
    slug = (category or {}).get("slug") or merchant.get("category_slug", "")
    if first:
        if slug == "dentists" and not first.lower().startswith("dr"):
            return f"Dr. {first}"
        return first
    return name or "there"


def _find_digest_item(category: Optional[dict], trigger: Optional[dict]) -> Optional[dict]:
    if not category:
        return None
    digests = category.get("digest") or []
    payload = (trigger or {}).get("payload") or {}
    target_id = payload.get("top_item_id") or payload.get("digest_item_id") or payload.get("alert_id")
    if target_id:
        for item in digests:
            if item.get("id") == target_id:
                return item
    if isinstance(payload.get("top_item"), dict):
        return payload["top_item"]
    return digests[0] if digests else None


def _build_action_reply(
    state: ConversationState,
    message: str,
    hinglish: bool,
) -> tuple[str, str, str]:
    """Build an immediate action-mode response (no qualifying questions!)."""
    merchant = state.merchant or {}
    category = state.category or {}
    trigger = state.trigger or {}
    customer = state.customer
    kind = state.trigger_kind or trigger.get("kind", "")
    salutation = _owner_salutation(merchant, category)
    biz_name = (merchant.get("identity") or {}).get("name") or "your business"
    payload = trigger.get("payload") or {}

    # Customer-facing reply handling (e.g., slot selection "1", "2", "YES", "CONFIRM")
    if customer or state.send_as == "merchant_on_behalf":
        cust_name = (customer or {}).get("identity", {}).get("name", "there").split("(")[0].strip()
        slots = payload.get("available_slots") or payload.get("next_session_options") or []
        norm = _normalize_text(message)
        chosen_slot = None
        if slots:
            if "1" in norm and len(slots) >= 1:
                chosen_slot = slots[0].get("label") or slots[0].get("iso")
            elif "2" in norm and len(slots) >= 2:
                chosen_slot = slots[1].get("label") or slots[1].get("iso")
            else:
                chosen_slot = slots[0].get("label") or slots[0].get("iso")

        if kind == "chronic_refill_due":
            meds = payload.get("molecule_list") or []
            med_text = ", ".join(meds) if meds else "your refill pack"
            body = (
                f"Done, {cust_name} — {biz_name} has confirmed your refill ({med_text}) "
                f"and scheduled dispatch to your saved address. Reply if any dosage change is needed."
            )
        elif chosen_slot:
            body = (
                f"Confirmed, {cust_name}! Your slot at {biz_name} is reserved for {chosen_slot}. "
                f"We will send a reminder 2 hours before your visit."
            )
        else:
            body = (
                f"Confirmed, {cust_name}! We've locked this in at {biz_name} and will share "
                f"your exact timing confirmation shortly."
            )
        return body, "none", "Customer confirmed; executed immediate booking/dispatch confirmation without extra questions."

    # Merchant-facing immediate action execution
    digest_item = _find_digest_item(category, trigger)
    patient_lib = category.get("patient_content_library") or []
    offers = [o.get("title") for o in (merchant.get("offers") or []) if o.get("status") == "active" and o.get("title")]

    if kind in ("research_digest", "regulation_change") or "abstract" in message.lower():
        if digest_item:
            title = digest_item.get("title", "this week's clinical update")
            source = digest_item.get("source", "")
            summary = digest_item.get("summary") or digest_item.get("actionable") or ""
            sample_post = patient_lib[0].get("body", "")[:160] if patient_lib else ""
            if sample_post:
                draft_line = f'Draft WhatsApp for patients: "{sample_post}..."'
            else:
                draft_line = f"Action checklist ready: {digest_item.get('actionable', title)}."
            cite = f" ({source})" if source else ""
            body = (
                f"Done, {salutation} — sending the summary now{cite}: {summary} "
                f"{draft_line} Confirm and I will queue this for your clinic updates."
            )
        else:
            body = (
                f"Done, {salutation} — preparing the brief and a ready-to-share customer draft for {biz_name}. "
                f"Here is the next step: reply CONFIRM to publish your updated profile post."
            )
        return body, "binary_confirm_cancel", "Merchant committed; delivered summary + ready draft and switched to action mode."

    if kind == "supply_alert":
        mol = payload.get("molecule", "the affected batch")
        batches = ", ".join(payload.get("affected_batches", []))
        chronic = (merchant.get("customer_aggregate") or {}).get("chronic_rx_count")
        count_note = f" across your {chronic} chronic-Rx patients" if chronic else ""
        body = (
            f"Proceeding now, {salutation}. Batch alert draft ready for {mol}"
            f"{f' ({batches})' if batches else ''}{count_note}: "
            f'"Urgent check from {biz_name}: please verify your {mol} strip batch; bring affected strips for free replacement." '
            f"Reply CONFIRM to queue the patient outreach list."
        )
        return body, "binary_confirm_cancel", "Merchant confirmed supply alert action; delivered patient draft and next step."

    if kind == "active_planning_intent" or "join" in message.lower() or "jud" in message.lower():
        offer_note = offers[0] if offers else (
            (category.get("offer_catalog") or [{}])[0].get("title", "starter package")
        )
        if hinglish:
            body = (
                f"Done {salutation} — {biz_name} ke liye next step ready hai. "
                f"Main '{offer_note}' ko aapke Google profile aur customer WhatsApp draft mein setup kar rahi hoon. "
                f"CONFIRM likhein aur main aaj hi live draft bhej deti hoon."
            )
        else:
            body = (
                f"Done, {salutation} — here is your ready-to-launch plan for {biz_name} featuring {offer_note}. "
                f"I have prepared the profile update and customer WhatsApp draft. Reply CONFIRM to proceed immediately."
            )
        return body, "binary_confirm_cancel", "Detected explicit commitment; switched directly to action execution with zero qualifying questions."

    # General merchant commitment across any trigger
    offer_ref = f" with {offers[0]}" if offers else ""
    if hinglish:
        body = (
            f"Done {salutation} — {biz_name} ke liye draft ready hai{offer_ref}. "
            f"Next step: aapka profile post aur customer message queue kar rahi hoon. CONFIRM likhein to proceed."
        )
    else:
        body = (
            f"Done, {salutation} — sending your ready-to-publish draft for {biz_name}{offer_ref} now. "
            f"Reply CONFIRM to proceed with publishing this update."
        )
    return body, "binary_confirm_cancel", "Merchant committed; transitioned straight to concrete deliverable and confirmation."


def _build_off_topic_reply(state: ConversationState, topic: str, hinglish: bool) -> tuple[str, str, str]:
    salutation = _owner_salutation(state.merchant, state.category)
    biz_name = (state.merchant or {}).get("identity", {}).get("name") or "your business"
    topic_label = topic.upper() if topic in ("gst", "itr", "ca") else topic

    if hinglish:
        body = (
            f"{salutation}, {topic_label} ke liye aapke CA/specialist hi best help kar payenge — woh mere scope se bahar hai. "
            f"Wapas {biz_name} par aate hain: kya main aapka current update draft taiyaar kar doon?"
        )
    else:
        body = (
            f"I'll have to leave {topic_label} to a specialist — that's outside what I can handle for {biz_name}. "
            f"Coming back to your business profile update: want me to finalize the draft we started?"
        )
    return body, "binary_yes_no", f"Politely declined out-of-scope '{topic_label}' ask and redirected to active business thread."


def _build_followup_reply(state: ConversationState, message: str, hinglish: bool) -> tuple[str, str, str]:
    """Handle questions, clarifications, or mild hesitation without repeating prior messages."""
    salutation = _owner_salutation(state.merchant, state.category)
    merchant = state.merchant or {}
    category = state.category or {}
    trigger = state.trigger or {}
    biz_name = (merchant.get("identity") or {}).get("name") or "your business"
    perf = merchant.get("performance") or {}
    views = perf.get("views")
    calls = perf.get("calls")
    offers = [o.get("title") for o in (merchant.get("offers") or []) if o.get("status") == "active" and o.get("title")]
    digest_item = _find_digest_item(category, trigger)

    norm = _normalize_text(message)
    if "?" in message or any(w in norm for w in ("how", "what", "why", "which", "when", "cost", "price", "kitna", "kaise")):
        if digest_item and digest_item.get("actionable"):
            fact = f"{digest_item['title']} ({digest_item.get('source', 'category update')}) — {digest_item['actionable']}."
        elif offers and views is not None:
            fact = f"{biz_name} had {views:,} views and {calls or 0} calls in 30 days; pushing '{offers[0]}' keeps setup to 5 minutes."
        elif views is not None:
            fact = f"{biz_name} saw {views:,} views and {calls or 0} calls in the last 30 days."
        else:
            fact = f"Everything is tailored to {biz_name}'s local profile and customer mix."

        if hinglish:
            body = f"{salutation}, seedha answer: {fact} Batayein, kya main draft bhej doon?"
        else:
            body = f"Good question, {salutation}: {fact} Shall I send the ready draft for your review?"
        return body, "binary_yes_no", "Answered merchant question using grounded context numbers and offered low-friction next step."

    # Mild hesitation / neutral ack ("maybe later", "busy", "hmm")
    if any(w in norm for w in ("later", "busy", "tomorrow", "baad mein", "kal")):
        return (
            "",
            "none",
            "Merchant is busy / asked for later; backing off gracefully.",
        )

    if hinglish:
        body = f"Samajh gayi, {salutation}. {biz_name} ke liye main 2-minute draft ready rakh rahi hoon — jab chahein 'YES' reply karein."
    else:
        body = f"Understood, {salutation}. I have the 2-minute draft ready for {biz_name} whenever you'd like to review — just reply YES."
    return body, "binary_yes_no", "Acknowledged neutral reply concisely without pressure."


def _ensure_non_repeating(body: str, state: ConversationState, salutation: str) -> str:
    """Guarantee we never emit a body already sent in this conversation."""
    norm_new = _normalize_text(body)
    existing = {_normalize_text(b) for b in state.sent_bodies}
    if norm_new not in existing:
        return body
    alt = f"Quick follow-up, {salutation}: {body}"
    if _normalize_text(alt) not in existing:
        return alt
    return f"Update #{len(state.sent_bodies) + 1} for {salutation}: ready to proceed whenever you reply CONFIRM."


def respond(
    state: ConversationState,
    incoming_message: str,
    merchant_auto_count: int = 0,
    turn_number: Optional[int] = None,
) -> dict[str, Any]:
    """Produce the next conversation action for a merchant or customer reply.

    Returns a dict matching POST /v1/reply response schema:
    - {"action": "send", "body": ..., "cta": ..., "rationale": ...}
    - {"action": "wait", "wait_seconds": ..., "rationale": ...}
    - {"action": "end", "rationale": ...}
    """
    msg = (incoming_message or "").strip()
    state.turn_count = turn_number if turn_number is not None else (state.turn_count + 1)
    state.history.append({"from": "inbound", "body": msg, "turn": state.turn_count})

    # 1. Explicit stop or hostility -> end immediately
    is_stop, is_hostile = _is_stop_or_hostile(msg)
    if is_stop or is_hostile:
        state.status = "ended"
        reason = "Merchant expressed hostility/spam complaint" if is_hostile else "Merchant explicitly asked to stop"
        return {
            "action": "end",
            "rationale": f"{reason}; closing conversation gracefully and suppressing further outreach.",
        }

    # 2. Auto-reply detection (handles both single-conv repeats and multi-conv turn escalation)
    if _is_auto_reply(msg, state, merchant_auto_count):
        state.auto_reply_count += 1
        effective_auto = max(state.auto_reply_count, merchant_auto_count + 1)
        # First auto-reply on early turn -> wait; repeated auto-reply or turn >= 3 -> end
        if effective_auto == 1 and state.turn_count <= 2:
            state.status = "waiting"
            return {
                "action": "wait",
                "wait_seconds": 14400,
                "rationale": "Detected canned WhatsApp Business auto-reply; backing off 4 hours for human owner.",
            }
        state.status = "ended"
        return {
            "action": "end",
            "rationale": f"Repeated auto-reply detected (count={effective_auto}, turn={state.turn_count}); ending to avoid wasting turns.",
        }

    hinglish = _detect_hinglish(msg, state.merchant, state.customer)
    salutation = _owner_salutation(state.merchant, state.category)

    # 3. Off-topic curveball check (before generic commitment so "can you file my GST?" isn't misrouted)
    off_topic = _is_off_topic(msg)
    if off_topic:
        body, cta, rationale = _build_off_topic_reply(state, off_topic, hinglish)
        body = _ensure_non_repeating(body, state, salutation)
        state.sent_bodies.append(body)
        state.history.append({"from": "bot", "body": body, "turn": state.turn_count})
        state.last_cta = cta
        return {"action": "send", "body": body, "cta": cta, "rationale": rationale}

    # 4. Explicit commitment / action intent -> switch immediately to action mode
    if _is_commitment(msg, state):
        body, cta, rationale = _build_action_reply(state, msg, hinglish)
        body = _ensure_non_repeating(body, state, salutation)
        state.status = "action_confirmed"
        state.sent_bodies.append(body)
        state.history.append({"from": "bot", "body": body, "turn": state.turn_count})
        state.last_cta = cta
        return {"action": "send", "body": body, "cta": cta, "rationale": rationale}

    # 5. Question or neutral follow-up
    body, cta, rationale = _build_followup_reply(state, msg, hinglish)
    if not body:
        state.status = "waiting"
        return {"action": "wait", "wait_seconds": 86400, "rationale": rationale}

    body = _ensure_non_repeating(body, state, salutation)
    state.sent_bodies.append(body)
    state.history.append({"from": "bot", "body": body, "turn": state.turn_count})
    state.last_cta = cta
    return {"action": "send", "body": body, "cta": cta, "rationale": rationale}
