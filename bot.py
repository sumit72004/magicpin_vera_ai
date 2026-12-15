"""Vera AI Engagement Composer and HTTP Server.

Implements:
- compose(category, merchant, trigger, customer=None) -> dict
- FastAPI service exposing:
  GET  /v1/healthz
  GET  /v1/metadata
  POST /v1/context
  POST /v1/tick
  POST /v1/reply
  POST /v1/teardown
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from conversation_handlers import ConversationState, _is_auto_reply, _is_stop_or_hostile, respond

MAX_CONTEXT_BYTES = 500 * 1024  # 500 KB limit from testing brief
MAX_ACTIONS_PER_TICK = 20
VALID_SCOPES = {"category", "merchant", "customer", "trigger"}

DB_PATH = Path(os.environ.get("VERA_DB_PATH", str(Path(__file__).parent / "vera_state.db")))
DEFAULT_TEAM_NAME = "Sumit Kumar"
DEFAULT_TEAM_MEMBERS = ["Sumit Kumar"]
DEFAULT_CONTACT_EMAIL = "sumitkumar.ug23@nsut.ac.in"

INTERNAL_JARGON = (
    "suppression_key",
    "trigger_id",
    "lapsed_soft",
    "lapsed_hard",
    "customer_aggregate",
    "merchantcontext",
    "categorycontext",
    "triggercontext",
    "customercontext",
    "placeholder",
    "curious_ask_due",
    "active_planning_intent",
)

# =============================================================================
# DETERMINISTIC FORMATTING & CONTEXT HELPERS
# =============================================================================


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _fmt_date(value: Optional[str]) -> str:
    dt = _parse_iso_dt(value)
    if not dt:
        return value or ""
    return f"{dt.day} {dt.strftime('%b %Y')}"


def _fmt_short_date(value: Optional[str]) -> str:
    dt = _parse_iso_dt(value)
    if not dt:
        return value or ""
    return f"{dt.day} {dt.strftime('%b')}"


def _fmt_time(value: Optional[str]) -> str:
    dt = _parse_iso_dt(value)
    if not dt:
        return value or ""
    hour = dt.hour % 12 or 12
    ampm = "am" if dt.hour < 12 else "pm"
    if dt.minute:
        return f"{hour}:{dt.minute:02d}{ampm}"
    return f"{hour}{ampm}"


def _fmt_pct_mag(val: Any) -> str:
    """Format a decimal ratio as an unsigned percentage string (e.g. -0.10 -> '10%')."""
    if val is None:
        return ""
    num = abs(float(val) * 100)
    rounded = round(num, 1)
    if rounded.is_integer():
        return f"{int(rounded)}%"
    return f"{rounded:.1f}%"


def _fmt_pct(val: Any, signed: bool = False) -> str:
    return _fmt_pct_mag(val)


def _fmt_trend_phrase(val: Any, up_word: str = "up", down_word: str = "down") -> str:
    if val is None:
        return ""
    num = float(val)
    mag = _fmt_pct_mag(num)
    return f"{down_word} {mag}" if num < 0 else f"{up_word} {mag}"


def _format_seasonal_trend(raw: str) -> str:
    """Convert 'ORS_demand_+40' / 'cold_cough_demand_-60' into plain language with no +/- signs."""
    m = re.match(r"^(.*?)_([+-]?\d+(?:\.\d+)?)$", raw.strip())
    if not m:
        return _clean_service_name(raw)
    label = _clean_service_name(m.group(1))
    num = float(m.group(2))
    direction = "down" if num < 0 else "up"
    val_str = f"{int(abs(num))}%" if abs(num).is_integer() else f"{abs(num):.1f}%"
    return f"{label} {direction} {val_str}"


def _loc_tag(locality: str, city: str = "") -> str:
    loc = (locality or "").strip()
    cty = (city or "").strip()
    if loc:
        return f" ({loc})"
    if cty:
        return f" ({cty})"
    return ""


def _biz_label(biz_name: str, locality: str = "", city: str = "") -> str:
    return f"{biz_name}{_loc_tag(locality, city)}"


def _greeting_salutation(merchant: dict[str, Any], category: dict[str, Any]) -> tuple[str, bool]:
    """Return (salutation, has_owner_name) to avoid repeating biz_name twice when owner is absent."""
    ident = merchant.get("identity") or {}
    first = (ident.get("owner_first_name") or "").strip()
    biz = (ident.get("name") or "").strip()
    slug = category.get("slug") or merchant.get("category_slug", "")
    if first:
        if slug == "dentists" and not first.lower().startswith("dr"):
            return f"Dr. {first}", True
        return first, True
    if biz:
        return f"{biz} team", False
    return "there", False


def _owner_salutation(merchant: dict[str, Any], category: dict[str, Any]) -> str:
    sal, _ = _greeting_salutation(merchant, category)
    return sal


def _customer_salutation(customer: dict[str, Any]) -> tuple[str, bool]:
    """Return (addressed_name, is_proxy_parent_or_son)."""
    ident = customer.get("identity") or {}
    prefs = customer.get("preferences") or {}
    raw_name = (ident.get("name") or "there").strip()
    channel = (prefs.get("channel") or "").lower()

    parent_match = re.search(r"\(parent:\s*([^)]+)\)", raw_name, re.IGNORECASE)
    if parent_match:
        parent_name = parent_match.group(1).strip()
        child_name = raw_name.split("(")[0].strip()
        return f"{parent_name} (for {child_name})", True

    if channel == "whatsapp_via_son":
        return raw_name, True

    return raw_name, False


def _customer_greeting(customer: dict[str, Any], cust_name: str) -> str:
    pref = str((customer.get("identity") or {}).get("language_pref") or "").lower()
    if pref.startswith("ta"):
        return f"Vanakkam {cust_name}"
    if pref.startswith("te"):
        return f"Namaskaram {cust_name}"
    if pref.startswith("kn"):
        return f"Namaskara {cust_name}"
    if pref == "hi":
        return f"Namaste {cust_name}"
    return f"Hi {cust_name}"


def _is_hinglish_merchant(merchant: dict[str, Any]) -> bool:
    langs = [str(x).lower() for x in ((merchant.get("identity") or {}).get("languages") or [])]
    return bool(langs and langs[0] == "hi")


def _merchant_perf_anchor(merchant: dict[str, Any]) -> str:
    perf = merchant.get("performance") or {}
    views = perf.get("views")
    calls = perf.get("calls")
    ctr = perf.get("ctr")
    parts = []
    if views is not None:
        parts.append(f"{views:,} views")
    if calls is not None:
        parts.append(f"{calls} calls")
    if ctr is not None:
        parts.append(f"{_fmt_pct(ctr)} CTR")
    return ", ".join(parts)


def _is_hinglish_customer(customer: dict[str, Any]) -> bool:
    pref = str((customer.get("identity") or {}).get("language_pref") or "").lower()
    return "hi" in pref


def _active_offers(merchant: dict[str, Any]) -> list[dict[str, Any]]:
    return [o for o in (merchant.get("offers") or []) if o.get("status") == "active" and o.get("title")]


def _find_digest_item(category: dict[str, Any], trigger: dict[str, Any]) -> Optional[dict[str, Any]]:
    digests = category.get("digest") or []
    payload = trigger.get("payload") or {}
    target_id = (
        payload.get("top_item_id")
        or payload.get("digest_item_id")
        or payload.get("alert_id")
    )
    if target_id:
        for item in digests:
            if item.get("id") == target_id:
                return item
    if isinstance(payload.get("top_item"), dict):
        return payload["top_item"]

    kind = trigger.get("kind", "")
    kind_map = {
        "research_digest": "research",
        "regulation_change": "compliance",
        "cde_opportunity": "cde",
        "supply_alert": "alert",
        "category_seasonal": "seasonal",
    }
    wanted_kind = kind_map.get(kind)
    if wanted_kind:
        for item in digests:
            if item.get("kind") == wanted_kind:
                return item
    # Pick newest digest item (last pushed items often sit at end on version updates)
    return digests[-1] if digests else None


def _strip_urls(text: str) -> str:
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _enforce_taboos(text: str, category: dict[str, Any]) -> str:
    voice = category.get("voice") or {}
    taboos = list(voice.get("vocab_taboo") or []) + list(voice.get("taboos") or [])
    cleaned = text
    for phrase in taboos:
        base = re.sub(r"\s*\([^)]*\)", "", str(phrase)).strip()
        if base and base.lower() in cleaned.lower():
            cleaned = re.sub(re.escape(base), "", cleaned, flags=re.IGNORECASE)
    for jargon in INTERNAL_JARGON:
        if jargon in cleaned.lower():
            cleaned = re.sub(re.escape(jargon), "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _check_customer_consent(customer: Optional[dict[str, Any]], trigger: dict[str, Any]) -> tuple[bool, str]:
    """Verify opt-in and consent scope before composing a customer-facing message."""
    if not customer:
        return False, "Missing customer context"
    prefs = customer.get("preferences") or {}
    consent = customer.get("consent") or {}
    ident = customer.get("identity") or {}

    if prefs.get("reminder_opt_in") is False:
        return False, "Customer opted out (reminder_opt_in=false)"
    channel = str(prefs.get("channel") or "").lower()
    if channel == "none_recorded":
        return False, "No outreach channel recorded for customer"
    if not consent.get("opted_in_at"):
        return False, "Customer has no recorded opt-in timestamp (opted_in_at=null)"
    scopes = [str(s).lower() for s in (consent.get("scope") or [])]
    if not scopes:
        return False, "Customer consent scope is empty"
    if ident.get("phone_redacted") is None and "whatsapp" not in channel:
        return False, "No reachable phone or WhatsApp proxy channel"

    # Generator uses ["promotional_offers"] as general opt-in; specific seeds have narrower scopes.
    if "promotional_offers" in scopes or "all" in scopes:
        return True, "Consent verified"

    kind = trigger.get("kind", "")
    allowed_by_kind = {
        "recall_due": {"recall_reminders", "recall_alerts", "appointment_reminders"},
        "appointment_tomorrow": {"appointment_reminders"},
        "chronic_refill_due": {"refill_reminders", "delivery_notifications", "recall_alerts"},
        "customer_lapsed_hard": {"winback_offers", "renewal_reminders", "recall_reminders"},
        "customer_lapsed_soft": {"winback_offers", "renewal_reminders", "recall_reminders", "appointment_reminders"},
        "trial_followup": {"kids_program_updates", "program_updates", "appointment_reminders"},
        "wedding_package_followup": {"bridal_package_followup", "appointment_reminders"},
    }
    needed = allowed_by_kind.get(kind)
    if needed and not (set(scopes) & needed):
        return False, f"Consent scope {scopes} does not authorize {kind}"
    return True, "Consent verified"


def _suppress(send_as: str, suppression_key: str, reason: str) -> dict[str, Any]:
    return {
        "body": "",
        "cta": "none",
        "send_as": send_as,
        "suppression_key": suppression_key,
        "rationale": f"Suppressed: {reason}",
    }


def _clean_service_name(raw: str) -> str:
    text = raw.replace("_", " ").strip()
    return re.sub(r"\bgbp\b", "GBP", text, flags=re.IGNORECASE)


def _plural(count: int, singular: str, plural: Optional[str] = None) -> str:
    if count == 1:
        return f"{count} {singular}"
    return f"{count} {plural or (singular + 's')}"


def _ensure_period(text: str) -> str:
    t = text.strip()
    if not t:
        return ""
    return t if t[-1] in ".!?" else t + "."


def _peer_comparison_snippet(merchant: dict[str, Any], category: dict[str, Any]) -> str:
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    ctr = perf.get("ctr")
    peer_ctr = peer.get("avg_ctr")
    views = perf.get("views")
    peer_views = peer.get("avg_views_30d")
    if ctr is not None and peer_ctr:
        if ctr < peer_ctr * 0.9:
            return f"{_fmt_pct(ctr)} CTR vs {_fmt_pct(peer_ctr)} local peer avg"
        if ctr > peer_ctr * 1.1:
            return f"{_fmt_pct(ctr)} CTR (above {_fmt_pct(peer_ctr)} peer avg)"
    if views is not None and peer_views:
        return f"{views:,} 30d views vs {peer_views:,} category avg"
    if views is not None:
        return f"{views:,} views and {perf.get('calls', 0)} calls in 30d"
    return ""


# =============================================================================
# CUSTOMER-FACING COMPOSITION
# =============================================================================


def _compose_customer(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any],
    suppression_key: str,
) -> dict[str, Any]:
    ok, consent_reason = _check_customer_consent(customer, trigger)
    if not ok:
        return _suppress("merchant_on_behalf", suppression_key, consent_reason)

    kind = trigger.get("kind", "")
    payload = trigger.get("payload") or {}
    is_placeholder = bool(payload.get("placeholder"))
    slug = category.get("slug") or merchant.get("category_slug", "")

    m_ident = merchant.get("identity") or {}
    biz_name = m_ident.get("name") or "our clinic"
    locality = m_ident.get("locality") or ""
    city = m_ident.get("city") or ""
    loc_tag = _loc_tag(locality, city)
    biz_loc = _biz_label(biz_name, locality, city)
    owner_first = (m_ident.get("owner_first_name") or "").strip()
    offers = _active_offers(merchant)
    offer_title = offers[0]["title"] if offers else ""

    cust_name, is_proxy = _customer_salutation(customer)
    rel = customer.get("relationship") or {}
    prefs = customer.get("preferences") or {}
    hinglish = _is_hinglish_customer(customer)
    last_visit = _fmt_date(rel.get("last_visit"))
    visits_total = rel.get("visits_total")
    services = [s for s in (rel.get("services_received") or []) if s and s != "..."]
    last_service = _clean_service_name(services[-1]) if services else ""

    if kind == "recall_due":
        slots = payload.get("available_slots") or []
        due_date = _fmt_date(payload.get("due_date"))
        last_svc_date = _fmt_date(payload.get("last_service_date")) or last_visit
        offer_part = f" ({offer_title})" if offer_title else ""

        if slots and len(slots) >= 2:
            s1 = slots[0].get("label") or _fmt_date(slots[0].get("iso"))
            s2 = slots[1].get("label") or _fmt_date(slots[1].get("iso"))
            if hinglish:
                body = (
                    f"Hi {cust_name}, {biz_loc} here — aapki last visit {last_svc_date} ko hui thi, "
                    f"aur due recall window ({due_date}) open hai{offer_part}. "
                    f"Sirf 2 evening slots bache hain: 1) {s1} ya 2) {s2}. Aaj 1 ya 2 reply karein slot lock karne ke liye, ya apna preferred time batayein."
                )
            else:
                body = (
                    f"{_customer_greeting(customer, cust_name)}, {biz_loc} here — since your last visit on {last_svc_date}, "
                    f"your scheduled check-in ({due_date}) is due{offer_part}. "
                    f"Only 2 slots left: 1) {s1} or 2) {s2}. Reply 1 or 2 today to lock your spot, or share a time that works."
                )
            cta = "multi_choice_slot"
        else:
            visit_ref = f"last visit on {last_visit}" if last_visit else f"{_plural(visits_total or 1, 'prior visit')}"
            pref_slot = _clean_service_name(prefs.get("preferred_slots") or "")
            slot_hint = f" ({pref_slot} slots available)" if pref_slot else ""
            if hinglish:
                body = (
                    f"Hi {cust_name}, {biz_loc} se — aapki {visit_ref} ke baad regular check-in due hai{offer_part}{slot_hint}. "
                    f"Is week ka slot lock karne ke liye YES reply karein."
                )
            else:
                body = (
                    f"{_customer_greeting(customer, cust_name)}, {biz_loc} here — following your {visit_ref}, "
                    f"it's time for your next routine check-in{offer_part}{slot_hint}. "
                    f"Reply YES today and we'll hold a slot for you this week."
                )
            cta = "binary_yes_no"
        rationale = (
            f"Customer-scoped recall for {cust_name} at {biz_name}; grounded in last_visit={rel.get('last_visit')}, "
            f"active offer='{offer_title or 'none'}', and language_pref='{customer.get('identity', {}).get('language_pref')}'."
        )

    elif kind == "chronic_refill_due":
        molecules = payload.get("molecule_list") or []
        runs_out = _fmt_short_date(payload.get("stock_runs_out_iso"))
        if slug == "pharmacies" or molecules:
            med_list = ", ".join(molecules) if molecules else "monthly medicines"
            delivery_offer = next((o["title"] for o in offers if "delivery" in o["title"].lower()), offer_title)
            senior_offer = next((o["title"] for o in offers if "senior" in o["title"].lower()), "")
            perks = " + ".join(p for p in (senior_offer, delivery_offer) if p)
            perk_text = f" ({perks} applied)" if perks else ""
            date_text = f" {runs_out} ko khatam hongi" if hinglish and runs_out else (f" run out on {runs_out}" if runs_out else " are due for refill")
            if hinglish:
                body = (
                    f"Namaste — {biz_loc} yahan. {cust_name} ji ki {len(molecules) or 'monthly'} medicines "
                    f"({med_list}){date_text}. "
                    f"Same dose aur brand pack ready hai{perk_text}. "
                    f"Aaj dispatch ke liye CONFIRM reply karein, ya dosage change ke liye batayein."
                )
            else:
                body = (
                    f"Namaste — {biz_loc} here. {cust_name}'s {med_list}{date_text}. "
                    f"Same dose and brand pack is ready{perk_text}. "
                    f"Reply CONFIRM today to dispatch to your saved address, or let us know if the dosage changed."
                )
            cta = "binary_confirm_cancel"
            rationale = f"Pharmacy chronic refill alert citing exact molecules ({med_list}), stock-out date ({runs_out}), and active pharmacy offers."
        else:
            # Generated chronic_refill_due paired with non-pharmacy merchant (e.g. dentist) — keep strictly true to category
            visit_ref = f"last visit on {last_visit}" if last_visit else "recent visit"
            offer_part = f" — {offer_title} is active" if offer_title else ""
            body = (
                f"Hi {cust_name}, {biz_name} in {locality} here. Following up after your {visit_ref} "
                f"({_plural(visits_total or 1, 'visit')} with us){offer_part} — your routine follow-up window is open. "
                f"Reply YES and we'll share open slots for this week."
            )
            cta = "binary_yes_no"
            rationale = f"Routine follow-up adapted to {slug} category using real visit date ({last_visit}) without inventing pharmacy data."

    elif kind == "appointment_tomorrow":
        visit_ref = f" ({_plural(visits_total, 'prior visit')})" if visits_total else ""
        svc_note = f" for {last_service}" if last_service else ""
        offer_part = f" Active perk: {offer_title}." if offer_title else ""
        if hinglish:
            body = (
                f"Hi {cust_name}, {biz_name} ({locality}) se reminder — kal aapki visit scheduled hai{svc_note}{visit_ref}.{offer_part} "
                f"Confirm karne ke liye YES reply karein, ya reschedule ke liye time batayein."
            )
        else:
            body = (
                f"Hi {cust_name}, reminder from {biz_name} ({locality}) — your visit is scheduled for tomorrow{svc_note}{visit_ref}.{offer_part} "
                f"Reply YES to confirm, or message us if you'd like to reschedule."
            )
        cta = "binary_yes_no"
        rationale = f"Tomorrow appointment reminder for {cust_name} with {biz_name} ({locality}); clear confirm/reschedule ask."

    elif kind in ("customer_lapsed_hard", "customer_lapsed_soft"):
        days_away = payload.get("days_since_last_visit")
        focus = _clean_service_name(payload.get("previous_focus") or prefs.get("training_focus") or "")
        fav_dish = rel.get("favourite_dish")
        stylist = prefs.get("preferred_stylist")
        since_phrase = f"{days_away} days since your last visit" if days_away else (
            f"a while since your {last_visit} visit" if last_visit else "a while since your last visit"
        )
        personal_bits = []
        if focus:
            personal_bits.append(f"your {focus} goal")
        if fav_dish:
            personal_bits.append(f"{fav_dish}")
        if stylist:
            personal_bits.append(f"with {stylist}")
        personal_text = f" around {' / '.join(personal_bits)}" if personal_bits else ""
        offer_part = f" We currently have {offer_title} open." if offer_title else ""
        pref_slot = _clean_service_name(prefs.get("preferred_slots") or "")
        slot_part = f" ({pref_slot} slots open)" if pref_slot else ""

        if slug == "gyms":
            sender_tag = f"{owner_first} from {biz_name}" if owner_first else biz_name
            gym_gap = f"{days_away} days" if days_away else (f"since {last_visit}" if last_visit else "a while")
            body = (
                f"Hi {cust_name}, {sender_tag} ({locality}) here. It's been {gym_gap} since your last session "
                f"— completely normal, no pressure.{offer_part} Let's get your momentum back{personal_text}{slot_part}: "
                f"reply YES this week and I'll lock one of our limited comeback spots with zero commitment."
            )
        elif hinglish:
            body = (
                f"Hi {cust_name}, {biz_name} ({locality}) se! Aapki last visit ({last_visit or f'{days_away}d ago'}) ke baad kaafi time ho gaya hai "
                f"({_plural(visits_total or 1, 'visit')}){personal_text}.{offer_part}{slot_part} "
                f"Wapas aana chahein to YES reply karein, hum slot hold kar denge."
            )
        else:
            body = (
                f"Hi {cust_name}, {biz_name} ({locality}) here — it's been {since_phrase} "
                f"({_plural(visits_total or 1, 'visit')} with us){personal_text}.{offer_part}{slot_part} "
                f"Reply YES if you'd like us to reserve a convenient slot this week."
            )
        cta = "binary_yes_no"
        rationale = f"Warm winback ({kind}) using real gap ({since_phrase}), visits ({visits_total}), and merchant offer ('{offer_title or 'none'}')."

    elif kind == "trial_followup":
        trial_date = _fmt_date(payload.get("trial_date")) or last_visit
        opts = payload.get("next_session_options") or []
        next_label = opts[0].get("label") if opts else ""
        offer_part = f" ({offer_title} open)" if offer_title else ""
        slot_line = f" Next batch: {next_label}{offer_part} — spots fill fast." if next_label else (f" {offer_title} is open." if offer_title else "")
        greet = _customer_greeting(customer, cust_name)
        coach_line = "Let's keep the energy and consistency going!" if slug == "gyms" else "Hope the trial went well!"
        body = (
            f"{greet}, {owner_first or biz_name} from {biz_name} ({locality}) here — {coach_line} "
            f"(trial on {trial_date}).{slot_line} "
            f"Reply YES today to lock the next spot."
        )
        cta = "binary_yes_no"
        rationale = f"Trial follow-up citing trial date ({trial_date}), session option ({next_label or 'open'}), language greeting, and active offer."

    elif kind == "wedding_package_followup":
        wed_date = _fmt_date(payload.get("wedding_date") or prefs.get("wedding_date"))
        days_wed = payload.get("days_to_wedding")
        trial_done = _fmt_date(payload.get("trial_completed")) or last_visit
        bridal_offer = next(
            (o["title"] for o in offers if any(k in o["title"].lower() for k in ("bridal", "spa", "facial", "skin"))),
            "",
        )
        offer_part = f" We also have {bridal_offer} active." if bridal_offer else ""
        count_part = f"{days_wed} days to {wed_date}" if days_wed else f"wedding on {wed_date}"
        body = (
            f"Hi {cust_name}, {owner_first or biz_name} from {biz_name} ({locality}) here — {count_part}, "
            f"and following your bridal trial on {trial_done}, your 30-day skin-prep window is open.{offer_part} "
            f"Reply YES if you'd like me to block your preferred Saturday slot."
        )
        cta = "binary_yes_no"
        rationale = f"Bridal follow-up anchored on wedding countdown ({count_part}) and completed trial ({trial_done})."

    else:
        visit_ref = f"last visit on {last_visit}" if last_visit else f"{visits_total or 1} visit(s)"
        offer_part = f" Current offer: {offer_title}." if offer_title else ""
        body = (
            f"Hi {cust_name}, {biz_name} ({locality}) here — checking in after your {visit_ref}.{offer_part} "
            f"Reply YES if you'd like to book your next visit."
        )
        cta = "binary_yes_no"
        rationale = f"Customer outreach for {kind} anchored on {visit_ref} and {biz_name}."

    body = _enforce_taboos(_strip_urls(body), category)
    return {
        "body": body,
        "cta": cta,
        "send_as": "merchant_on_behalf",
        "suppression_key": suppression_key,
        "rationale": rationale,
    }


# =============================================================================
# MERCHANT-FACING COMPOSITION
# =============================================================================


def _plain_topic_from_payload(payload: dict[str, Any]) -> str:
    """Derive a plain-language subject from payload fields without exposing internal trigger names."""
    for key in ("title", "headline", "topic", "feature", "note", "season"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return _clean_service_name(val)
    joined_keys = " ".join(str(k).lower() for k in payload.keys())
    if "photo" in joined_keys:
        return "your Google profile photos"
    if "review" in joined_keys or "rating" in joined_keys:
        return "your customer reviews"
    if "offer" in joined_keys or "price" in joined_keys:
        return "your active profile offers"
    if "hour" in joined_keys or "slot" in joined_keys:
        return "your business hours and slots"
    return "your Google Business Profile"


def _compose_merchant(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    suppression_key: str,
) -> dict[str, Any]:
    kind = trigger.get("kind", "")
    payload = trigger.get("payload") or {}

    slug = category.get("slug") or merchant.get("category_slug", "")
    salutation = _owner_salutation(merchant, category)
    m_ident = merchant.get("identity") or {}
    raw_biz_name = (m_ident.get("name") or "").strip()
    biz_name = raw_biz_name or "your business"
    locality = m_ident.get("locality") or ""
    city = m_ident.get("city") or ""
    biz_loc = _biz_label(biz_name, locality, city)
    hinglish = _is_hinglish_merchant(merchant)

    perf = merchant.get("performance") or {}
    views = perf.get("views")
    calls = perf.get("calls")
    directions = perf.get("directions")
    ctr = perf.get("ctr")
    delta_7d = perf.get("delta_7d") or {}
    sub = merchant.get("subscription") or {}
    cust_agg = merchant.get("customer_aggregate") or {}
    peer = category.get("peer_stats") or {}
    offers = _active_offers(merchant)
    offer_title = offers[0]["title"] if offers else ""
    cat_offers = category.get("offer_catalog") or []
    suggested_cat_offer = cat_offers[0]["title"] if cat_offers else ""
    review_themes = merchant.get("review_themes") or []
    seasonal_beats = category.get("seasonal_beats") or []
    trend_signals = category.get("trend_signals") or []
    digest_item = _find_digest_item(category, trigger)

    has_perf = any(v is not None for v in (views, calls, ctr))
    has_offers = bool(offers)
    has_reviews = bool(review_themes)
    has_sub = sub.get("days_remaining") is not None or sub.get("days_since_expiry") is not None
    has_payload_facts = any(
        k not in ("placeholder", "metric_or_topic", "category", "merchant_id", "customer_id")
        and v not in (None, "", [], {})
        for k, v in payload.items()
    )
    has_digest = bool(
        digest_item
        and kind in ("research_digest", "regulation_change", "cde_opportunity", "supply_alert", "category_seasonal")
    )

    if not (has_perf or has_offers or has_reviews or has_sub or has_payload_facts or has_digest):
        if not raw_biz_name:
            return _suppress("vera", suppression_key, "Context too sparse: missing merchant identity, metrics, and trigger facts")
        missing_parts = []
        if not locality and not city:
            missing_parts.append("your locality")
        if not offers:
            missing_parts.append("your top service and price")
        if not missing_parts:
            missing_parts.append("a current priority or offer you want to highlight")
        ask_txt = " and ".join(missing_parts)
        body = (
            f"Hi {salutation} — I'm missing {ask_txt} on file right now. "
            f"Reply with {ask_txt} so I can prepare a relevant update."
        )
        return {
            "body": _enforce_taboos(_strip_urls(body), category),
            "cta": "open_ended",
            "send_as": "vera",
            "suppression_key": suppression_key,
            "rationale": f"Context sparse for {biz_name}; asked for one concrete missing detail ({ask_txt}) instead of sending a generic message.",
        }

    if kind == "research_digest":
        if not digest_item:
            return _suppress("vera", suppression_key, "No digest item available for research_digest")
        title = digest_item.get("title", "")
        source = digest_item.get("source", "")
        trial_n = digest_item.get("trial_n")
        summary = _ensure_period(digest_item.get("summary", ""))

        # Merchant anchor (grounded in clinic/metric context)
        biz_loc = _biz_label(biz_name, locality, city)
        high_risk = cust_agg.get("high_risk_adult_count")
        lapsed = cust_agg.get("lapsed_180d_plus")
        if high_risk:
            anchor = f"relevant for {biz_loc} ({high_risk} high-risk adult patients)"
        elif lapsed:
            anchor = f"relevant for {biz_loc} ({lapsed} lapsed patients)"
        elif ctr is not None and peer.get("avg_ctr"):
            anchor = f"relevant for {biz_loc} (your CTR is {_fmt_pct(ctr)} vs {_fmt_pct(peer['avg_ctr'])} peer avg)"
        else:
            anchor = f"relevant for {biz_loc}"

        already_has_n = trial_n and (f"{trial_n:,}" in summary or str(trial_n) in summary)
        trial_note = f" (n={trial_n:,} trial)" if (trial_n and not already_has_n) else ""
        fact = f" {summary}" if summary else ""
        cite = f" — {source}" if source else ""
        body = (
            f"{salutation}, {anchor}: {title}{trial_note}.{fact} "
            f"Want me to send the brief + draft a patient-friendly message you can share?{cite}"
        )
        cta = "binary_yes_no"
        rationale = f"Research digest anchored on source '{source}', {biz_loc}, and low-friction share offer."

    elif kind == "regulation_change":
        if not digest_item:
            return _suppress("vera", suppression_key, "No compliance item available for regulation_change")
        title = digest_item.get("title", "")
        summary = _ensure_period(digest_item.get("summary", ""))
        deadline = _fmt_date(payload.get("deadline_iso"))
        actionable = _ensure_period(digest_item.get("actionable", ""))
        deadline_note = f" Effective deadline: {deadline}." if deadline else ""
        perf_anchor = _merchant_perf_anchor(merchant)
        perf_txt = f" ({perf_anchor})" if perf_anchor else ""
        body = (
            f"{salutation}, compliance heads-up for {biz_loc}{perf_txt}: {title}. "
            f"{summary}{deadline_note} {actionable} Want me to share a 3-point compliance checklist?"
        )
        cta = "binary_yes_no"
        rationale = f"Compliance trigger citing exact deadline ({deadline or 'per circular'}), {biz_loc} context, and checklist CTA."

    elif kind == "cde_opportunity":
        credits = payload.get("credits") or (digest_item or {}).get("credits")
        fee = payload.get("fee", "").replace("_", " ")
        title = (digest_item or {}).get("title", "Upcoming CDE session")
        source = (digest_item or {}).get("source", "")
        dt_str = _fmt_date((digest_item or {}).get("date"))
        credit_txt = f" ({credits} CDE credits" + (f", {fee})" if fee else ")") if credits else ""
        date_txt = f" on {dt_str}" if dt_str else ""
        body = (
            f"{salutation}, {title}{date_txt}{credit_txt} — {source}. "
            f"{(digest_item or {}).get('summary', '')} Want me to send the registration summary?"
        )
        cta = "binary_yes_no"
        rationale = f"CDE webinar invite citing credits ({credits}), date ({dt_str}), and source ({source})."

    elif kind == "supply_alert":
        molecule = payload.get("molecule", "")
        batches = ", ".join(payload.get("affected_batches") or [])
        mfr = payload.get("manufacturer", "")
        perf_anchor = _merchant_perf_anchor(merchant)
        body = (
            f"{salutation}, urgent recall check for {biz_name} ({locality}{', ' + perf_anchor if perf_anchor else ''}): "
            f"voluntary recall on {molecule} batches {batches} by {mfr}. "
            f"Customers on this batch should be notified right away. "
            f"Want me to draft the customer WhatsApp notice + replacement checklist?"
        )
        cta = "binary_yes_no"
        rationale = f"Urgent pharmacy supply alert citing exact batches ({batches}), manufacturer ({mfr}), and {locality} clinic metrics."

    elif kind == "ipl_match_today":
        match = payload.get("match", "today's IPL match")
        venue = payload.get("venue", city)
        time_str = _fmt_time(payload.get("match_time_iso"))
        is_weeknight = payload.get("is_weeknight")
        perf_anchor = _merchant_perf_anchor(merchant)
        perf_txt = f" ({perf_anchor} in 30d)" if perf_anchor else ""

        if is_weeknight is False:
            offer_play = f"push '{offer_title}' for home-watch delivery" if offer_title else "focus on delivery combos"
            body = (
                f"{salutation}, {match} at {venue} starts at {time_str} today — weekend IPL shifts diners to home-watch parties. "
                f"For {biz_name} in {locality}{perf_txt}, skip dine-in match promos tonight and {offer_play} instead. "
                f"Want me to draft the delivery banner copy before kickoff?"
            )
            rationale = f"Weekend IPL call for {biz_name} ({locality}) citing {match} at {venue} ({time_str}) and active offer '{offer_title}'."
        else:
            offer_play = f"featuring '{offer_title}'" if offer_title else "with a match-night combo"
            body = (
                f"{salutation}, {match} at {venue} ({time_str}) tonight — strong window to spotlight "
                f"{biz_name} ({locality}{', ' + perf_anchor if perf_anchor else ''}) {offer_play}. "
                f"Want me to draft a quick post before kickoff?"
            )
            rationale = f"Weeknight IPL opportunity for {match} at {venue} leveraging active offer."
        cta = "binary_yes_no"

    elif kind == "active_planning_intent":
        topic = _clean_service_name(payload.get("intent_topic", ""))
        last_msg = payload.get("merchant_last_message", "")
        perf_anchor = _merchant_perf_anchor(merchant)

        if "thali" in topic.lower() or slug == "restaurants":
            base_offer = offer_title or "Weekday Lunch Thali"
            body = (
                f"Hi {salutation}, starter {topic or 'corporate package'} draft for {biz_name} ({locality} — {perf_anchor}) "
                f"built around your active '{base_offer}': "
                f"1) Pre-order cutoff 5pm prior day for 12:30-1pm lunch dispatch; "
                f"2) Group office-team tiers anchored on '{base_offer}'; "
                f"3) Ready WhatsApp pitch for nearby {locality} offices. Reply CONFIRM to customize prices and publish today."
            )
        elif "yoga" in topic.lower() or slug == "gyms":
            base_offer = offer_title or "First Month @ ₹499"
            second_offer = offers[1]["title"] if len(offers) > 1 else ""
            offer_pair = f"'{base_offer}'" + (f" + '{second_offer}'" if second_offer else "")
            body = (
                f"Hi {salutation}, let's launch {topic or 'your summer program'} at {biz_name} ({locality} — {perf_anchor})! "
                f"Starter plan: 1) 4-week schedule with 3 morning classes/week; "
                f"2) Pair sign-ups with your active {offer_pair}; "
                f"3) Weekend trial + GBP post targeting {locality} families. Reply CONFIRM to finalize and publish today."
            )
        else:
            body = (
                f"Hi {salutation}, here is a starter plan for {topic or 'your campaign'} at {biz_name} ({locality} — {perf_anchor}): "
                f"1) Anchor on {offer_title or 'your signature service'}; 2) Update your GBP post this week; "
                f"3) Message your recent visitors. Reply CONFIRM to generate the ready copy."
            )
        cta = "binary_confirm_cancel"
        rationale = f"Immediate planning draft responding to merchant message '{last_msg}' with verified {locality} metrics and active offers."

    elif kind == "seasonal_perf_dip":
        delta = payload.get("delta_pct") or delta_7d.get("views_pct")
        metric = payload.get("metric", "views")
        season_note = _clean_service_name(payload.get("season_note", "post-resolution Apr-Jun lull"))
        perf_anchor = _merchant_perf_anchor(merchant)
        offer_txt = f" Keep pushing '{offer_title}' for member referrals and retention." if offer_title else ""
        trend_txt = _fmt_trend_phrase(delta, up_word="up", down_word="down")
        body = (
            f"{salutation}, quick coaching check for {biz_loc}: your 7d {metric} are {trend_txt} "
            f"({perf_anchor} in 30d). Don't panic — {season_note} is expected right now. "
            f"Hold ad spend, protect retention, and focus on current members.{offer_txt} "
            f"Want me to draft a 7-day member retention challenge today?"
        )
        cta = "binary_yes_no"
        rationale = f"Reframed expected seasonal dip ({trend_txt}) for {biz_loc} using verified performance metrics."

    elif kind == "perf_dip":
        metric = payload.get("metric", "calls")
        delta = payload.get("delta_pct")
        if delta is None:
            cand_calls = delta_7d.get("calls_pct")
            cand_views = delta_7d.get("views_pct")
            if cand_calls is not None and cand_calls < 0:
                metric, delta = "calls", cand_calls
            elif cand_views is not None and cand_views < 0:
                metric, delta = "views", cand_views
            else:
                delta = cand_calls if cand_calls is not None else cand_views
        baseline = payload.get("vs_baseline")
        issues = []
        if "verified" in m_ident and not m_ident.get("verified"):
            issues.append("unverified GBP listing")
        if "offers" in merchant and not offers:
            issues.append("no active offer")
        if ctr is not None:
            issues.append(f"{_fmt_pct_mag(ctr)} CTR")
        perf_anchor = _merchant_perf_anchor(merchant)
        issue_txt = "; ".join(issues[:2]) if issues else (perf_anchor or "incomplete profile details")
        base_txt = f", vs {baseline} baseline" if baseline else ""
        perf_paren = f" ({perf_anchor} in 30d{base_txt})" if perf_anchor else ""
        if delta is not None and float(delta) < 0:
            trend_clause = f"7d {metric} dipped {_fmt_pct_mag(delta)}"
        elif delta is not None:
            trend_clause = f"7d {metric} are up {_fmt_pct_mag(delta)}"
        else:
            trend_clause = f"30d {metric} update"
        body = (
            f"{salutation}, quick flag on {biz_loc}: {trend_clause}{perf_paren}. "
            f"Key focus: {issue_txt}. "
            f"Want me to help address this first?"
        )
        cta = "binary_yes_no"
        rationale = f"Performance alert for {biz_loc} grounded in {trend_clause} and verified profile gaps ({issue_txt})."

    elif kind == "perf_spike":
        metric = payload.get("metric", "calls")
        delta = payload.get("delta_pct")
        if delta is None:
            cand_calls = delta_7d.get("calls_pct")
            cand_views = delta_7d.get("views_pct")
            if cand_calls is not None and cand_calls > 0:
                metric, delta = "calls", cand_calls
            elif cand_views is not None and cand_views > 0:
                metric, delta = "views", cand_views
            else:
                delta = cand_calls if cand_calls is not None else cand_views
        driver = _clean_service_name(payload.get("likely_driver", ""))
        driver_txt = f" likely driven by {driver}" if driver else ""
        peer_txt = _merchant_perf_anchor(merchant)
        offer_txt = f" while '{offer_title}' is active" if offer_title else ""
        trend_txt = _fmt_trend_phrase(delta, up_word="up", down_word="down")
        body = (
            f"{salutation}, {biz_loc} is {trend_txt} on 7d {metric}{driver_txt} "
            f"({peer_txt} in 30d){offer_txt}. "
            f"Want me to draft a follow-up GBP post today to build on this momentum?"
        )
        cta = "binary_yes_no"
        rationale = f"Performance spike update anchored on {trend_txt} 7d delta and verified 30d stats."

    elif kind == "milestone_reached":
        val_now = payload.get("value_now")
        milestone = payload.get("milestone_value")
        is_imminent = payload.get("is_imminent")
        if val_now is not None and milestone is not None:
            gap = milestone - val_now
            if is_imminent and gap > 0:
                hook = f"{biz_name} is at {val_now} reviews — just {gap} away from {milestone} (peer avg: {peer.get('avg_review_count', 'lower')})"
            else:
                hook = f"{biz_name} just crossed {val_now} reviews (target {milestone})"
            ask = "Want me to draft a 1-line WhatsApp review ask for today's repeat customers?"
        else:
            hook = f"{biz_name} ({locality}) reached {views or 0:,} views and {directions or 0} direction taps in 30d ({_fmt_pct(ctr)} CTR)"
            ask = "Want me to turn this traction into a celebratory GBP post?"
        body = f"{salutation}, milestone check: {hook}. {ask}"
        cta = "binary_yes_no"
        rationale = f"Milestone nudge grounded in exact count ({val_now or views}) and peer comparison."

    elif kind == "competitor_opened":
        comp = payload.get("competitor_name")
        dist = payload.get("distance_km")
        their_offer = payload.get("their_offer")
        opened = _fmt_date(payload.get("opened_date"))
        perf_anchor = _merchant_perf_anchor(merchant)
        if comp:
            edge = f"your active '{offer_title}'" if offer_title else f"your {views or 0:,} monthly views"
            body = (
                f"{salutation}, heads-up: {comp} opened {dist}km away in {locality} ({opened}) "
                f"with '{their_offer}'. Protect {biz_name}'s share ({perf_anchor}) without undercutting — lean on {edge}. "
                f"Want me to refresh your GBP post today so local searchers pick {biz_name} first?"
            )
            rationale = f"Competitor alert naming {comp} ({dist}km, '{their_offer}') with margin-preserving counter-play and {perf_anchor}."
        else:
            edge = f"your '{offer_title}' offer" if offer_title else f"{views or 0:,} monthly views"
            body = (
                f"{salutation}, new local competition is heating up in {locality} ({city}). "
                f"{biz_name} stands at {perf_anchor} — strong time to defend visibility around {edge}. "
                f"Want me to draft a fresh GBP highlight post for {locality} today?"
            )
            rationale = f"Local competitor visibility defense for {biz_name} ({locality}) using real performance stats."
        cta = "binary_yes_no"

    elif kind == "review_theme_emerged":
        theme = _clean_service_name(payload.get("theme") or (review_themes[0]["theme"] if review_themes else "customer feedback"))
        occ = payload.get("occurrences_30d") or (review_themes[0].get("occurrences_30d") if review_themes else None)
        quote = payload.get("common_quote") or (review_themes[0].get("common_quote") if review_themes else "")
        quote_txt = f' (e.g. "{quote}")' if quote else ""
        occ_txt = f"{occ} reviews in 30d" if occ else "recent reviews"
        perf_anchor = _merchant_perf_anchor(merchant)
        body = (
            f"{salutation}, pattern spotted in {biz_name} ({locality}) reviews: '{theme}' came up in {occ_txt}{quote_txt}. "
            f"Fixing this protects your {perf_anchor}. "
            f"Want me to draft polite review replies + a quick workflow tweak today?"
        )
        cta = "binary_yes_no"
        rationale = f"Review theme alert citing '{theme}' ({occ_txt}), exact customer quote, and {perf_anchor}."

    elif kind == "renewal_due":
        days_rem = payload.get("days_remaining") or sub.get("days_remaining")
        plan = payload.get("plan") or sub.get("plan", "Pro")
        amt = payload.get("renewal_amount")
        amt_txt = f" (₹{amt:,})" if amt else ""
        body = (
            f"{salutation}, {biz_name}'s {plan} plan expires in {days_rem} days{amt_txt}. "
            f"In the last 30d your listing generated {views or 0:,} views, {directions or 0} direction taps, and {calls or 0} calls. "
            f"Want me to send your renewal link summary so there's no pause?"
        )
        cta = "binary_yes_no"
        rationale = f"Renewal reminder citing {days_rem} days remaining, plan {plan}, and 30d ROI metrics."

    elif kind == "winback_eligible":
        days_exp = payload.get("days_since_expiry") or sub.get("days_since_expiry")
        dip = payload.get("perf_dip_pct") or delta_7d.get("calls_pct")
        lapsed_added = payload.get("lapsed_customers_added_since_expiry") or cust_agg.get("lapsed_90d_plus")
        lapsed_txt = f" and {lapsed_added} customers lapsed" if lapsed_added else ""
        perf_anchor = _merchant_perf_anchor(merchant)
        dip_txt = _fmt_trend_phrase(dip, up_word="up", down_word="down")
        body = (
            f"{salutation}, it's been {days_exp} days since {biz_loc}'s Pro plan paused — "
            f"weekly calls are {dip_txt} ({perf_anchor} in 30d){lapsed_txt}. "
            f"Want me to share a 2-step restart plan for {locality or biz_name} today?"
        )
        cta = "binary_yes_no"
        rationale = f"Winback outreach anchored on {days_exp}d post-expiry, {dip_txt}, and lapsed count ({lapsed_added})."

    elif kind == "dormant_with_vera":
        days_dormant = payload.get("days_since_last_merchant_message")
        last_topic = _clean_service_name(payload.get("last_topic", ""))
        perf_anchor = _merchant_perf_anchor(merchant)
        gap_note = f"it's been {days_dormant} days since we last synced" if days_dormant else "quick 30-second check-in"
        topic_note = f" (last note: {last_topic})" if last_topic else ""
        body = (
            f"{salutation}, {gap_note}{topic_note} — {biz_loc} is currently at {perf_anchor}. "
            f"Want me to draft one quick GBP update for this week?"
        )
        cta = "binary_yes_no"
        gap_desc = f"{days_dormant}d" if days_dormant else "periodic"
        rationale = f"Re-engagement message using dormancy check-in ({gap_desc}) and verified performance ({perf_anchor})."

    elif kind == "gbp_unverified":
        uplift = payload.get("estimated_uplift_pct")
        vpath = _clean_service_name(payload.get("verification_path", "postcard or phone"))
        uplift_txt = f" ({_fmt_pct_mag(uplift)} estimated call/view uplift)" if uplift else ""
        body = (
            f"{salutation}, {biz_loc} is at {views or 0:,} views and {calls or 0} calls/30d, "
            f"but your Google Business Profile is still unverified{uplift_txt}. "
            f"Verification via {vpath} takes 5 minutes. Want me to walk you through it today?"
        )
        cta = "binary_yes_no"
        rationale = f"GBP verification nudge citing unverified status, current 30d baseline ({views} views/{calls} calls), and {vpath} path."

    elif kind == "festival_upcoming":
        fest = payload.get("festival")
        fdate = _fmt_date(payload.get("date"))
        days_until = payload.get("days_until")
        perf_anchor = _merchant_perf_anchor(merchant)
        if fest:
            offer_line = f" Spotlight your '{offer_title}' before early bookings fill up." if offer_title else ""
            body = (
                f"{salutation}, {fest} is {days_until} days away ({fdate}) — "
                f"strong time to plan {biz_name} ({locality}, {perf_anchor}) early.{offer_line} "
                f"Want me to save a {fest} campaign draft today so you're first in {locality}?"
            )
            rationale = f"Festival planning nudge citing {fest} ({fdate}, {days_until}d out), {locality} metrics, and active offer."
        else:
            beat = next(
                (b for b in seasonal_beats if any(w in b.get("note", "").lower() for w in ("festival", "wedding", "diwali"))),
                seasonal_beats[0] if seasonal_beats else {},
            )
            beat_txt = f"{beat.get('month_range', 'upcoming season')}: {beat.get('note', 'seasonal demand shift')}"
            if offer_title:
                offer_line = f" around your active '{offer_title}'"
            elif suggested_cat_offer:
                offer_line = f" with a suggested offer like '{suggested_cat_offer}'"
            else:
                offer_line = ""
            body = (
                f"{salutation}, seasonal planning check for {biz_name} ({locality}) — {beat_txt}. "
                f"With {views or 0:,} views/30d, prepping a seasonal offer{offer_line} early locks in repeat bookings. "
                f"Want me to draft a seasonal post?"
            )
            rationale = f"Seasonal/festival prep grounded in category seasonal beat ({beat.get('month_range')}) and 30d views."
        cta = "binary_yes_no"

    elif kind == "category_seasonal":
        season = _clean_service_name(payload.get("season", "this season"))
        trends = payload.get("trends") or []
        trend_txt = ", ".join(_format_seasonal_trend(t) for t in trends[:4])
        if digest_item and digest_item.get("actionable"):
            action_hint = digest_item["actionable"]
            cite = f" ({digest_item.get('source', '')})" if digest_item.get("source") else ""
        else:
            action_hint = "prioritize high-demand items on your front counter and GBP"
            cite = ""
        offer_line = f" Pair it with '{offer_title}'." if offer_title else ""
        body = (
            f"{salutation}, {season} demand shift{cite}: {trend_txt}. "
            f"For {biz_loc} ({views or 0:,} views/30d): {action_hint}.{offer_line} "
            f"Want me to draft a seasonal customer WhatsApp update?"
        )
        cta = "binary_yes_no"
        rationale = f"Category seasonal shift citing exact trends ({trend_txt}) and actionable counter/GBP move."

    elif kind == "curious_ask_due":
        trend = trend_signals[0] if trend_signals else None
        trend_txt = f" ('{trend['query']}' searches are {_fmt_trend_phrase(trend['delta_yoy'], up_word='up', down_word='down')} YoY)" if trend else ""
        offer_txt = f" alongside '{offer_title}'" if offer_title else ""
        if hinglish:
            body = (
                f"Hi {salutation}, {biz_loc} ke liye ek quick sawaal{trend_txt}: "
                f"is hafte customers ka sabse zyada poocha jaane wala service kaunsa raha{offer_txt}? "
                f"Aapke reply se main 5 min mein ek Google post aur 4-line WhatsApp reply draft bana doongi."
            )
        else:
            body = (
                f"Hi {salutation}, quick question for {biz_loc} — what service has been most asked-for this week"
                f"{trend_txt}{offer_txt}? Reply with one line and I'll turn it into a Google post + customer WhatsApp reply in 5 min."
            )
        cta = "open_ended"
        rationale = f"Curiosity-driven merchant ask anchored on {biz_loc}, trend data, and immediate artifact promise."

    else:
        # Generalizes cleanly to any unseen trigger kind pushed mid-test without exposing internal trigger names
        plain_topic = _plain_topic_from_payload(payload)
        facts = []
        for k, v in payload.items():
            if k in ("placeholder", "metric_or_topic", "category", "merchant_id", "customer_id"):
                continue
            label = _clean_service_name(str(k))
            if isinstance(v, (str, int, float, bool)) and str(v):
                facts.append(f"{label}: {v}")
            elif isinstance(v, list) and v:
                facts.append(f"{label}: {', '.join(str(x) for x in v[:3])}")
            elif isinstance(v, dict) and v:
                sub_parts = [f"{_clean_service_name(str(sk))}: {sv}" for sk, sv in list(v.items())[:3] if sv is not None]
                if sub_parts:
                    facts.append(", ".join(sub_parts))

        perf_anchor = _merchant_perf_anchor(merchant)
        offer_note = f" alongside your active '{offer_title}'" if offer_title else ""
        if facts:
            fact_txt = ", ".join(facts[:4])
            perf_clause = f" ({perf_anchor} in 30d)" if perf_anchor else ""
            body = (
                f"{salutation}, update on {plain_topic} for {biz_loc}{perf_clause}: {fact_txt}. "
                f"Want me to draft a tailored update{offer_note} today?"
            )
        else:
            base_anchor = perf_anchor or _peer_comparison_snippet(merchant, category)
            body = (
                f"{salutation}, quick check on {plain_topic} for {biz_loc} — your profile is at {base_anchor}{offer_note}. "
                f"Want me to draft a crisp update for your profile today?"
            )
        cta = "binary_yes_no"
        rationale = f"Dynamic composition for '{kind}' framed in plain language ('{plain_topic}') and grounded in {biz_loc} metrics."

    body = _enforce_taboos(_strip_urls(body), category)
    return {
        "body": body,
        "cta": cta,
        "send_as": "vera",
        "suppression_key": suppression_key,
        "rationale": rationale,
    }


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compose a deterministic Vera or merchant-on-behalf message from the 4 contexts.

    Returns dict with keys: body, cta, send_as, suppression_key, rationale.
    """
    category = category or {}
    merchant = merchant or {}
    trigger = trigger or {}

    kind = trigger.get("kind", "update")
    mid = merchant.get("merchant_id") or trigger.get("merchant_id") or "unknown"
    cid = (customer or {}).get("customer_id") or trigger.get("customer_id")
    suppression_key = trigger.get("suppression_key") or f"{kind}:{mid}:{cid or 'merchant'}"

    if customer is not None:
        return _compose_customer(category, merchant, trigger, customer, suppression_key)
    if trigger.get("scope") == "customer":
        return _suppress("merchant_on_behalf", suppression_key, "Customer-scoped trigger missing CustomerContext")
    return _compose_merchant(category, merchant, trigger, suppression_key)


# =============================================================================
# TEMPLATE PARAMS & CONVERSATION ID HELPERS
# =============================================================================


def _build_template_info(
    composed: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]],
) -> tuple[str, list[str]]:
    kind = trigger.get("kind", "generic")
    biz_name = (merchant.get("identity") or {}).get("name", "Merchant")
    salutation = (merchant.get("identity") or {}).get("owner_first_name") or biz_name
    prefix = "merchant" if composed["send_as"] == "merchant_on_behalf" else "vera"
    template_name = f"{prefix}_{kind}_v1"
    recipient = ((customer or {}).get("identity") or {}).get("name") or salutation
    # Split body into up to 3 clean template parameters without breaking on "Dr." / "Mr."
    body = composed["body"]
    protected = re.sub(r"\b(Dr|Mr|Mrs|Ms)\.", r"\1<DOT>", body)
    sentences = [s.replace("<DOT>", ".").strip() for s in re.split(r"(?<=[.!?])\s+", protected) if s.strip()]
    param1 = recipient
    param2 = sentences[0] if sentences else body[:120]
    param3 = " ".join(sentences[1:]) if len(sentences) > 1 else composed["cta"]
    return template_name, [param1, param2, param3]


def _make_conversation_id(merchant_id: str, trigger_id: str, customer_id: Optional[str], existing: dict) -> str:
    base = f"conv_{customer_id or merchant_id}_{trigger_id}"
    base = re.sub(r"[^a-zA-Z0-9_]", "_", base)[:64]
    cid = base
    idx = 2
    while cid in existing:
        cid = f"{base[:58]}_{idx}"
        idx += 1
    return cid


# =============================================================================
# SQLITE PERSISTENCE & FASTAPI APPLICATION
# =============================================================================

START_TIME = time.time()
STATE_LOCK = threading.RLock()

contexts: dict[tuple[str, str], dict[str, Any]] = {}  # (scope, context_id) -> {version, payload, delivered_at}
conversations: dict[str, ConversationState] = {}
suppressed_keys: set[str] = set()
opted_out_merchants: set[str] = set()
merchant_auto_reply_counts: dict[str, int] = {}

_db_conn: Optional[sqlite3.Connection] = None


def _get_db() -> sqlite3.Connection:
    global _db_conn
    if _db_conn is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        _db_conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        _db_conn.execute("PRAGMA journal_mode=WAL;")
        _db_conn.execute("PRAGMA synchronous=NORMAL;")
        _db_conn.execute(
            "CREATE TABLE IF NOT EXISTS contexts ("
            "scope TEXT NOT NULL, context_id TEXT NOT NULL, version INTEGER NOT NULL, "
            "payload_json TEXT NOT NULL, delivered_at TEXT NOT NULL, "
            "PRIMARY KEY (scope, context_id))"
        )
        _db_conn.execute(
            "CREATE TABLE IF NOT EXISTS conversations ("
            "conversation_id TEXT PRIMARY KEY, state_json TEXT NOT NULL)"
        )
        _db_conn.execute(
            "CREATE TABLE IF NOT EXISTS flags ("
            "kind TEXT NOT NULL, key TEXT NOT NULL, PRIMARY KEY (kind, key))"
        )
        _db_conn.execute(
            "CREATE TABLE IF NOT EXISTS auto_counts ("
            "merchant_id TEXT PRIMARY KEY, count INTEGER NOT NULL)"
        )
        _db_conn.commit()
    return _db_conn


def reload_state_from_db() -> None:
    """Load persisted contexts, conversations, and suppression flags into memory."""
    conn = _get_db()
    contexts.clear()
    conversations.clear()
    suppressed_keys.clear()
    opted_out_merchants.clear()
    merchant_auto_reply_counts.clear()

    for scope, cid, ver, pjson, delivered in conn.execute(
        "SELECT scope, context_id, version, payload_json, delivered_at FROM contexts"
    ):
        contexts[(scope, cid)] = {
            "version": ver,
            "payload": json.loads(pjson),
            "delivered_at": delivered,
        }

    for conv_id, sjson in conn.execute("SELECT conversation_id, state_json FROM conversations"):
        data = json.loads(sjson)
        conversations[conv_id] = ConversationState(**data)

    for kind, key in conn.execute("SELECT kind, key FROM flags"):
        if kind == "suppressed":
            suppressed_keys.add(key)
        elif kind == "opted_out":
            opted_out_merchants.add(key)

    for mid, cnt in conn.execute("SELECT merchant_id, count FROM auto_counts"):
        merchant_auto_reply_counts[mid] = cnt


def _db_save_context(scope: str, context_id: str, version: int, payload: dict[str, Any], delivered_at: str) -> None:
    conn = _get_db()
    conn.execute(
        "INSERT OR REPLACE INTO contexts (scope, context_id, version, payload_json, delivered_at) VALUES (?, ?, ?, ?, ?)",
        (scope, context_id, version, json.dumps(payload, ensure_ascii=False), delivered_at),
    )
    conn.commit()


def _db_save_conversation(state: ConversationState) -> None:
    conn = _get_db()
    conn.execute(
        "INSERT OR REPLACE INTO conversations (conversation_id, state_json) VALUES (?, ?)",
        (state.conversation_id, json.dumps(asdict(state), ensure_ascii=False)),
    )
    conn.commit()


def _db_save_flag(kind: str, key: str) -> None:
    conn = _get_db()
    conn.execute("INSERT OR IGNORE INTO flags (kind, key) VALUES (?, ?)", (kind, key))
    conn.commit()


def _db_save_auto_count(merchant_id: str, count: int) -> None:
    conn = _get_db()
    conn.execute("INSERT OR REPLACE INTO auto_counts (merchant_id, count) VALUES (?, ?)", (merchant_id, count))
    conn.commit()


def _db_wipe_all() -> None:
    conn = _get_db()
    conn.execute("DELETE FROM contexts")
    conn.execute("DELETE FROM conversations")
    conn.execute("DELETE FROM flags")
    conn.execute("DELETE FROM auto_counts")
    conn.commit()


def close_db() -> None:
    global _db_conn
    if _db_conn is not None:
        _db_conn.close()
        _db_conn = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    with STATE_LOCK:
        reload_state_from_db()
    yield
    close_db()


app = FastAPI(title="Vera AI Engagement Bot", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def limit_payload_size(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_CONTEXT_BYTES:
        return JSONResponse(
            status_code=413,
            content={"accepted": False, "reason": "payload_too_large", "max_bytes": MAX_CONTEXT_BYTES},
        )
    if request.method in ("POST", "PUT", "PATCH"):
        raw_body = await request.body()
        if len(raw_body) > MAX_CONTEXT_BYTES:
            return JSONResponse(
                status_code=413,
                content={"accepted": False, "reason": "payload_too_large", "max_bytes": MAX_CONTEXT_BYTES},
            )
    return await call_next(request)


class CtxBody(BaseModel):
    scope: str
    context_id: str
    version: int = Field(..., ge=0)
    payload: dict[str, Any]
    delivered_at: str


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int = 1


@app.get("/v1/healthz")
@app.get("/healthz")
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for scope, _ in list(contexts.keys()):
        counts[scope] = counts.get(scope, 0) + 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": counts,
    }


@app.get("/v1/metadata")
async def metadata():
    members_raw = os.environ.get("VERA_TEAM_MEMBERS", "").strip()
    members = [m.strip() for m in members_raw.split(",") if m.strip()] if members_raw else list(DEFAULT_TEAM_MEMBERS)
    return {
        "team_name": os.environ.get("VERA_TEAM_NAME", DEFAULT_TEAM_NAME),
        "team_members": members,
        "model": "deterministic-rules-v1",
        "approach": "Deterministic 4-context signal selector with category-voiced templates, consent enforcement, SQLite persistence, and stateful multi-turn routing",
        "contact_email": os.environ.get("VERA_CONTACT_EMAIL", DEFAULT_CONTACT_EMAIL),
        "version": "1.0.0",
        "submitted_at": "2026-12-15T00:00:00Z",
    }


@app.post("/v1/context")
async def push_context(body: CtxBody):
    if body.scope not in VALID_SCOPES:
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_scope", "details": f"Unsupported scope '{body.scope}'"},
        )

    key = (body.scope, body.context_id)
    with STATE_LOCK:
        cur = contexts.get(key)
        if cur and cur["version"] >= body.version:
            return JSONResponse(
                status_code=409,
                content={"accepted": False, "reason": "stale_version", "current_version": cur["version"]},
            )
        contexts[key] = {
            "version": body.version,
            "payload": body.payload,
            "delivered_at": body.delivered_at,
        }
        _db_save_context(body.scope, body.context_id, body.version, body.payload, body.delivered_at)
    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": _utc_now_iso(),
    }


@app.post("/v1/tick")
async def tick(body: TickBody):
    actions: list[dict[str, Any]] = []
    seen_targets_in_tick: set[tuple[str, Optional[str]]] = set()

    with STATE_LOCK:
        candidates: list[tuple[int, str, dict[str, Any]]] = []
        for trg_id in body.available_triggers:
            trg_entry = contexts.get(("trigger", trg_id))
            if not trg_entry:
                continue
            trg = trg_entry["payload"]
            candidates.append((int(trg.get("urgency", 1)), trg_id, trg))
        candidates.sort(key=lambda x: x[0], reverse=True)

        for _, trg_id, trg in candidates:
            if len(actions) >= MAX_ACTIONS_PER_TICK:
                break

            t_payload = trg.get("payload") or {}
            merchant_id = trg.get("merchant_id") or t_payload.get("merchant_id")
            customer_id = trg.get("customer_id") or t_payload.get("customer_id")
            if not merchant_id:
                continue

            if merchant_id in opted_out_merchants:
                continue

            skey = trg.get("suppression_key") or f"{trg.get('kind', 'update')}:{merchant_id}:{customer_id or 'merchant'}"
            if skey in suppressed_keys:
                continue

            if (merchant_id, customer_id) in seen_targets_in_tick:
                continue

            m_entry = contexts.get(("merchant", merchant_id))
            if not m_entry:
                continue
            merchant = m_entry["payload"]
            cat_slug = merchant.get("category_slug") or t_payload.get("category")
            c_entry = contexts.get(("category", cat_slug)) if cat_slug else None
            if not c_entry:
                continue
            category = c_entry["payload"]

            customer = None
            if customer_id:
                cust_entry = contexts.get(("customer", customer_id))
                if not cust_entry:
                    continue
                customer = cust_entry["payload"]

            composed = compose(category, merchant, trg, customer)
            if not composed.get("body"):
                continue

            conv_id = _make_conversation_id(merchant_id, trg_id, customer_id, conversations)
            template_name, template_params = _build_template_info(composed, merchant, trg, customer)

            suppressed_keys.add(composed["suppression_key"])
            _db_save_flag("suppressed", composed["suppression_key"])
            seen_targets_in_tick.add((merchant_id, customer_id))

            conv_state = ConversationState(
                conversation_id=conv_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                send_as=composed["send_as"],
                trigger_id=trg_id,
                trigger_kind=trg.get("kind"),
                category=category,
                merchant=merchant,
                trigger=trg,
                customer=customer,
                history=[{"from": "bot", "body": composed["body"], "turn": 1}],
                sent_bodies=[composed["body"]],
                last_cta=composed["cta"],
                suppression_key=composed["suppression_key"],
                turn_count=1,
            )
            conversations[conv_id] = conv_state
            _db_save_conversation(conv_state)

            actions.append({
                "conversation_id": conv_id,
                "merchant_id": merchant_id,
                "customer_id": customer_id,
                "send_as": composed["send_as"],
                "trigger_id": trg_id,
                "template_name": template_name,
                "template_params": template_params,
                "body": composed["body"],
                "cta": composed["cta"],
                "suppression_key": composed["suppression_key"],
                "rationale": composed["rationale"],
            })

    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    with STATE_LOCK:
        state = conversations.get(body.conversation_id)
        merchant = (contexts.get(("merchant", body.merchant_id)) or {}).get("payload") if body.merchant_id else None
        customer = (contexts.get(("customer", body.customer_id)) or {}).get("payload") if body.customer_id else None
        cat_slug = (merchant or {}).get("category_slug")
        category = (contexts.get(("category", cat_slug)) or {}).get("payload") if cat_slug else None

        if state is None:
            state = ConversationState(
                conversation_id=body.conversation_id,
                merchant_id=body.merchant_id,
                customer_id=body.customer_id,
                send_as="merchant_on_behalf" if body.from_role == "customer" else "vera",
                category=category,
                merchant=merchant,
                customer=customer,
            )
            conversations[body.conversation_id] = state
        else:
            if merchant:
                state.merchant = merchant
            if category:
                state.category = category
            if customer:
                state.customer = customer

        if state.status == "ended":
            return {"action": "end", "rationale": "Conversation was already closed."}

        mid = body.merchant_id or state.merchant_id or ""
        m_auto_count = merchant_auto_reply_counts.get(mid, 0)
        is_stop, is_hostile = _is_stop_or_hostile(body.message)
        was_auto = _is_auto_reply(body.message, state, m_auto_count)

        result = respond(
            state,
            body.message,
            merchant_auto_count=m_auto_count,
            turn_number=body.turn_number,
        )

        if was_auto and mid:
            merchant_auto_reply_counts[mid] = m_auto_count + 1
            _db_save_auto_count(mid, m_auto_count + 1)
        if (is_stop or is_hostile) and mid and body.from_role == "merchant":
            opted_out_merchants.add(mid)
            _db_save_flag("opted_out", mid)

        _db_save_conversation(state)
        return result


@app.post("/v1/teardown")
async def teardown():
    with STATE_LOCK:
        contexts.clear()
        conversations.clear()
        suppressed_keys.clear()
        opted_out_merchants.clear()
        merchant_auto_reply_counts.clear()
        _db_wipe_all()
    return {"wiped": True, "timestamp": _utc_now_iso()}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
