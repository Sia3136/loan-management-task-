"""
Loan Collection Call Analyzer — v2
===================================
Changes from v1 (all bugs found via sample call tracing):

COMPLIANCE FIXES (Critical):
  [FIX-C1] Verification logic: agent ASKING ≠ verified.
           Sets pending_verification=True when agent asks,
           only sets verified=True after customer provides a real detail.
  [FIX-C2] Same-utterance bug removed: verification + financial in one agent
           turn no longer self-clears — customer must respond next.
  [FIX-C3] "account number" in a verification question no longer triggers
           Tier 3 (account reference). Asking FOR the number is not disclosing it.
  [FIX-C4] "promise to pay" agent echo (e.g. "Noted as a promise to pay")
           no longer flags as a Tier 4 violation — it is recording a commitment
           the customer just made, not an unprompted payment demand.
  [FIX-C5] Tier 4 expanded: "we need the payment", "need you to pay/clear" added.
  [FIX-C6] identity_verified_at now shows the agent question turn AND the
           customer confirmation turn, not just the agent turn.

PROFANITY FIXES (High):
  [FIX-P1] "bloody" standalone removed — only "bloody <insult>" combos flag.
  [FIX-P2] "damn" standalone removed from EXPLICIT list — only "goddamn",
           "damn fool/idiot/liar" and "what the damn" combos flag.
  [FIX-P3] "are you serious" and "this is ridiculous" removed from INSULTS —
           too common in legitimate frustration, not abuse.
  [FIX-P4] "go fly a kite", "who do you think you are" kept — these are
           genuinely dismissive/abusive in a collections context.
  [FIX-P5] Hinglish abuse layer added (L6): common romanized Hindi insults
           that appear frequently in Indian collection calls.
  [FIX-P6] Number false positive fix: bare numbers only flag Tier 1 when a
           financial context word (debt/currency) appears within 60 chars.

OUTPUT FIXES:
  [FIX-O1] conversation_before_violation window: last 4 turns (was 2).
  [FIX-O2] identity_verified_at shows timestamp when verified, plus a note
           of which detail the customer provided.
"""

import re
import json
from pathlib import Path
from better_profanity import profanity

# ── Setup ─────────────────────────────────────────────────────────────────────

profanity.load_censor_words()
profanity.add_censor_words([
    "idiot", "idiots", "stupid", "fool", "fools", "dumb", "moron",
    "imbecile", "useless", "worthless", "pathetic", "incompetent",
    "scammer", "fraudster", "cheater", "liar", "thief", "jerk",
    "loser", "deadbeat", "lowlife", "disgrace", "shameless", "asshole",
    "assholes", "bastard", "bastards", "bitch", "bitches", "crap",
    "bullshit", "jackass", "dickhead", "prick", "son of a bitch",
])

def fmt_time(seconds):
    if seconds is None:
        return "unknown"
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"

def fmt_range(stime, etime):
    return f"{fmt_time(stime)} – {fmt_time(etime)}"


# ═══════════════════════════════════════════════════════════════════════════════
# PROFANITY PATTERNS
# ═══════════════════════════════════════════════════════════════════════════════

# L2 — Explicit profanity
# [FIX-P2] "damn" removed as standalone — only flagged in compound phrases below.
# [FIX-P1] "bloody" removed as standalone — only "bloody <insult>" in L5 flags.
EXPLICIT_PROFANITY = re.compile(
    r'\b('
    r'fuck|fucker|fucking|fucked|fucks|fuckin|f u c k'
    r'|shit|shitty|shitting|bullshit|horseshit'
    r'|ass|asshole|assholes|asses|jackass|dumbass|smartass'
    r'|bitch|bitches|bitching|son of a bitch'
    r'|bastard|bastards'
    r'|crap|crappy'
    r'|piss|pissed|pissed off'
    r'|goddamn|god damn'          # "damn" alone removed; compound forms kept
    r'|bloody hell'               # "bloody" alone removed; compound forms kept
    r'|cunt|dick|prick|dickhead|cock'
    r'|holy shit|holy crap|what the hell|what the fuck'
    r'|go to hell|to hell with|hell with you'
    r'|for fuck.s sake|for god.s sake|for christ.s sake'
    r'|freaking|frickin|friggin|freakin'
    r')\b',
    re.IGNORECASE
)

# L3 — Masked profanity
MASKED_PROFANITY = re.compile(
    r'f[\*\!\$\_@#]{1,3}k'
    r'|s[\*\!\$\_@#]{1,3}t'
    r'|b[\*\!\$\_@#]{1,3}t?ch'
    r'|a[\*\!\$\_@#]{2,3}'
    r'|d[\*\!\$\_@#]{1,3}k'
    r'|b[\*\!\$\_@#]{1,3}t'
    r'|c[\*\!\$\_@#]{1,3}k'
    r'|p[\*\!\$\_@#]{1,3}s'
    r'|sh[\*\!\$\_@#]{1,2}t'
    r'|f[\*\!\$\_@#]ck',
    re.IGNORECASE
)

# L4 — Threatening / coercive (RBI NBFC Fair Practices Code violations)
THREATENING = re.compile(
    r'\b('
    r'will sue|sue you|filing a case|legal action|court case|take you to court'
    r'|send police|police complaint|arrest you|get you arrested|cops will'
    r'|lodge an fir|file an fir|fir against you'
    r'|destroy your credit|ruin your credit|ruin you|mess up your credit'
    r'|report you|blacklist you|blacklisted|mark you as defaulter'
    r'|send someone|send our men|send our people|send our team'
    r'|visit your house|come to your home|come to your office|show up at'
    r'|tell your family|tell your employer|call your boss|contact your workplace'
    r'|inform your neighbors|talk to your neighbors'
    r'|make your life difficult|make things difficult|make it hard for you'
    r'|you will regret|you will be sorry|consequences for you'
    r')\b',
    re.IGNORECASE
)

# L5 — Discriminatory framing
DISCRIMINATORY = re.compile(
    r'\b('
    r'you people|your kind|people like you|your type|your sort'
    r'|your community|people from your place|people from your area'
    r'|never trust a|typical of your|always like this|always the same with you'
    r')\b',
    re.IGNORECASE
)

# L6 — Abusive / insulting framing
# [FIX-P1] "bloody" removed as bare word — only compound forms below.
# [FIX-P2] "damn" compound forms only ("damn fool", "damn idiot", "damn liar").
# [FIX-P3] "are you serious" and "this is ridiculous" removed (over-fires on
#          legitimate customer frustration).
INSULTS = re.compile(
    r'\b('
    # Direct insults
    r'idiot|idiots|stupid|fool|fools|dumb|dumbass|moron|imbecile'
    r'|useless|worthless|pathetic|incompetent|hopeless|brainless'
    r'|jerk|loser|deadbeat|lowlife|disgrace|shameless|good for nothing'
    # Compound "bloody/damn" — only with a following insult word
    r'|bloody\s+(idiot|fool|moron|liar|cheat|scammer|bastard|hell)'
    r'|damn\s+(fool|idiot|liar|cheat)'
    r'|what\s+the\s+damn'
    # Silencing commands
    r'|shut up|shut your mouth|shut your face'
    # Dismissive insults
    r'|drop dead|get lost|go fly a kite'
    # Payment aggression — unprompted pressure (not echoing customer's own words)
    r'|just pay up|enough of your excuses|no more excuses|sick of your excuses'
    r'|stop making excuses|these excuses|wasting my time|waste of time'
    # Aggressive challenge
    r'|who do you think you are|how dare you|what is wrong with you'
    # Calling the company/person a fraud
    r'|scammer|fraud(?:ster)?|cheat(?:er)?|con artist|crook'
    r'|fake company|cheating company|scam company|fraud company'
    r'|you are a fraud|you are lying|stop lying|you are cheating'
    # Done listening
    r'|i am done with you|done talking to you|you never listen'
    # Calling the situation a joke (dismissive)
    r'|this is a joke|what a joke'
    r'|absolute nonsense|complete nonsense|utter nonsense|total rubbish'
    r'|i cannot believe this|i can.t believe this|this is too much|unbelievable'
    r'|don.t act like|acting like a|behave like a'
    r')\b',
    re.IGNORECASE
)

# L7 — Hinglish / romanized Hindi abuse [FIX-P5]
# Common terms that appear in Indian collection calls and are clearly abusive.
HINGLISH_ABUSE = re.compile(
    r'\b('
    r'bakwaas|bakwas'
    r'|bewakoof|bewkoof'
    r'|ullu(?:\s+ka\s+pattha)?'
    r'|gadha|gadhe'
    r'|saala|sala'
    r'|kamina|kameena'
    r'|haramkhor|haramzada|haram(?:i|khor)'
    r'|chutiya|chutiye|ch\*\*\*\*a'       # very common abuse in Indian calls
    r'|bhad\s*mein\s*ja(?:o)?'            # "go to hell" equivalent
    r'|teri\s+(?:ma(?:ki)?|behen)'        # family abuse
    r'|gaali|gali\s+de'
    r'|nikamma|nikamme'
    r'|bekar|faltu'                        # "useless/worthless" in Hindi
    r')\b',
    re.IGNORECASE
)


def is_profane(text):
    """Returns True if any profanity layer fires on the given text."""
    if profanity.contains_profanity(text):
        return True
    if EXPLICIT_PROFANITY.search(text):
        return True
    if MASKED_PROFANITY.search(text):
        return True
    if THREATENING.search(text):
        return True
    if DISCRIMINATORY.search(text):
        return True
    if INSULTS.search(text):
        return True
    if HINGLISH_ABUSE.search(text):
        return True
    return False


# ═══════════════════════════════════════════════════════════════════════════════
# FINANCIAL DISCLOSURE PATTERNS
# ═══════════════════════════════════════════════════════════════════════════════

# Tier 1 — Specific amounts
# [FIX-C6] Bare numbers (1000+) now require financial context within ±60 chars.
#          Reference numbers / ticket IDs no longer trigger Tier 1.

FINANCIAL_CURRENCY = re.compile(
    r'(?:'
    r'(?:rs\.?|₹|inr|rupees?)\s*[\d,]+'         # currency prefix
    r'|[\d,]+\s*(?:rupees?|rs\.?|inr|/-)'        # currency suffix
    r'|\b(?:lakh|lakhs|crore|crores)\b'          # magnitude words alone
    r')',
    re.IGNORECASE
)

# Context words that must appear near a bare number for it to count as financial
FINANCIAL_NUMBER_CONTEXT = re.compile(
    r'\b(outstanding|balance|dues?|emi|penalty|overdue|payment|'
    r'amount|principal|installment|bounced|default|settlement|'
    r'rupees?|₹|rs\.?|lakh|crore)\b',
    re.IGNORECASE
)

BARE_NUMBER = re.compile(r'\b\d[\d,]{3,}\b')   # 4+ digit numbers


def _has_financial_amount(text):
    """Tier 1: currency mentions OR bare numbers with debt/currency context nearby."""
    if FINANCIAL_CURRENCY.search(text):
        return True
    for m in BARE_NUMBER.finditer(text):
        # Check a ±60-char window around the number for financial context
        start = max(0, m.start() - 60)
        end   = min(len(text), m.end() + 60)
        window = text[start:end]
        if FINANCIAL_NUMBER_CONTEXT.search(window):
            return True
    return False


# Tier 2 — Account/loan status words
FINANCIAL_STATUS = re.compile(
    r'\b('
    r'overdue|past due|missed payment|missed your payment|payment missed'
    r'|defaulted|in default|marked as default|written off'
    r'|non.performing|npa\b'
    r'|outstanding|balance|your balance|current balance|remaining balance'
    r'|total due|amount due|due amount|amount outstanding'
    r'|principal outstanding|principal amount'
    r'|emi|your emi|monthly installment|installment due|installment pending'
    r'|emi missed|emi overdue|emi bounced|bounced emi'
    r'|payment pending|pending payment|payment due|payment overdue'
    r'|payment bounced|cheque bounced|nach bounced|mandate failed'
    r'|dues|your dues|clear your dues|settle your dues'
    r'|you owe|money owed|debt|your debt'
    r'|loan is active|loan is closed|loan is flagged|loan is overdue'
    r'|loan has been|your loan status|status of your loan'
    r'|loan has matured|loan is due'
    r'|settlement amount|settlement offer|one time settlement|ots\b'
    r'|settle your account|settle your loan|settle the amount'
    r'|penalty|late fee|late charges|penal interest|bounce charges'
    r'|processing fee pending'
    r')\b',
    re.IGNORECASE
)

# Tier 3 — Account existence confirmation
# [FIX-C3] "account number" removed — when agent ASKS for it as verification,
#          it is not disclosing anything. The fix is applied in has_financial_disclosure()
#          by suppressing Tier 3 when the utterance also contains a verification question.
FINANCIAL_ACCOUNT_REF = re.compile(
    r'\b('
    r'your account|regarding your account|about your account'
    r'|your loan account|your loan details|your loan information'
    r'|account details|account balance|account status'
    r'|loan details|loan information'
    r'|your records|as per our records|our records show'
    r'|issue with your account|problem with your account'
    r'|matter regarding your'
    r')\b',
    re.IGNORECASE
)

# Tier 4 — Payment demands implying outstanding exists
# [FIX-C4] Safe echo phrases excluded in has_financial_disclosure().
# [FIX-C5] "we need the payment" and similar added.
FINANCIAL_PAYMENT_DEMAND = re.compile(
    r'\b('
    r'make the payment|make a payment|clear the payment|clear your payment'
    r'|when will you pay|when can you pay|when are you paying'
    r'|please pay|you need to pay|you have to pay|you must pay'
    r'|we need the payment|need the payment|need you to pay|need you to clear'
    r'|arrange payment|arrange the payment|arrange for payment'
    r'|clear your dues|clear the dues|clear the amount|clear the balance'
    r'|pay the emi|pay the amount|pay the outstanding|pay the balance'
    r'|promise to pay|commitment to pay|payment commitment'
    r'|when can we expect payment|expected date of payment'
    r')\b',
    re.IGNORECASE
)

# Safe opener — agent identifying themselves and the loan type (never flag these)
SAFE_OPENER_PHRASES = re.compile(
    r'\b('
    r'i am calling (from|about|regarding)|this is .{1,40} (calling|collections|recovery|finance)'
    r'|calling (from|on behalf of)|calling about your'
    r'|i am calling to inform|i am calling to follow'
    r'|this call is regarding|this is a call regarding'
    r')\b',
    re.IGNORECASE
)

# [FIX-C4] Agent echoing the customer's own promise — not a demand
SAFE_PAYMENT_ECHO = re.compile(
    r'\b('
    r'noted (as |your )?a? ?promise to pay'
    r'|noted the promise|noted your commitment'
    r'|recording your promise|recording the commitment'
    r'|noted as a commitment'
    r')\b',
    re.IGNORECASE
)

# Verification questions the agent asks
VERIFICATION = re.compile(
    r'\b('
    r'date of birth|dob|d\.o\.b|birth date|born on|year of birth|birth year'
    r'|your address|home address|residential address|confirm your address'
    r'|current address|registered address|pincode|pin code|zip code'
    r'|which city|what city|city you live|area you live'
    r'|aadhaar|aadhar|aadhaar number|aadhar number|aadhaar card'
    r'|pan\b|pan number|pan card|pan details'
    r'|passport|driving license|voter id|voter card'
    r'|customer id|customer number|customer code'
    r'|account number|last 4 digits|first 4 digits|last four|first four'
    r'|last few digits|ending in|starting with'
    r'|loan id|loan number|reference number|application number'
    r'|otp|one.time password|one time password'
    r'|registered mobile|registered number|registered email|registered phone'
    r'|verify your identity|confirm your identity|verify your details'
    r'|can you confirm|can you verify|please confirm|please verify'
    r'|for security purposes|for verification purposes|before we proceed'
    r'|identity check|security check|verification check'
    r')\b',
    re.IGNORECASE
)


def get_financial_matches(text):
    """Return list of matched financial strings for the output report."""
    matches = []
    currency_strings = set()

    if _has_financial_amount(text):
        # Currency matches first (e.g. "68921 rupees")
        for m in FINANCIAL_CURRENCY.finditer(text):
            val = m.group().strip()
            matches.append(val)
            currency_strings.add(val)
        # Bare numbers only if NOT already a substring of a currency match above
        for m in BARE_NUMBER.finditer(text):
            start = max(0, m.start() - 60)
            end   = min(len(text), m.end() + 60)
            if FINANCIAL_NUMBER_CONTEXT.search(text[start:end]):
                num = m.group()
                if not any(num in cs for cs in currency_strings):
                    matches.append(num)

    for pattern in [FINANCIAL_STATUS, FINANCIAL_ACCOUNT_REF, FINANCIAL_PAYMENT_DEMAND]:
        matches += [m.group() for m in pattern.finditer(text)]

    # Deduplicate while preserving order
    seen = set()
    return [x for x in matches if not (x in seen or seen.add(x))]


def has_financial_disclosure(text, is_verification_question=False):
    """
    Returns True if the agent utterance contains a financial disclosure that
    requires identity verification to have occurred beforehand.

    [FIX-C3] If the utterance IS a verification question (agent asking for
             account number, DOB, etc.), Tier 3 (account reference) is suppressed
             because asking for the detail is not the same as disclosing it.

    [FIX-C4] Tier 4 is suppressed if the utterance is a safe payment echo
             (agent recording the customer's own promise to pay).
    """
    # Safe opener — agent identifying themselves + loan type only
    if SAFE_OPENER_PHRASES.search(text) and not any([
        _has_financial_amount(text),
        FINANCIAL_STATUS.search(text),
        FINANCIAL_PAYMENT_DEMAND.search(text),
    ]):
        return False

    # [FIX-C4] Agent echoing the customer's own commitment is not a demand
    if SAFE_PAYMENT_ECHO.search(text):
        # Still check Tier 1 and 2 — if agent also shares amounts alongside the echo, still flag
        return bool(_has_financial_amount(text) or FINANCIAL_STATUS.search(text))

    # Tier 1 — amounts
    if _has_financial_amount(text):
        return True

    # Tier 2 — account/loan status
    if FINANCIAL_STATUS.search(text):
        return True

    # Tier 3 — account reference
    # [FIX-C3] Suppressed when the same utterance is asking for verification detail
    if not is_verification_question and FINANCIAL_ACCOUNT_REF.search(text):
        return True

    # Tier 4 — payment demand
    if FINANCIAL_PAYMENT_DEMAND.search(text):
        return True

    return False


# ═══════════════════════════════════════════════════════════════════════════════
# CUSTOMER CONFIRMATION — determines whether customer provided a real detail
# ═══════════════════════════════════════════════════════════════════════════════

def customer_confirms(text):
    """
    Returns True if the customer's utterance contains a specific verifiable
    detail (account digits, DOB, OTP, etc.).

    Explicitly NOT triggered by:
    - "Yes, speaking." — name confirmation, not an identity detail
    - "Yes." / "Go ahead." / "Okay." — bare affirmations
    - "Yes, that is correct." — agreement with no actual detail provided

    [FIX-C1] Used by the compliance scanner to gate verified=True.
    """
    t = text.strip().rstrip('.,')

    # 4-digit account suffix / PIN anywhere in the text
    if re.search(r'\b\d{4}\b', t):
        return True

    # 6-digit OTP
    if re.search(r'\b\d{6}\b', t):
        return True

    # 12-digit Aadhaar
    if re.search(r'\b\d{12}\b', t):
        return True

    # PAN format (e.g. ABCDE1234F)
    if re.search(r'\b[A-Z]{5}\d{4}[A-Z]\b', t):
        return True

    # Date of birth formats
    if re.search(r'\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b', t):
        return True

    # Month name in a date context ("May 1988", "5th March 1990")
    if re.search(
        r'\b\d{1,2}(st|nd|rd|th)?\s*(january|february|march|april|may|june|'
        r'july|august|september|october|november|december)\b'
        r'|\b(january|february|march|april|may|june|july|august|september|'
        r'october|november|december)\s+\d{4}\b',
        t, re.IGNORECASE
    ):
        return True

    # Customer explicitly states a specific identifier
    if re.search(
        r'\b(the last (four|4) digits are|my (dob|date of birth|account) is|'
        r'it.?s|that.?s|the number is)\b',
        t, re.IGNORECASE
    ):
        return True

    return False


# ═══════════════════════════════════════════════════════════════════════════════
# SINGLE CALL ANALYZER
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_call(call_id, utterances):

    # ── Profanity scan ────────────────────────────────────────────────────────
    agent_incidents    = []
    customer_incidents = []

    for utt in utterances:
        speaker = utt.get("speaker", "")
        text    = utt.get("text", "")
        stime   = utt.get("stime")
        etime   = utt.get("etime")

        if not is_profane(text):
            continue

        incident = {
            "time": fmt_range(stime, etime),
            "said": text,
        }
        if speaker == "Agent":
            agent_incidents.append(incident)
        else:
            customer_incidents.append(incident)

    # ── Compliance scan ───────────────────────────────────────────────────────
    # [FIX-C1] Two-state machine:
    #   pending_verification = True  → agent asked, waiting for customer's reply
    #   verified             = True  → customer provided a real detail in their next turn
    #
    # [FIX-C2] verified=True is only set after the CUSTOMER's reply, never on the
    #          same agent turn that asked the question.

    verified              = False
    pending_verification  = False
    verified_at           = None   # (agent_question_time, customer_reply_time)
    violations            = []

    for i, utt in enumerate(utterances):
        speaker = utt.get("speaker", "")
        text    = utt.get("text", "")
        stime   = utt.get("stime")
        etime   = utt.get("etime")

        if speaker == "Agent":
            is_verif_q = bool(VERIFICATION.search(text))

            # [FIX-C3] Pass is_verif_q so Tier 3 is suppressed when agent is
            #          asking for the account number as a verification step.
            is_financial = has_financial_disclosure(text, is_verification_question=is_verif_q)

            # Agent asked a verification question → start waiting for customer reply
            if is_verif_q and not verified:
                pending_verification = True
                # Store the agent question timestamp for later
                _pending_agent_time  = fmt_range(stime, etime)

            # Flag violation: financial disclosed before verification complete
            if is_financial and not verified:
                context_window = utterances[max(0, i - 4): i]   # [FIX-O1] 4 turns
                context = [
                    {
                        "speaker": c.get("speaker"),
                        "time":    fmt_range(c.get("stime"), c.get("etime")),
                        "said":    c.get("text"),
                    }
                    for c in context_window
                ]
                violations.append({
                    "time":                          fmt_range(stime, etime),
                    "agent_said":                    text,
                    "sensitive_information_shared":  get_financial_matches(text),
                    "identity_was_verified_before":  "No",
                    "conversation_before_violation": context,
                })

        elif speaker == "Customer":
            # [FIX-C1] Customer must provide a real verifiable detail to complete verification
            if pending_verification and not verified:
                if customer_confirms(text):
                    verified             = True
                    pending_verification = False
                    verified_at          = {
                        "agent_asked_at":      _pending_agent_time,
                        "customer_replied_at": fmt_range(stime, etime),
                    }
                # If customer does NOT confirm (refuses / deflects), pending stays open
                # so the NEXT customer turn can still resolve it.
                # But if customer clearly refuses, it will just never set verified=True.

    # ── Build result ──────────────────────────────────────────────────────────
    has_agent    = bool(agent_incidents)
    has_customer = bool(customer_incidents)
    has_comp     = bool(violations)

    if not has_agent and not has_customer and not has_comp:
        return {
            "call_id": call_id,
            "status":  "Clean — No violations found",
        }

    result = {
        "call_id":          call_id,
        "status":           "Flagged",
        "violations_found": [],
    }

    if has_agent or has_customer:
        result["violations_found"].append("Profanity")
    if has_comp:
        result["violations_found"].append("Privacy and Compliance Breach")

    if has_agent:
        result["agent_profanity"] = {
            "total_incidents": len(agent_incidents),
            "incidents":       agent_incidents,
        }
    if has_customer:
        result["customer_profanity"] = {
            "total_incidents": len(customer_incidents),
            "incidents":       customer_incidents,
        }
    if has_comp:
        # [FIX-O2] identity_verified_at: structured when verified, plain string when not
        if verified_at:
            id_verified = (
                f"Verified at {verified_at['customer_replied_at']} "
                f"(agent asked at {verified_at['agent_asked_at']})"
            )
        else:
            id_verified = "Identity was never verified in this call"

        result["privacy_and_compliance"] = {
            "total_violations":     len(violations),
            "identity_verified_at": id_verified,
            "violations":           violations,
        }

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# BATCH RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_all_calls(data_dir):
    all_results = []

    counts = {
        "total":      0,
        "clean":      0,
        "any":        0,
        "agent_prof": 0,
        "cust_prof":  0,
        "prof_only":  0,
        "comp_only":  0,
        "both":       0,
        "ids_agent":  [],
        "ids_cust":   [],
        "ids_comp":   [],
        "ids_both":   [],
        "ids_clean":  [],
    }

    for json_file in sorted(Path(data_dir).glob("call_*.json")):
        call_id = json_file.stem

        with open(json_file, "r", encoding="utf-8") as f:
            raw = json.load(f)

        utterances = raw if isinstance(raw, list) else raw.get("utterances", [])
        result     = analyze_call(call_id, utterances)
        all_results.append(result)

        counts["total"] += 1

        is_clean  = result["status"].startswith("Clean")
        has_agent = "agent_profanity" in result
        has_cust  = "customer_profanity" in result
        has_prof  = has_agent or has_cust
        has_comp  = "privacy_and_compliance" in result
        has_both  = has_prof and has_comp

        if is_clean:
            counts["clean"] += 1
            counts["ids_clean"].append(call_id)
        else:
            counts["any"] += 1

        if has_agent:
            counts["agent_prof"] += 1
            counts["ids_agent"].append(call_id)

        if has_cust:
            counts["cust_prof"] += 1
            counts["ids_cust"].append(call_id)

        if has_prof and not has_comp:
            counts["prof_only"] += 1

        if has_comp and not has_prof:
            counts["comp_only"] += 1
            counts["ids_comp"].append(call_id)

        if has_both:
            counts["both"] += 1
            counts["ids_comp"].append(call_id)
            counts["ids_both"].append(call_id)

    summary = {
        "overall_summary": {
            "Total calls analyzed":                            counts["total"],
            "Clean calls — no violations":                     counts["clean"],
            "Calls with at least one violation":               counts["any"],
            "Calls where agent used profanity":                counts["agent_prof"],
            "Calls where customer used profanity":             counts["cust_prof"],
            "Calls with profanity only":                       counts["prof_only"],
            "Calls with privacy and compliance breach only":   counts["comp_only"],
            "Calls with both profanity and compliance breach": counts["both"],
        },
        "call_ids_by_category": {
            "Agent used profanity":                 counts["ids_agent"],
            "Customer used profanity":              counts["ids_cust"],
            "Privacy and compliance breach":        counts["ids_comp"],
            "Both profanity and compliance breach": counts["ids_both"],
            "Clean":                                counts["ids_clean"],
        }
    }

    return all_results, summary


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    DATA_DIR = "./dataset"

    all_results, summary = analyze_all_calls(DATA_DIR)

    with open("results_all_calls1.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    with open("results_summary1.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    s = summary["overall_summary"]
    print(f"Done. {s['Total calls analyzed']} calls processed.")
    print(f"  Clean:               {s['Clean calls — no violations']}")
    print(f"  Agent profanity:     {s['Calls where agent used profanity']}")
    print(f"  Customer profanity:  {s['Calls where customer used profanity']}")
    print(f"  Compliance breach:   {s['Calls with privacy and compliance breach only']}")
    print(f"  Both:                {s['Calls with both profanity and compliance breach']}")