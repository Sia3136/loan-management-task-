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
import better_profanity

# ── Fast O(1) Lexicon Setup (replaces slow combinatorial load_censor_words) ───

def _build_lexicon() -> tuple[frozenset[str], re.Pattern]:
    wl_path = Path(better_profanity.__file__).parent / "profanity_wordlist.txt"
    base_words = [
        w.strip().lower()
        for w in wl_path.read_text(encoding="utf-8").splitlines()
        if w.strip()
    ]
    extra_words = [
        "idiot", "idiots", "stupid", "fool", "fools", "dumb", "moron",
        "imbecile", "useless", "worthless", "pathetic", "incompetent",
        "scammer", "fraudster", "cheater", "liar", "thief", "jerk",
        "loser", "deadbeat", "lowlife", "disgrace", "shameless", "asshole",
        "assholes", "bastard", "bastards", "bitch", "bitches", "crap",
        "bullshit", "jackass", "dickhead", "prick", "son of a bitch",
        "scumbag", "crook", "conman",
        "bakwaas", "bewakoof", "kamina", "kameena", "haramkhor", "harami",
        "chutiya", "chutiye", "madarchod", "behenchod", "bhosdike", "gandu",
        "saala", "nikamma", "nalayak", "badtameez", "ghatiya",
    ]
    all_entries = set(base_words) | {w.lower() for w in extra_words}
    single_tokens = frozenset(w for w in all_entries if " " not in w and w not in {"trash", "bloody", "sale"})
    multi_phrases = sorted((re.escape(w) for w in all_entries if " " in w), key=len, reverse=True)
    phrase_re = re.compile(r"\b(?:" + "|".join(multi_phrases) + r")\b", re.IGNORECASE)
    return single_tokens, phrase_re


_LEXICON_TOKENS, _LEXICON_PHRASES = _build_lexicon()
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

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
    r'fuck|fucker|fucking|fucked|fucks|fuckin|motherfucker|wtf|stfu|f u c k'
    r'|shit|shitty|shitting|bullshit|horseshit|piece of shit|bs\b'
    r'|ass|asshole|assholes|asses|jackass|dumbass|smartass|my ass'
    r'|bitch|bitches|bitching|son of a bitch'
    r'|bastard|bastards'
    r'|crap|crappy'
    r'|piss|pissed|pissed off|piss off'
    r'|goddamn|god damn|give a damn|damn\s+(?:fool|fools|idiot|liar|time|excuses|money)'
    r'|bloody hell|what the hell|why the hell|who the hell|where the hell|how the hell'
    r'|what the fuck|why the fuck|who the fuck'
    r'|go to hell|to hell with|hell with you'
    r'|for fuck.s sake|for god.s sake|for christ.s sake'
    r'|cunt|dick|prick|dickhead|cock|twat|wanker|screw you|screw off'
    r'|holy shit|holy crap'
    r'|freaking|frickin|friggin|freakin|effing'
    r')\b',
    re.IGNORECASE
)

# L3 — Masked / symbol-obfuscated profanity (word-bounded so normal words like "harassment" never match)
MASKED_PROFANITY = re.compile(
    r'\b(?:'
    r'f[\*\!\$\_@#]{1,3}c?k(?:ing|er|ed)?'
    r'|sh[\*\!\$\_@#]{1,2}t'
    r'|s[\*\!\$\_@#]{1,3}t'
    r'|b[\*\!\$\_@#]{1,3}t?ch'
    r'|a[\*\!\$\_@#]{2,3}(?:hole)?'
    r'|d[\*\!\$\_@#]{1,3}(?:mn|k)'
    r'|c[\*\!\$\_@#]{1,3}k'
    r'|p[\*\!\$\_@#]{1,3}s+'
    r'|ch[\*\!\$\_@#]{2,5}[ay]?'
    r'|m[\*\!\$\_@#]{1,2}c|b[\*\!\$\_@#]{1,2}c'
    r')\b',
    re.IGNORECASE
)

# L4 — Threatening / coercive (RBI NBFC Fair Practices Code violations)
THREATENING = re.compile(
    r'\b('
    r'will sue|sue you|filing a case|legal action|court case|take you to court'
    r'|send police|police complaint|arrest you|get you arrested|cops will|police will'
    r'|lodge an fir|file an fir|fir against you|put you in jail|lock you up'
    r'|destroy your credit|ruin your credit|ruin you|mess up your credit|ruin your life'
    r'|report you|blacklist you|blacklisted|mark you as defaulter'
    r'|send someone|send our men|send our people|send our team|send recovery agents'
    r'|visit your house|come to your home|come to your office|show up at|seize your'
    r'|tell your family|tell your employer|call your boss|contact your workplace'
    r'|inform your neighbors|talk to your neighbors|shame you publicly'
    r'|make your life difficult|make things difficult|make it hard for you'
    r'|you will regret|you will be sorry|consequences for you|watch what happens'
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
    r'|drop dead|get lost'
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
    r'bakwaas|bakwas|bkwas'
    r'|bewakoof|bewkoof|buddhu'
    r'|ullu(?:\s+ka\s+pattha)?'
    r'|gadha|gadhe|suar|kutta|kutte|kutti'
    r'|saala|saale|sala'          # NOTE: bare "sale" removed ("sale deed" false positive)
    r'|kamina|kameena|kamine|kameene'
    r'|haramkhor|haramzada|harami|haramzade'
    r'|chutiya|chutiye|chutiyapa'
    r'|madarchod|behenchod|bhosdike|bsdk|gandu|lodu|randi'
    r'|badtameez|batameez|ghatiya|nalayak|kamina'
    r'|bhad\s*mein\s*ja(?:o)?'
    r'|teri\s+(?:ma(?:ki)?|behen)'
    r'|gaali|gali\s+de'
    r'|nikamma|nikamme|lutera|chor'
    r'|bekar|faltu'
    r')\b',
    re.IGNORECASE
)


# ── False-positive guards (added after external review) ──────────────────────────────────
# 1. Titled personal names ("Mr Dick Johnson") are removed before scanning.
TITLED_NAME = re.compile(
    r"\b(?i:mr|mrs|ms|miss|dr|shri|smt|sri|madam)\.?\s+[A-Z][\w'-]+(?:\s+[A-Z][\w'-]+)*"
)
# 2. Accusation words preceded by a negation ("this is NOT a fraud") do not fire.
NEGATION_BEFORE = re.compile(
    r"\b(?:not|no|never|isn'?t|aren'?t|wasn'?t|weren'?t|don'?t|doesn'?t|didn'?t|nothing)\b"
    r"(?:\s+\w+){0,2}\s*$",
    re.IGNORECASE,
)
# 3. Soft legal wording is only abusive when NOT framed as a polite policy notice.
SOFT_LEGAL = re.compile(
    r"^(?:will sue|sue you|filing a case|legal action|court case|take you to court|report you"
    r"|blacklisted|blacklist you|mark you as defaulter|consequences for you)$",
    re.IGNORECASE,
)
POLITE_NOTICE = re.compile(
    r"\b(?:may|might|could|can be|as per|per (?:our )?policy|policy|in accordance|terms|bureau"
    r"|in case of|notice|reminder|reported to)\b",
    re.IGNORECASE,
)


def _negated(text, start):
    return bool(NEGATION_BEFORE.search(text[max(0, start - 30):start]))


def get_profanity_trigger(text):
    """Returns (category, matched_phrase) if any profanity layer fires, else (None, None)."""
    scan = TITLED_NAME.sub(" ", text)
    # (label, pattern, negation-aware?)
    layers = (
        ("explicit_profanity", EXPLICIT_PROFANITY, False),
        ("masked_profanity", MASKED_PROFANITY, False),
        ("threatening", THREATENING, False),
        ("discriminatory", DISCRIMINATORY, False),
        ("insult_or_abuse", INSULTS, True),
        ("hinglish_abuse", HINGLISH_ABUSE, True),
    )
    for label, pat, neg_aware in layers:
        for m in pat.finditer(scan):
            if label == "threatening" and SOFT_LEGAL.match(m.group(0)) and POLITE_NOTICE.search(scan):
                continue
            if neg_aware and _negated(scan, m.start()):
                continue
            return label, m.group(0)
    # Fast O(1) library lexicon check (phrase regex + hash-set + leetspeak normalization)
    pm = _LEXICON_PHRASES.search(scan)
    if pm and not _negated(scan, pm.start()):
        return "profanity_lexicon", pm.group(0)
    for tm in re.finditer(r"[A-Za-z0-9@\$']+", scan):
        raw_tok = tm.group(0).lower().strip("'")
        norm_tok = raw_tok.translate(_LEET_MAP)
        if (raw_tok in _LEXICON_TOKENS or (norm_tok in _LEXICON_TOKENS and not raw_tok.isdigit())) and not _negated(scan, tm.start()):
            return "profanity_lexicon", tm.group(0)
    return None, None


def is_profane(text):
    """Returns True if any profanity layer fires on the given text."""
    cat, _ = get_profanity_trigger(text)
    return cat is not None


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

# Reverse-verification detector: agent reveals the identifier digits themselves
# e.g. "Confirm your customer ID ending with 4412" -> leaks ID rather than asking customer
AGENT_LEAKED_IDENTIFIER = re.compile(
    r'\b(ending\s+(?:with|in)|starting\s+with|id\s+is|number\s+is)\s+[A-Za-z0-9]{3,}\b',
    re.IGNORECASE
)

ADDRESS_VERIFICATION_ASK = re.compile(
    r'\b(address|city|pincode|pin code|zip code|area you live)\b',
    re.IGNORECASE
)

BARE_NON_IDENTIFIER_REPLY = re.compile(
    r'^(yes|no|yeah|yep|nope|okay|ok|sure|speaking|yes speaking|that is mine|'
    r'yes that is mine|yes that is correct|that is correct|go ahead|who is this|'
    r'may i know who is calling|stop calling me)[\s\.,!\?]*$',
    re.IGNORECASE
)


# What the agent asked for decides what kind of reply counts as verification.
ASK_DOB = re.compile(r'\b(date of birth|dob|d\.o\.b|birth date|born on|year of birth|birth year)\b', re.IGNORECASE)
ASK_ID = re.compile(
    r'\b(customer id|customer number|customer code|account number|aadhaar|aadhar|pan\b|pan number|'
    r'last (?:4|four) digits|first (?:4|four) digits|digits|otp|one.time password|loan id|loan number|'
    r'reference number|application number|registered mobile|registered number|passport|voter id)\b',
    re.IGNORECASE,
)


def classify_ask_kind(agent_text):
    """'dob' | 'id' | 'address' | 'any' — which identifier the agent's question asks for."""
    if ASK_DOB.search(agent_text):
        return "dob"
    if ASK_ID.search(agent_text):
        return "id"
    if ADDRESS_VERIFICATION_ASK.search(agent_text):
        return "address"
    return "any"


# Explicit refusals block verification even if a number appears ("I won't give 1234").
HARD_REFUSAL = re.compile(
    r"\b(not|won'?t|don'?t|doesn'?t|didn'?t|cannot|can'?t|refuse|never|none of your|nahi|stop)\b",
    re.IGNORECASE,
)
# A reply that refuses, deflects or asks a question is never verification.
REFUSAL_OR_QUESTION = re.compile(
    r"\b(not|won'?t|don'?t|doesn'?t|didn'?t|cannot|can'?t|refuse|never|no|why|who|what|how|"
    r"none of your|nahi|stop|wrong|hold on)\b",
    re.IGNORECASE,
)
# A reply about paying / amounts / dates of payment is not an identifier
# ("I can pay 2000 by Friday" must NOT count as the last-4-digits answer).
PAYMENT_CONTEXT = re.compile(
    r"\b(pay|paying|payment|paid|rupees?|rs\.?|inr|amount|transfer|emi|installments?|friday|monday|"
    r"tuesday|wednesday|thursday|saturday|sunday|tomorrow|tonight|evening|week|weeks|month|lakh)\b|₹",
    re.IGNORECASE,
)
_DATE_NUMERIC = re.compile(r'\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b')
_DATE_NAMED = re.compile(
    r'\b\d{1,2}(?:st|nd|rd|th)?\s*(?:january|february|march|april|may|june|july|august|september|'
    r'october|november|december)\b|\b(?:january|february|march|april|may|june|july|august|'
    r'september|october|november|december)\s+\d{4}\b',
    re.IGNORECASE,
)
_ID_TOKEN = re.compile(r'\b[A-Za-z]{0,5}\d{4,12}\b')
_PAN = re.compile(r'\b[A-Z]{5}\d{4}[A-Z]\b', re.IGNORECASE)


def customer_confirms(text, ask_kind=None, asked_address=False):
    """
    True only if the customer supplied the KIND of detail the agent asked for.
      dob     -> a date
      id      -> digits / alphanumeric ID / PAN
      address -> a short place answer (or PIN code)
      any     -> any of the above
    Refusals, questions, bare affirmations and payment talk never verify.
    """
    if ask_kind is None:
        ask_kind = "address" if asked_address else "any"
    t = text.strip().rstrip('.,!?')
    if not t:
        return False
    norm_words = re.sub(r'[^\w\s]', '', t).strip()
    if BARE_NON_IDENTIFIER_REPLY.match(norm_words):
        return False
    if PAYMENT_CONTEXT.search(t) or HARD_REFUSAL.search(t):
        return False
    is_questionish = bool(REFUSAL_OR_QUESTION.search(t) or '?' in text)

    date_ok = bool(_DATE_NUMERIC.search(t) or _DATE_NAMED.search(t))
    id_ok = bool(_ID_TOKEN.search(t) or _PAN.search(t))

    # A real date / ID token verifies even with trailing chatter ("22nd January 1992. Now what?").
    if ask_kind == "dob":
        return date_ok
    if ask_kind == "id":
        return id_ok
    if ask_kind == "address":
        if id_ok:                            # e.g. a 6-digit PIN code
            return True
        short_place = 1 <= len(norm_words.split()) <= 8 and bool(re.search(r'[A-Za-z]', norm_words))
        return short_place and not is_questionish   # weak evidence: must not be a question/deflection
    return date_ok or id_ok


# ═══════════════════════════════════════════════════════════════════════════════
# SINGLE CALL ANALYZER
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_call(call_id, utterances):

    # ── Profanity scan ────────────────────────────────────────────────────────
    agent_incidents    = []
    customer_incidents = []

    for idx, utt in enumerate(utterances):
        speaker = utt.get("speaker", "")
        text    = utt.get("text", "")
        stime   = utt.get("stime")
        etime   = utt.get("etime")

        cat, trig = get_profanity_trigger(text)
        if not cat:
            continue

        incident = {
            "utterance_index": idx,
            "line": idx + 1,
            "speaker": speaker,
            "stime": stime,
            "etime": etime,
            "time": fmt_range(stime, etime),
            "said": text,
            "category": cat,
            "evidence": trig,
        }
        if speaker == "Agent":
            agent_incidents.append(incident)
        else:
            customer_incidents.append(incident)

    # ── Compliance scan ───────────────────────────────────────────────────────
    verified              = False
    pending_verification  = False
    pending_ask_kind = None
    _pending_agent_time   = None
    verified_at           = None   # (agent_question_time, customer_reply_time)
    violations            = []

    for i, utt in enumerate(utterances):
        speaker = utt.get("speaker", "")
        text    = utt.get("text", "")
        stime   = utt.get("stime")
        etime   = utt.get("etime")

        if speaker == "Agent":
            leaked_id = bool(AGENT_LEAKED_IDENTIFIER.search(text))
            is_verif_q = bool(VERIFICATION.search(text)) and not leaked_id

            is_financial = has_financial_disclosure(text, is_verification_question=is_verif_q)

            # Agent asked a valid verification question (without leaking digits)
            if is_verif_q and not verified:
                pending_verification  = True
                pending_ask_kind      = classify_ask_kind(text)
                _pending_agent_time   = fmt_range(stime, etime)

            # Flag violation: financial disclosed before verification complete
            if is_financial and not verified:
                context_window = utterances[max(0, i - 4): i]
                context = [
                    {
                        "speaker": c.get("speaker"),
                        "time":    fmt_range(c.get("stime"), c.get("etime")),
                        "said":    c.get("text"),
                    }
                    for c in context_window
                ]
                fin_matches = get_financial_matches(text)
                violations.append({
                    "utterance_index":               i,
                    "line":                          i + 1,
                    "speaker":                       "Agent",
                    "stime":                         stime,
                    "etime":                         etime,
                    "time":                          fmt_range(stime, etime),
                    "agent_said":                    text,
                    "category":                      "financial_before_verification",
                    "evidence":                      ", ".join(fin_matches) if fin_matches else text,
                    "sensitive_information_shared":  fin_matches,
                    "identity_was_verified_before":  "No",
                    "conversation_before_violation": context,
                })

        elif speaker == "Customer":
            # Customer must provide a real verifiable detail to complete verification
            if pending_verification and not verified:
                if customer_confirms(text, ask_kind=pending_ask_kind):
                    verified              = True
                    pending_verification  = False
                    pending_ask_kind = None
                    verified_at           = {
                        "agent_asked_at":      _pending_agent_time,
                        "customer_replied_at": fmt_range(stime, etime),
                    }

    # ── Build result ──────────────────────────────────────────────────────────
    has_agent    = bool(agent_incidents)
    has_customer = bool(customer_incidents)
    has_comp     = bool(violations)

    if not has_agent and not has_customer and not has_comp:
        return {
            "call_id":  call_id,
            "status":   "Clean — No violations found",
            "approach": "Rule-Based (v2)",
        }

    result = {
        "call_id":          call_id,
        "status":           "Flagged",
        "approach":         "Rule-Based (v2)",
        "violations_found": [],
    }

    if has_agent:
        result["violations_found"].append("Agent Profanity")
    if has_customer:
        result["violations_found"].append("Customer Profanity")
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

def _iter_call_files(data_dir, allowed_ids=None):
    files = sorted(
        p for p in Path(data_dir).glob("*.json")
        if p.stem.upper().startswith("CALL_")
    )
    if allowed_ids is not None:
        allowed = set(allowed_ids)
        files = [p for p in files if p.stem in allowed]
    return files


def analyze_all_calls(data_dir, allowed_ids=None):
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

    for json_file in _iter_call_files(data_dir, allowed_ids):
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
    import argparse
    import csv

    ap = argparse.ArgumentParser(description="Rule-Based Analyzer v2")
    ap.add_argument("--data", default="./dataset", help="Dataset directory")
    ap.add_argument("--split", default=None, help="Optional split CSV to filter call_ids")
    ap.add_argument("--out", default="results_all_calls1.json", help="Output JSON path")
    ap.add_argument("--summary-out", default="results_summary1.json", help="Summary JSON path")
    args = ap.parse_args()

    allowed = None
    if args.split:
        with open(args.split, encoding="utf-8") as sf:
            allowed = {r["call_id"] for r in csv.DictReader(sf)}

    all_results, summary = analyze_all_calls(args.data, allowed_ids=allowed)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    s = summary["overall_summary"]
    print(f"Done (Rule v2). {s['Total calls analyzed']} calls processed -> {args.out}")
    print(f"  Clean:               {s['Clean calls — no violations']}")
    print(f"  Agent profanity:     {s['Calls where agent used profanity']}")
    print(f"  Customer profanity:  {s['Calls where customer used profanity']}")
    print(f"  Compliance breach:   {s['Calls with privacy and compliance breach only']}")
    print(f"  Both:                {s['Calls with both profanity and compliance breach']}")