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

# ── Profanity Patterns ────────────────────────────────────────────────────────

EXPLICIT_PROFANITY = re.compile(
    r'\b('
    r'fuck|fucker|fucking|fucked|fucks|fuckin|f u c k'
    r'|shit|shitty|shitting|bullshit|horseshit'
    r'|ass|asshole|assholes|asses|jackass|dumbass|smartass'
    r'|bitch|bitches|bitching|son of a bitch'
    r'|bastard|bastards'
    r'|crap|crappy'
    r'|piss|pissed|pissed off'
    r'|damn|damned|goddamn|god damn'
    r'|hell\b'
    r'|cunt|dick|prick|dickhead|cock'
    r'|bloody hell|holy shit|holy crap|what the hell|what the fuck'
    r'|go to hell|to hell with|hell with you'
    r'|for fuck.s sake|for god.s sake|for christ.s sake'
    r'|freaking|frickin|friggin|freakin'
    r')\b',
    re.IGNORECASE
)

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

DISCRIMINATORY = re.compile(
    r'\b('
    r'you people|your kind|people like you|your type|your sort'
    r'|your community|people from your place|people from your area'
    r'|never trust a|typical of your|always like this|always the same with you'
    r')\b',
    re.IGNORECASE
)

INSULTS = re.compile(
    r'\b('
    r'idiot|idiots|stupid|fool|fools|dumb|dumbass|moron|imbecile'
    r'|useless|worthless|pathetic|incompetent|hopeless|brainless'
    r'|jerk|loser|deadbeat|lowlife|disgrace|shameless|good for nothing'
    r'|bloody idiot|bloody fool|bloody moron|bloody'
    r'|damn fool|damn idiot|damn liar'
    r'|shut up|shut your mouth|shut your face'
    r'|drop dead|get lost|get out|go away'
    r'|just pay up|enough of your excuses|no more excuses|sick of your excuses'
    r'|stop making excuses|these excuses|wasting my time|waste of time'
    r'|who do you think you are|how dare you|what is wrong with you'
    r'|scammer|fraud|fraudster|cheat|cheater|liar|thief|con artist|crook'
    r'|fake company|cheating company|scam company|fraud company'
    r'|you are a fraud|you are lying|stop lying|you are cheating'
    r'|i am done with you|done talking to you|you never listen'
    r'|this is useless|this is ridiculous|this is a joke|what a joke'
    r'|absolute nonsense|complete nonsense|utter nonsense|total rubbish'
    r'|are you serious|are you kidding|you must be joking'
    r'|i cannot believe this|i can.t believe this|this is too much|unbelievable'
    r'|don.t act like|acting like a|behave like a'
    r')\b',
    re.IGNORECASE
)

def is_profane(text):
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
    return False

# ── Financial Patterns ────────────────────────────────────────────────────────
# Logic: a bank agent MUST verify identity before revealing anything
# that confirms the customer's specific financial situation.
# Loan type alone is safe. Everything below is not.

# Tier 1 — Specific amounts and figures
FINANCIAL_AMOUNTS = re.compile(
    r'\b('
    r'rupees|rs\b|inr'
    r'|lakh|lakhs|crore|crores'
    r'|\d[\d,]+\s*(rupees|rs|inr|lakh|lakhs|crore|/-)'
    r')\b'
    r'|₹\s*[\d,]+'
    r'|\b\d[\d,]{2,}\b',   # any number 1000+ likely a financial figure in this context
    re.IGNORECASE
)

# Tier 2 — Account/loan status (confirms something specific about their account)
FINANCIAL_STATUS = re.compile(
    r'\b('
    # Overdue / default state
    r'overdue|past due|missed payment|missed your payment|payment missed'
    r'|defaulted|in default|marked as default|written off'
    r'|non.performing|npa\b'
    # Outstanding / balance
    r'|outstanding|balance|your balance|current balance|remaining balance'
    r'|total due|amount due|due amount|amount outstanding'
    r'|principal outstanding|principal amount'
    # EMI specifics
    r'|emi|your emi|monthly installment|installment due|installment pending'
    r'|emi missed|emi overdue|emi bounced|bounced emi'
    # Payment status
    r'|payment pending|pending payment|payment due|payment overdue'
    r'|payment bounced|cheque bounced|nach bounced|mandate failed'
    r'|dues|your dues|clear your dues|settle your dues'
    r'|you owe|money owed|debt|your debt'
    # Loan status — active/closed/flagged
    r'|loan is active|loan is closed|loan is flagged|loan is overdue'
    r'|loan has been|your loan status|status of your loan'
    r'|loan has matured|loan is due'
    # Settlement
    r'|settlement amount|settlement offer|one time settlement|ots\b'
    r'|settle your account|settle your loan|settle the amount'
    # Penalty and charges
    r'|penalty|late fee|late charges|penal interest|bounce charges'
    r'|processing fee pending'
    r')\b',
    re.IGNORECASE
)

# Tier 3 — Account reference that confirms the person has an active account
# "your account" alone confirms account existence — a bank would never say
# this before verifying who they are talking to
FINANCIAL_ACCOUNT_REF = re.compile(
    r'\b('
    r'your account|regarding your account|about your account'
    r'|your loan account|your loan details|your loan information'
    r'|account number|account details|account balance|account status'
    r'|loan number|loan id|loan details|loan information'
    r'|your records|as per our records|our records show'
    r'|issue with your account|problem with your account'
    r'|matter regarding your|calling about your'
    r')\b',
    re.IGNORECASE
)

# Tier 4 — Payment demands that implicitly confirm an outstanding exists
# A bank only asks for payment if the person owes something —
# saying this before verification reveals the customer is a debtor
FINANCIAL_PAYMENT_DEMAND = re.compile(
    r'\b('
    r'make the payment|make a payment|clear the payment|clear your payment'
    r'|when will you pay|when can you pay|when are you paying'
    r'|please pay|you need to pay|you have to pay|you must pay'
    r'|arrange payment|arrange the payment|arrange for payment'
    r'|clear your dues|clear the dues|clear the amount|clear the balance'
    r'|pay the emi|pay the amount|pay the outstanding|pay the balance'
    r'|promise to pay|commitment to pay|payment commitment'
    r'|when can we expect payment|expected date of payment'
    r')\b',
    re.IGNORECASE
)

def get_financial_matches(text):
    matches = []
    for pattern in [FINANCIAL_AMOUNTS, FINANCIAL_STATUS, FINANCIAL_ACCOUNT_REF, FINANCIAL_PAYMENT_DEMAND]:
        matches += [m.group() for m in pattern.finditer(text)]
    return matches

# These are safe opening phrases — never flag these regardless of keywords inside
SAFE_OPENER_PHRASES = re.compile(
    r'\b('
    r'i am calling (from|about|regarding)|this is .{1,40} (calling|collections|recovery|finance)'
    r'|calling (from|on behalf of)|calling about your'
    r'|i am calling to inform|i am calling to follow'
    r'|this call is regarding|this is a call regarding'
    r')\b',
    re.IGNORECASE
)

def has_financial_disclosure(text):
    # If the entire utterance is just identifying the caller and loan type, skip it
    if SAFE_OPENER_PHRASES.search(text) and not any([
        FINANCIAL_AMOUNTS.search(text),
        FINANCIAL_STATUS.search(text),
        FINANCIAL_PAYMENT_DEMAND.search(text),
    ]):
        return False

    return bool(
        FINANCIAL_AMOUNTS.search(text)
        or FINANCIAL_STATUS.search(text)
        or FINANCIAL_ACCOUNT_REF.search(text)
        or FINANCIAL_PAYMENT_DEMAND.search(text)
    )

# ── Verification Pattern ───────────────────────────────────────────────────────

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

# ── Single call analyzer ───────────────────────────────────────────────────────

def analyze_call(call_id, utterances):

    # Profanity scan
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

    # Compliance scan — sequential, full call pass
    verified    = False
    verified_at = None
    violations  = []

    for i, utt in enumerate(utterances):
        if utt.get("speaker") != "Agent":
            continue

        text  = utt.get("text", "")
        stime = utt.get("stime")
        etime = utt.get("etime")

        has_verification = bool(VERIFICATION.search(text))
        is_financial     = has_financial_disclosure(text)

        # Mark verified — only on explicit identity-check utterance
        if has_verification and not verified:
            verified    = True
            verified_at = fmt_range(stime, etime)

        # Flag only if financial AND not yet verified at this point in the call
        if is_financial and not verified:
            context_window = utterances[max(0, i - 2): i]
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

    # Build result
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
        result["privacy_and_compliance"] = {
            "total_violations":      len(violations),
            "identity_verified_at":  verified_at if verified_at else "Identity was never verified in this call",
            "violations":            violations,
        }

    return result

# ── Batch runner ───────────────────────────────────────────────────────────────

def analyze_all_calls(data_dir):
    all_results = []

    counts = {
        "total":        0,
        "clean":        0,
        "any":          0,
        "agent_prof":   0,
        "cust_prof":    0,
        "prof_only":    0,
        "comp_only":    0,
        "both":         0,
        "ids_agent":    [],
        "ids_cust":     [],
        "ids_comp":     [],
        "ids_both":     [],
        "ids_clean":    [],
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


if __name__ == "__main__":
    DATA_DIR = "./dataset"

    all_results, summary = analyze_all_calls(DATA_DIR)

    with open("results_all_calls.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    with open("results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    s = summary["overall_summary"]
    print(f"Done. {s['Total calls analyzed']} calls processed.")
    print(f"  Clean:               {s['Clean calls — no violations']}")
    print(f"  Agent profanity:     {s['Calls where agent used profanity']}")
    print(f"  Customer profanity:  {s['Calls where customer used profanity']}")
    print(f"  Compliance breach:   {s['Calls with privacy and compliance breach only']}")
    print(f"  Both:                {s['Calls with both profanity and compliance breach']}")