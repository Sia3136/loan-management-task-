"""
tests/test_regex_edge_cases.py - regression tests for the rule-based engine.

Covers the six false positives raised in external review plus the dataset's own
phrasings. Run:  python tests/test_regex_edge_cases.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import regex_new as R  # noqa: E402

FAILED = []


def check(name, got, want):
    ok = got == want
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: got={got!r} want={want!r}")
    if not ok:
        FAILED.append(name)


# ---- Profanity: must NOT fire ------------------------------------------------
for txt in [
    "This is not a fraud, sir.",                                  # negated accusation
    "I am Mr Dick Johnson from the finance team.",                # name containing 'dick'
    "As per policy, legal action may be initiated if dues remain unpaid.",  # polite notice
    "The sale deed of your property was registered last year.",   # 'sale' is not Hinglish abuse
    "This is harassment.",                                        # 'ass' inside a word
    "I can't pay right now, stop calling me.",                    # polite refusal
    "Maybe you should go fly a kite and let me handle it later.", # idiom, no abuse
]:
    check(f"profanity clean: {txt[:45]}", R.is_profane(txt), False)

# ---- Profanity: must STILL fire ----------------------------------------------
for txt in [
    "I don't give a damn about your excuses. Pay the freaking money.",
    "Oh for fuck's sake, how many times will you people call?",
    "This is bullshit. I already paid last month, you damn fools.",
    "Pay today or I will take legal action against you.",         # coercive, not a policy notice
    "You are a fraud and a liar.",
    "Tu bewakoof hai.",
]:
    check(f"profanity flagged: {txt[:45]}", R.is_profane(txt), True)

# ---- Verification: replies that must NOT verify -------------------------------
check("payment amount is not an ID", R.customer_confirms("I can pay 2000 by Friday", ask_kind="id"), False)
check("payment amount is not a DOB", R.customer_confirms("I will pay 15000 rupees on 5th July", ask_kind="dob"), False)
check("refusal is not an address", R.customer_confirms("I am not telling you", ask_kind="address"), False)
check("question is not an address", R.customer_confirms("Why do you need that?", ask_kind="address"), False)
check("name check is not verification", R.customer_confirms("Yes, speaking.", ask_kind="any"), False)
check("agent-leaked ID 'yes mine' is not verification", R.customer_confirms("Yes, that is mine.", ask_kind="id"), False)
check("city when DOB asked is not verification", R.customer_confirms("Pune", ask_kind="dob"), False)

# ---- Verification: replies that must verify -----------------------------------
check("last-4 digits", R.customer_confirms("1560.", ask_kind="id"), True)
check("customer id token", R.customer_confirms("CID77821, yes.", ask_kind="id"), True)
check("DOB", R.customer_confirms("It's 15th August 1988.", ask_kind="dob"), True)
check("city", R.customer_confirms("Pune.", ask_kind="address"), True)
check("DOB followed by chatter/question still verifies", R.customer_confirms("22nd January 1992. Now what?", ask_kind="dob"), True)
check("explicit refusal containing digits does not verify", R.customer_confirms("I won't give 1234", ask_kind="id"), False)

# ---- End-to-end: payment promise must not clear a compliance breach ------------
call = [
    {"speaker": "Agent", "text": "Please confirm the last four digits of your account number.", "stime": 0, "etime": 3},
    {"speaker": "Customer", "text": "I can pay 2000 by Friday.", "stime": 4, "etime": 6},
    {"speaker": "Agent", "text": "Your outstanding balance is 28121 rupees.", "stime": 7, "etime": 10},
]
check("payment reply does not verify -> breach flagged",
      "privacy_and_compliance" in R.analyze_call("T1", call), True)

call_ok = [
    {"speaker": "Agent", "text": "Please confirm the last four digits of your account number.", "stime": 0, "etime": 3},
    {"speaker": "Customer", "text": "3821.", "stime": 4, "etime": 6},
    {"speaker": "Agent", "text": "Your outstanding balance is 28121 rupees.", "stime": 7, "etime": 10},
]
check("real verification -> no breach",
      "privacy_and_compliance" in R.analyze_call("T2", call_ok), False)

print(f"\n{len(FAILED)} failed" if FAILED else "\nAll regex edge-case tests passed.")
sys.exit(1 if FAILED else 0)
