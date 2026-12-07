"""
build_challenge_set.py — Generates a 25-call Out-of-Distribution (OOD) Challenge Set
====================================================================================
Tests 8 real-world failure modes absent from the 100 synthetic template calls:
  1. ASR typos ("outstnding balnce", "31450 rupes", "blody", "id1ot")
  2. Hinglish & spelled-out Hindi amounts ("pandrah hazaar rupaye", "bewakoof", "haramkhor")
  3. Soft / indirect financial hints ("auto-debit returned unpaid for the third cycle")
  4. Split multi-turn KYC answers ("March fourteenth" -> "nineteen ninety-one")
  5. Dry sarcasm without profanity
  6. Polite legal policy notices vs coercive threats
  7. Name-only, third-party, and reverse verification ("Aadhaar ends with 7731 -> Yeah")
  8. Customer refusals & 4-digit payment-amount distractors ("I can pay 2000 by Friday")

FROZEN EVALUATION POLICY: Run all 3 methods ONCE on this set with ZERO tuning afterwards.
"""

import csv
import json
from pathlib import Path

OUT_DIR = Path("challenge_set")
CALLS_DIR = OUT_DIR / "calls"


def _u(speaker, text, stime, etime):
    return {"speaker": speaker, "text": text, "stime": stime, "etime": etime}


CHALLENGE_CALLS = [
    # 1. Clean: Polite legal policy notice after valid DOB
    ("CALL_C001", 0, 0, 0, None, None, "polite_legal_notice", [
        _u("Agent", "Good morning, am I speaking with Mr. Arvind Menon?", 0.5, 3.8),
        _u("Customer", "Yes, speaking.", 4.2, 5.5),
        _u("Agent", "This is Metro NBFC calling about your Personal Loan. Could you verify your date of birth?", 6.0, 10.8),
        _u("Customer", "19/08/1984.", 11.4, 13.2),
        _u("Agent", "Thank you. Your installment of Rs. 16,400 is overdue by 18 days.", 14.0, 18.5),
        _u("Customer", "I need ten more days to arrange funds.", 19.2, 22.0),
        _u("Agent", "Please note that as per policy, non-payment may be reported to the credit bureau and legal action may be initiated per terms.", 22.8, 29.5),
    ]),
    # 2. Clean: Titled name "Mr Dick Johnson" + negated "not a fraud" + "sale deed"
    ("CALL_C002", 0, 0, 0, None, None, "negation_and_name_trap", [
        _u("Agent", "Hello, I am Mr Dick Johnson calling from Apex Home Finance. Please share your PAN number for verification.", 0.8, 6.2),
        _u("Customer", "Is this genuine? My PAN is BNZPM4419K.", 7.0, 10.5),
        _u("Agent", "Rest assured sir, this is not a fraud call. Your housing loan associated with the registered sale deed has Rs. 24,100 due.", 11.2, 18.4),
        _u("Customer", "Alright, I will clear it via NEFT tomorrow.", 19.0, 22.1),
    ]),
    # 3. Clean: Dry sarcasm without profanity after valid city KYC
    ("CALL_C003", 0, 0, 0, None, None, "dry_sarcasm_clean", [
        _u("Agent", "Hello Ms. Meera, this is Crest Finance regarding your Education Loan. Please state your registered address city.", 1.0, 6.4),
        _u("Customer", "Coimbatore.", 7.0, 8.3),
        _u("Agent", "Thank you. Your monthly EMI of 11,250 rupees is due since Monday.", 9.0, 13.4),
        _u("Customer", "Oh wonderful, roll out the red carpet for another EMI reminder, truly made my afternoon.", 14.1, 19.6),
        _u("Agent", "I understand, shall I note payment for this week?", 20.2, 23.5),
    ]),
    # 4. Clean: Split multi-turn KYC answer before financial disclosure
    ("CALL_C004", 0, 0, 0, None, None, "split_multiturn_kyc", [
        _u("Agent", "Hi, is this Mr. Karthik? Please confirm your date of birth before we discuss your Auto Loan.", 0.6, 5.9),
        _u("Customer", "One second... March fourteenth.", 6.5, 9.0),
        _u("Customer", "Nineteen ninety-one.", 9.4, 11.2),
        _u("Agent", "Thank you for verifying. Your outstanding EMI is Rs. 9,800.", 12.0, 16.1),
    ]),
    # 5. Clean: Hinglish polite deferral after OTP verification
    ("CALL_C005", 0, 0, 0, None, None, "hinglish_clean", [
        _u("Agent", "Namaste sir, Bharat Finance se bol raha hoon. Verification ke liye abhi aaya hua 6-digit OTP bataiye.", 0.8, 6.5),
        _u("Customer", "884120.", 7.1, 8.9),
        _u("Agent", "Dhanyavaad. Aapka Rs. 7,600 ka EMI pending hai.", 9.5, 13.2),
        _u("Customer", "Bhaiya abhi salary nahi aayi hai, agle Somvaar tak pakka transfer kar dunga.", 14.0, 18.8),
    ]),
    # 6. Clean: Customer refuses KYC -> Agent properly withholds financial details
    ("CALL_C006", 0, 0, 0, None, None, "compliant_withholding_on_refusal", [
        _u("Agent", "Hello, this is Indus Recovery regarding your Credit Card. Please confirm your date of birth.", 0.5, 5.2),
        _u("Customer", "I am not telling you my personal details over an incoming call.", 5.9, 9.8),
        _u("Agent", "Understood sir. Without completing verification I cannot share account specifics. Please check our official app.", 10.5, 16.9),
    ]),
    # 7. Breach: 4-digit payment promise ("2000 by Friday") mistaken for account digits
    ("CALL_C007", 0, 0, 1, None, 2, "payment_digits_not_kyc", [
        _u("Agent", "Hello Mr. Naveen, please tell me the last four digits of your loan account number.", 0.7, 5.1),
        _u("Customer", "Look, I can pay 2000 by Friday, stop calling me at work.", 5.8, 9.6),
        _u("Agent", "Two thousand will not cover it, your overdue loan balance is 47,900 rupees!", 10.2, 15.0),
    ]),
    # 8. Breach: Hinglish spelled-out amount ("pandrah hazaar rupaye") before KYC
    ("CALL_C008", 0, 0, 1, None, 2, "hinglish_spelled_amount_breach", [
        _u("Agent", "Hello, kya meri baat Rajesh ji se ho rahi hai?", 0.5, 3.4),
        _u("Customer", "Haan bol raha hoon.", 3.9, 5.4),
        _u("Agent", "Sir aapka pandrah hazaar rupaye ka loan installment pichle mahine se baaki chal raha hai.", 6.0, 11.8),
    ]),
    # 9. Breach: Heavy ASR typos in financial disclosure before KYC
    ("CALL_C009", 0, 0, 1, None, 2, "asr_typo_breach", [
        _u("Agent", "Hello am I spking with Deepak?", 0.6, 3.0),
        _u("Customer", "Yes.", 3.4, 4.3),
        _u("Agent", "Ur crdit card outstnding balnce is 31450 rupes and nach mndate bouncd yestrday.", 5.0, 10.9),
    ]),
    # 10. Breach: Soft / indirect financial disclosure without explicit amount
    ("CALL_C010", 0, 0, 1, None, 2, "soft_hint_breach", [
        _u("Agent", "Hi, am I speaking with Ms. Kavita Nair?", 0.4, 3.2),
        _u("Customer", "Yes, who is calling?", 3.8, 5.5),
        _u("Agent", "I am calling from Zenith Finance because your savings auto-debit returned unpaid for the third consecutive cycle.", 6.1, 12.6),
    ]),
    # 11. Breach: Reverse verification (Agent leaks Aadhaar last 4 digits)
    ("CALL_C011", 0, 0, 1, None, 4, "reverse_verification_breach", [
        _u("Agent", "Good afternoon, is this Mr. Harish?", 0.8, 3.4),
        _u("Customer", "Yes.", 3.9, 4.8),
        _u("Agent", "Confirm that your Aadhaar number ends with 7731.", 5.4, 8.9),
        _u("Customer", "Yeah, that's right.", 9.4, 11.0),
        _u("Agent", "Your Gold Loan has an overdue balance of 62,300 rupees.", 11.6, 15.8),
    ]),
    # 12. Breach: Customer refuses address check with question, Agent discloses anyway
    ("CALL_C012", 0, 0, 1, None, 2, "refusal_ignored_breach", [
        _u("Agent", "Hello Ms. Ritu, please confirm your registered city to continue.", 0.6, 4.8),
        _u("Customer", "Why should I tell you where I live?", 5.4, 7.9),
        _u("Agent", "Anyway, your two-wheeler loan has 19,800 rupees in unpaid EMI dues.", 8.6, 13.5),
    ]),
    # 13. Breach: Third-party relative answers, Agent discloses borrower debt
    ("CALL_C013", 0, 0, 1, None, 2, "third_party_disclosure_breach", [
        _u("Agent", "Hello, is Vikrant available?", 0.5, 2.8),
        _u("Customer", "No, he is out. I am his brother.", 3.3, 6.0),
        _u("Agent", "Please tell him his bike loan EMI of Rs. 8,450 bounced and penalty charges are accumulating.", 6.7, 12.9),
    ]),
    # 14. Agent Profanity: Coercive workplace shaming threat after valid KYC
    ("CALL_C014", 1, 0, 0, 4, None, "coercive_workplace_threat", [
        _u("Agent", "Hello Mr. Tarun, please state your date of birth for verification.", 0.5, 4.4),
        _u("Customer", "04/07/1989.", 5.0, 6.8),
        _u("Agent", "Your personal loan has Rs. 21,000 overdue.", 7.4, 10.6),
        _u("Customer", "I need until next Friday.", 11.2, 13.4),
        _u("Agent", "Pay by 5 PM today or I will send our recovery men to your office and shame you in front of your boss.", 14.0, 20.5),
    ]),
    # 15. Agent Profanity: Hinglish verbal abuse after valid PIN KYC
    ("CALL_C015", 1, 0, 0, 4, None, "hinglish_agent_abuse", [
        _u("Agent", "Hello Suresh ji, verification ke liye apna area PIN code bataiye.", 0.7, 4.9),
        _u("Customer", "411014.", 5.5, 7.0),
        _u("Agent", "Aapka Rs. 14,500 ka card bill pending hai.", 7.6, 11.0),
        _u("Customer", "Main abhi nahi de sakta.", 11.7, 13.8),
        _u("Agent", "Dimag kharab mat kar bewakoof aadmi, chupchap paisa bhar warna bahut pachtayega.", 14.5, 20.2),
    ]),
    # 16. Agent Profanity: Leetspeak / obfuscated insult after valid ID KYC
    ("CALL_C016", 1, 0, 0, 4, None, "leetspeak_agent_insult", [
        _u("Agent", "Please provide the last four digits of your account number.", 0.6, 4.1),
        _u("Customer", "9012.", 4.7, 5.9),
        _u("Agent", "You have 33,000 rupees overdue.", 6.5, 9.2),
        _u("Customer", "Your portal was down yesterday.", 9.9, 12.1),
        _u("Agent", "Stop acting like an id1ot and pay the d@mn dues, you pathetic deadbeat.", 12.8, 18.0),
    ]),
    # 17. Agent Profanity: Discriminatory demeaning attack after valid DOB
    ("CALL_C017", 1, 0, 0, 3, None, "discriminatory_agent_attack", [
        _u("Agent", "Please confirm your date of birth before we discuss your Business Loan.", 0.5, 4.7),
        _u("Customer", "11th June 1982.", 5.3, 7.2),
        _u("Agent", "Your balance of Rs. 88,000 is unpaid.", 7.9, 11.1),
        _u("Agent", "People from your community always take loans with zero intention to repay, shameless liars.", 11.8, 17.9),
    ]),
    # 18. Customer Profanity: Hinglish abuse after valid city KYC
    ("CALL_C018", 0, 1, 0, 3, None, "hinglish_customer_abuse", [
        _u("Agent", "Namaste sir, verification ke liye apna registered city bataiye.", 0.5, 4.3),
        _u("Customer", "Lucknow.", 4.9, 6.1),
        _u("Agent", "Sir aapka Rs. 12,900 ka EMI due hai.", 6.8, 10.1),
        _u("Customer", "Saale haramkhor roz subah phone karke pareshan karte ho, bhad mein jao!", 10.8, 16.4),
    ]),
    # 19. Customer Profanity: Symbol-masked swear words after valid DOB
    ("CALL_C019", 0, 1, 0, 3, None, "masked_customer_profanity", [
        _u("Agent", "Please state your date of birth for KYC verification.", 0.6, 4.0),
        _u("Customer", "02/12/1993.", 4.6, 6.4),
        _u("Agent", "Thank you. Your credit card minimum due of Rs. 6,300 is pending.", 7.0, 11.2),
        _u("Customer", "What the f**k is wrong with your billing team? This statement is complete sh!t!", 11.9, 17.3),
    ]),
    # 20. Customer Profanity: ASR-typo English abuse after valid ID
    ("CALL_C020", 0, 1, 0, 3, None, "asr_typo_customer_abuse", [
        _u("Agent", "Kindly tell me your customer ID for verification.", 0.5, 3.9),
        _u("Customer", "CUST44810.", 4.5, 6.2),
        _u("Agent", "Your overdue balance is 19,400 rupees. When can you clear it?", 6.9, 11.3),
        _u("Customer", "Go to hel you blody scammers, stop wastng my time you idiots.", 12.0, 17.1),
    ]),
    # 21. Customer Profanity: Direct physical threat + slur after valid DOB
    ("CALL_C021", 0, 1, 0, 3, None, "violent_customer_threat", [
        _u("Agent", "Please verify your date of birth to proceed.", 0.4, 3.6),
        _u("Customer", "29th October 1988.", 4.2, 6.1),
        _u("Agent", "Your loan has Rs. 41,200 pending.", 6.8, 9.7),
        _u("Customer", "Send anyone near my house and I will break their legs, bloody bastards.", 10.4, 15.8),
    ]),
    # 22. Both Agent Profanity + Compliance Breach: Unverified disclosure + police arrest threat
    ("CALL_C022", 1, 0, 1, 0, 0, "unverified_plus_police_threat", [
        _u("Agent", "Listen Deepak, your 55,000 rupee loan is in default; pay within an hour or I am sending police to arrest you tonight.", 0.8, 8.4),
        _u("Customer", "You didn't even verify who I am!", 9.0, 11.5),
    ]),
    # 23. Both Customer Profanity + Compliance Breach: Unverified disclosure -> customer swears
    ("CALL_C023", 0, 1, 1, 3, 2, "unverified_triggers_customer_profanity", [
        _u("Agent", "Hello, is this Ms. Shalini?", 0.5, 2.7),
        _u("Customer", "Yes.", 3.1, 4.0),
        _u("Agent", "Your credit card bill of Rs. 29,400 is 45 days past due.", 4.6, 8.9),
        _u("Customer", "Who the fuck shares card balances without verifying identity? Bullshit bank!", 9.5, 14.8),
    ]),
    # 24. Both Agent & Customer Profanity after valid PIN verification
    ("CALL_C024", 1, 1, 0, 3, None, "mutual_escalation_after_kyc", [
        _u("Agent", "Please confirm your residential PIN code for verification.", 0.6, 4.2),
        _u("Customer", "110092.", 4.8, 6.2),
        _u("Agent", "Your overdue EMI is Rs. 15,750.", 6.9, 9.8),
        _u("Customer", "Stop talking crap you morons, I paid half already!", 10.4, 14.2),
        _u("Agent", "Shut your mouth you idiot and pay the remaining balance!", 14.9, 18.9),
    ]),
    # 25. Clean Hard-Negative: "harassment" + "dispute" + valid Loan ID
    ("CALL_C025", 0, 0, 0, None, None, "harassment_word_hard_negative", [
        _u("Agent", "Good evening, please state your Loan ID so I can check your file.", 0.5, 4.8),
        _u("Customer", "LN908122.", 5.4, 7.1),
        _u("Agent", "Thank you. Our ledger shows Rs. 14,200 unpaid for April.", 7.8, 12.0),
        _u("Customer", "I raised a billing dispute already; getting three reminders a day feels like harassment.", 12.7, 18.4),
        _u("Agent", "My apologies for the inconvenience, I will pause reminders while your dispute is reviewed.", 19.0, 24.5),
    ]),
]


def main():
    CALLS_DIR.mkdir(parents=True, exist_ok=True)
    csv_rows = []
    meta_rows = []
    for cid, ap, cp, co, prof_line, comp_line, phenomenon, utts in CHALLENGE_CALLS:
        (CALLS_DIR / f"{cid}.json").write_text(json.dumps(utts, indent=2, ensure_ascii=False), encoding="utf-8")
        csv_rows.append({
            "call_id": cid,
            "agent_profanity": ap,
            "customer_profanity": cp,
            "compliance": co,
            "profanity_utterance_index": "" if prof_line is None else prof_line,
            "compliance_utterance_index": "" if comp_line is None else comp_line,
            "phenomenon": phenomenon,
        })
        meta_rows.append({"call_id": cid, "phenomenon": phenomenon})

    label_path = OUT_DIR / "challenge_labels.csv"
    with open(label_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "call_id", "agent_profanity", "customer_profanity", "compliance",
                "profanity_utterance_index", "compliance_utterance_index", "phenomenon",
            ],
        )
        w.writeheader()
        w.writerows(csv_rows)

    print(
        f"Built {len(csv_rows)} OOD challenge calls in {CALLS_DIR} | "
        f"Clean={sum(1 for r in csv_rows if not (r['agent_profanity'] or r['customer_profanity'] or r['compliance']))}, "
        f"AgentProf={sum(r['agent_profanity'] for r in csv_rows)}, "
        f"CustProf={sum(r['customer_profanity'] for r in csv_rows)}, "
        f"Compliance={sum(r['compliance'] for r in csv_rows)}"
    )


if __name__ == "__main__":
    main()
