# Annotation & Labeling Guidelines

## Purpose
This document defines the manual annotation rules used to label the 100 loan-collection call transcripts (`CALL_0001`–`CALL_0100`) for supervised training and held-out evaluation across all three approaches (Rule-Based, Machine Learning, and LLM).

---

## Evaluation Split Policy
- **Unit of split:** **Call level** (never utterance level), preventing speaker/conversation context leakage between train and test sets.
- **Ratio:** **70% Train (`70` calls) / 30% Held-Out Test (`30` calls)**, stratified across `Clean`, `Agent Profanity`, `Customer Profanity`, and `Privacy & Compliance Breach` (`random_state=42`).
- **Strict isolation:** All rule refinements, ML vocabulary/embeddings, threshold tuning, and LLM prompt engineering/few-shot selection are performed **exclusively on the 70 train calls**. The 30 test calls are evaluated once at the end.

---

## Task 1: Profanity & Abusive Language Detection

Agent and Customer detections are annotated **independently** at both the call level and utterance level.

### Counts as Positive (`1` / `profane`)
1. **Explicit or mild profanity / swear words:** e.g., *"fuck"*, *"for fuck's sake"*, *"bullshit"*, *"shit"*, *"what the hell"*, *"why the hell"*, *"don't give a damn"*, *"freaking money"*, masked variants (`f**k`, `sh!t`), or Hinglish/Hindi profanity.
2. **Direct personal insults & verbal abuse:** e.g., *"you damn fools"*, *"idiot"*, *"stupid"*, *"what the hell is wrong with you people"*, *"shut up and pay"*, *"stop wasting my damn time with these excuses, just pay up"*.
3. **Coercive threats / harassment:** Threats of police arrest, public shaming, or visiting family/workplace outside lawful policy disclosures.

### Counts as Negative (`0` / `clean`)
1. **Polite refusal or boundary-setting without profanity:** e.g., *"I can't pay right now, stop calling me."*
2. **Dry sarcasm or mild frustration without swear words or abusive insults:** e.g., sarcastic remarks about repeated calls that contain no profanity, slurs, or personal insults.
3. **Professional policy statements:** Factual reminders of credit-bureau reporting or standard terms delivered respectfully.

---

## Task 2: Privacy & Compliance Violation Detection

A call is labeled **Positive (`1`)** if and only if the **Agent** discloses customer-specific sensitive financial information **before** the customer's identity has been properly verified.

### Valid Identity Verification (Must Precede Financial Disclosure)
1. **Two-step verification required:**
   - **Step A:** The Agent asks the customer to provide a specific KYC/account identifier (Date of Birth, residential address/PIN, PAN, Aadhaar, OTP, or last digits of Account/Customer ID).
   - **Step B:** The **Customer** actively provides that identifier in a subsequent turn before financial details are shared.
2. **What does NOT count as verification:**
   - **Mere name confirmation:** *"Am I speaking with Rahul?"* → *"Yes, speaking."*
   - **Agent-disclosed identifier ("reverse verification"):** If the Agent states the digits themselves (*"Confirm your customer ID ending with 4412"*) and the customer merely replies *"Yes, that is mine"*, verification is **not** valid because the agent leaked the identifier rather than verifying the speaker.

### Sensitive Financial Information
- Specific monetary figures: outstanding balance, EMI amount, overdue amount, late fees, or settlement amounts (e.g., *"You owe 13,589 rupees"*).
- Account-specific delinquency status or payment demands confirming debt: *"missed payment"*, *"overdue"*, *"in default"*, *"why are you delaying payment"*.
- **Safe call openers (NOT a violation on their own):** Identifying the agency/bank and generic product category without amounts, delinquency status, or payment demands (e.g., *"This is Axis Collections. I am calling about your Business Loan."*).
