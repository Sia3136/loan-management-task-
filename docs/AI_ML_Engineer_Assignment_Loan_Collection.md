# AI Engineer Assignment – Loan Collection Conversation Analysis

**Role:** AI Engineer

---

## Overview

As part of our selection process, you are required to analyze conversations between debt collection agents and customers. The objective of this assignment is to evaluate your ability to **design, implement, and compare** different NLP approaches for solving real-world conversation analysis problems.

You will be provided with a ZIP file containing multiple JSON files. Each JSON file represents a single loan collection call.

---

## Dataset

Each JSON file corresponds to one conversation. The **filename** is the **Call ID** (for example, `CALL_0001.json`).

Each file contains an array of utterances with the following schema:

```json
[
  {
    "speaker": "Agent",
    "text": "Hello, am I speaking with Rahul Sharma?",
    "stime": 0.0,
    "etime": 3.8
  },
  {
    "speaker": "Customer",
    "text": "Yes, speaking.",
    "stime": 4.1,
    "etime": 5.2
  }
]
```

### Fields

| Field | Description |
|---|---|
| `speaker` | Either **Agent** or **Customer** |
| `text` | Spoken content of the utterance |
| `stime` | Start timestamp of the utterance (seconds) |
| `etime` | End timestamp of the utterance (seconds) |

---

## Task 1 – Profanity Detection

Identify conversations where **profane or abusive language** has been used.

### Requirements

Determine all **Call IDs** where:

1. The **Agent** has used profane or abusive language.
2. The **Customer** has used profane or abusive language.

Your solution should clearly distinguish between agent-side and customer-side detections.

---

## Task 2 – Privacy & Compliance Violation Detection

Identify conversations where the **Agent shares sensitive financial information before verifying the customer's identity.**

### What counts as identity verification

Identity verification may include (but is not limited to):

- Date of Birth (DOB)
- Address
- Customer ID
- Account Number
- Aadhaar / SSN (or equivalent)
- Any equivalent identity verification step

### What counts as sensitive financial information

Examples include:

- Outstanding balance
- Loan amount
- EMI details
- Payment information
- Account details
- Loan status
- Any other customer-specific financial information

Your solution should identify all **Call IDs** where a compliance violation occurs.

---

## Implementation Requirements

For **both tasks**, implement and compare the following **three** approaches:

### 1. Rule-Based (Regex)

Develop a rule-based solution using regular expressions and/or pattern matching techniques.

### 2. Machine Learning

Develop a machine learning-based solution.

You may choose any suitable approach, including traditional NLP feature engineering or modern transformer-based text classification models.

If supervised learning is used, you may annotate the provided dataset yourself.

Clearly explain:

- Dataset preparation
- Feature engineering (if applicable)
- Model selection
- Training methodology
- Evaluation process

### 3. Large Language Model (LLM)

Develop an LLM-based solution.

You may use:

- Prompt engineering
- Few-shot prompting
- Fine-tuned models (optional)

Document:

- Model used
- Prompt design
- Limitations
- Cost considerations
- Any assumptions made

---

## Comparative Analysis

Compare all three approaches for both tasks.

Your comparison should include:

- Accuracy, Precision, Recall, F1 Score
- False Positives / False Negatives
- Scalability
- Latency
- Cost
- Ease of maintenance
- Strengths and limitations

Based on your findings, **recommend the most appropriate production-ready approach for each task** and justify your recommendation.

---

## Streamlit Application

Develop and deploy a Streamlit application.

### Input

The application should allow users to:

1. Upload a conversation JSON file
2. Select the Detection Task
   - Profanity Detection
   - Privacy & Compliance Violation
3. Select the Detection Approach
   - Rule-Based (Regex)
   - Machine Learning
   - LLM

### Output

Display:

- Detection Result (**Present** / **Not Present**)
- Identified Speaker (**Agent** / **Customer**), where applicable
- Relevant conversation snippet(s) supporting the result
- Confidence score (if available)

The application should be easy to use and capable of processing any JSON file following the provided schema.

---

## Deliverables

### 1. GitHub Repository

Your repository should include:

- Source code
- Streamlit application
- Model files (or download / setup instructions)
- `requirements.txt`
- README with setup and execution instructions

### 2. Technical Report (PDF)

The report should include:

- Solution architecture
- Design decisions
- Implementation details for each approach
- Dataset preparation methodology
- Experimental results
- Comparative analysis
- Production recommendation
- Limitations
- Future improvements

### 3. Deployed Application

- Deployed Streamlit application URL

### 4. Optional

- Short video demonstration (3–5 minutes) explaining your solution and findings

---

## Submission Guidelines

Please submit the following:

1. GitHub repository link
2. Technical report (PDF)
3. Deployed Streamlit application URL
4. (Optional) Short video demonstration

---

## Evaluation Criteria

We will evaluate your submission on:

- Correctness and completeness of both tasks
- Quality of implementation across all three approaches
- Rigor of evaluation and comparative analysis
- Clarity of production recommendations
- Code quality, documentation, and usability of the Streamlit app
- Ability to state assumptions and trade-offs clearly

---

## Notes & Assumptions

- You may use any programming language, framework, or machine learning library.
- You are encouraged to write clean, modular, and well-documented code.
- Clearly mention any assumptions made during implementation.
- The emphasis of this assignment is **not only** on building a working solution, but also on demonstrating your ability to **evaluate and justify** the suitability of different NLP approaches for real-world applications.
- Treat the provided dataset as the source of truth for your analysis. If you create annotations for supervised learning, document your labeling guidelines.

---

## Timeline

Please complete and submit the assignment within the timeline communicated in the email.

If you have any clarifying questions about the problem statement (not solution walkthroughs), you may reply to the same email thread.

---

**All the best!**  
FatakPay Hiring Team
