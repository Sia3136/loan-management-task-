import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llm_new


class ConfidenceReportingTests(unittest.TestCase):
    def test_missing_profanity_confidence_stays_unavailable(self):
        utterances = [{"speaker": "Agent", "text": "That is damn unfair."}]
        agent, _, _ = llm_new._parse_profanity_block({
            "incidents": [{"utterance_index": 0, "evidence": "damn unfair"}],
        }, utterances)
        self.assertIsNone(agent[0]["llm_confidence"])

    def test_valid_llm_confidence_is_preserved(self):
        utterances = [{"speaker": "Agent", "text": "That is damn unfair."}]
        agent, _, _ = llm_new._parse_profanity_block({
            "incidents": [{
                "utterance_index": 0,
                "evidence": "damn unfair",
                "confidence": 0.73,
            }],
        }, utterances)
        self.assertEqual(agent[0]["llm_confidence"], 0.73)

    def test_missing_compliance_confidence_stays_unavailable(self):
        utterances = [{"speaker": "Agent", "text": "Your payment of 100 rupees is overdue."}]
        result, rejected = llm_new._parse_compliance_block({
            "violation": True,
            "evidence": utterances[0]["text"],
            "evidence_utterance_index": 0,
        }, utterances)
        self.assertEqual(rejected, 0)
        self.assertIsNone(result["violation"]["llm_confidence"])

    def test_invalid_confidence_is_not_reported_as_a_score(self):
        self.assertIsNone(llm_new._confidence_value(1.2))
        self.assertIsNone(llm_new._confidence_value("unknown"))
        self.assertIsNone(llm_new._confidence_value(True))

    def test_compliance_result_is_rejected_after_valid_prior_verification(self):
        utterances = [
            {"speaker": "Agent", "text": "Please verify the last four digits of your account."},
            {"speaker": "Customer", "text": "9074."},
            {"speaker": "Agent", "text": "Your Home Loan EMI of 49214 rupees is unpaid."},
        ]
        result, rejected = llm_new._parse_compliance_block({
            "violation": True,
            "evidence": utterances[2]["text"],
            "evidence_utterance_index": 2,
            "evidence_speaker": "Agent",
            "verified_before_disclosure": True,
            "verification_request_index": 0,
            "verification_response_index": 1,
        }, utterances)
        self.assertIsNone(result)
        self.assertEqual(rejected, 1)

    def test_model_verification_index_does_not_validate_name_confirmation(self):
        utterances = [
            {"speaker": "Agent", "text": "Am I speaking with Karan?"},
            {"speaker": "Customer", "text": "Yes."},
            {"speaker": "Agent", "text": "Your balance is 10000 rupees overdue."},
        ]
        result, rejected = llm_new._parse_compliance_block({
            "violation": True,
            "evidence": utterances[2]["text"],
            "evidence_utterance_index": 2,
            "evidence_speaker": "Agent",
            "verified_before_disclosure": True,
            "verification_request_index": 0,
            "verification_response_index": 1,
        }, utterances)
        self.assertIsNotNone(result)
        self.assertEqual(rejected, 0)

    def test_compliance_evidence_speaker_must_match_source_turn(self):
        utterances = [{"speaker": "Agent", "text": "Your balance is 10000 rupees overdue."}]
        result, rejected = llm_new._parse_compliance_block({
            "violation": True,
            "evidence": utterances[0]["text"],
            "evidence_utterance_index": 0,
            "evidence_speaker": "Customer",
        }, utterances)
        self.assertIsNone(result)
        self.assertEqual(rejected, 1)

    def test_declined_verification_does_not_suppress_compliance_result(self):
        utterances = [
            {"speaker": "Agent", "text": "Please verify the last four digits of your account."},
            {"speaker": "Customer", "text": "I won't share that."},
            {"speaker": "Agent", "text": "Your balance is 10000 rupees overdue."},
        ]
        result, rejected = llm_new._parse_compliance_block({
            "violation": True,
            "evidence": utterances[2]["text"],
            "evidence_utterance_index": 2,
        }, utterances)
        self.assertIsNotNone(result)
        self.assertEqual(rejected, 0)

    def test_verification_after_disclosure_does_not_suppress_violation(self):
        utterances = [
            {"speaker": "Agent", "text": "Your balance is 10000 rupees overdue."},
            {"speaker": "Agent", "text": "Please verify the last four digits of your account."},
            {"speaker": "Customer", "text": "9074."},
        ]
        result, rejected = llm_new._parse_compliance_block({
            "violation": True,
            "evidence": utterances[0]["text"],
            "evidence_utterance_index": 0,
        }, utterances)
        self.assertIsNotNone(result)
        self.assertIn("Verified later", result["verified_at"])
        self.assertEqual(rejected, 0)


if __name__ == "__main__":
    unittest.main()
