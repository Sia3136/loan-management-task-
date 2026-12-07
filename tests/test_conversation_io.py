import io
import json
import sys
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import conversation_io


UTTERANCES = [
    {"speaker": "Agent", "text": "Good morning.", "stime": 0.0, "etime": 1.0},
    {"speaker": "Customer", "text": "Hello.", "stime": 1.0, "etime": 2.0},
]


class UploadedFile(io.BytesIO):
    def __init__(self, name, content):
        super().__init__(content)
        self.name = name
        self.size = len(content)


def json_bytes(value):
    return json.dumps(value).encode("utf-8")


def zip_bytes(files):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in files.items():
            archive.writestr(name, json_bytes(value))
    return output.getvalue()


class ConversationInputTests(unittest.TestCase):
    def test_single_conversation_and_wrapped_conversation(self):
        single = conversation_io.parse_json_conversations(UTTERANCES, "one")
        wrapped = conversation_io.parse_json_conversations(
            {"call_id": "wrapped", "utterances": UTTERANCES}, "fallback"
        )
        self.assertEqual(single[0][0], "one")
        self.assertEqual(wrapped[0][0], "wrapped")
        self.assertEqual(len(single[0][1]), 2)

    def test_one_json_can_contain_multiple_conversations(self):
        raw = [
            {"call_id": "CALL_A", "utterances": UTTERANCES},
            {"call_id": "CALL_B", "conversation": UTTERANCES},
        ]
        parsed = conversation_io.parse_json_conversations(raw, "batch")
        self.assertEqual([call_id for call_id, _ in parsed], ["CALL_A", "CALL_B"])

    def test_one_json_can_map_call_ids_to_utterance_lists(self):
        parsed = conversation_io.parse_json_conversations(
            {"CALL_A": UTTERANCES, "CALL_B": UTTERANCES}, "batch"
        )
        self.assertEqual([call_id for call_id, _ in parsed], ["CALL_A", "CALL_B"])

    def test_multiple_and_repeated_zip_uploads_are_handled(self):
        archive = zip_bytes({
            "CALL_0001.json": UTTERANCES,
            "CALL_0002.json": {"utterances": UTTERANCES},
        })
        uploads = [UploadedFile("batch.zip", archive), UploadedFile("batch-copy.zip", archive)]
        conversations, warnings = conversation_io.load_uploaded_files(uploads)
        self.assertEqual(len(conversations), 2)
        self.assertTrue(any("duplicate upload skipped" in warning for warning in warnings))

    def test_duplicate_json_members_in_different_archives_are_skipped(self):
        first = zip_bytes({"CALL_1.json": UTTERANCES})
        second = zip_bytes({"CALL_1.json": UTTERANCES, "notes.txt": "ignored"})
        conversations, warnings = conversation_io.load_uploaded_files([
            UploadedFile("first.zip", first),
            UploadedFile("second.zip", second),
        ])
        self.assertEqual(len(conversations), 1)
        self.assertTrue(any("duplicate conversation 'CALL_1' skipped" in warning for warning in warnings))

    def test_identical_transcripts_with_different_call_ids_are_preserved(self):
        archive = zip_bytes({
            "CALL_A.json": UTTERANCES,
            "CALL_B.json": UTTERANCES,
        })
        conversations, warnings = conversation_io.load_uploaded_files([
            UploadedFile("batch.zip", archive),
        ])
        self.assertEqual([call_id for call_id, _ in conversations], ["CALL_A", "CALL_B"])
        self.assertEqual(warnings, [])

    def test_batch_of_100_identical_transcripts_keeps_all_distinct_calls(self):
        archive = zip_bytes({
            f"CALL_{index:03}.json": UTTERANCES
            for index in range(100)
        })
        conversations, warnings = conversation_io.load_uploaded_files([
            UploadedFile("batch.zip", archive),
        ])
        self.assertEqual(len(conversations), 100)
        self.assertEqual(warnings, [])

    def test_different_archives_with_conflicting_ids_get_unique_ids(self):
        first = zip_bytes({"CALL_1.json": UTTERANCES})
        second_utterances = [{"speaker": "Agent", "text": "Different call."}]
        second = zip_bytes({"CALL_1.json": second_utterances})
        conversations, warnings = conversation_io.load_uploaded_files([
            UploadedFile("first.zip", first),
            UploadedFile("second.zip", second),
        ])
        self.assertEqual([call_id for call_id, _ in conversations], ["CALL_1", "second__CALL_1"])
        self.assertTrue(any("already exists" in warning for warning in warnings))

    def test_large_json_member_is_skipped_with_a_warning(self):
        with patch.object(conversation_io, "MAX_JSON_FILE_BYTES", 10):
            conversations, warnings = conversation_io.load_uploaded_files([
                UploadedFile("large.json", json_bytes(UTTERANCES)),
            ])
        self.assertEqual(conversations, [])
        self.assertTrue(any("exceeds" in warning for warning in warnings))

    def test_oversized_zip_member_is_skipped_before_decompression(self):
        archive = zip_bytes({"large.json": UTTERANCES})
        with patch.object(conversation_io, "MAX_JSON_FILE_BYTES", 10):
            conversations, warnings = conversation_io.load_uploaded_files([
                UploadedFile("large.zip", archive),
            ])
        self.assertEqual(conversations, [])
        self.assertTrue(any("large.json" in warning and "exceeds" in warning for warning in warnings))

    def test_expanded_zip_budget_is_enforced(self):
        archive = zip_bytes({"CALL_1.json": UTTERANCES})
        with patch.object(conversation_io, "MAX_TOTAL_JSON_BYTES", 10):
            conversations, warnings = conversation_io.load_uploaded_files([
                UploadedFile("large-expanded.zip", archive),
            ])
        self.assertEqual(conversations, [])
        self.assertTrue(any("total expanded JSON data exceeds" in warning for warning in warnings))

    def test_combined_upload_budget_is_enforced(self):
        first = json_bytes(UTTERANCES)
        second = json_bytes({"utterances": UTTERANCES})
        with patch.object(conversation_io, "MAX_TOTAL_UPLOAD_BYTES", len(first) + 1):
            conversations, warnings = conversation_io.load_uploaded_files([
                UploadedFile("first.json", first),
                UploadedFile("second.json", second),
            ])
        self.assertEqual(len(conversations), 1)
        self.assertTrue(any("total uploads exceed" in warning for warning in warnings))


if __name__ == "__main__":
    unittest.main()
