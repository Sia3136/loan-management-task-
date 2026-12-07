"""Conversation JSON and ZIP upload parsing for the Streamlit app."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

MAX_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_TOTAL_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_JSON_FILE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_JSON_BYTES = 512 * 1024 * 1024
MAX_JSON_FILES = 10_000


def _normalize_utts(raw_list, label):
    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError(f"{label}: empty utterance list.")
    utts = []
    for utterance in raw_list:
        if isinstance(utterance, dict):
            utts.append({
                "speaker": str(utterance.get("speaker", "Unknown")).strip().title(),
                "text": str(utterance.get("text", "")).strip(),
                "stime": utterance.get("stime"),
                "etime": utterance.get("etime"),
            })
    if not any(utterance["text"] for utterance in utts):
        raise ValueError(f"{label}: no utterance text found.")
    return utts


def parse_json_conversations(raw_obj, default_id: str) -> list[tuple[str, list[dict]]]:
    """Parse one transcript, wrapped transcript, or multi-conversation JSON."""
    wrapper_keys = ("utterances", "conversation", "transcript", "messages")
    if isinstance(raw_obj, list):
        if raw_obj and isinstance(raw_obj[0], dict) and any(
            key in raw_obj[0] for key in wrapper_keys
        ):
            conversations = []
            for index, item in enumerate(raw_obj, 1):
                if not isinstance(item, dict):
                    continue
                call_id = str(item.get("call_id", f"{default_id}_{index}"))
                for key in wrapper_keys:
                    if isinstance(item.get(key), list):
                        conversations.append((call_id, _normalize_utts(item[key], call_id)))
                        break
            if not conversations:
                raise ValueError(f"{default_id}: no conversations found in JSON list.")
            return conversations
        return [(default_id, _normalize_utts(raw_obj, default_id))]

    if isinstance(raw_obj, dict):
        for key in wrapper_keys:
            if isinstance(raw_obj.get(key), list):
                call_id = str(raw_obj.get("call_id", default_id))
                return [(call_id, _normalize_utts(raw_obj[key], call_id))]
        conversations = []
        for call_id, value in raw_obj.items():
            if isinstance(value, list):
                conversations.append((str(call_id), _normalize_utts(value, str(call_id))))
        if conversations:
            return conversations

    raise ValueError(f"{default_id}: unrecognized JSON conversation schema.")


def _is_zip_junk(name):
    parts = Path(name).parts
    return (
        not name.lower().endswith(".json")
        or "__MACOSX" in parts
        or Path(name).name.startswith(".")
    )


def _read_uploaded_file(uploaded_file):
    if hasattr(uploaded_file, "getvalue"):
        return uploaded_file.getvalue()
    return uploaded_file.read()


def load_uploaded_files(uploaded_files) -> tuple[list[tuple[str, list[dict]]], list[str]]:
    conversations = []
    warnings = []
    seen_uploads = set()
    seen_json_files = set()
    seen_conversation_payloads = set()
    used_call_ids = set()
    total_upload_bytes = 0
    total_json_bytes = 0
    json_file_count = 0

    def add_bytes(stem, raw_bytes, label, collision_prefix=None):
        nonlocal total_json_bytes, json_file_count
        if len(raw_bytes) > MAX_JSON_FILE_BYTES:
            warnings.append(f"{label}: skipped (JSON file exceeds {MAX_JSON_FILE_BYTES // (1024 * 1024)} MB).")
            return
        if total_json_bytes + len(raw_bytes) > MAX_TOTAL_JSON_BYTES:
            warnings.append(f"{label}: skipped (total expanded JSON data exceeds {MAX_TOTAL_JSON_BYTES // (1024 * 1024)} MB).")
            return
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest in seen_json_files:
            warnings.append(f"{label}: duplicate JSON content skipped.")
            return
        if json_file_count >= MAX_JSON_FILES:
            warnings.append(f"{label}: skipped (maximum of {MAX_JSON_FILES} JSON files reached).")
            return
        seen_json_files.add(digest)
        total_json_bytes += len(raw_bytes)
        json_file_count += 1
        try:
            raw_obj = json.loads(raw_bytes.decode("utf-8-sig"))
            parsed = parse_json_conversations(raw_obj, stem)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            warnings.append(f"{label}: skipped ({error})")
            return

        for call_id, utterances in parsed:
            payload = json.dumps(utterances, ensure_ascii=False, sort_keys=True)
            content_digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            duplicate_key = (call_id, content_digest)
            if duplicate_key in seen_conversation_payloads:
                warnings.append(f"{label}: duplicate conversation '{call_id}' skipped.")
                continue
            seen_conversation_payloads.add(duplicate_key)

            unique_id = call_id
            if unique_id in used_call_ids:
                unique_id = f"{collision_prefix or stem}__{call_id}"
                suffix = 2
                while unique_id in used_call_ids:
                    unique_id = f"{collision_prefix or stem}__{call_id}_{suffix}"
                    suffix += 1
                warnings.append(
                    f"{label}: conversation ID '{call_id}' already exists; using '{unique_id}'."
                )
            used_call_ids.add(unique_id)
            conversations.append((unique_id, utterances))

    for uploaded_file in uploaded_files or []:
        name = str(uploaded_file.name)
        declared_size = getattr(uploaded_file, "size", None)
        if declared_size is not None and declared_size > MAX_UPLOAD_BYTES:
            warnings.append(f"{name}: skipped (file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit).")
            continue

        raw_upload = _read_uploaded_file(uploaded_file)
        upload_digest = hashlib.sha256(raw_upload).hexdigest()
        if upload_digest in seen_uploads:
            warnings.append(f"{name}: duplicate upload skipped.")
            continue
        if total_upload_bytes + len(raw_upload) > MAX_TOTAL_UPLOAD_BYTES:
            warnings.append(f"{name}: skipped (total uploads exceed {MAX_TOTAL_UPLOAD_BYTES // (1024 * 1024)} MB).")
            continue
        total_upload_bytes += len(raw_upload)
        seen_uploads.add(upload_digest)

        if name.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(raw_upload)) as archive:
                    for info in sorted(archive.infolist(), key=lambda entry: entry.filename):
                        if info.is_dir() or _is_zip_junk(info.filename):
                            continue
                        if info.file_size > MAX_JSON_FILE_BYTES:
                            warnings.append(
                                f"{name}:{info.filename}: skipped (JSON file exceeds "
                                f"{MAX_JSON_FILE_BYTES // (1024 * 1024)} MB)."
                            )
                            continue
                        if total_json_bytes + info.file_size > MAX_TOTAL_JSON_BYTES:
                            warnings.append(
                                f"{name}:{info.filename}: skipped (total expanded JSON data exceeds "
                                f"{MAX_TOTAL_JSON_BYTES // (1024 * 1024)} MB)."
                            )
                            continue
                        if json_file_count >= MAX_JSON_FILES:
                            warnings.append(f"{name}: stopped at the maximum of {MAX_JSON_FILES} JSON files.")
                            break
                        add_bytes(
                            Path(info.filename).stem,
                            archive.read(info),
                            f"{name}:{info.filename}",
                            collision_prefix=Path(name).stem,
                        )
            except (zipfile.BadZipFile, OSError, RuntimeError) as error:
                warnings.append(f"{name}: could not read ZIP archive ({error}).")
        else:
            add_bytes(Path(name).stem, raw_upload, name)

    return conversations, warnings
