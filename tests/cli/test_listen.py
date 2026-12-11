"""听力练习命令的输入和 OpenAI 兼容接口测试。"""

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
import respx
from typer.testing import CliRunner

from zhs.__main__ import app
from zhs.config import AIConfig, AppConfig

API = "https://api.example.test/v1"


@pytest.fixture(autouse=True)
def ai_config(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("NO_PROXY", "api.example.test")
    monkeypatch.delenv("ALL_PROXY", raising=False)
    monkeypatch.delenv("all_proxy", raising=False)
    config = AppConfig(ai=AIConfig(api_key="example-key", base_url=API, model="practice-model"))
    with patch("zhs.__main__.ConfigManager.load", return_value=config):
        yield


def _args(material: Path, question: Path) -> list[str]:
    return [
        "listen",
        "--material",
        str(material),
        "--question-audio",
        str(question),
        "--option",
        "Before his final year.",
        "--option",
        "After graduation.",
    ]


@respx.mock
def test_two_recordings_and_the_selected_option_reach_the_correct_api(tmp_path: Path) -> None:
    material = tmp_path / "material.mp3"
    question = tmp_path / "question.m4a"
    material.write_bytes(b"example material audio")
    question.write_bytes(b"example question audio")
    transcription = respx.post(f"{API}/audio/transcriptions").mock(
        side_effect=[
            httpx.Response(200, json={"text": "He got the job after graduation."}),
            httpx.Response(200, json={"text": "When did he get the job?"}),
        ]
    )
    explanation = respx.post(f"{API}/chat/completions").respond(
        200, json={"choices": [{"message": {"content": "选项 2。原文说 after graduation。"}}]}
    )

    result = CliRunner().invoke(app, [*_args(material, question), "--answer", "2"])

    assert result.exit_code == 0, result.output
    assert b"example material audio" in transcription.calls[0].request.content
    assert b"example question audio" in transcription.calls[1].request.content
    payload = json.loads(explanation.calls.last.request.content)
    assert payload["model"] == "practice-model"
    assert json.loads(payload["messages"][1]["content"]) == {
        "material": "He got the job after graduation.",
        "question": "When did he get the job?",
        "options": ["Before his final year.", "After graduation."],
        "learner_answer": 2,
    }
    assert "When did he get the job?" in result.output
    assert "选项 2" in result.output


def test_empty_question_transcript_stops_before_answering(tmp_path: Path) -> None:
    material = tmp_path / "material.txt"
    question = tmp_path / "question.mp3"
    material.write_text("He got the job after graduation.", encoding="utf-8")
    question.write_bytes(b"inaudible")
    with respx.mock(assert_all_called=False) as router:
        transcription = router.post(f"{API}/audio/transcriptions").respond(200, json={"text": "  "})
        explanation = router.post(f"{API}/chat/completions")
        result = CliRunner().invoke(app, _args(material, question))

    assert result.exit_code == 1
    assert "问题音频" in result.output
    assert transcription.call_count == 1
    assert not explanation.called


@respx.mock
def test_existing_transcripts_work_without_uploading_audio(tmp_path: Path) -> None:
    material = tmp_path / "material.txt"
    question = tmp_path / "question.txt"
    material.write_text("He studied film.", encoding="utf-8-sig")
    question.write_text("When did he get his first job?", encoding="utf-8")
    respx.post(f"{API}/chat/completions").respond(
        200, json={"choices": [{"message": {"content": "证据不足。原文没有提到第一份工作的时间。"}}]}
    )

    result = CliRunner().invoke(app, _args(material, question))

    assert result.exit_code == 0, result.output
    assert "He studied film." in result.output
    assert "证据不足" in result.output


def test_invalid_answer_is_rejected_before_any_api_request(tmp_path: Path) -> None:
    material = tmp_path / "material.txt"
    question = tmp_path / "question.txt"
    material.touch()
    question.touch()

    result = CliRunner().invoke(app, [*_args(material, question), "--answer", "3"])

    assert result.exit_code == 2
    assert "--answer" in result.output
