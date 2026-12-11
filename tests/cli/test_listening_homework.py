"""通过模拟知到和模型接口验证作业读取、暂存与提交。"""

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import pytest
import respx
from typer.testing import CliRunner

from zhs.__main__ import app
from zhs.config import AIConfig, AppConfig, ProxyConfig
from zhs.session import ZhsSession

_URL = (
    "https://onlineexamh5new.zhihuishu.com/stuExamWeb.html"
    "#/webExamList/dohomework/example-recruit/example-student/example-homework/10001/10002/0"
)
_API = "https://api.example.test/v1"
_MEDIA = "https://alivideo.zhihuishu.com/example/"
_RUNNER = CliRunner()


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    monkeypatch.delenv("ALL_PROXY", raising=False)
    monkeypatch.delenv("all_proxy", raising=False)
    config = AppConfig(
        ai=AIConfig(api_key="example-key", base_url=_API, model="example-chat"),
        proxies=ProxyConfig(http="", https=""),
    )
    zhidao = Mock(spec=ZhsSession)
    zhidao.urls = config.urls
    zhidao.uuid = "example-user"
    zhidao.homework_do.return_value = {
        "rt": {
            "examBase": {
                "name": "听力单元测试",
                "problemNum": 1,
                "workExamParts": [
                    {
                        "questionDtos": [
                            {
                                "questionType": {"id": 10},
                                "questionOptions": None,
                                "questionDatas": [{"suffix": "mp3", "interfaceDataId": 42}],
                                "questionChildrens": [
                                    {
                                        "eid": "example-child",
                                        "name": "<p>请点击题干播放第 1 题</p>",
                                        "questionType": {"id": 1},
                                        "questionDatas": [{"suffix": "mp3", "url": f"{_MEDIA}question.mp3"}],
                                        "questionOptions": [
                                            {"id": 72, "content": "Before his final year."},
                                            {"id": 31, "content": "<b>After graduation.</b>"},
                                        ],
                                    }
                                ],
                            }
                        ]
                    }
                ],
            }
        }
    }
    zhidao.get.return_value = httpx.Response(
        200,
        text='zhsAudio({"result":"' + _MEDIA + 'material.mp3"});',
        request=httpx.Request("GET", "https://newbase.zhihuishu.com/video/changeVideoLine"),
    )
    zhidao.homework_save_answer.return_value = {"status": "200", "rt": {"statu": 1}}
    zhidao.homework_query.return_value = {"status": "200"}
    zhidao.homework_submit.return_value = {"status": "200", "rt": {"score": 100}}
    with (
        patch("zhs.__main__.ConfigManager.load", return_value=config),
        patch("zhs.cli.services.listening_homework.ZhsSession", return_value=zhidao),
        patch("zhs.cli.services.listening_homework.try_restore_cookies", return_value=True),
    ):
        yield zhidao


def _media_responses(router: respx.MockRouter) -> None:
    router.get(f"{_MEDIA}material.mp3").respond(200, content=b"material", headers={"Content-Type": "audio/mpeg"})
    router.get(f"{_MEDIA}question.mp3").respond(200, content=b"question", headers={"Content-Type": "audio/mpeg"})


def _ai_responses(router: respx.MockRouter, evidence: str = "after graduation") -> respx.Route:
    router.post(f"{_API}/audio/transcriptions").mock(
        side_effect=[
            httpx.Response(200, json={"text": "He got the job after graduation."}),
            httpx.Response(200, json={"text": "When did he get the job?"}),
        ]
    )
    model_result = json.dumps({"option": 2, "evidence": evidence, "explanation": "毕业以后找到了工作。"})
    return router.post(f"{_API}/chat/completions").respond(
        200, json={"choices": [{"message": {"content": model_result}}]}
    )


def test_inspect_exports_both_attachments_and_text_without_using_ai(session: Mock, tmp_path: Path) -> None:
    export = tmp_path / "result"
    with respx.mock as router:
        _media_responses(router)
        result = _RUNNER.invoke(app, ["listen", "--url", _URL, "--inspect", "--export", str(export)])
    assert result.exit_code == 0, result.output
    assert session.homework_do.call_args.kwargs["student_exam_id"] == "example-student"
    assert session.get.call_args.kwargs["params"]["videoID"] == 42
    question = json.loads((export / "questions.json").read_text(encoding="utf-8"))["questions"][0]
    assert question["question"] == "请点击题干播放第 1 题"
    assert question["options"] == ["Before his final year.", "After graduation."]
    assert (export / question["material_audio"][0]).read_bytes() == b"material"
    assert (export / question["question_audio"][0]).read_bytes() == b"question"
    session.homework_save_answer.assert_not_called()
    session.homework_submit.assert_not_called()


def test_preview_uses_both_transcripts_without_writing_to_the_homework(session: Mock) -> None:
    with respx.mock as router:
        _media_responses(router)
        completion = _ai_responses(router)
        result = _RUNNER.invoke(app, ["listen", "--url", _URL])
    assert result.exit_code == 0, result.output
    assert "建议 2. After graduation." in result.output
    payload = json.loads(json.loads(completion.calls.last.request.content)["messages"][1]["content"])
    assert payload["material"] == "He got the job after graduation."
    assert payload["question_audio"] == "When did he get the job?"
    session.homework_save_answer.assert_not_called()
    session.homework_submit.assert_not_called()


def test_save_uses_the_nested_question_id_and_option_id(session: Mock) -> None:
    with respx.mock as router:
        _media_responses(router)
        _ai_responses(router)
        result = _RUNNER.invoke(app, ["listen", "--url", _URL, "--save"])
    assert result.exit_code == 0, result.output
    answer = session.homework_save_answer.call_args.args[0]
    assert answer["eid"] == "example-child"
    assert answer["answer"] == 31
    assert session.homework_query.call_args.args[0].endswith("/temporarySave")
    session.homework_submit.assert_not_called()


def test_standalone_audio_judgment_uses_the_option_content_and_id(session: Mock) -> None:
    paper = session.homework_do.return_value["rt"]["examBase"]
    paper["workExamParts"][0]["questionDtos"] = [
        {
            "eid": "example-judgment",
            "questionType": {"id": 14},
            "questionDatas": [{"suffix": "mp3", "url": f"{_MEDIA}dialogue.mp3"}],
            "questionOptions": [{"id": 90, "content": "错"}, {"id": 96, "content": "对"}],
        }
    ]
    with respx.mock as router:
        router.get(f"{_MEDIA}dialogue.mp3").respond(200, content=b"dialogue", headers={"Content-Type": "audio/mpeg"})
        router.post(f"{_API}/audio/transcriptions").respond(200, json={"text": "I'll bring the calculator."})
        option = json.dumps({"option": 2, "evidence": "bring the calculator", "explanation": "会带上计算器。"})
        router.post(f"{_API}/chat/completions").respond(200, json={"choices": [{"message": {"content": option}}]})
        result = _RUNNER.invoke(app, ["listen", "--url", _URL, "--save"])
    assert result.exit_code == 0, result.output
    assert "建议 2. 对" in result.output
    assert session.homework_save_answer.call_args.args[0]["answer"] == 96
    assert session.homework_save_answer.call_args.args[0]["questionType"] == 14


def test_submit_rejects_an_answer_with_an_unverifiable_quote(session: Mock) -> None:
    with respx.mock as router:
        _media_responses(router)
        _ai_responses(router, evidence="never graduated")
        result = _RUNNER.invoke(app, ["listen", "--url", _URL, "--submit"], input="y\n")
    assert result.exit_code == 1
    assert "无法与原文核对" in result.output
    session.homework_save_answer.assert_not_called()
    session.homework_submit.assert_not_called()


@pytest.mark.parametrize("answer,submitted", [("n\n", False), ("y\n", True)])
def test_submit_requires_confirmation(session: Mock, answer: str, submitted: bool) -> None:
    with respx.mock as router:
        _media_responses(router)
        _ai_responses(router)
        result = _RUNNER.invoke(app, ["listen", "--url", _URL, "--submit"], input=answer)
    assert result.exit_code == 0, result.output
    assert session.homework_save_answer.called == submitted
    assert session.homework_submit.called == submitted
    if submitted:
        assert session.homework_submit.call_args.args == ("example-recruit", "example-homework", "example-student", 1)


def test_media_redirect_to_an_unrelated_host_is_not_followed(session: Mock, tmp_path: Path) -> None:
    with respx.mock as router:
        router.get(f"{_MEDIA}material.mp3").respond(200, content=b"material", headers={"Content-Type": "audio/mpeg"})
        router.get(f"{_MEDIA}question.mp3").respond(302, headers={"Location": "https://other.example.test/private"})
        result = _RUNNER.invoke(app, ["listen", "--url", _URL, "--inspect", "--export", str(tmp_path / "result")])
    assert result.exit_code == 0, result.output
    assert "未提供受支持的智慧树 HTTPS 音频地址" in result.output
    session.homework_save_answer.assert_not_called()
