"""读取知到作业播放器正常提供的音频附件。"""

import hashlib
import json
import re
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from zhs.cli.services.listening_service import AUDIO_SUFFIXES, MAX_AUDIO_BYTES
from zhs.exceptions import ZhsError
from zhs.session import ZhsSession


class AudioAttachment(BaseModel):
    """题目 questionDatas 中供听力播放器使用的字段。"""

    suffix: str | None = None
    url: str | None = None
    resource_id: str | int | None = Field(None, alias="interfaceDataId")

    @property
    def extension(self) -> str:
        if self.suffix:
            return "." + self.suffix.strip().lower().lstrip(".")
        try:
            return Path(httpx.URL(self.url or "").path).suffix.lower()
        except httpx.InvalidURL:
            return ""


def _media_url(value: str) -> httpx.URL:
    """只访问智慧树提供的 HTTPS 媒体地址和同类重定向。"""
    if value.startswith("//"):
        value = "https:" + value
    if value.startswith("http://"):
        value = "https://" + value.removeprefix("http://")
    try:
        url = httpx.URL(value)
    except httpx.InvalidURL as exc:
        raise ZhsError("音频地址格式无效。") from exc
    if (
        url.scheme != "https"
        or not (url.host == "zhihuishu.com" or url.host.endswith(".zhihuishu.com"))
        or url.port not in (None, 443)
        or url.userinfo
    ):
        raise ZhsError("附件未提供受支持的智慧树 HTTPS 音频地址。")
    return url


def _player_url(session: ZhsSession, resource_id: str | int) -> str:
    """用网页音频播放器的接口取得可播放地址。"""
    endpoint = _media_url(f"{session.urls.newbase.rstrip('/')}/video/changeVideoLine")
    response = session.get(
        str(endpoint),
        params={"videoID": resource_id, "lineID": 12, "uuid": session.uuid or "", "jsonpCallBack": "zhsAudio"},
        follow_redirects=False,
    )
    response.raise_for_status()
    message = response.text.strip()
    callback = re.fullmatch(r"zhsAudio\((.*)\)\s*;?", message, re.DOTALL)
    try:
        body = json.loads(callback[1] if callback else message)
    except ValueError as exc:
        raise ZhsError("智慧树播放器未返回可用音频信息。") from exc
    if not isinstance(body, dict) or not isinstance(result := body.get("result"), str) or not result:
        raise ZhsError("智慧树播放器未返回可用音频地址。")
    return result


def _download(client: httpx.Client, value: str) -> bytes:
    url = _media_url(value)
    for _ in range(4):
        with client.stream("GET", url) as response:
            redirect = response.next_request
            if redirect is not None:
                url = _media_url(str(redirect.url))
                continue
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if content_type and not (
                content_type.startswith(("audio/", "video/"))
                or content_type in {"application/octet-stream", "application/mp4"}
            ):
                raise ZhsError("附件返回的是页面或非音频内容。")
            audio = bytearray()
            for chunk in response.iter_bytes():
                if len(audio) + len(chunk) > MAX_AUDIO_BYTES:
                    raise ZhsError("单份音频超过 25 MB。")
                audio.extend(chunk)
            if not audio:
                raise ZhsError("音频文件为空。")
            return bytes(audio)
    raise ZhsError("音频链接重定向次数过多。")


class ListeningMedia:
    """缓存已下载附件，相同录音可跨小题复用。"""

    def __init__(self, session: ZhsSession, client: httpx.Client, folder: Path) -> None:
        self._session = session
        self._client = client
        self._folder = folder
        self._assets: dict[tuple[str | int | None, str | None], Path] = {}
        self._files: dict[str, Path] = {}

    def fetch(self, attachment: AudioAttachment) -> Path:
        """从课堂附件链接或播放器读取音频。"""
        extension = attachment.extension
        if extension not in AUDIO_SUFFIXES:
            raise ZhsError("暂不支持该音频格式。")
        key = (attachment.resource_id, attachment.url)
        if key in self._assets:
            return self._assets[key]

        try:
            audio = self._read(attachment)
        except httpx.HTTPError as exc:
            raise ZhsError("音频下载失败，请检查平台登录和播放权限。") from exc

        digest = hashlib.sha256(audio).hexdigest()
        path = self._files.get(digest)
        if path is None:
            path = self._folder / f"audio-{len(self._files) + 1:02}{extension}"
            path.write_bytes(audio)
            self._files[digest] = path
        self._assets[key] = path
        return path

    def _read(self, attachment: AudioAttachment) -> bytes:
        if attachment.url:
            try:
                return _download(self._client, attachment.url)
            except (ZhsError, httpx.HTTPError):
                if not attachment.resource_id:
                    raise
        if not attachment.resource_id:
            raise ZhsError("附件没有播放地址或资源 ID。")
        return _download(self._client, _player_url(self._session, attachment.resource_id))
