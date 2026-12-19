"""知到考试做题器

提供 ExamWorker 类，实现做考试的完整流程：
doExam → 生成答案（缓存/LLM/随机）→ saveStudentAnswer → [可选] submit

与 HomeworkWorker 的关键差异：
- **无心跳**：已抓包确认考试无心跳机制（不像 AI 考试有 updateUserUsedTime）
- **可选提交**：默认不提交（仅保存答案），用户指定 --submit 时调用 submit API
- **无检查对错**：无 lookExam/getStuAnswerInfo，不做错题分析和重做循环
- **源感知延迟**：仅缓存/随机答案延迟（避免 API 限流），LLM 答案不延迟（LLM API 本身有延迟）
- **examType=1**：saveStudentAnswer 中 examType 为整数 1（作业为空字符串 ""）
- **source=1**：saveStudentAnswer 额外发送 source=1 明文字段（由 API 层处理）

继承 HomeworkWorker 复用答案生成逻辑（缓存 → LLM → 随机）。
"""

from __future__ import annotations

import random
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from loguru import logger

from zhs.config import AppConfig
from zhs.exceptions import ApiError, ZhsError
from zhs.reporter import ProgressReporter
from zhs.session import ZhsSession
from zhs.utils.display import _C, msg_done, msg_error, msg_info, msg_warn, progress_bar, styled
from zhs.utils.html import extract_text
from zhs.zhidao.exam.models import ExamDetail, ExamInfo
from zhs.zhidao.homework.models import (
    HomeworkQuestion,
)
from zhs.zhidao.homework.worker import HomeworkWorker

if TYPE_CHECKING:
    from zhs.cache.zhidao_cache import ZhidaoHomeworkCache as HomeworkCache
    from zhs.llm.base import LLMProvider
    from zhs.question_bank.client import QuestionBankClient


# 需要延迟的答案来源（缓存/随机，不含 LLM）
_SLEEP_SOURCES = frozenset({"缓存正确", "缓存排除直接", "无LLM随机"})


def _should_sleep(source: str) -> bool:
    """判断答案来源是否需要延迟（缓存/随机需延迟，LLM 不延迟）"""
    base = source.removesuffix("+题库")
    return base in _SLEEP_SOURCES


class ExamWorker(HomeworkWorker):
    """知到考试做题器

    继承 HomeworkWorker 的答案生成逻辑（缓存 → LLM → 随机），
    覆盖做题流程：doExam → 生成答案 → saveStudentAnswer（不提交）。

    关键差异见模块文档字符串。
    """

    def __init__(
        self,
        session: ZhsSession,
        config: AppConfig,
        cache: HomeworkCache,
        llm: LLMProvider | None = None,
        reporter: ProgressReporter | None = None,
        question_bank: QuestionBankClient | None = None,
        transcription_model: str = "gpt-transcribe",
    ) -> None:
        super().__init__(session, config, cache, llm=llm, reporter=reporter, question_bank=question_bank)
        self._transcription_model = transcription_model

    def _split_questions(
        self, detail: ExamDetail
    ) -> tuple[list[HomeworkQuestion], list[Any]]:
        """拆成普通题与听力复合题（听力题按子题展开）。"""
        from zhs.cli.services.listening_homework import _Item as ListeningItem

        normal: list[HomeworkQuestion] = []
        listening: list[Any] = []
        index = 0
        for part in detail.exam_base.work_exam_parts:
            for question in part.question_dtos:
                index += 1
                # 仅带材料音频（listenData）的复合题按听力处理；
                # 阅读材料题（如 type=9）子题没有音频，走普通题流程，材料在父题题干中。
                if question.children and question.listen_id:
                    for child_index, child in enumerate(question.children, 1):
                        listening.append(ListeningItem(f"{index}.{child_index}", child, question))
                elif question.children:
                    normal.extend(question.children)
                else:
                    normal.append(question)
        return normal, listening

    def _answer_listening(
        self,
        items: list[Any],
        exam: ExamInfo,
        recruit_id: str,
        school_id: str,
    ) -> int:
        """听力复合题：下载音频 → 转写 → LLM 作答 → 逐小题保存。"""
        import httpx

        from zhs.cli.services.listening_homework import _review
        from zhs.cli.services.listening_media import ListeningMedia
        from zhs.cli.services.listening_service import listening_client

        proxy = self._config.proxies.http or self._config.proxies.https or None
        saved = 0
        with ExitStack() as stack:
            from contextlib import closing

            client = stack.enter_context(closing(listening_client(self._config.ai)))
            folder = Path(stack.enter_context(TemporaryDirectory(prefix="zhs-exam-listen-")))
            media_client = stack.enter_context(
                httpx.Client(
                    timeout=30.0,
                    proxy=proxy,
                    headers={"Referer": "https://onlineexamh5new.zhihuishu.com/stuExamWeb.html"},
                )
            )
            media = ListeningMedia(self._session, media_client, folder)
            records, suggestions = _review(
                items, media, client, self._config.ai.model, self._transcription_model
            )
        for item, option_id in suggestions:
            try:
                self._save_answer(item.question, option_id, exam, recruit_id, school_id)
                saved += 1
            except Exception as exc:
                logger.error(f"听力题 {item.number} 保存失败: {exc}")
                self._reporter.print(f"    {msg_error(f'听力题 {item.number} 保存失败: {exc}')}")
        return saved

    def run_exam(self, exam: ExamInfo, recruit_id: str, school_id: str, submit: bool = False) -> int:
        """运行考试做题流程（doExam → 生成答案 → saveStudentAnswer → [可选] submit）

        无心跳、无检查对错。
        默认不提交，仅当 submit=True 时调用 submit API。

        Args:
            exam: 考试信息
            recruit_id: 招募 ID
            school_id: 学校 ID
            submit: 是否自动提交考试（默认 False，仅保存答案）

        Returns:
            已保存答案数量
        """
        # 考试标题
        self._reporter.print()
        self._reporter.print(styled("=" * 60, _C.DIM))
        self._reporter.print(styled(f"考试: {exam.exam_name}", _C.BOLD, _C.BRIGHT_CYAN))
        self._reporter.print(styled("=" * 60, _C.DIM))
        self._reporter.print(f"  课程: {styled(exam.course_name, _C.CYAN)}")
        self._reporter.print(f"  状态: state={exam.state}, 时限={exam.limit_time}分钟")
        self._reporter.print(f"  剩余次数: {exam.fa_student_exam_remain_count}")

        # 1. 获取题目
        self._reporter.print()
        self._reporter.print(msg_info("获取题目..."))
        try:
            detail = self._fetch_exam_detail(exam, recruit_id, school_id)
        except ApiError as exc:
            # doExam 返回 status=-1, msg="3"：开考验证码未通过（本会话尚未校验）
            if str(exc.message).strip() != "3":
                raise
            self._reporter.print(f"  {msg_warn('需要先通过开考验证码，正在自动识别...')}")
            if not self._pass_exam_captcha(exam):
                raise ZhsError("开考验证码识别失败，请在网页端通过验证码后重试") from exc
            detail = self._fetch_exam_detail(exam, recruit_id, school_id)
        questions, listening = self._split_questions(detail)
        total = len(questions) + len(listening)

        if total == 0:
            logger.warning(f"考试 {exam.exam_name} 无题目，跳过")
            self._reporter.print(f"  {msg_error('无题目，跳过')}")
            return 0

        self._reporter.print(f"  共 {styled(str(total), _C.BRIGHT_CYAN)} 题")

        # 2. 逐题生成答案并保存
        self._reporter.print()
        self._reporter.print(msg_info("开始答题..."))
        answer_count = 0
        for i, question in enumerate(questions, 1):
            # 保存选项到缓存
            self._save_options_to_cache(question, exam)  # type: ignore[arg-type]

            # 显示固定进度条
            qt_name = self._get_question_type_name(question.question_type_id)
            question_text = extract_text(question.name)[:30]
            bar_str = progress_bar(i - 1, total, width=30)
            self._reporter.progress(f"  {bar_str} [{styled(qt_name, _C.CYAN)}] {question_text}... ")

            # 生成答案
            answer, source = self._generate_answer_with_source(question, exam)  # type: ignore[arg-type]
            if answer is None:
                self._reporter.wipe_line()
                self._reporter.print(
                    f"  {progress_bar(i, total, width=30)} [{styled(qt_name, _C.CYAN)}] {question_text}"
                )
                self._reporter.print(f"    {msg_warn('无法生成答案，跳过')}")
                logger.warning(f"第 {i} 题无法生成答案，跳过")
                continue

            # 显示答案来源和内容
            answer_display = self._format_answer_display(answer, question)
            source_styled = self._style_source(source)
            self._reporter.wipe_line()
            self._reporter.print(
                f"  {progress_bar(i, total, width=30)} [{styled(qt_name, _C.CYAN)}] {question_text}"
            )
            self._reporter.print(f"    来源: {source_styled}, 答案: {styled(answer_display, _C.BRIGHT_CYAN)}")

            # 保存答案
            try:
                self._save_answer(question, answer, exam, recruit_id, school_id)
                answer_count += 1
                self._reporter.print(f"    {msg_done('已保存')}")
                logger.debug(f"第 {i} 题答案已保存: {answer}")
            except Exception as e:
                self._reporter.print(f"    {msg_error(f'保存失败: {e}')}")
                logger.error(f"第 {i} 题保存答案失败: {e}")

            # 源感知延迟：仅缓存/随机答案延迟，LLM 不延迟
            if _should_sleep(source):
                delay = random.uniform(self._config.exam.delay_min, self._config.exam.delay_max)
                time.sleep(delay)
                logger.debug(f"答案来源={source}, 延迟 {delay:.1f}s")
            else:
                logger.debug(f"答案来源={source}, 不延迟（LLM 答案）")

        # 2b. 听力复合题：子题按转写+LLM 作答并保存
        if listening:
            self._reporter.print()
            self._reporter.print(msg_info(f"开始处理听力题（{len(listening)} 道小题）..."))
            try:
                answer_count += self._answer_listening(listening, exam, recruit_id, school_id)
            except Exception as e:
                logger.error(f"听力题处理失败: {e}")
                self._reporter.print(f"  {msg_error(f'听力题处理失败: {e}')}")

        # 3. 完成（按需提交）
        self._reporter.print()
        self._reporter.print(styled("=" * 60, _C.DIM))
        self._reporter.print(msg_done(f"答题完成: {exam.exam_name} ({answer_count}/{total} 题)"))

        if submit and answer_count > 0:
            # 自动提交
            self._reporter.print(msg_info("正在提交考试..."))
            try:
                self._submit_exam(exam, recruit_id, answer_count)
                self._reporter.print(msg_done("考试已提交"))
                logger.info(f"考试 {exam.exam_name}: 已提交（achieveCount={answer_count}）")
            except Exception as e:
                self._reporter.print(f"  {msg_error(f'提交失败: {e}')}")
                self._reporter.print(f"  {msg_warn('请手动提交考试')}")
                logger.error(f"考试 {exam.exam_name}: 提交失败: {e}")
        else:
            # 不提交，提示用户手动提交
            self._reporter.print(f"  {msg_warn('请手动提交考试（未指定 --submit）')}")
        self._reporter.print(styled("=" * 60, _C.DIM))

        # 题库使用统计
        if self._question_bank is not None:
            success, total = self._question_bank.get_usage_stats()
            if total > 0:
                self._reporter.print(msg_info(f"题库使用: 成功 {success} 次 / 总查询 {total} 次"))

        logger.info(f"考试 {exam.exam_name}: 答题完成，已保存 {answer_count}/{total} 题")
        return answer_count

    def _pass_exam_captcha(self, exam: ExamInfo, attempts: int = 5) -> bool:
        """自动识别并通过开考验证码（changeCodeImg → 识别 → codeImgIsRight）

        Args:
            exam: 考试信息
            attempts: 最多尝试次数（每次换一张验证码）

        Returns:
            True 表示验证通过
        """
        from zhs.cli.services.listening_service import listening_client

        with listening_client(self._config.ai) as client:
            for attempt in range(1, attempts + 1):
                try:
                    captcha = self._session.exam_get_captcha()
                    code = self._recognize_captcha(client, captcha.get("url") or "")
                    if not code:
                        logger.warning(f"验证码识别为空（第 {attempt}/{attempts} 次），换一张重试")
                        continue
                    if self._session.exam_verify_captcha(code, captcha.get("keyCaptchaKey", ""), exam.id):
                        logger.info(f"开考验证码通过（第 {attempt} 次，识别为 {code}）")
                        return True
                    logger.warning(f"开考验证码校验失败（识别为 {code}，第 {attempt}/{attempts} 次），换一张重试")
                except (ApiError, OSError) as e:
                    logger.warning(f"开考验证码处理异常（第 {attempt}/{attempts} 次）: {e}")
        return False

    def _recognize_captcha(self, client: Any, data_uri: str) -> str:
        """用视觉模型识别 4 位验证码（data:image/...;base64,...）

        Returns:
            识别出的验证码（去除空白），失败返回空字符串
        """
        import re

        if not data_uri:
            return ""
        _, _, payload = data_uri.partition(",")
        try:
            result = client.chat.completions.create(
                model=self._config.ai.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "识别这张验证码图片中的 4 个字符，只输出字符本身，不要解释。",
                            },
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{payload}"}},
                        ],
                    }
                ],
                max_tokens=20,
                temperature=0,
            )
            text = (result.choices[0].message.content or "").strip() if result.choices else ""
        except Exception as e:
            logger.warning(f"验证码识别请求失败: {e}")
            return ""
        return re.sub(r"[^0-9A-Za-z]", "", text)[:4]

    def _fetch_exam_detail(self, exam: ExamInfo, recruit_id: str, school_id: str) -> ExamDetail:
        """调用 doExam 获取题目详情

        响应结构与 doHomework 一致（rt.examBase.workExamParts[].questionDtos[]），
        用 ExamDetail 解析（保留子题、音频附件与 listenId）。
        """
        result = self._session.exam_do(
            recruit_id=recruit_id,
            exam_id=exam.exam_id,
            student_exam_id=exam.id,
            school_id=school_id,
            course_id=str(exam.course_id),
        )
        return ExamDetail.model_validate(result)

    def _save_answer(
        self,
        question: HomeworkQuestion,
        answer: int | str,
        exam: ExamInfo,  # type: ignore[override]
        recruit_id: str,
        school_id: str,
    ) -> None:
        """保存单题答案（saveStudentAnswer）

        与 HomeworkWorker._save_answer 的差异：
        - 使用 session.exam_save_answer（而非 homework_save_answer）
        - examType=1（整数），作业为 ""（空字符串）
        - source=1 明文字段由 API 层自动添加

        注意：故意窄化参数类型为 ExamInfo（父类为 HomeworkItem），违反 LSP。
        ExamWorker 仅通过 run_exam 调用此方法（不继承 do_homework 流程），
        故实际不会传入 HomeworkItem，LSP 违规安全。
        """
        if not question.eid:
            raise ZhsError(f"题目无 eid，无法保存答案: {extract_text(question.name)[:30]}")

        answer_item: dict[str, Any] = {
            "examId": exam.exam_id,
            "recruitId": recruit_id,
            "stuExamId": exam.id,
            "eid": question.eid,
            "schoolId": school_id,
            "deviceId": "",
            "examType": 1,  # 考试为 1（整数），作业为 ""（空字符串）
            "fromType": 3,
            "answer": answer,
            "dataIds": "",
            "questionType": question.question_type_id,
        }

        self._session.exam_save_answer(answer_item, recruit_id)

    def _submit_exam(self, exam: ExamInfo, recruit_id: str, answer_count: int) -> None:
        """提交考试（submit）

        调用 session.exam_submit 提交考试。
        achieveCount 为已答题数量（字符串型）。

        Args:
            exam: 考试信息
            recruit_id: 招募 ID
            answer_count: 已答题数量

        Raises:
            ZhsError: 提交失败时抛出（statu != "1" 或 API 异常）
        """
        result = self._session.exam_submit(
            recruit_id=recruit_id,
            exam_id=exam.exam_id,
            stu_exam_id=exam.id,
            achieve_count=str(answer_count),
        )
        statu = result.get("statu", "")
        if statu != "1":
            raise ZhsError(f"提交失败: rt.statu={statu}, msg={result.get('msg', '')}")
        logger.debug(f"考试 {exam.exam_name} 提交成功: {result.get('msg', '')}")
