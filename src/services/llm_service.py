# services/llm_service.py
import asyncio
import time
from typing import List, Dict, Any, Optional
import json

import httpx
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config.config_settings import settings
from src.config.logging_config import get_logger, log_execution_time, CustomLoggerTracker
from src.models.schemas import (
    SearchResult,
    RAGResponse,
    EvaluationRubric,
    CriterionScore,
    ReliabilitySignals,
    EvaluationRecord,
    TopicCandidate,
)
from src.utilities.arabic_utils import arabic_processor
from src.services.resource_manager import resource_manager


try:
    custom = CustomLoggerTracker()
    _logger = custom.get_logger("ollama_llm_service")
    _logger.info("Custom Logger Start Working.....")
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    _logger = logging.getLogger("ollama_llm_service")
    _logger.info("Using standard logger - custom logger not available")


class OllamaService:
    def __init__(self):
        self.logger = get_logger(__name__)
        self.base_url = getattr(settings, 'OLLAMA_HOST', 'http://localhost:11434')
        self.model = getattr(settings, 'OLLAMA_MODEL', 'custom-qwen3_30b_a3b_Q3_K_S:latest')
        self._initialized = False

    def _build_ollama_options(self) -> Dict[str, Any]:
        """Conservative Ollama options to reduce memory footprint."""
        opts: Dict[str, Any] = {
            "num_ctx": int(getattr(settings, 'OLLAMA_NUM_CTX', 256)),
            "num_predict": int(getattr(settings, 'OLLAMA_NUM_PREDICT', 256)),
            "temperature": 0.2,
            "repeat_penalty": 1.1,
            "use_mmap": True,
            "use_mlock": False,
        }
        # Optional GPU offload control if provided in settings
        gpu_layers = getattr(settings, 'OLLAMA_GPU_LAYERS', None)
        if gpu_layers is not None:
            try:
                opts["gpu_layers"] = int(gpu_layers)
            except Exception:
                pass
        num_gpu = getattr(settings, 'OLLAMA_NUM_GPU', None)
        if num_gpu is not None:
            try:
                opts["num_gpu"] = int(num_gpu)
            except Exception:
                pass
        # Some backends honor low_vram
        if getattr(settings, 'OLLAMA_LOW_VRAM', None):
            opts["low_vram"] = True
        return opts

    async def initialize(self):
        if self._initialized:
            return
        try:
            await resource_manager.claim("llm")
            self.logger.info(f"Initializing Ollama LLM at {self.base_url} with model {self.model}")
            async with httpx.AsyncClient(timeout=120.0) as client: # Increased timeout to 120 seconds
                # Try a trivial generation to validate
                payload = {
                    "model": self.model,
                    "prompt": "hi",
                    "stream": False,
                    "options": self._build_ollama_options(),
                    "keep_alive": 0,
                }
                resp = await client.post(f"{self.base_url}/api/generate", json=payload)
                if resp.status_code != 200:
                    raise RuntimeError(f"Ollama generate failed: {resp.status_code} {resp.text}")
                _ = resp.json().get("response", "")
            self._initialized = True
            self.logger.info("Ollama LLM initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize Ollama LLM: {str(e)}")
            raise

    async def _generate_text(self, prompt: str, system: Optional[str] = None) -> str:
        try:
            await self.initialize()
            data = {
                "model": self.model,
                "prompt": (f"{system}\n\n{prompt}" if system else prompt),
                "stream": False,
                "options": self._build_ollama_options(),
                "keep_alive": 0,
            }
            async with httpx.AsyncClient(timeout=None) as client:
                resp = await client.post(f"{self.base_url}/api/generate", json=data)
                if resp.status_code != 200:
                    return f"عذراً، فشل التوليد: {resp.status_code}"
                out = resp.json()
                return out.get("response", "")
        except Exception as e:
            self.logger.error(f"Ollama generation error: {str(e)}")
            return f"عذراً، حدث خطأ في توليد الإجابة: {str(e)}"

    async def _build_rag_prompt(
        self,
        query: str,
        search_results: List[SearchResult],
        conversation_history: Optional[List[Dict[str, str]]] = None
    ) -> str:
        # Detect language
        query_language = arabic_processor.detect_language(query)

        # Build context
        context_parts = []
        for i, result in enumerate(search_results[:10], 1):
            context_parts.append(f"[مصدر {i}]\n{result.text}\n")
        context = "\n".join(context_parts)

        # History
        history_text = ""
        if conversation_history:
            parts = []
            for turn in conversation_history[-5:]:
                parts.append(f"المستخدم: {turn.get('user', '')}")
                parts.append(f"المساعد: {turn.get('assistant', '')}")
            history_text = "\n".join(parts)

        if query_language in ("ar", "mixed"):
            prompt = f"""
أنت مساعد ذكي متخصص في التعليم الثانوي العربي. أجب عن أسئلة الطلاب اعتماداً فقط على المصادر المرجعية التالية.

{'## سياق المحادثة السابقة:' + chr(10) + history_text + chr(10) if history_text else ''}

## المحتوى المرجعي:
{context}

## سؤال الطالب:
{query}

## تعليمات الإجابة:
1. اكتب الإجابة بالعربية الفصحى بدقة ووضوح
2. استخدم فقط المعلومات الموجودة في المحتوى المرجعي أعلاه
3. إذا لم تتوفر الإجابة في المصادر، اذكر ذلك صراحة
4. قدم أمثلة أو خطوات حل عند الإمكان
5. حافظ على تنظيم الإجابة باستخدام نقاط مرتبة

## الإجابة:
"""
        else:
            prompt = f"""
You are an assistant specialized in Arabic secondary education. Answer the student's question using ONLY the reference content below. Respond in Arabic.

{'## Previous Conversation Context:' + chr(10) + history_text + chr(10) if history_text else ''}

## Reference Content:
{context}

## Student Question:
{query}

## Answer Instructions:
1. Respond in Modern Standard Arabic clearly and accurately
2. Use only the information present in the reference content
3. If not found, explicitly say so
4. Provide examples or steps when possible
5. Use structured bullet points

## Answer:
"""
        return prompt

    async def _calculate_confidence_score(
        self,
        query: str,
        response: str,
        search_results: List[SearchResult]
    ) -> float:
        try:
            factors = []
            if search_results:
                avg_source = sum(r.score for r in search_results) / len(search_results)
                factors.append(avg_source)
            length = len(response.split())
            if 10 <= length <= 250:
                factors.append(1.0)
            elif length < 10:
                factors.append(0.3)
            else:
                factors.append(max(0.5, 1.0 - (length - 250) / 400))
            q_lang = arabic_processor.detect_language(query)
            r_lang = arabic_processor.detect_language(response)
            factors.append(1.0 if q_lang == r_lang or r_lang == 'ar' else 0.7)
            bad_terms = ["عذراً", "لم أتمكن", "خطأ", "غير متأكد"]
            factors.append(0.3 if any(bt in response for bt in bad_terms) else 1.0)
            weights = [0.4, 0.2, 0.2, 0.2]
            score = sum(f * w for f, w in zip(factors, weights))
            return min(max(score, 0.0), 1.0)
        except Exception:
            return 0.5

    @log_execution_time
    async def generate_rag_response(
        self,
        query: str,
        search_results: List[SearchResult],
        conversation_history: Optional[List[Dict[str, str]]] = None
    ) -> RAGResponse:
        start = time.time()
        try:
            prompt = await self._build_rag_prompt(query, search_results, conversation_history)
            response_text = await self._generate_text(prompt)
            conf = await self._calculate_confidence_score(query, response_text, search_results)
            elapsed = time.time() - start
            return RAGResponse(
                query=query,
                answer=response_text,
                sources=search_results,
                processing_time=elapsed,
                confidence_score=conf,
            )
        except Exception as e:
            elapsed = time.time() - start
            self.logger.error(f"Ollama RAG failed: {str(e)}")
            return RAGResponse(
                query=query,
                answer=f"عذراً، حدث خطأ: {str(e)}",
                sources=search_results,
                processing_time=elapsed,
                confidence_score=0.0,
            )

    # Convenience helpers similar to Gemini service
    async def summarize_text(self, text: str, max_length: int = 200) -> str:
        language = arabic_processor.detect_language(text)
        if language in ("ar", "mixed"):
            prompt = f"لخص النص التالي في {max_length} كلمة كحد أقصى:\n\n{text}\n\nالملخص:"
        else:
            prompt = f"Summarize the following text in maximum {max_length} words in Arabic:\n\n{text}\n\nSummary:"
        return await self._generate_text(prompt)

    async def generate_questions(self, text: str, num_questions: int = 3) -> List[str]:
        prompt = f"""
بناءً على النص التعليمي التالي، أنشئ {num_questions} أسئلة تعليمية مفيدة:

{text}

الأسئلة:
"""
        resp = await self._generate_text(prompt)
        qs: List[str] = []
        for line in resp.split('\n'):
            s = line.strip()
            if not s:
                continue
            if s.startswith('- ') or s.startswith('• ') or any(s.startswith(f"{i}.") for i in range(1, 11)):
                qs.append(s.lstrip('- •0123456789. ').strip())
        return qs[:num_questions]

    async def generate_scoped_questions_with_citations(
        self,
        labeled_context: List[Dict[str, Any]],
        num_questions: int = 5,
        language: str = "ar",
    ) -> List[Dict[str, Any]]:
        """Generate exactly N questions using provided labeled context and return questions with citations.

        labeled_context: List of {"id": "S1", "text": str, "meta": {source_file, page, chapter, section}}
        Returns: [{"question": str, "sources": ["S1","S3"]}, ...]
        """
        # Build labeled context block
        parts: List[str] = []
        for item in labeled_context:
            src_meta = item.get("meta", {})
            src_label = item.get("id")
            file_name = os.path.basename(str(src_meta.get("source_file", "")))
            page = src_meta.get("page")
            chapter = src_meta.get("chapter")
            header_bits = [f"{src_label}", file_name]
            if chapter:
                header_bits.append(f"chapter: {chapter}")
            if page is not None:
                header_bits.append(f"page: {page}")
            header = " | ".join(header_bits)
            parts.append(f"[{header}]\n{item.get('text','')}")
        context_block = "\n\n".join(parts)

        # Instruction and format
        if language in ("ar", "mixed"):
            instruction = (
                f"أنشئ بالضبط {num_questions} أسئلة قصيرة وواضحة تعتمد فقط على المصادر الموسومة أدناه. "
                "لكل سؤال أرفق مصادرك كقائمة من معرفات المصادر مثل ['S1','S3']. "
                "أعِد الناتج بصيغة JSON فقط دون نص إضافي وفق البنية: "
                "{\"questions\":[{\"question\":\"...\",\"sources\":[\"S1\"]}, ...]}"
            )
        else:
            instruction = (
                f"Generate exactly {num_questions} concise questions using ONLY the labeled sources below. "
                "For each question, include citations as a list of source ids like ['S1','S3']. "
                "Return JSON only with the shape: {\"questions\":[{\"question\":\"...\",\"sources\":[\"S1\"]}, ...]}"
            )

        prompt = (
            f"{instruction}\n\n"
            f"## Labeled Sources\n{context_block}\n\n"
            f"JSON:"
        )

        raw = await self._generate_text(prompt)
        # Try parse JSON
        try:
            data = json.loads(raw)
            questions = data.get("questions", [])
            # normalize and clamp to exactly N
            out: List[Dict[str, Any]] = []
            for q in questions[:num_questions]:
                qq = {
                    "question": str(q.get("question", "")).strip(),
                    "sources": [str(s) for s in (q.get("sources", []) or [])],
                }
                if qq["question"]:
                    out.append(qq)
            # pad if fewer than requested (fallback: take first label)
            while len(out) < num_questions:
                out.append({"question": "", "sources": [labeled_context[0]["id"]] if labeled_context else []})
            return out[:num_questions]
        except Exception:
            # Fallback: parse list lines and attach first source
            qs: List[Dict[str, Any]] = []
            for line in raw.split('\n'):
                s = line.strip()
                if not s:
                    continue
                if s.startswith('- ') or any(s.startswith(f"{i}.") for i in range(1, 11)):
                    text = s.lstrip('- 0123456789.').strip()
                    qs.append({
                        "question": text,
                        "sources": [labeled_context[0]["id"]] if labeled_context else []
                    })
            return qs[:num_questions]

    async def evaluate_answer(self, question: str, student_answer: str, correct_answer: str) -> Dict[str, Any]:
        rubric = EvaluationRubric(
            criteria=[
                {"id": "correctness", "name": "Correctness", "weight": 0.4},
                {"id": "completeness", "name": "Completeness", "weight": 0.25},
                {"id": "reasoning", "name": "Reasoning", "weight": 0.2},
                {"id": "clarity", "name": "Clarity", "weight": 0.1},
                {"id": "language", "name": "Language Quality", "weight": 0.05},
            ]
        )

        rubric_json = rubric.model_dump()
        prompt = (
            "قيم إجابة الطالب مقارنة بالإجابة المرجعية وفق المعايير التالية، وأعد JSON فقط.\n"
            f"السؤال: {question}\n\n"
            f"إجابة الطالب: {student_answer}\n\n"
            f"الإجابة المرجعية: {correct_answer}\n\n"
            "المعايير (id, name, weight):\n"
            f"{json.dumps(rubric_json['criteria'], ensure_ascii=False)}\n\n"
            "أعد JSON بالشكل التالي فقط: {\n"
            " \"total_score\": number (0-10),\n"
            " \"criteria_scores\": [{\"id\":str, \"name\":str, \"weight\":number, \"score\":number (0-1), \"rationale\":str}],\n"
            " \"reliability\": {\"hallucination_risk\":0-1, \"off_topic_risk\":0-1, \"citation_coverage\":0-1, \"language_match\":0-1, \"length_adequacy\":0-1},\n"
            " \"evaluation_text\": str\n"
            "}"
        )

        raw = await self._generate_text(prompt)
        try:
            data = json.loads(raw)
        except Exception:
            # Fallback minimal structure
            data = {
                "total_score": 5.0,
                "criteria_scores": [
                    {"id": c["id"], "name": c["name"], "weight": c["weight"], "score": 0.5, "rationale": ""}
                    for c in rubric_json["criteria"]
                ],
                "reliability": {
                    "hallucination_risk": 0.0,
                    "off_topic_risk": 0.0,
                    "citation_coverage": 0.0,
                    "language_match": 1.0,
                    "length_adequacy": 0.5,
                },
                "evaluation_text": raw,
            }

        # Normalize and clamp
        try:
            total = float(data.get("total_score", 0.0))
            total = max(0.0, min(10.0, total))
            crit = []
            for c in data.get("criteria_scores", []):
                crit.append(CriterionScore(
                    id=str(c.get("id", "")),
                    name=str(c.get("name", "")),
                    weight=float(c.get("weight", 0.0)),
                    score=max(0.0, min(1.0, float(c.get("score", 0.0)))),
                    rationale=str(c.get("rationale", "")) or None,
                ).model_dump())
            rel = data.get("reliability", {})
            reliability = ReliabilitySignals(
                hallucination_risk=max(0.0, min(1.0, float(rel.get("hallucination_risk", 0.0)))),
                off_topic_risk=max(0.0, min(1.0, float(rel.get("off_topic_risk", 0.0)))),
                citation_coverage=max(0.0, min(1.0, float(rel.get("citation_coverage", 0.0)))),
                language_match=max(0.0, min(1.0, float(rel.get("language_match", 1.0)))),
                length_adequacy=max(0.0, min(1.0, float(rel.get("length_adequacy", 0.5)))),
            ).model_dump()

            record = EvaluationRecord(
                question=question,
                student_answer=student_answer,
                correct_answer=correct_answer,
                rubric=EvaluationRubric(criteria=[
                    # rebuild rubric pydantic objects
                    type("RC", (), {})
                ]).model_copy(update=rubric_json),
                total_score=total,
                criteria_scores=[CriterionScore(**c) for c in crit],
                reliability=ReliabilitySignals(**reliability),
                evaluation_text=str(data.get("evaluation_text", "")),
                created_at=datetime.utcnow(),
            )
            # Return dict for API compatibility
            return record.model_dump()
        except Exception:
            # Minimal fallback
            return {
                "total_score": 5.0,
                "criteria_scores": [],
                "reliability": {
                    "hallucination_risk": 0.0,
                    "off_topic_risk": 0.0,
                    "citation_coverage": 0.0,
                    "language_match": 1.0,
                    "length_adequacy": 0.5
                },
                "evaluation_text": raw,
                "created_at": datetime.utcnow().isoformat(),
            }

    async def health_check(self) -> bool:
        try:
            await self.initialize()
            return True
        except Exception:
            return False

    async def get_service_info(self) -> Dict[str, Any]:
        healthy = await self.health_check()
        return {
            "service": "Ollama LLM Service",
            "base_url": self.base_url,
            "model": self.model,
            "healthy": healthy,
        }

    async def classify_topic(
        self,
        question: str,
        answer: Optional[str],
        candidates: List[Dict[str, Any]],
        language: str = "ar",
    ) -> List[TopicCandidate]:
        """LLM-based topic classification over a provided candidate list.

        candidates: list of {topic_id, topic_name, context?}
        Returns ranked candidates with confidence in [0,1].
        """
        # Build prompt
        lines = []
        for i, c in enumerate(candidates, 1):
            line = {
                "id": c.get("topic_id"),
                "name": c.get("topic_name"),
                "context": (c.get("context") or "")[:300],
            }
            lines.append(line)
        if language in ("ar", "mixed"):
            instruction = (
                "صنّف السؤال والإجابة (إن وجدت) إلى أقرب موضوع من القائمة التالية. "
                "أعد JSON فقط يحوي قائمة 'candidates' كل عنصر فيها: {topic_id, topic_name, confidence}. "
                "قِيِّم الثقة بين 0 و1."
            )
        else:
            instruction = (
                "Classify the Q&A to the closest topic from the list. "
                "Return JSON only: {\"candidates\":[{\"topic_id\":int|null,\"topic_name\":str,\"confidence\":0-1}]}."
            )
        payload = {
            "question": question,
            "answer": answer or "",
            "topics": lines,
        }
        prompt = f"{instruction}\n\nDATA:\n{json.dumps(payload, ensure_ascii=False)}\n\nJSON:"
        raw = await self._generate_text(prompt)
        out: List[TopicCandidate] = []
        try:
            data = json.loads(raw)
            for c in data.get("candidates", []):
                out.append(TopicCandidate(
                    topic_id=c.get("topic_id"),
                    topic_name=str(c.get("topic_name", "")),
                    confidence=max(0.0, min(1.0, float(c.get("confidence", 0.0))))
                ))
        except Exception:
            # Fallback: choose the first candidate heuristically
            if lines:
                out.append(TopicCandidate(topic_id=lines[0]["id"], topic_name=lines[0]["name"], confidence=0.5))
        return out


# Global instance
llm_service = OllamaService()
try:
    import gc
    resource_manager.register("llm", lambda: gc.collect())
except Exception:
    pass


