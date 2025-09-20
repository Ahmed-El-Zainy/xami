# Gradio client to test FastAPI service
import gradio as gr
import requests
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

API_BASE_URL = "http://localhost:8000/api/v1"

    
class RAGClient:
    def __init__(self, base_url: str = API_BASE_URL):
        self.base_url = base_url
        self.conversation_history: List[Dict[str, str]] = []
        
    def health(self) -> Dict:
        try:
            r = requests.get(f"{self.base_url}/health/", timeout=10)
            return r.json()
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def upload_pdf(self, file_path: str) -> Tuple[bool, str]:
        try:
            with open(file_path, "rb") as f:
                files = {"file": f}
                r = requests.post(f"{self.base_url}/upload-document/", files=files, timeout=600)
            if r.status_code == 200:
                return True, json.dumps(r.json(), ensure_ascii=False, indent=2)
            return False, r.text
        except Exception as e:
            return False, str(e)

    def index_local(self, payload: Dict) -> Tuple[bool, str]:
        try:
            r = requests.post(f"{self.base_url}/index-local/", json=payload, timeout=None)
            if r.status_code == 200:
                return True, json.dumps(r.json(), ensure_ascii=False, indent=2)
            return False, r.text
        except Exception as e:
            return False, str(e)
    
    def rag_query(self, query: str, top_k: int = 5, rerank: bool = True, filters: Optional[Dict] = None) -> Dict:
        params = {
            "query": query,
            "top_k": top_k,
            "rerank": rerank,
            "conversation_history": json.dumps(self.conversation_history[-3:]) if self.conversation_history else None,
        }
        if filters:
            # Add known filters as query params
            for k in ["curriculum", "grade", "subject", "term", "book", "chapter", "section"]:
                if k in filters:
                    params[k] = filters[k]
        r = requests.post(f"{self.base_url}/rag-query/", params=params)
        if r.status_code == 200:
            data = r.json()
            self.conversation_history.append({"user": query, "assistant": data.get("answer", "")})
            return data
        return {"error": r.text}

    def generate_scoped_questions(self, body: Dict) -> Dict:
        r = requests.post(f"{self.base_url}/generate-questions-scoped/", json=body)
        return r.json() if r.status_code == 200 else {"error": r.text}

    def evaluate(self, body: Dict) -> Dict:
        r = requests.post(f"{self.base_url}/evaluate-answer/", json=body)
        return r.json() if r.status_code == 200 else {"error": r.text}

    def classify_topic(self, body: Dict) -> Dict:
        r = requests.post(f"{self.base_url}/classify-topic/", json=body)
        return r.json() if r.status_code == 200 else {"error": r.text}


client = RAGClient()


def ui_health():
    return json.dumps(client.health(), ensure_ascii=False, indent=2)


def ui_upload(pdf_file) -> str:
    if not pdf_file:
        return "No file"
    ok, msg = client.upload_pdf(pdf_file.name)
    return msg if ok else f"Error: {msg}"


def ui_index_local(pdf_path: str, curriculum: str, grade: str, subject: str, subject_id: str,
                   term: str, book: str, chapter: str, section: str,
                   topics_json: str, topic_details: str) -> str:
    try:
        payload: Dict = {"pdf_path": pdf_path}
        hierarchy = {
            "curriculum": curriculum or None,
            "grade": grade or None,
            "subject": subject or None,
            "subject_id": int(subject_id) if subject_id else None,
            "term": term or None,
            "book": book or None,
            "chapter": chapter or None,
            "section": section or None,
        }
        payload["hierarchy"] = {k: v for k, v in hierarchy.items() if v is not None}
        if topics_json.strip():
            payload["topics"] = json.loads(topics_json)
        if topic_details.strip():
            payload["topic_details"] = topic_details
        ok, msg = client.index_local(payload)
        return msg if ok else f"Error: {msg}"
    except Exception as e:
        return f"Error: {str(e)}"

    
def ui_rag(query: str, top_k: int, rerank: bool, filters_json: str) -> str:
    filters = None
    if filters_json.strip():
        try:
            filters = json.loads(filters_json)
        except Exception as e:
            return f"Bad filters JSON: {e}"
    data = client.rag_query(query, top_k=top_k, rerank=rerank, filters=filters)
    return json.dumps(data, ensure_ascii=False, indent=2)


def ui_scoped_questions(book: str, subject: str, subject_id: str, chapter: str, section: str,
                        topic_id: str, topic_name: str, num_q: int, language: str) -> str:
    body = {
        "book": book or None,
        "subject": subject or None,
        "subject_id": int(subject_id) if subject_id else None,
        "chapter": chapter or None,
        "section": section or None,
        "topic_id": int(topic_id) if topic_id else None,
        "topic_name": topic_name or None,
        "num_questions": num_q,
        "language": language or None,
    }
    body = {k: v for k, v in body.items() if v is not None}
    data = client.generate_scoped_questions(body)
    return json.dumps(data, ensure_ascii=False, indent=2)


def ui_evaluate(question: str, student_answer: str, correct_answer: str, rubric_json: str) -> str:
    body = {
        "question": question,
        "student_answer": student_answer,
        "correct_answer": correct_answer,
    }
    if rubric_json.strip():
        try:
            body["rubric"] = json.loads(rubric_json)
        except Exception as e:
            return f"Bad rubric JSON: {e}"
    data = client.evaluate(body)
    return json.dumps(data, ensure_ascii=False, indent=2)


def ui_classify_topic(question: str, answer: str, scope_filters_json: str, top_k: int, update_qdrant: bool) -> str:
    body = {
        "question": question,
        "answer": answer or None,
        "top_k": top_k,
        "update_qdrant": update_qdrant,
    }
    if scope_filters_json.strip():
        try:
            body["scope_filters"] = json.loads(scope_filters_json)
        except Exception as e:
            return f"Bad scope_filters JSON: {e}"
    data = client.classify_topic(body)
    return json.dumps(data, ensure_ascii=False, indent=2)


with gr.Blocks(title="Arabic Educational RAG - Service Tester") as demo:
    gr.Markdown("""
    # Arabic Educational RAG - Service Tester
    Service must be running at http://localhost:8000/api/v1
    """)

    with gr.Tab("Health"):
        btn = gr.Button("Check Health")
        out = gr.Code(label="Health", language="json")
        btn.click(fn=ui_health, outputs=out)

    with gr.Tab("Index PDF"):
        gr.Markdown("Upload a PDF (runs OCR→chunk→embed) or index an existing local PDF path with metadata.")
        with gr.Row():
            up = gr.File(label="Upload PDF", file_types=[".pdf"], interactive=True)
            up_btn = gr.Button("Upload & Start Indexing")
        up_out = gr.Code(label="Upload Response", language="json")
        up_btn.click(fn=ui_upload, inputs=up, outputs=up_out)

        gr.Markdown("Index Local PDF Path")
        with gr.Row():
            pdf_path = gr.Textbox(label="PDF Path on Server", placeholder="/absolute/path/to/file.pdf")
        with gr.Row():
            curriculum = gr.Textbox(label="curriculum")
            grade = gr.Textbox(label="grade")
            subject = gr.Textbox(label="subject")
            subject_id = gr.Textbox(label="subject_id (int)")
            term = gr.Textbox(label="term")
        with gr.Row():
            book = gr.Textbox(label="book")
            chapter = gr.Textbox(label="chapter")
            section = gr.Textbox(label="section")
        topics_json = gr.Textbox(label="topics JSON (e.g. [{\"topic_name\":\"...\",\"topic_id\":1}])")
        topic_details = gr.Textbox(label="topic_details")
        idx_btn = gr.Button("Index Local Path")
        idx_out = gr.Code(label="Index Response", language="json")
        idx_btn.click(
            fn=ui_index_local,
            inputs=[pdf_path, curriculum, grade, subject, subject_id, term, book, chapter, section, topics_json, topic_details],
            outputs=idx_out,
        )

    with gr.Tab("RAG Query"):
        query = gr.Textbox(label="Query")
        topk = gr.Slider(label="top_k", minimum=1, maximum=20, value=5, step=1)
        rerank = gr.Checkbox(label="rerank", value=True)
        filters_json = gr.Textbox(label="Optional filters JSON (curriculum, grade, subject, term, book, chapter, section)")
        q_btn = gr.Button("Run RAG Query")
        q_out = gr.Code(label="RAG Response", language="json")
        q_btn.click(fn=ui_rag, inputs=[query, topk, rerank, filters_json], outputs=q_out)

    with gr.Tab("Scoped Questions"):
        with gr.Row():
            book = gr.Textbox(label="book")
            subject = gr.Textbox(label="subject")
            subject_id = gr.Textbox(label="subject_id (int)")
        with gr.Row():
            chapter = gr.Textbox(label="chapter")
            section = gr.Textbox(label="section")
        with gr.Row():
            topic_id = gr.Textbox(label="topic_id (int)")
            topic_name = gr.Textbox(label="topic_name")
        with gr.Row():
            num_q = gr.Slider(label="num_questions", minimum=1, maximum=20, value=5, step=1)
            language = gr.Textbox(label="language (ar/en)", value="en")
        sq_btn = gr.Button("Generate Scoped Questions")
        sq_out = gr.Code(label="Questions", language="json")
        sq_btn.click(fn=ui_scoped_questions, inputs=[book, subject, subject_id, chapter, section, topic_id, topic_name, num_q, language], outputs=sq_out)

    with gr.Tab("Evaluate Answer"):
        e_q = gr.Textbox(label="Question")
        e_sa = gr.Textbox(label="Student Answer")
        e_ca = gr.Textbox(label="Correct Answer")
        e_rub = gr.Textbox(label="Optional rubric JSON")
        e_btn = gr.Button("Evaluate")
        e_out = gr.Code(label="Evaluation", language="json")
        e_btn.click(fn=ui_evaluate, inputs=[e_q, e_sa, e_ca, e_rub], outputs=e_out)

    with gr.Tab("Classify Topic"):
        c_q = gr.Textbox(label="Question")
        c_a = gr.Textbox(label="Answer (optional)")
        c_scope = gr.Textbox(label="scope_filters JSON (e.g. book,subject)")
        c_topk = gr.Slider(label="top_k", minimum=1, maximum=20, value=5, step=1)
        c_update = gr.Checkbox(label="update_qdrant", value=False)
        c_btn = gr.Button("Classify")
        c_out = gr.Code(label="Topic Assignment", language="json")
        c_btn.click(fn=ui_classify_topic, inputs=[c_q, c_a, c_scope, c_topk, c_update], outputs=c_out)

if __name__ == "__main__":
    demo.launch()