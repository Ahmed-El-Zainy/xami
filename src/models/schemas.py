# models/schemas.py
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class DocumentUpload(BaseModel):
    filename: str
    content_type: str = "application/pdf"

class OCRResult(BaseModel):
    text: str
    confidence: float
    processing_time: float
    language_detected: str
    num_pages: int

class TextChunk(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any]
    chunk_index: int
    source_file: str
    page_number: Optional[int] = None
    
class EmbeddingResult(BaseModel):
    chunk_id: str
    embedding: List[float]
    text: str
    metadata: Dict[str, Any]

class SearchQuery(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)
    include_metadata: bool = True
    rerank: bool = True

class SearchResult(BaseModel):
    chunk_id: str
    text: str
    score: float
    metadata: Dict[str, Any]
    rerank_score: Optional[float] = None

class RAGResponse(BaseModel):
    query: str
    answer: str
    sources: List[SearchResult]
    processing_time: float
    confidence_score: float

# Goal 3: Structured evaluation
class RubricCriterion(BaseModel):
    id: str
    name: str
    weight: float = Field(ge=0.0, le=1.0, default=0.2)
    description: Optional[str] = None

class EvaluationRubric(BaseModel):
    criteria: List[RubricCriterion]
    notes: Optional[str] = None

class CriterionScore(BaseModel):
    id: str
    name: str
    weight: float
    score: float = Field(ge=0.0, le=1.0)
    rationale: Optional[str] = None

class ReliabilitySignals(BaseModel):
    hallucination_risk: float = Field(ge=0.0, le=1.0, default=0.0)
    off_topic_risk: float = Field(ge=0.0, le=1.0, default=0.0)
    citation_coverage: float = Field(ge=0.0, le=1.0, default=0.0)
    language_match: float = Field(ge=0.0, le=1.0, default=1.0)
    length_adequacy: float = Field(ge=0.0, le=1.0, default=0.5)

class EvaluationRecord(BaseModel):
    question: str
    student_answer: str
    correct_answer: str
    rubric: EvaluationRubric
    total_score: float = Field(ge=0.0, le=10.0)
    criteria_scores: List[CriterionScore]
    reliability: ReliabilitySignals
    evaluation_text: str
    created_at: datetime
    id: Optional[str] = None

# Goal 4: Topic assignment
class TopicCandidate(BaseModel):
    topic_id: Optional[int] = None
    topic_name: str
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)

class TopicAssignmentRequest(BaseModel):
    question: str
    answer: Optional[str] = None
    scope_filters: Optional[Dict[str, Any]] = None  # filter inside Qdrant for candidate topics
    top_k: int = 5
    update_qdrant: bool = False

class TopicAssignmentResponse(BaseModel):
    candidates: List[TopicCandidate]
    assigned: Optional[TopicCandidate] = None

class ProcessingStatus(BaseModel):
    status: str  # "processing", "completed", "failed"
    message: str
    progress: float  # 0.0 to 1.0
    timestamp: datetime
    file_id: str

class DocumentInfo(BaseModel):
    id: str
    filename: str
    upload_time: datetime
    processing_status: str
    page_count: Optional[int] = None
    chunk_count: Optional[int] = None
    file_size: int
    language: Optional[str] = None

class HealthCheck(BaseModel):
    status: str
    timestamp: datetime
    services: Dict[str, bool]  # Service availability status