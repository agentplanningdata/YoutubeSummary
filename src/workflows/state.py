"""
YouTube Video Analysis Workflow State Definition

이 모듈은 LangGraph 워크플로우에서 사용되는 상태 정의를 담고 있습니다.
"""

from typing import List, Dict, Optional, Annotated
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class YouTubeVideoState(TypedDict):
    """
    YouTube 영상 분석 워크플로우의 전체 상태를 정의합니다.
    
    Attributes:
        # User Input
        channel_query: str - 사용자가 입력한 채널 검색 쿼리
        
        # Channel Search Results
        search_results: List[Dict] - 채널 검색 결과 목록
        selected_channel: Optional[Dict] - 선택된 채널 정보
        
        # Video Information
        latest_video: Optional[Dict] - 최신 영상 정보
        video_transcript: List[Dict] - 영상 자막 데이터
        
        # RAG Components
        processed_chunks: List[Dict] - 처리된 텍스트 청크들
        vector_store_status: str - 벡터 스토어 상태 ("empty", "processing", "ready")
        
        # Q&A Session
        messages: Annotated[List[AnyMessage], add_messages] - 대화 히스토리
        current_query: Optional[str] - 현재 질문
        retrieved_context: List[Dict] - 검색된 컨텍스트
        final_answer: Optional[str] - 최종 답변
        
        # Workflow Control
        workflow_stage: str - 현재 워크플로우 단계
        error_message: Optional[str] - 에러 메시지 (있는 경우)
    """
    
    # User Input
    channel_query: str
    
    # Channel Search Results  
    search_results: List[Dict]
    selected_channel: Optional[Dict]
    
    # Video Information
    latest_video: Optional[Dict]
    video_transcript: List[Dict]
    
    # RAG Components
    processed_chunks: List[Dict]
    generated_summaries: List[Dict]  # 생성된 요약들
    vector_store_status: str
    vector_collection_name: Optional[str]  # 현재 사용 중인 컬렉션명
    
    # Q&A Session
    messages: Annotated[List[AnyMessage], add_messages]
    current_query: Optional[str] 
    retrieved_context: List[Dict]
    final_answer: Optional[str]
    
    # Workflow Control
    workflow_stage: str
    error_message: Optional[str]


class ChunkingState(TypedDict):
    """
    텍스트 청킹 프로세스의 상태
    
    Attributes:
        raw_transcript: List[Dict] - 원본 자막 데이터
        chunks: List[Dict] - 생성된 청크들
        chunk_summaries: List[str] - 청크 요약들
        chunking_method: str - 사용된 청킹 방법
    """
    raw_transcript: List[Dict]
    chunks: List[Dict] 
    chunk_summaries: List[str]
    chunking_method: str


class RAGState(TypedDict):
    """
    RAG 파이프라인 상태
    
    Attributes:
        query: str - 사용자 질문
        reformulated_query: str - 재구성된 질문
        retrieved_docs: List[Dict] - 검색된 문서들
        context: str - 통합된 컨텍스트
        answer: str - 생성된 답변
        sources: List[Dict] - 답변 근거 (타임스탬프 포함)
    """
    query: str
    reformulated_query: str
    retrieved_docs: List[Dict]
    context: str
    answer: str
    sources: List[Dict]


# Workflow Stage Constants
class WorkflowStages:
    """워크플로우 단계 상수 정의"""
    
    INIT = "init"
    CHANNEL_SEARCH = "channel_search"
    CHANNEL_SELECTION = "channel_selection" 
    VIDEO_EXTRACTION = "video_extraction"
    TRANSCRIPT_PROCESSING = "transcript_processing"
    CHUNKING = "chunking"
    VECTOR_STORE_SETUP = "vector_store_setup"
    SUMMARIZATION = "summarization"
    QA_READY = "qa_ready"
    QA_PROCESSING = "qa_processing"
    COMPLETED = "completed"
    ERROR = "error"


# Vector Store Status Constants
class VectorStoreStatus:
    """벡터 스토어 상태 상수"""
    
    EMPTY = "empty"
    PROCESSING = "processing"
    READY = "ready"
    ERROR = "error"