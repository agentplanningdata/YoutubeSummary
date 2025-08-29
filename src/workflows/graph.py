"""
LangGraph 메인 워크플로우 그래프

YouTube 영상 분석 및 Q&A를 위한 전체 워크플로우를 정의합니다.
하이브리드 검색(BM25 + 벡터 검색)과 Query Reformulation을 포함합니다.
"""

import logging
from typing import Dict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from .state import YouTubeVideoState, WorkflowStages
from ..config.tracing import initialize_tracing, log_workflow_start, log_qa_interaction
from .nodes import (
    channel_search_node,
    channel_selection_node, 
    video_extraction_node,
    transcript_processing_node,
    chunking_node,
    vector_store_setup_node,
    summarization_node,
    qa_ready_node,
    qa_processing_node,
    error_node
)

logger = logging.getLogger(__name__)


def should_continue_to_qa(state: YouTubeVideoState) -> Literal["qa_processing", "error"]:
    """Q&A 처리 여부를 결정하는 조건부 엣지 함수"""
    current_query = state.get("current_query")
    
    if current_query and current_query.strip():
        return "qa_processing"
    else:
        return "error"


def route_after_processing(state: YouTubeVideoState) -> Literal["channel_selection", "video_extraction", "transcript_processing", "chunking", "vector_store_setup", "summarization", "qa_ready", "qa_processing", "error", "__end__"]:
    """워크플로우 단계에 따른 라우팅 함수"""
    stage = state.get("workflow_stage", WorkflowStages.INIT)
    
    routing_map = {
        WorkflowStages.CHANNEL_SELECTION: "channel_selection",
        WorkflowStages.VIDEO_EXTRACTION: "video_extraction", 
        WorkflowStages.TRANSCRIPT_PROCESSING: "transcript_processing",
        WorkflowStages.CHUNKING: "chunking",
        WorkflowStages.VECTOR_STORE_SETUP: "vector_store_setup",
        WorkflowStages.SUMMARIZATION: "summarization",
        WorkflowStages.QA_READY: "qa_ready",
        WorkflowStages.QA_PROCESSING: "qa_processing",
        WorkflowStages.ERROR: "error",
        WorkflowStages.COMPLETED: "__end__"
    }
    
    return routing_map.get(stage, "error")


def create_youtube_workflow() -> StateGraph:
    """YouTube 영상 분석 워크플로우 그래프를 생성합니다."""
    
    logger.info("YouTube 워크플로우 그래프 생성 중...")
    
    # StateGraph 초기화
    workflow = StateGraph(YouTubeVideoState)
    
    # 노드들 추가
    workflow.add_node("channel_search", channel_search_node)
    workflow.add_node("channel_selection", channel_selection_node)
    workflow.add_node("video_extraction", video_extraction_node)
    workflow.add_node("transcript_processing", transcript_processing_node)
    workflow.add_node("chunking", chunking_node)
    workflow.add_node("vector_store_setup", vector_store_setup_node)
    workflow.add_node("summarization", summarization_node)
    workflow.add_node("qa_ready", qa_ready_node)
    workflow.add_node("qa_processing", qa_processing_node)
    workflow.add_node("error", error_node)
    
    # 시작점 설정
    workflow.add_edge(START, "channel_search")
    
    # 각 노드 간의 조건부 엣지 설정
    workflow.add_conditional_edges(
        "channel_search",
        route_after_processing,
        {
            "channel_selection": "channel_selection",
            "error": "error",
            "__end__": END
        }
    )
    
    workflow.add_conditional_edges(
        "channel_selection",
        route_after_processing,
        {
            "video_extraction": "video_extraction", 
            "error": "error",
            "__end__": END
        }
    )
    
    workflow.add_conditional_edges(
        "video_extraction",
        route_after_processing,
        {
            "transcript_processing": "transcript_processing",
            "error": "error",
            "__end__": END
        }
    )
    
    workflow.add_conditional_edges(
        "transcript_processing", 
        route_after_processing,
        {
            "chunking": "chunking",
            "error": "error",
            "__end__": END
        }
    )
    
    workflow.add_conditional_edges(
        "chunking",
        route_after_processing,
        {
            "vector_store_setup": "vector_store_setup",
            "error": "error", 
            "__end__": END
        }
    )
    
    workflow.add_conditional_edges(
        "vector_store_setup",
        route_after_processing,
        {
            "summarization": "summarization",
            "error": "error",
            "__end__": END
        }
    )
    
    workflow.add_conditional_edges(
        "summarization",
        route_after_processing,
        {
            "qa_ready": "qa_ready",
            "error": "error",
            "__end__": END
        }
    )
    
    # Q&A 준비 완료 후 종료 (사용자 질문 대기)
    workflow.add_edge("qa_ready", END)
    
    # Q&A 처리 후 다시 질문 대기 상태로
    workflow.add_edge("qa_processing", END)
    
    # 에러 노드에서 종료
    workflow.add_edge("error", END)
    
    logger.info("✅ YouTube 워크플로우 그래프 생성 완료")
    return workflow


def create_qa_workflow() -> StateGraph:
    """Q&A 전용 워크플로우를 생성합니다."""
    
    logger.info("Q&A 워크플로우 그래프 생성 중...")
    
    # Q&A 전용 StateGraph
    qa_workflow = StateGraph(YouTubeVideoState)
    
    # Q&A 관련 노드만 추가
    qa_workflow.add_node("qa_processing", qa_processing_node)
    qa_workflow.add_node("error", error_node)
    
    # 시작점에서 Q&A 처리로 바로 연결
    qa_workflow.add_edge(START, "qa_processing")
    
    # Q&A 처리 후 종료
    qa_workflow.add_edge("qa_processing", END)
    
    # 에러 처리 후 종료
    qa_workflow.add_edge("error", END)
    
    logger.info("✅ Q&A 워크플로우 그래프 생성 완료")
    return qa_workflow


def compile_workflow(workflow: StateGraph, use_memory: bool = True):
    """워크플로우를 컴파일합니다."""
    
    if use_memory:
        # 메모리 체크포인터 사용
        checkpointer = InMemorySaver()
        compiled = workflow.compile(checkpointer=checkpointer)
        logger.info("✅ 메모리 체크포인터와 함께 워크플로우 컴파일 완료")
    else:
        compiled = workflow.compile()
        logger.info("✅ 워크플로우 컴파일 완료")
    
    return compiled


# 전역 워크플로우 인스턴스들
_main_workflow = None
_qa_workflow = None


def get_main_workflow():
    """메인 워크플로우 인스턴스를 가져옵니다."""
    global _main_workflow
    if _main_workflow is None:
        # 트레이싱 초기화
        initialize_tracing()
        workflow_graph = create_youtube_workflow()
        _main_workflow = compile_workflow(workflow_graph, use_memory=True)
    return _main_workflow


def get_qa_workflow():
    """Q&A 워크플로우 인스턴스를 가져옵니다."""
    global _qa_workflow
    if _qa_workflow is None:
        # 트레이싱 초기화
        initialize_tracing()
        qa_graph = create_qa_workflow()
        _qa_workflow = compile_workflow(qa_graph, use_memory=True)
    return _qa_workflow