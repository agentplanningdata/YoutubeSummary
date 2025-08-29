"""
LangSmith Tracing Configuration

이 모듈은 LangSmith를 통한 워크플로우 추적 및 모니터링 설정을 담당합니다.
"""

import os
import logging
from typing import Dict, Any, Optional
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# 환경 변수 로드
load_dotenv()


def setup_langsmith_tracing() -> bool:
    """
    LangSmith 트레이싱을 설정합니다.
    
    Returns:
        bool: 설정 성공 여부
    """
    try:
        # 필수 환경 변수 확인 (기존 LANGSMITH_ 키도 지원)
        langchain_api_key = (
            os.getenv("LANGCHAIN_API_KEY") or 
            os.getenv("LANGSMITH_API_KEY")
        )
        langchain_project = (
            os.getenv("LANGCHAIN_PROJECT") or 
            os.getenv("LANGSMITH_PROJECT") or 
            "youtube-summary-ai"
        )
        langchain_tracing = (
            os.getenv("LANGCHAIN_TRACING_V2") or 
            os.getenv("LANGSMITH_TRACING", "false")
        )
        
        if not langchain_api_key or langchain_api_key == "your_langsmith_api_key_here":
            logger.warning("⚠️ LangSmith API 키가 설정되지 않았습니다. 트레이싱이 비활성화됩니다.")
            return False
        
        # LangSmith 환경 변수 설정
        os.environ["LANGCHAIN_TRACING_V2"] = str(langchain_tracing).lower() 
        os.environ["LANGCHAIN_API_KEY"] = langchain_api_key
        os.environ["LANGCHAIN_PROJECT"] = langchain_project
        
        logger.info(f"✅ LangSmith 트레이싱 활성화됨 (프로젝트: {langchain_project})")
        return True
        
    except Exception as e:
        logger.error(f"❌ LangSmith 트레이싱 설정 실패: {e}")
        return False


def get_tracing_config() -> Dict[str, Any]:
    """
    현재 트레이싱 설정 상태를 반환합니다.
    
    Returns:
        Dict[str, Any]: 트레이싱 설정 정보
    """
    return {
        "tracing_enabled": os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true",
        "api_key_set": bool(os.getenv("LANGCHAIN_API_KEY")),
        "project": os.getenv("LANGCHAIN_PROJECT", "youtube-summary-ai"),
        "endpoint": os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
    }


def create_run_config(
    run_name: Optional[str] = None,
    tags: Optional[list] = None,
    metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    LangSmith 실행 설정을 생성합니다.
    
    Args:
        run_name: 실행 이름
        tags: 태그 목록
        metadata: 추가 메타데이터
    
    Returns:
        Dict[str, Any]: 실행 설정
    """
    config = {
        "run_name": run_name or "youtube-summary-workflow",
        "tags": tags or ["youtube", "summary", "rag", "langgraph"],
        "metadata": {
            "project": "youtube-summary-ai",
            "version": "1.0.0",
            **(metadata or {})
        }
    }
    
    return {"configurable": config}


def log_workflow_start(channel_query: str, video_id: Optional[str] = None) -> Dict[str, Any]:
    """워크플로우 시작을 로깅합니다."""
    metadata = {
        "channel_query": channel_query,
        "workflow_type": "main",
        "stage": "start"
    }
    
    if video_id:
        metadata["video_id"] = video_id
    
    return create_run_config(
        run_name=f"youtube-analysis-{channel_query[:20]}",
        tags=["workflow", "main", "start"],
        metadata=metadata
    )


def log_qa_interaction(question: str, video_id: Optional[str] = None) -> Dict[str, Any]:
    """Q&A 상호작용을 로깅합니다."""
    metadata = {
        "question": question[:100] + "..." if len(question) > 100 else question,
        "workflow_type": "qa",
        "stage": "qa_processing"
    }
    
    if video_id:
        metadata["video_id"] = video_id
    
    return create_run_config(
        run_name=f"qa-{question[:30]}",
        tags=["qa", "question", "rag"],
        metadata=metadata
    )


# 트레이싱 초기화
_tracing_initialized = False

def initialize_tracing():
    """트레이싱을 초기화합니다 (앱 시작 시 한 번만 호출)."""
    global _tracing_initialized
    
    if _tracing_initialized:
        return
    
    success = setup_langsmith_tracing()
    _tracing_initialized = True
    
    if success:
        logger.info("🔍 LangSmith 트레이싱이 활성화되었습니다.")
        config = get_tracing_config()
        logger.info(f"프로젝트: {config['project']}")
    else:
        logger.info("트레이싱이 비활성화된 상태로 실행됩니다.")