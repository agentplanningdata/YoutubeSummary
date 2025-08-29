"""
Query Reformulation 모듈

사용자의 질문을 검색에 최적화된 형태로 재구성하는 기능을 제공합니다.
"""

import logging
from typing import Dict, List, Optional
from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)

def reformulate_query(
    query: str, 
    llm: BaseChatModel, 
    chat_history: Optional[List[Dict]] = None
) -> str:
    """
    사용자 질문을 검색에 최적화된 형태로 재구성합니다.
    
    Args:
        query: 원본 사용자 질문
        llm: 질문 재구성에 사용할 LLM
        chat_history: 이전 대화 기록 (선택 사항)
        
    Returns:
        str: 재구성된 질문
    """
    logger.info(f"원본 질문: {query}")
    
    # 대화 기록이 있으면 컨텍스트로 활용
    context = ""
    if chat_history and len(chat_history) > 0:
        # 최근 3개 대화만 사용
        recent_history = chat_history[-3:]
        context_parts = []
        for message in recent_history:
            if 'human' in message:
                context_parts.append(f"사용자: {message['human']}")
            if 'ai' in message:
                context_parts.append(f"AI: {message['ai']}")
        
        context = "이전 대화 내용:\n" + "\n".join(context_parts) + "\n\n"
    
    # 질문 재구성 프롬프트
    prompt = f"""
{context}사용자 질문: "{query}"

위 질문을 검색 엔진에서 더 효과적으로 검색할 수 있도록 재구성해주세요.
재구성 시 다음 기법을 적용하세요:

1. 동의어 및 관련 키워드 추가
2. 모호한 표현 구체화
3. 검색에 중요한 핵심 개념 강조
4. 불필요한 단어 제거

출력 형식:
- 재구성된 질문만 출력하세요
- 다른 설명이나 부가 정보 없이 질문 자체만 출력하세요
"""
    
    try:
        # LLM을 사용하여 질문 재구성
        response = llm.invoke(prompt)
        reformulated_query = response.content if hasattr(response, 'content') else str(response)
        
        # 불필요한 따옴표 제거
        reformulated_query = reformulated_query.strip('"\'')
        
        logger.info(f"재구성된 질문: {reformulated_query}")
        return reformulated_query
    
    except Exception as e:
        logger.error(f"질문 재구성 실패: {e}")
        # 실패 시 원본 질문 반환
        return query 