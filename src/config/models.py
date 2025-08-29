"""
LLM 및 임베딩 모델 설정

이 모듈은 LangGraph 워크플로우에서 사용할 LLM과 임베딩 모델들을 설정합니다.
Fallback 시스템을 포함하여 안정적인 서비스를 제공합니다.
"""

import os
import logging
from typing import Optional, Dict
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings

# 환경 변수 로드
load_dotenv()

logger = logging.getLogger(__name__)


def get_llm(model_preference: str = "gemini") -> BaseChatModel:
    """
    LLM 모델을 가져옵니다. Fallback 시스템을 포함합니다.
    
    Args:
        model_preference: 선호하는 모델 ("gemini", "openai", "ollama")
        
    Returns:
        BaseChatModel: 설정된 LLM 모델
    """
    
    # Primary 모델들
    primary_models = {
        "gemini": _get_gemini_model,
        "openai": _get_openai_model,
        "ollama": _get_ollama_model
    }
    
    # 선호하는 모델 시도
    if model_preference in primary_models:
        try:
            model = primary_models[model_preference]()
            if model:
                logger.info(f"✅ {model_preference.upper()} 모델 로드 성공")
                return model
        except Exception as e:
            logger.warning(f"⚠️ {model_preference.upper()} 모델 로드 실패: {e}")
    
    # Fallback 순서: gemini -> openai -> ollama
    fallback_order = ["gemini", "openai", "ollama"]
    if model_preference in fallback_order:
        fallback_order.remove(model_preference)
        fallback_order.insert(0, model_preference)
    
    for model_name in fallback_order:
        try:
            model = primary_models[model_name]()
            if model:
                logger.info(f"✅ Fallback {model_name.upper()} 모델 로드 성공")
                return model
        except Exception as e:
            logger.warning(f"⚠️ Fallback {model_name.upper()} 모델 로드 실패: {e}")
            continue
    
    raise RuntimeError("❌ 사용 가능한 LLM 모델이 없습니다. API 키를 확인하거나 Ollama를 설치해주세요.")


def get_embeddings(model_preference: str = "ollama") -> Embeddings:
    """
    임베딩 모델을 가져옵니다. Fallback 시스템을 포함합니다.
    
    Args:
        model_preference: 선호하는 모델 ("openai", "ollama")
        
    Returns:
        Embeddings: 설정된 임베딩 모델
    """
    
    # Primary 모델들
    primary_models = {
        "openai": _get_openai_embeddings,
        "ollama": _get_ollama_embeddings
    }
    
    # 선호하는 모델 시도
    if model_preference in primary_models:
        try:
            embeddings = primary_models[model_preference]()
            if embeddings:
                logger.info(f"✅ {model_preference.upper()} 임베딩 모델 로드 성공")
                return embeddings
        except Exception as e:
            logger.warning(f"⚠️ {model_preference.upper()} 임베딩 모델 로드 실패: {e}")
    
    # Fallback 순서: openai -> ollama
    fallback_order = ["openai", "ollama"]
    if model_preference in fallback_order:
        fallback_order.remove(model_preference)
        fallback_order.insert(0, model_preference)
    
    for model_name in fallback_order:
        try:
            embeddings = primary_models[model_name]()
            if embeddings:
                logger.info(f"✅ Fallback {model_name.upper()} 임베딩 모델 로드 성공")
                return embeddings
        except Exception as e:
            logger.warning(f"⚠️ Fallback {model_name.upper()} 임베딩 모델 로드 실패: {e}")
            continue
    
    raise RuntimeError("❌ 사용 가능한 임베딩 모델이 없습니다. API 키를 확인하거나 Ollama를 설치해주세요.")


def _get_gemini_model() -> Optional[BaseChatModel]:
    """Google Gemini 모델 설정"""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        logger.warning("GOOGLE_API_KEY가 설정되지 않았습니다.")
        return None
    
    try:
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.1,
            max_output_tokens=2048
        )
    except Exception as e:
        logger.error(f"Gemini 모델 초기화 실패: {e}")
        return None


def _get_openai_model() -> Optional[BaseChatModel]:
    """OpenAI 모델 설정"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OPENAI_API_KEY가 설정되지 않았습니다.")
        return None
    
    try:
        return ChatOpenAI(
            model="gpt-4.1-mini",
            api_key=api_key,
            temperature=0.1,
            max_tokens=2048
        )
    except Exception as e:
        logger.error(f"OpenAI 모델 초기화 실패: {e}")
        return None


def _get_ollama_model() -> Optional[BaseChatModel]:
    """Ollama 모델 설정"""
    try:
        return ChatOllama(
            model="qwen2.5:0.5b",
            temperature=0.1,
            base_url="http://localhost:11434"
        )
    except Exception as e:
        logger.error(f"Ollama 모델 초기화 실패: {e}")
        return None


def _get_openai_embeddings() -> Optional[Embeddings]:
    """OpenAI 임베딩 모델 설정"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OPENAI_API_KEY가 설정되지 않았습니다.")
        return None
    
    try:
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=api_key
        )
    except Exception as e:
        logger.error(f"OpenAI 임베딩 초기화 실패: {e}")
        return None


def _get_ollama_embeddings() -> Optional[Embeddings]:
    """Ollama 임베딩 모델 설정"""
    try:
        return OllamaEmbeddings(
            model="bge-m3",
            base_url="http://localhost:11434"
        )
    except Exception as e:
        logger.error(f"Ollama 임베딩 초기화 실패: {e}")
        return None


def check_model_availability() -> Dict[str, bool]:
    """
    사용 가능한 모델들을 확인합니다.
    
    Returns:
        Dict[str, bool]: 각 모델의 가용성
    """
    availability = {}
    
    # LLM 모델들 확인
    llm_models = ["gemini", "openai", "ollama"]
    for model_name in llm_models:
        try:
            model = get_llm(model_name)
            availability[f"llm_{model_name}"] = model is not None
        except:
            availability[f"llm_{model_name}"] = False
    
    # 임베딩 모델들 확인
    embedding_models = ["openai", "ollama"]
    for model_name in embedding_models:
        try:
            embeddings = get_embeddings(model_name)
            availability[f"embeddings_{model_name}"] = embeddings is not None
        except:
            availability[f"embeddings_{model_name}"] = False
    
    return availability