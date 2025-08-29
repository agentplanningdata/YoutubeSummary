"""
하이브리드 검색 모듈

BM25와 벡터 검색을 결합한 하이브리드 검색 기능을 제공합니다.
"""

import logging
import numpy as np
from typing import Dict, List, Optional, Any
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

logger = logging.getLogger(__name__)

class HybridSearchRetriever:
    """
    BM25와 벡터 검색을 결합한 하이브리드 검색 기능을 제공하는 클래스
    """
    
    def __init__(
        self,
        vector_store: Chroma,
        embeddings: Embeddings,
        documents: List[Document],
        bm25_weight: float = 0.5,
        vector_weight: float = 0.5,
        k: int = 5
    ):
        """
        하이브리드 검색 초기화
        
        Args:
            vector_store: 벡터 스토어 (Chroma)
            embeddings: 임베딩 모델
            documents: 검색 대상 문서 리스트
            bm25_weight: BM25 검색 결과 가중치 (0.0 ~ 1.0)
            vector_weight: 벡터 검색 결과 가중치 (0.0 ~ 1.0)
            k: 검색 결과 개수
        """
        self.vector_store = vector_store
        self.embeddings = embeddings
        self.documents = documents
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.k = k
        
        # BM25 Retriever 초기화
        self.bm25_retriever = BM25Retriever.from_documents(
            documents,
            k=k
        )
        
        # Vector Retriever (이미 초기화된 vector_store 사용)
        self.vector_retriever = vector_store.as_retriever(search_kwargs={"k": k})
        
        # EnsembleRetriever 초기화
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=[bm25_weight, vector_weight]
        )
        
        logger.info(f"하이브리드 검색 초기화 완료 (BM25 가중치: {bm25_weight}, 벡터 가중치: {vector_weight})")
    
    def search(self, query: str, k: Optional[int] = None) -> List[Document]:
        """
        하이브리드 검색 실행
        
        Args:
            query: 검색 질의
            k: 검색 결과 개수 (기본값: 초기화 시 설정한 k)
            
        Returns:
            List[Document]: 검색 결과 문서 리스트
        """
        search_k = k if k is not None else self.k
        
        try:
            logger.info(f"하이브리드 검색 실행: '{query}', k={search_k}")
            
            # EnsembleRetriever를 사용하여 검색
            results = self.ensemble_retriever.get_relevant_documents(query)
            
            logger.info(f"하이브리드 검색 결과: {len(results)}개 문서")
            return results[:search_k]
            
        except Exception as e:
            logger.error(f"하이브리드 검색 실패: {e}")
            
            # 실패 시 벡터 검색만 시도
            try:
                logger.info("벡터 검색으로 대체 시도")
                return self.vector_retriever.get_relevant_documents(query)[:search_k]
            except:
                # 모든 검색이 실패한 경우 빈 리스트 반환
                logger.error("모든 검색 방법 실패")
                return []

def create_hybrid_retriever_from_vector_store(
    vector_store: Chroma,
    embeddings: Embeddings,
    bm25_weight: float = 0.5,
    vector_weight: float = 0.5,
    k: int = 5
) -> Optional[HybridSearchRetriever]:
    """
    벡터 스토어로부터 하이브리드 검색 리트리버 생성
    
    Args:
        vector_store: 벡터 스토어 (Chroma)
        embeddings: 임베딩 모델
        bm25_weight: BM25 검색 결과 가중치 (0.0 ~ 1.0)
        vector_weight: 벡터 검색 결과 가중치 (0.0 ~ 1.0)
        k: 검색 결과 개수
        
    Returns:
        HybridSearchRetriever: 하이브리드 검색 리트리버
    """
    try:
        # 벡터 스토어에서 모든 문서 가져오기
        documents = vector_store.get()["documents"]
        metadatas = vector_store.get()["metadatas"]
        
        # Document 객체 생성
        doc_objects = []
        for i, (content, metadata) in enumerate(zip(documents, metadatas)):
            doc_objects.append(Document(page_content=content, metadata=metadata))
        
        # 하이브리드 검색 리트리버 생성
        return HybridSearchRetriever(
            vector_store=vector_store,
            embeddings=embeddings,
            documents=doc_objects,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            k=k
        )
    
    except Exception as e:
        logger.error(f"하이브리드 검색 리트리버 생성 실패: {e}")
        return None 