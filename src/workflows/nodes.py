"""
LangGraph 워크플로우 노드 구현

이 모듈은 YouTube 영상 분석 워크플로우의 각 단계별 노드들을 포함합니다.
"""

import logging
from typing import Dict, List, Optional
from langchain_core.messages import HumanMessage, AIMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document

from .state import YouTubeVideoState, WorkflowStages, VectorStoreStatus, RAGState
from ..utils.channel_manager import channel_manager
from ..utils.youtube_api import youtube_api
from ..utils.timestamp_helper import extract_timestamp_range_from_chunk, clean_and_merge_sources, format_sources_for_display
from ..utils.cache_manager import video_cache
from ..config.models import get_llm, get_embeddings
from .query_reformulation import reformulate_query
from .retrieval import create_hybrid_retriever_from_vector_store

logger = logging.getLogger(__name__)


def channel_search_node(state: YouTubeVideoState) -> Dict:
    """채널 검색 노드"""
    try:
        channel_query = state['channel_query']
        logger.info(f"🔍 [LangSmith] 채널 검색 시작: {channel_query}")
        
        # 채널 검색 실행
        search_results = channel_manager.search_channels(
            state["channel_query"], 
            max_results=10
        )
        
        if not search_results:
            return {
                "workflow_stage": WorkflowStages.ERROR,
                "error_message": f"'{state['channel_query']}'에 대한 채널을 찾을 수 없습니다."
            }
        
        logger.info(f"🔍 [LangSmith] {len(search_results)}개 채널 검색 완료")
        
        return {
            "search_results": search_results,
            "workflow_stage": WorkflowStages.CHANNEL_SELECTION
        }
        
    except Exception as e:
        logger.error(f"채널 검색 실패: {e}")
        return {
            "workflow_stage": WorkflowStages.ERROR,
            "error_message": f"채널 검색 중 오류가 발생했습니다: {str(e)}"
        }


def channel_selection_node(state: YouTubeVideoState) -> Dict:
    """채널 선택 노드 (사용자가 선택한 채널 처리)"""
    try:
        if not state.get("selected_channel"):
            return {
                "workflow_stage": WorkflowStages.ERROR,
                "error_message": "선택된 채널이 없습니다."
            }
        
        # 선택된 채널 정보 사용
        selected_channel = state["selected_channel"]
        channel_manager.selected_channel = selected_channel
        
        logger.info(f"채널 선택됨: {selected_channel['title']}")
        
        return {
            "selected_channel": selected_channel,
            "workflow_stage": WorkflowStages.VIDEO_EXTRACTION
        }
        
    except Exception as e:
        logger.error(f"채널 선택 실패: {e}")
        return {
            "workflow_stage": WorkflowStages.ERROR,
            "error_message": f"채널 선택 중 오류가 발생했습니다: {str(e)}"
        }


def video_extraction_node(state: YouTubeVideoState) -> Dict:
    """최신 영상 정보 추출 노드"""
    try:
        channel = state.get("selected_channel")
        if not channel:
            return {
                "workflow_stage": WorkflowStages.ERROR,
                "error_message": "선택된 채널이 없습니다."
            }
        
        logger.info(f"최신 영상 추출 시작: {channel['channel_id']}")
        
        # 최신 영상 정보 가져오기
        latest_video = youtube_api.get_latest_video(channel["channel_id"])
        
        if not latest_video:
            return {
                "workflow_stage": WorkflowStages.ERROR,
                "error_message": f"채널 '{channel['title']}'의 최신 영상을 찾을 수 없습니다."
            }
        
        logger.info(f"최신 영상 추출 완료: {latest_video['title']}")
        
        return {
            "latest_video": latest_video,
            "workflow_stage": WorkflowStages.TRANSCRIPT_PROCESSING
        }
        
    except Exception as e:
        logger.error(f"영상 추출 실패: {e}")
        return {
            "workflow_stage": WorkflowStages.ERROR,
            "error_message": f"영상 추출 중 오류가 발생했습니다: {str(e)}"
        }


def transcript_processing_node(state: YouTubeVideoState) -> Dict:
    """자막 처리 노드 (캐싱 지원)"""
    try:
        video = state.get("latest_video")
        if not video:
            return {
                "workflow_stage": WorkflowStages.ERROR,
                "error_message": "영상 정보가 없습니다."
            }
        
        logger.info(f"자막 추출 시작: {video['video_id']}")
        
        # 캐시된 자막 확인
        cached_transcript = video_cache.get_cached_transcript(video)
        
        if cached_transcript:
            logger.info("🚀 캐시된 자막 사용 (처리 시간 단축)")
            transcript = cached_transcript
        else:
            # 자막 추출
            transcript = youtube_api.get_transcript(video["video_id"])
            
            if not transcript:
                return {
                    "workflow_stage": WorkflowStages.ERROR,
                    "error_message": f"영상 '{video['title']}'의 자막을 찾을 수 없습니다."
                }
            
            # 자막 캐시 저장
            video_cache.save_transcript_cache(video, transcript)
            logger.info(f"자막 추출 완료: {len(transcript)}개 세그먼트")
        
        return {
            "video_transcript": transcript,
            "workflow_stage": WorkflowStages.CHUNKING
        }
        
    except Exception as e:
        logger.error(f"자막 처리 실패: {e}")
        return {
            "workflow_stage": WorkflowStages.ERROR,
            "error_message": f"자막 처리 중 오류가 발생했습니다: {str(e)}"
        }


def chunking_node(state: YouTubeVideoState) -> Dict:
    """텍스트 청킹 노드 (캐싱 지원)"""
    try:
        video = state.get("latest_video")
        if not video:
            return {
                "workflow_stage": WorkflowStages.ERROR,
                "error_message": "영상 정보가 없습니다."
            }
        
        logger.info("텍스트 청킹 시작")
        
        # 캐시된 청크 확인
        cached_chunks = video_cache.get_cached_chunks(video)
        
        if cached_chunks:
            logger.info("🚀 캐시된 청크 사용 (처리 시간 단축)")
            return {
                "processed_chunks": cached_chunks,
                "workflow_stage": WorkflowStages.VECTOR_STORE_SETUP
            }
        
        # 캐시가 없으면 새로 처리
        transcript = state.get("video_transcript")
        if not transcript:
            return {
                "workflow_stage": WorkflowStages.ERROR,
                "error_message": "자막 데이터가 없습니다."
            }
        
        # 자막을 시간순으로 결합하여 긴 텍스트로 만들기
        full_text = youtube_api.format_transcript_with_timestamps(transcript)
        
        # RecursiveCharacterTextSplitter를 사용한 시맨틱 청킹
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # 청크 생성
        texts = text_splitter.split_text(full_text)
        
        # 각 청크에 메타데이터 추가
        processed_chunks = []
        for i, chunk_text in enumerate(texts):
            # 타임스탬프 범위 추출
            start_ts, end_ts = extract_timestamp_range_from_chunk(chunk_text)
            
            processed_chunks.append({
                "id": f"chunk_{i}",
                "text": chunk_text,
                "start_timestamp": start_ts or "00:00",
                "end_timestamp": end_ts or "00:00", 
                "timestamp_range": f"[{start_ts}-{end_ts}]" if start_ts != end_ts else f"[{start_ts}]",
                "chunk_index": i,
                "video_id": video.get("video_id", "")
            })
        
        # 청크 캐시 저장
        video_cache.save_chunks_cache(video, processed_chunks)
        logger.info(f"청킹 완료: {len(processed_chunks)}개 청크 생성")
        
        return {
            "processed_chunks": processed_chunks,
            "workflow_stage": WorkflowStages.VECTOR_STORE_SETUP
        }
        
    except Exception as e:
        logger.error(f"청킹 실패: {e}")
        return {
            "workflow_stage": WorkflowStages.ERROR,
            "error_message": f"텍스트 청킹 중 오류가 발생했습니다: {str(e)}"
        }


def vector_store_setup_node(state: YouTubeVideoState) -> Dict:
    """벡터 스토어 설정 노드 (캐시 고려)"""
    try:
        chunks = state.get("processed_chunks")
        video = state.get("latest_video")
        if not chunks or not video:
            return {
                "workflow_stage": WorkflowStages.ERROR,
                "error_message": "처리된 청크 또는 영상 정보가 없습니다."
            }
        
        logger.info("벡터 스토어 설정 시작")
        
        # 영상별 고유 컬렉션명 생성
        video_id = video.get("video_id", "default")
        collection_name = f"youtube_transcript_{video_id}"
        
        # 캐시에서 벡터 스토어 상태 확인
        cache_indicates_ready = video_cache.is_vector_store_cached(video)
        logger.info(f"캐시 상태: {cache_indicates_ready}")
        
        if cache_indicates_ready:
            logger.info("✅ 캐시가 벡터 스토어 준비 상태를 나타냄")
            
            # 실제로 벡터 스토어가 존재하는지 검증
            try:
                embeddings = get_embeddings()
                test_store = Chroma(
                    embedding_function=embeddings,
                    collection_name=collection_name,
                    persist_directory="./chroma_db"
                )
                # 테스트 검색으로 실제 데이터 존재 확인
                test_docs = test_store.similarity_search("test", k=1)
                if test_docs and len(test_docs) > 0:
                    logger.info("✅ 실제 벡터 스토어 데이터 확인됨 (벡터 스토어 생성 건너뛰기)")
                    return {
                        "vector_store_status": VectorStoreStatus.READY,
                        "vector_collection_name": collection_name,
                        "workflow_stage": WorkflowStages.SUMMARIZATION
                    }
                else:
                    logger.warning("⚠️ 벡터 스토어 컬렉션이 비어있음. 재생성 필요")
            except Exception as e:
                logger.warning(f"⚠️ 벡터 스토어 검증 실패: {e}. 재생성 필요")
        
        logger.info("💾 벡터 스토어 새로 생성 시작")
        
        # 임베딩 모델 가져오기
        embeddings = get_embeddings()
        
        # 새로운 벡터 스토어 생성
        logger.info("💾 새로운 벡터 스토어 생성")
        
        # Document 객체 생성
        documents = []
        for chunk in chunks:
            doc = Document(
                page_content=chunk["text"],
                metadata={
                    "chunk_id": chunk["id"],
                    "start_timestamp": chunk["start_timestamp"],
                    "end_timestamp": chunk["end_timestamp"], 
                    "timestamp_range": chunk["timestamp_range"],
                    "chunk_index": chunk["chunk_index"],
                    "video_id": chunk["video_id"],
                    "source": "youtube_transcript"
                }
            )
            documents.append(doc)
        
        # 기존 컬렉션 삭제 (있다면)
        try:
            existing_store = Chroma(
                embedding_function=embeddings,
                collection_name=collection_name,
                persist_directory="./chroma_db"
            )
            existing_store.delete_collection()
            logger.info(f"기존 컬렉션 삭제됨: {collection_name}")
        except Exception as e:
            logger.debug(f"기존 컬렉션 삭제 시도 실패 (정상): {e}")
        
        # 새로운 벡터 스토어 생성
        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            collection_name=collection_name,
            persist_directory="./chroma_db"
        )
        
        logger.info(f"벡터 스토어 설정 완료: {len(documents)}개 문서 저장 (컬렉션: {collection_name})")
        
        return {
            "vector_store_status": VectorStoreStatus.READY,
            "vector_collection_name": collection_name,
            "workflow_stage": WorkflowStages.SUMMARIZATION
        }
        
    except Exception as e:
        logger.error(f"벡터 스토어 설정 실패: {e}")
        return {
            "workflow_stage": WorkflowStages.ERROR,
            "error_message": f"벡터 스토어 설정 중 오류가 발생했습니다: {str(e)}"
        }


def summarization_node(state: YouTubeVideoState) -> Dict:
    """구간별 요약 생성 노드 (캐싱 지원)"""
    try:
        video = state.get("latest_video")
        chunks = state.get("processed_chunks")
        if not chunks or not video:
            return {
                "workflow_stage": WorkflowStages.ERROR,
                "error_message": "처리된 청크 또는 영상 정보가 없습니다."
            }
        
        logger.info("구간별 요약 생성 시작")
        
        # 캐시된 요약 확인
        cached_summaries = video_cache.get_cached_summaries(video)
        
        if cached_summaries:
            logger.info("🚀 캐시된 요약 사용 (처리 시간 단축)")
            
            # 캐시된 요약을 청크에 병합
            updated_chunks = chunks.copy()
            for chunk in updated_chunks:
                for summary in cached_summaries:
                    if chunk["id"] == summary["chunk_id"]:
                        chunk["summary"] = summary["summary"]
                        break
            
            return {
                "processed_chunks": updated_chunks,
                "generated_summaries": cached_summaries,  # 캐시된 요약 내용 추가
                "workflow_stage": WorkflowStages.QA_READY
            }
        
        # 캐시가 없으면 새로 생성
        # LLM 가져오기
        llm = get_llm()
        
        # 각 청크에 대한 요약 생성
        summaries = []
        for i, chunk in enumerate(chunks[:5]):  # 처음 5개 청크만 요약 (데모용)
            try:
                summary_prompt = f"""
다음은 YouTube 영상의 일부 자막입니다. 이 내용을 간단히 요약해주세요:

시간: {chunk['timestamp_range']}
내용: {chunk['text'][:500]}...

요약 작성 규칙:
- 순수한 텍스트로만 작성하세요
- HTML 태그나 마크다운 형식을 사용하지 마세요
- 간단명료하게 2-3문장으로 작성하세요

요약:"""
                
                response = llm.invoke(summary_prompt)
                
                summary = {
                    "chunk_id": chunk["id"],
                    "start_timestamp": chunk["start_timestamp"],
                    "end_timestamp": chunk["end_timestamp"],
                    "timestamp_range": chunk["timestamp_range"],
                    "summary": response.content if hasattr(response, 'content') else str(response),
                    "chunk_index": chunk["chunk_index"]
                }
                summaries.append(summary)
                
            except Exception as e:
                logger.warning(f"청크 {i} 요약 실패: {e}")
                continue
        
        # 요약 캐시 저장
        if summaries:
            video_cache.save_summaries_cache(video, summaries)
        
        logger.info(f"요약 생성 완료: {len(summaries)}개 요약")
        
        # 상태에 요약 정보 추가 (기존 청크 정보 업데이트)
        updated_chunks = state["processed_chunks"].copy()
        for chunk in updated_chunks:
            for summary in summaries:
                if chunk["id"] == summary["chunk_id"]:
                    chunk["summary"] = summary["summary"]
                    break
        
        return {
            "processed_chunks": updated_chunks,
            "generated_summaries": summaries,  # 요약 내용 추가
            "workflow_stage": WorkflowStages.QA_READY
        }
        
    except Exception as e:
        logger.error(f"요약 생성 실패: {e}")
        return {
            "workflow_stage": WorkflowStages.ERROR,
            "error_message": f"요약 생성 중 오류가 발생했습니다: {str(e)}"
        }


def qa_ready_node(state: YouTubeVideoState) -> Dict:
    """Q&A 준비 완료 노드"""
    try:
        video = state.get("latest_video")
        channel = state.get("selected_channel")
        chunks_count = len(state.get("processed_chunks", []))
        
        ready_message = f"""
🎉 YouTube 영상 분석이 완료되었습니다!

📺 **분석된 영상:**
- 채널: {channel.get('title', 'Unknown') if channel else 'Unknown'}
- 제목: {video.get('title', 'Unknown') if video else 'Unknown'}
- 처리된 청크: {chunks_count}개

💬 **이제 영상 내용에 대해 질문하실 수 있습니다!**
예시: "이 영상의 주요 내용은 무엇인가요?", "특정 주제에 대해 설명해주세요" 등
        """
        
        logger.info("Q&A 준비 완료")
        
        return {
            "workflow_stage": WorkflowStages.QA_READY,
            "messages": [AIMessage(content=ready_message.strip())]
        }
        
    except Exception as e:
        logger.error(f"Q&A 준비 실패: {e}")
        return {
            "workflow_stage": WorkflowStages.ERROR,
            "error_message": f"Q&A 준비 중 오류가 발생했습니다: {str(e)}"
        }


def qa_processing_node(state: YouTubeVideoState) -> Dict:
    """Q&A 처리 노드 (Query Reformulation 및 하이브리드 검색 적용)"""
    try:
        current_query = state.get("current_query")
        if not current_query:
            return {
                "workflow_stage": WorkflowStages.ERROR,
                "error_message": "질문이 없습니다."
            }
        
        logger.info(f"💬 [LangSmith] 질문 처리 시작: {current_query}")
        
        # 현재 사용 중인 컬렉션명 가져오기
        collection_name = state.get("vector_collection_name")
        
        if not collection_name:
            # 백업: video_id로부터 컬렉션명 생성
            video_id = state.get("latest_video", {}).get("video_id")
            if not video_id:
                chunks = state.get("processed_chunks", [])
                if chunks:
                    video_id = chunks[0].get("video_id", "default")
                else:
                    video_id = "default"
            collection_name = f"youtube_transcript_{video_id}"
        
        logger.info(f"사용할 컬렉션: {collection_name}")
        
        # 임베딩과 벡터 스토어 가져오기
        embeddings = get_embeddings()
        vector_store = Chroma(
            embedding_function=embeddings,
            collection_name=collection_name,
            persist_directory="./chroma_db"
        )
        
        # LLM 가져오기
        llm = get_llm()
        
        # 1. Query Reformulation: 질문 재구성
        # 대화 기록 추출
        messages = state.get("messages", [])
        chat_history = []
        for i in range(0, len(messages), 2):
            if i+1 < len(messages):
                chat_history.append({
                    "human": messages[i].content if hasattr(messages[i], 'content') else str(messages[i]),
                    "ai": messages[i+1].content if hasattr(messages[i+1], 'content') else str(messages[i+1])
                })
        
        # 질문 재구성
        reformulated_query = reformulate_query(current_query, llm, chat_history)
        logger.info(f"🔄 [LangSmith] 재구성된 질문: '{reformulated_query}'")
        
        # 2. 하이브리드 검색 설정
        try:
            # 하이브리드 검색 리트리버 생성
            hybrid_retriever = create_hybrid_retriever_from_vector_store(
                vector_store=vector_store,
                embeddings=embeddings,
                bm25_weight=0.3,  # BM25에 30% 가중치
                vector_weight=0.7,  # 벡터 검색에 70% 가중치
                k=5
            )
            
            # 하이브리드 검색 실행
            if hybrid_retriever:
                retrieved_docs = hybrid_retriever.search(reformulated_query)
                logger.info(f"하이브리드 검색 결과: {len(retrieved_docs)}개 문서")
            else:
                # 하이브리드 검색 실패 시 기본 벡터 검색으로 폴백
                logger.warning("하이브리드 검색 초기화 실패, 기본 벡터 검색으로 대체")
                retrieved_docs = vector_store.similarity_search(reformulated_query, k=5)
        except Exception as e:
            logger.error(f"하이브리드 검색 실패: {e}, 기본 벡터 검색으로 대체")
            # 기본 벡터 검색으로 폴백
            retrieved_docs = vector_store.similarity_search(reformulated_query, k=5)
        
        # 문서 정보를 표준 형식으로 변환
        docs_for_cleaning = []
        for i, doc in enumerate(retrieved_docs):
            logger.info(f"문서 {i+1}: {doc.page_content[:100]}...")
            docs_for_cleaning.append({
                'content': doc.page_content,
                'metadata': doc.metadata
            })
        
        # 타임스탬프 정리 및 소스 병합
        cleaned_sources = clean_and_merge_sources(docs_for_cleaning, max_sources=5, merge_gap_seconds=45)
        logger.info(f"정리된 소스 수: {len(cleaned_sources)}")
        
        # 컨텍스트 구성 (정리된 소스 기반)
        context_parts = []
        for source in cleaned_sources:
            timestamp_range = source.get('timestamp_range', '[00:00]')
            content = source.get('content', '')
            context_parts.append(f"{timestamp_range} {content}")
        
        context = "\n\n".join(context_parts)
        logger.info(f"생성된 컨텍스트 길이: {len(context)} 문자")
        logger.info(f"컨텍스트 미리보기: {context[:200]}...")
        
        # 3. LLM으로 답변 생성
        answer_prompt = f"""
다음은 YouTube 영상의 자막 내용입니다. 사용자의 질문에 대해 자막 내용을 바탕으로 정확하고 도움이 되는 답변을 해주세요.

영상 자막 내용:
{context}

원본 사용자 질문: {current_query}
재구성된 질문: {reformulated_query}

답변 작성 가이드라인:
1. 답변 내용에 해당 구간의 타임스탬프를 직접 포함하여 작성하세요 (예: [15:20]에서 언급된 바에 따르면...)
2. 주요 포인트별로 타임스탬프와 함께 설명하세요
3. 구체적이고 정확한 정보를 제공하세요
4. 타임스탬프는 대괄호 형식으로 표시하세요 (예: [15:20] 또는 [15:20-15:35])
5. 원본 질문에 직접 답변하되, 재구성된 질문의 추가 컨텍스트도 고려하세요

답변:"""
        
        logger.info(f"LLM에 전달되는 프롬프트 길이: {len(answer_prompt)} 문자")
        logger.info(f"프롬프트 미리보기: {answer_prompt[:300]}...")
        
        response = llm.invoke(answer_prompt)
        final_answer = response.content if hasattr(response, 'content') else str(response)
        
        logger.info(f"LLM 응답 타입: {type(response)}")
        logger.info(f"응답 속성: {dir(response)}")
        if hasattr(response, 'content'):
            logger.info(f"응답 content: '{response.content}'")
        else:
            logger.info(f"응답 전체: '{response}'")
        
        logger.info("답변 생성 완료")
        logger.info(f"답변: {final_answer}")
        
        # RAG 상태 정보 구성
        rag_info = {
            "query": current_query,
            "reformulated_query": reformulated_query,
            "retrieved_docs": docs_for_cleaning,
            "context": context,
            "answer": final_answer,
            "sources": cleaned_sources
        }
        
        return {
            "retrieved_context": cleaned_sources,
            "final_answer": final_answer,
            "workflow_stage": WorkflowStages.QA_READY,  # 다시 질문 받을 수 있는 상태로
            "messages": [
                HumanMessage(content=current_query),
                AIMessage(content=final_answer)
            ]
        }
        
    except Exception as e:
        logger.error(f"Q&A 처리 실패: {e}")
        return {
            "workflow_stage": WorkflowStages.ERROR,
            "error_message": f"질문 처리 중 오류가 발생했습니다: {str(e)}"
        }


def error_node(state: YouTubeVideoState) -> Dict:
    """에러 처리 노드"""
    error_msg = state.get("error_message", "알 수 없는 오류가 발생했습니다.")
    logger.error(f"워크플로우 에러: {error_msg}")
    
    return {
        "workflow_stage": WorkflowStages.ERROR,
        "messages": [AIMessage(content=f"❌ 오류가 발생했습니다: {error_msg}")]
    }