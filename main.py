"""
YouTube Summary - LangGraph 기반 영상 분석 및 Q&A 시스템

이 애플리케이션은 LangGraph를 사용하여 YouTube 채널의 최신 영상을 분석하고,
해당 영상 내용에 대해 질의응답을 수행하는 RAG 시스템입니다.
"""

import logging
import asyncio
import uuid
from typing import Dict, Any

from src.workflows.graph import get_main_workflow, get_qa_workflow
from src.workflows.state import YouTubeVideoState, WorkflowStages, VectorStoreStatus
from src.config.models import check_model_availability

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_banner():
    """애플리케이션 배너 출력"""
    banner = """
    ╔══════════════════════════════════════════════════════════════════╗
    ║                    🎥 YouTube Summary AI                         ║
    ║                  LangGraph 기반 영상 분석 시스템                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def display_video_summaries(summaries):
    """생성된 영상 요약을 보기 좋게 출력"""
    if not summaries:
        return
    
    print("\n" + "="*60)
    print("📋 영상 구간별 요약")
    print("="*60)
    
    for i, summary in enumerate(summaries, 1):
        timestamp = summary.get('timestamp_range', '[시간 정보 없음]')
        content = summary.get('summary', '요약 내용 없음').strip()
        
        print(f"\n🔸 구간 {i}: {timestamp}")
        print(f"   {content}")
    
    print("\n" + "="*60)


def check_system_requirements():
    """시스템 요구사항 확인"""
    print("🔍 시스템 요구사항 확인 중...")
    
    availability = check_model_availability()
    
    print("\n📊 모델 가용성 확인:")
    for model_name, is_available in availability.items():
        status = "✅" if is_available else "❌"
        print(f"  {status} {model_name}")
    
    # 최소 요구사항 확인
    has_llm = any(availability.get(f"llm_{model}", False) for model in ["gemini", "openai", "ollama"])
    has_embeddings = any(availability.get(f"embeddings_{model}", False) for model in ["openai", "ollama"])
    
    if not (has_llm and has_embeddings):
        print("\n❌ 최소 요구사항을 충족하지 않습니다.")
        print("  - LLM 모델과 임베딩 모델 중 하나씩은 사용 가능해야 합니다.")
        print("  - .env 파일에 API 키를 설정하거나 Ollama를 설치해주세요.")
        return False
    
    print("\n✅ 시스템 요구사항 충족")
    return True


async def run_main_workflow(channel_query: str) -> Dict[str, Any]:
    """메인 워크플로우 실행"""
    
    # 워크플로우 가져오기
    workflow = get_main_workflow()
    
    # 초기 상태 설정
    initial_state: YouTubeVideoState = {
        "channel_query": channel_query,
        "search_results": [],
        "selected_channel": None,
        "latest_video": None,
        "video_transcript": [],
        "processed_chunks": [],
        "generated_summaries": [],
        "vector_store_status": VectorStoreStatus.EMPTY,
        "vector_collection_name": None,
        "messages": [],
        "current_query": None,
        "retrieved_context": [],
        "final_answer": None,
        "workflow_stage": WorkflowStages.INIT,
        "error_message": None
    }
    
    # 설정 정보 (스레드 ID 포함)
    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4())
        }
    }
    
    print(f"🚀 워크플로우 시작: '{channel_query}' 채널 검색")
    
    try:
        # 워크플로우 실행
        final_state = await workflow.ainvoke(initial_state, config)
        
        return final_state, config, workflow
        
    except Exception as e:
        logger.error(f"워크플로우 실행 실패: {e}")
        raise


async def run_qa_session(config: Dict[str, Any], main_workflow):
    """Q&A 세션 실행"""
    
    qa_workflow = get_qa_workflow()
    
    print("\n💬 Q&A 세션이 시작되었습니다!")
    print("질문을 입력하세요 (종료하려면 'quit' 또는 'exit' 입력):")
    
    while True:
        try:
            # 사용자 질문 입력
            user_question = input("\n❓ 질문: ").strip()
            
            if user_question.lower() in ['quit', 'exit', 'q', '종료']:
                print("👋 Q&A 세션을 종료합니다.")
                break
            
            if not user_question:
                print("질문을 입력해주세요.")
                continue
            
            # 메인 워크플로우에서 현재 상태 가져오기
            current_state = await main_workflow.aget_state(config)
            
            # 현재 상태에 질문 추가하여 Q&A 실행
            updated_state = current_state.values.copy()
            updated_state["current_query"] = user_question
            updated_state["workflow_stage"] = WorkflowStages.QA_PROCESSING
            
            print("🤔 답변을 생성하고 있습니다...")
            
            # Q&A 워크플로우 실행
            result_state = await qa_workflow.ainvoke(updated_state, config)
            
            # 답변 출력
            if result_state.get("final_answer"):
                print(f"\n🤖 답변:\n{result_state['final_answer']}")
                
                # 소스 정보 출력
                if result_state.get("retrieved_context"):
                    print("\n📚 참고한 영상 구간:")
                    for source in result_state["retrieved_context"][:5]:
                        timestamp_range = source.get("timestamp_range", "[00:00]")
                        meaningful_content = source.get("meaningful_content", "관련 내용")
                        print(f"  {timestamp_range} {meaningful_content}")
            else:
                print("❌ 답변 생성에 실패했습니다.")
            
        except KeyboardInterrupt:
            print("\n\n👋 사용자에 의해 중단되었습니다.")
            break
        except Exception as e:
            logger.error(f"Q&A 처리 중 오류: {e}")
            print(f"❌ 오류가 발생했습니다: {e}")


async def main():
    """메인 실행 함수"""
    
    print_banner()
    
    # 시스템 요구사항 확인
    if not check_system_requirements():
        return
    
    print("\n" + "="*70)
    
    while True:
        try:
            # 채널 검색 쿼리 입력
            channel_query = input("\n🔍 분석할 YouTube 채널명을 입력하세요: ").strip()
            
            if not channel_query:
                print("채널명을 입력해주세요.")
                continue
            
            if channel_query.lower() in ['quit', 'exit', 'q', '종료']:
                print("👋 프로그램을 종료합니다.")
                break
            
            # 메인 워크플로우 실행
            print("\n⏳ 영상 분석을 시작합니다...")
            final_state, config, workflow = await run_main_workflow(channel_query)
            
            # 결과 확인
            if final_state.get("workflow_stage") == WorkflowStages.QA_READY:
                print("\n🎉 영상 분석이 완료되었습니다!")
                
                # 분석 결과 요약 출력
                video = final_state.get("latest_video")
                channel = final_state.get("selected_channel")
                chunks_count = len(final_state.get("processed_chunks", []))
                
                print(f"\n📺 분석된 영상 정보:")
                if channel:
                    print(f"  📢 채널: {channel.get('title', 'Unknown')}")
                if video:
                    print(f"  🎬 영상: {video.get('title', 'Unknown')}")
                print(f"  📄 처리된 텍스트 청크: {chunks_count}개")
                
                # 생성된 요약 내용 표시
                summaries = final_state.get("generated_summaries", [])
                if summaries:
                    display_video_summaries(summaries)
                    
                    # 사용자에게 계속 진행할지 묻기
                    proceed = input("\n💬 Q&A 세션을 시작하시겠습니까? (y/n): ").strip().lower()
                    if proceed in ['y', 'yes', '예', 'ㅇ', '']:
                        await run_qa_session(config, workflow)
                    else:
                        print("📋 요약 내용을 확인하셨습니다. 다른 채널을 분석하거나 종료하세요.")
                else:
                    # 요약이 없으면 바로 Q&A 세션 시작
                    await run_qa_session(config, workflow)
                
            elif final_state.get("workflow_stage") == WorkflowStages.ERROR:
                error_msg = final_state.get("error_message", "알 수 없는 오류")
                print(f"\n❌ 오류가 발생했습니다: {error_msg}")
                print("다른 채널로 다시 시도해보세요.")
            
            else:
                print("\n⚠️ 워크플로우가 예상하지 못한 상태로 종료되었습니다.")
            
            # 다시 시작할지 확인
            restart = input("\n🔄 다른 채널을 분석하시겠습니까? (y/n): ").strip().lower()
            if restart not in ['y', 'yes', '예', 'ㅇ']:
                break
            
            print("\n" + "="*70)
            
        except KeyboardInterrupt:
            print("\n\n👋 사용자에 의해 중단되었습니다.")
            break
        except Exception as e:
            logger.error(f"메인 루프 실행 중 오류: {e}")
            print(f"❌ 예상하지 못한 오류가 발생했습니다: {e}")
            
            # 계속할지 확인
            continue_choice = input("계속 진행하시겠습니까? (y/n): ").strip().lower()
            if continue_choice not in ['y', 'yes', '예', 'ㅇ']:
                break
    
    print("\n👋 YouTube Summary AI를 사용해주셔서 감사합니다!")


if __name__ == "__main__":
    asyncio.run(main())
