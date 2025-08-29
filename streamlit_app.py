"""
YouTube Summary - Streamlit UI
"""

import streamlit as st
import asyncio
import logging
import uuid
from typing import Dict, Any, Optional
import re
import textwrap # textwrap 모듈을 import 합니다.

from src.workflows.graph import get_main_workflow, get_qa_workflow
from src.workflows.state import YouTubeVideoState, WorkflowStages, VectorStoreStatus
from src.config.models import check_model_availability
from src.config.tracing import log_workflow_start, log_qa_interaction

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Streamlit 페이지 설정
st.set_page_config(
    page_title="YouTube Summary AI",
    page_icon="🎥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 커스텀 CSS 스타일
st.markdown("""
<style>
            
.block-container {
    padding: 1rem 1rem 10rem;
}

.main {
    padding-top: 2rem;
}

.video-container {
    position: relative;
    width: 100%;
    height: 0;
    padding-bottom: 56.25%; /* 16:9 aspect ratio */
}

.video-container iframe {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
}

.video-container #player {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
}

.summary-box {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 8px;
    margin: 15px 0;
    border-radius: 10px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
}


.summary-section {
    margin-bottom: 15px;
    padding: 10px;
    background-color: rgba(255, 255, 255, 0.1);
    border-radius: 5px;
    border-left: 3px solid rgba(255, 215, 0, 0.7);
}

.summary-section h4 {
    color: #ffd700;
    font-size: 1em;
    margin-bottom: 8px;
    font-weight: 600;
}

.summary-section p {
    color: #f0f0f0;
    line-height: 1.6;
    margin: 0;
}

.chat-container {
    height: 650px;
    overflow-y: auto;
    border: 2px solid #e0e0e0;
    border-radius: 10px;
    padding: 15px;
    margin-bottom: 15px;
    background-color: #fafafa;
}

.user-message {
    text-align: right;
    margin: 10px 0;
    padding: 12px 16px;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border-radius: 15px 15px 5px 15px;
    max-width: 80%;
    margin-left: auto;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
}

.assistant-message {
    text-align: left;
    margin: 10px 0;
    padding: 12px 16px;
    background-color: #ffffff;
    color: #333333;
    border: 1px solid #e0e0e0;
    border-radius: 15px 15px 15px 5px;
    max-width: 80%;
    margin-right: auto;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
}

.loading-message {
    text-align: left;
    margin: 10px 0;
    padding: 12px 16px;
    background-color: #f5f5f5;
    color: #666;
    border: 1px solid #ddd;
    border-radius: 15px 15px 15px 5px;
    max-width: 80%;
    margin-right: auto;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    font-style: italic;
}

.spinner {
    display: inline-block;
    animation: spin 1s linear infinite;
    margin-right: 8px;
}

@keyframes spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

.status-info {
    background: linear-gradient(135deg, #4caf50 0%, #45a049 100%);
    color: white;
    padding: 15px;
    border-radius: 8px;
    margin: 10px 0;
    box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
}
</style>
""", unsafe_allow_html=True)


def extract_video_id(url_or_id: str) -> Optional[str]:
    """YouTube URL에서 비디오 ID를 추출합니다."""
    if not url_or_id:
        return None
    
    # 이미 비디오 ID인 경우
    if len(url_or_id) == 11 and url_or_id.isalnum():
        return url_or_id
    
    # YouTube URL 패턴들
    patterns = [
        r'(?:youtube\.com\/watch\?v=|youtu\.be\/)([a-zA-Z0-9_-]{11})',
        r'youtube\.com\/embed\/([a-zA-Z0-9_-]{11})',
        r'youtube\.com\/v\/([a-zA-Z0-9_-]{11})'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)
    
    return None


def get_youtube_embed_url(video_id: str) -> str:
    """YouTube 임베드 URL을 생성합니다."""
    return f"https://www.youtube.com/embed/{video_id}"


def parse_timestamp_to_seconds(timestamp_range: str) -> int:
    """[01:13-02:36] 형태의 타임스탬프를 초 단위로 변환합니다."""
    if not timestamp_range or timestamp_range == '[시간 정보 없음]':
        return 0
    
    # [01:13-02:36] 형태에서 시작 시간 추출
    import re
    match = re.search(r'\[(\d{2}):(\d{2})', timestamp_range)
    if match:
        minutes = int(match.group(1))
        seconds = int(match.group(2))
        return minutes * 60 + seconds
    return 0


def display_chat_messages():
    """채팅 메시지를 표시합니다."""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    chat_html = '<div class="chat-container">'
    
    for message in st.session_state.chat_history:
        if message["role"] == "user":
            chat_html += f'<div class="user-message"><strong>사용자:</strong> {message["content"]}</div>'
        else:
            if message.get("is_loading", False):
                chat_html += f'<div class="loading-message"><strong>AI:</strong> <span class="spinner">⏳</span>{message["content"]}</div>'
            else:
                chat_html += f'<div class="assistant-message"><strong>AI:</strong> {message["content"]}</div>'
    
    chat_html += '</div>'
    st.markdown(chat_html, unsafe_allow_html=True)


def display_summary(summaries: list):
    """구간별 요약들을 영상 아래에 표시합니다."""
    if not summaries:
        return
    
    # 현재 비디오 ID 가져오기
    video_id = st.session_state.get('current_video_id')
    if not video_id:
        return
    
    summary_html = '''
    <div class="summary-box">
    '''
    
    for i, summary in enumerate(summaries, 1):
        timestamp = summary.get('timestamp_range', '[시간 정보 없음]')
        content = summary.get('summary', '요약 내용 없음').strip()
        seconds = parse_timestamp_to_seconds(timestamp)
        
        # YouTube 원본 영상 링크 (새 탭에서 열림)
        youtube_url = f"https://www.youtube.com/watch?v={video_id}&t={seconds}s"
        
        summary_html += textwrap.dedent(f'''
        <div class="summary-section">
            <h4><a href="{youtube_url}" target="_blank" style="color: #ffd700; text-decoration: underline;">{timestamp}</a></h4>
            <p>{content}</p>
        </div>
        ''')
    
    summary_html += '</div>'
    st.markdown(summary_html, unsafe_allow_html=True)


async def search_channels(channel_query: str) -> Dict[str, Any]:
    """채널 검색 워크플로우를 실행합니다."""
    workflow = get_main_workflow()
    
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
    
    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4())
        }
    }
    
    try:
        # 전체 워크플로우를 실행하되 채널 검색 단계까지만 진행
        # 채널 검색 노드만 실행하기 위해 channel_search 노드만 실행하도록 수정된 워크플로우 필요
        # 현재는 전체 워크플로우를 실행하고 결과에서 search_results만 가져옴
        
        # 채널 검색 실행
        from src.utils.channel_manager import channel_manager
        search_results = channel_manager.search_channels(channel_query, max_results=10)
        
        if not search_results:
            return {
                "workflow_stage": WorkflowStages.ERROR,
                "error_message": f"'{channel_query}'에 대한 채널을 찾을 수 없습니다."
            }, config, workflow
        
        # 검색 결과 저장
        result = {
            "search_results": search_results,
            "workflow_stage": WorkflowStages.CHANNEL_SELECTION,
            "channel_query": channel_query
        }
        
        return result, config, workflow
    except Exception as e:
        logger.error(f"채널 검색 실패: {e}")
        raise

async def select_channel(channel_index: int, state: Dict[str, Any], config: Dict[str, Any], workflow) -> Dict[str, Any]:
    """선택된 채널로 워크플로우를 진행합니다."""
    try:
        # 선택한 채널 정보로 상태 업데이트
        updated_state = state.copy()
        search_results = updated_state.get("search_results", [])
        
        if not search_results or channel_index >= len(search_results):
            return {
                "workflow_stage": WorkflowStages.ERROR,
                "error_message": "유효하지 않은 채널 선택입니다."
            }
        
        # 선택한 채널 정보 설정
        selected_channel = search_results[channel_index]
        updated_state["selected_channel"] = selected_channel
        updated_state["workflow_stage"] = WorkflowStages.CHANNEL_SELECTION
        
        # 전체 워크플로우 실행 (선택된 채널 정보로 시작)
        result = await workflow.ainvoke(updated_state, config)
        return result
    except Exception as e:
        logger.error(f"채널 선택 실패: {e}")
        raise

async def run_workflow(channel_query: str) -> Dict[str, Any]:
    """메인 워크플로우를 실행합니다. (기존 함수 - 레거시 지원용)"""
    workflow = get_main_workflow()
    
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
    
    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4())
        }
    }
    
    try:
        final_state = await workflow.ainvoke(initial_state, config)
        return final_state, config, workflow
    except Exception as e:
        logger.error(f"워크플로우 실행 실패: {e}")
        raise


async def process_question(question: str, config: Dict[str, Any], main_workflow) -> str:
    """사용자 질문을 처리하고 답변을 반환합니다."""
    qa_workflow = get_qa_workflow()
    
    try:
        # 현재 상태 가져오기
        current_state = await main_workflow.aget_state(config)
        
        # 질문 추가하여 Q&A 실행
        updated_state = current_state.values.copy()
        updated_state["current_query"] = question
        updated_state["workflow_stage"] = WorkflowStages.QA_PROCESSING
        
        # Q&A 워크플로우 실행
        result_state = await qa_workflow.ainvoke(updated_state, config)
        
        if result_state.get("final_answer"):
            answer = result_state["final_answer"]
            
            # 참고 소스 추가
            if result_state.get("retrieved_context"):
                answer += "\n\n**참고 영상 구간:**\n"
                for source in result_state["retrieved_context"][:3]:
                    timestamp = source.get("timestamp_range", "[00:00]")
                    content = source.get("meaningful_content", "관련 내용")
                    answer += f"• {timestamp} {content}\n"
            
            return answer
        else:
            return "죄송합니다. 답변을 생성할 수 없습니다."
            
    except Exception as e:
        logger.error(f"Q&A 처리 중 오류: {e}")
        return f"오류가 발생했습니다: {e}"

def subscriber_count_to_k(subscriber_count: int) -> str:
    """구독자 수를 M, K 단위로 변환합니다."""
    if subscriber_count >= 1000000:
        return f"{subscriber_count // 1000000}M"
    elif subscriber_count >= 1000:
        return f"{subscriber_count // 1000}K"
    return str(subscriber_count)


def display_workflow_progress(current_stage):
    """워크플로우 진행 상태를 표시합니다."""
    stages = [
        "채널 검색", 
        "채널 선택", 
        "영상 정보 추출", 
        "자막 처리", 
        "텍스트 분석", 
        "벡터 스토어 설정", 
        "요약 생성", 
        "완료"
    ]
    
    # 현재 단계 인덱스 계산
    stage_mapping = {
        "init": -1,  # 시작 전
        "channel_search_completed": 0,
        "processing_video": 1
    }
    
    # WorkflowStages 매핑
    workflow_stage_mapping = {
        WorkflowStages.VIDEO_EXTRACTION: 2,
        WorkflowStages.TRANSCRIPT_PROCESSING: 3,
        WorkflowStages.CHUNKING: 4,
        WorkflowStages.VECTOR_STORE_SETUP: 5,
        WorkflowStages.SUMMARIZATION: 6,
        WorkflowStages.QA_READY: 7,
        "completed": 7
    }
    
    current_index = -1
    
    # 세션 상태의 워크플로우 단계 확인
    if isinstance(current_stage, str) and current_stage in stage_mapping:
        current_index = stage_mapping[current_stage]
    elif current_stage in workflow_stage_mapping:
        current_index = workflow_stage_mapping[current_stage]
    
    # 프로그레스 바 표시
    if current_index >= 0:
        progress_percentage = (current_index + 1) / len(stages)
        st.progress(progress_percentage)
        
        # 현재 단계 표시
        if current_index < len(stages):
            st.caption(f"현재 단계: {stages[current_index]}")


def main():
    """메인 Streamlit 앱"""
    
    # 제목
    st.title("YouTube Summary AI")
    
    # LangSmith 트레이싱 상태 표시
    from src.config.tracing import get_tracing_config
    tracing_config = get_tracing_config()
    
    if tracing_config["tracing_enabled"] and tracing_config["api_key_set"]:
        st.sidebar.success(f"🔍 LangSmith 트레이싱 활성화됨")
        st.sidebar.caption(f"프로젝트: {tracing_config['project']}")
    else:
        st.sidebar.info("트레이싱 비활성화됨")
    
    # 세션 상태 초기화
    if "workflow_completed" not in st.session_state:
        st.session_state.workflow_completed = False
    if "current_video_id" not in st.session_state:
        st.session_state.current_video_id = None
    if "workflow_config" not in st.session_state:
        st.session_state.workflow_config = None
    if "main_workflow" not in st.session_state:
        st.session_state.main_workflow = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "video_summaries" not in st.session_state:
        st.session_state.video_summaries = []
    if "channel_info" not in st.session_state:
        st.session_state.channel_info = None
    # 단계별 워크플로우를 위한 상태 변수 추가
    if "workflow_stage" not in st.session_state:
        st.session_state.workflow_stage = "init"  # 초기 상태
    if "search_results" not in st.session_state:
        st.session_state.search_results = []
    if "workflow_state" not in st.session_state:
        st.session_state.workflow_state = None
    if "selected_channel_index" not in st.session_state:
        st.session_state.selected_channel_index = None
    
    # 채널 검색 섹션
    col1, col2 = st.columns([4, 1])
    with col1:
        channel_query = st.text_input(
            "YouTube 채널명을 입력하세요:",
            label_visibility="collapsed",
            placeholder="예: 슈카월드, 침착맨",
            key="channel_input"
        )
    with col2:
        search_button = st.button("🔍 검색", type="primary")
    
    # 검색 버튼 클릭 시 채널 검색 실행
    if search_button and channel_query:
        with st.spinner("채널을 검색하고 있습니다..."):
            try:
                # 비동기 함수 실행
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                
                # 트레이싱 설정 추가
                tracing_config = log_workflow_start(channel_query)
                
                result, config, workflow = loop.run_until_complete(
                    search_channels(channel_query)
                )
                loop.close()
                
                # 검색 결과 저장
                st.session_state.workflow_stage = "channel_search_completed"
                st.session_state.workflow_config = config
                st.session_state.main_workflow = workflow
                st.session_state.workflow_state = result
                
                if result.get("search_results"):
                    st.session_state.search_results = result.get("search_results")
                    st.success("✅ 채널 검색이 완료되었습니다!")
                    st.rerun()
                else:
                    st.error(f"❌ 채널을 찾을 수 없습니다: {result.get('error_message', '알 수 없는 오류')}")
                
            except Exception as e:
                st.error(f"❌ 채널 검색 중 오류가 발생했습니다: {e}")
    
    # 채널 검색 결과 표시
    if st.session_state.workflow_stage == "channel_search_completed" and st.session_state.search_results:
        # 프로그레스 바 표시
        display_workflow_progress(st.session_state.workflow_stage)
        
        st.subheader("검색된 채널 목록")
        
        # 채널 목록 표시 및 선택 버튼
        for i, channel in enumerate(st.session_state.search_results):
            col1, col2, col3 = st.columns([1, 3, 1])
            
            with col1:
                if channel.get("thumbnail"):
                    st.image(channel["thumbnail"], width=80)
            
            with col2:
                st.markdown(f"### {channel.get('title', '제목 없음')}")
                if channel.get("subscriber_count"):
                    sub_count = subscriber_count_to_k(channel["subscriber_count"])
                    st.caption(f"구독자 {sub_count}명")
                st.caption(f"채널 ID: {channel.get('channel_id', 'N/A')}")
            
            with col3:
                if st.button("선택", key=f"select_channel_{i}"):
                    st.session_state.selected_channel_index = i
                    st.session_state.workflow_stage = "processing_video"
                    st.rerun()
    
    # 선택된 채널로 비디오 처리 진행
    if st.session_state.workflow_stage == "processing_video" and st.session_state.selected_channel_index is not None:
        # 프로그레스 바 표시
        display_workflow_progress(st.session_state.workflow_stage)
        
        with st.spinner("영상을 분석하고 있습니다..."):
            try:
                # 비동기 함수 실행
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                
                # 채널 선택 및 나머지 워크플로우 진행
                result = loop.run_until_complete(
                    select_channel(
                        st.session_state.selected_channel_index,
                        st.session_state.workflow_state,
                        st.session_state.workflow_config,
                        st.session_state.main_workflow
                    )
                )
                
                # 각 단계별로 상태 메시지 표시
                # 비디오 추출 단계
                if result.get("workflow_stage") == WorkflowStages.VIDEO_EXTRACTION:
                    st.info("최신 영상을 가져오는 중...")
                    display_workflow_progress(WorkflowStages.VIDEO_EXTRACTION)
                
                # 자막 처리 단계
                elif result.get("workflow_stage") == WorkflowStages.TRANSCRIPT_PROCESSING:
                    st.info("영상 자막을 처리하는 중...")
                    display_workflow_progress(WorkflowStages.TRANSCRIPT_PROCESSING)
                
                # 청킹 단계
                elif result.get("workflow_stage") == WorkflowStages.CHUNKING:
                    st.info("텍스트를 분석하는 중...")
                    display_workflow_progress(WorkflowStages.CHUNKING)
                
                # 벡터 스토어 설정 단계
                elif result.get("workflow_stage") == WorkflowStages.VECTOR_STORE_SETUP:
                    st.info("벡터 스토어를 설정하는 중...")
                    display_workflow_progress(WorkflowStages.VECTOR_STORE_SETUP)
                
                # 요약 생성 단계
                elif result.get("workflow_stage") == WorkflowStages.SUMMARIZATION:
                    st.info("영상을 요약하는 중...")
                    display_workflow_progress(WorkflowStages.SUMMARIZATION)
                
                # QA 준비 단계
                elif result.get("workflow_stage") == WorkflowStages.QA_READY:
                    st.info("질문 응답 준비 중...")
                    display_workflow_progress(WorkflowStages.QA_READY)
                
                loop.close()
                
                if result.get("workflow_stage") == WorkflowStages.QA_READY:
                    st.session_state.workflow_completed = True
                    st.session_state.workflow_stage = "completed"
                    
                    # 비디오 정보 저장
                    video = result.get("latest_video")
                    if video and video.get("video_id"):
                        st.session_state.current_video_id = video["video_id"]
                    
                    # 채널 정보 저장
                    channel = result.get("selected_channel")
                    if channel:
                        st.session_state.channel_info = {
                            "name": channel.get("title", "알 수 없는 채널"),
                            "thumbnail": channel.get("thumbnail", ""),
                            "subscriber_count": channel.get("subscriber_count", "")
                        }
                    
                    # 요약 저장
                    summaries = result.get("generated_summaries", [])
                    if summaries:
                        st.session_state.video_summaries = summaries
                        # 채팅 히스토리는 초기화 (요약은 별도 표시)
                        st.session_state.chat_history = []
                    
                    st.success("✅ 영상 분석이 완료되었습니다!")
                    st.rerun()
                    
                else:
                    error_msg = result.get("error_message", "알 수 없는 오류")
                    st.error(f"❌ 오류가 발생했습니다: {error_msg}")
                    
            except Exception as e:
                st.error(f"❌ 워크플로우 실행 중 오류가 발생했습니다: {e}")
    
    # 메인 컨텐츠 영역 (기존 코드 유지)
    if st.session_state.workflow_completed:
        # 3:2 비율로 컬럼 나누기
        video_col, chat_col = st.columns([3, 2])
        
        # 왼쪽: 비디오 플레이어 및 요약
        with video_col:
            # 채널 정보 표시
            if hasattr(st.session_state, 'channel_info') and st.session_state.channel_info:
                channel_info = st.session_state.channel_info
                col1, col2 = st.columns([1, 4])
                
                with col1:
                    if channel_info.get("thumbnail"):
                        st.image(channel_info["thumbnail"], width=80)
                
                with col2:
                    st.markdown(f"### {channel_info['name']}")
                    if channel_info.get("subscriber_count"):
                        subscriber_count = channel_info["subscriber_count"]
                        if subscriber_count >= 1000000:
                            sub_text = f"{subscriber_count/1000000:.1f}M"
                        elif subscriber_count >= 1000:
                            sub_text = f"{subscriber_count/1000:.1f}K"
                        else:
                            sub_text = str(subscriber_count)
                        st.caption(f"구독자 {sub_text}명")
                
                st.divider()
            
            
            if st.session_state.current_video_id:
                embed_url = get_youtube_embed_url(st.session_state.current_video_id)
                
                # 반응형 iframe 컨테이너
                st.markdown(f"""
                <div class="video-container">
                    <iframe src="{embed_url}" 
                            frameborder="0" 
                            allowfullscreen>
                    </iframe>
                </div>
                """, unsafe_allow_html=True)
                
                # 영상 아래에 요약 표시
                if st.session_state.video_summaries:
                    display_summary(st.session_state.video_summaries)
                    
            else:
                st.info("영상 정보를 불러오는 중...")
        st.divider()
        # 오른쪽: 채팅 인터페이스
        with chat_col:
            st.markdown("### 💬")
            
            # 채팅 히스토리 표시
            display_chat_messages()
            
            # 질문 입력
            input_col, button_col = st.columns([5, 1])
            with input_col:
                question = st.text_input(
                    "영상에 대해 질문해보세요:",
                    label_visibility="collapsed",
                    placeholder="예: 이 영상의 주요 내용은 무엇인가요?",
                    key="question_input"
                )
            
            with button_col:
                ask_button = st.button("→", type="secondary")
            
            # 질문 처리
            if ask_button and question and question.strip():
                # 사용자 메시지 즉시 추가
                st.session_state.chat_history.append({
                    "role": "user", 
                    "content": question
                })
                
                # 로딩 메시지 추가
                st.session_state.chat_history.append({
                    "role": "assistant", 
                    "content": "답변을 작성하고 있습니다...",
                    "is_loading": True
                })
                
                # 처리 상태 설정
                st.session_state.processing_question = question
                
                # UI 즉시 업데이트
                st.rerun()
            
            # 처리 중인 질문이 있는 경우 비동기 처리 실행
            if hasattr(st.session_state, 'processing_question') and st.session_state.processing_question:
                question_to_process = st.session_state.processing_question
                st.session_state.processing_question = None
                
                try:
                    # 비동기 함수 실행
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    
                    # Q&A 트레이싱 설정
                    video_id = st.session_state.get('current_video_id')
                    qa_tracing_config = log_qa_interaction(question_to_process, video_id)
                    
                    answer = loop.run_until_complete(
                        process_question(
                            question_to_process,
                            st.session_state.workflow_config,
                            st.session_state.main_workflow
                        )
                    )
                    loop.close()
                    
                    # 로딩 메시지를 실제 답변으로 교체
                    if st.session_state.chat_history and st.session_state.chat_history[-1].get("is_loading"):
                        st.session_state.chat_history[-1] = {
                            "role": "assistant",
                            "content": answer
                        }
                    
                    # UI 업데이트
                    st.rerun()
                    
                except Exception as e:
                    # 로딩 메시지를 에러 메시지로 교체
                    if st.session_state.chat_history and st.session_state.chat_history[-1].get("is_loading"):
                        st.session_state.chat_history[-1] = {
                            "role": "assistant",
                            "content": f"답변 생성 중 오류가 발생했습니다: {e}"
                        }
                    st.rerun()
    
    else:
        # 초기 상태 - 사용 안내 (워크플로우 진행 중이 아닐 때만 표시)
        if st.session_state.workflow_stage == "init":
            st.markdown("""
            ### 🚀 사용 방법
            1. **채널 검색**: 위의 입력 필드에 YouTube 채널명을 입력하고 검색하세요
            2. **채널 선택**: 검색 결과에서 원하는 채널을 선택하세요
            3. **영상 분석**: AI가 해당 채널의 최신 영상을 분석합니다
            4. **요약 확인**: 영상의 구간별 요약을 확인하세요
            5. **질문하기**: 영상 내용에 대해 자유롭게 질문하세요
            """)


if __name__ == "__main__":
    main()