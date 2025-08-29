"""
타임스탬프 처리 유틸리티 함수들

이 모듈은 YouTube 자막의 타임스탬프를 효율적으로 처리하고 정리하는 함수들을 제공합니다.
"""

import re
from typing import List, Dict, Tuple, Optional
from datetime import timedelta


def parse_timestamp_to_seconds(timestamp_str: str) -> int:
    """
    타임스탬프 문자열을 초 단위로 변환합니다.
    
    Args:
        timestamp_str: "[mm:ss]" 또는 "[hh:mm:ss]" 형식의 문자열
        
    Returns:
        int: 초 단위 시간
    """
    try:
        # [mm:ss] 형식에서 대괄호 제거
        clean_timestamp = timestamp_str.strip("[]")
        
        parts = clean_timestamp.split(":")
        if len(parts) == 2:  # mm:ss
            minutes, seconds = map(int, parts)
            return minutes * 60 + seconds
        elif len(parts) == 3:  # hh:mm:ss
            hours, minutes, seconds = map(int, parts)
            return hours * 3600 + minutes * 60 + seconds
        else:
            return 0
    except (ValueError, AttributeError):
        return 0


def seconds_to_timestamp(seconds: int) -> str:
    """
    초 단위를 mm:ss 또는 hh:mm:ss 형식으로 변환합니다.
    
    Args:
        seconds: 초 단위 시간
        
    Returns:
        str: 포맷된 타임스탬프
    """
    try:
        hours, remainder = divmod(seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        else:
            return f"{minutes:02d}:{secs:02d}"
    except (ValueError, TypeError):
        return "00:00"


def extract_timestamp_range_from_chunk(chunk_text: str) -> Tuple[Optional[str], Optional[str]]:
    """
    청크 텍스트에서 시작과 끝 타임스탬프를 추출합니다.
    
    Args:
        chunk_text: 타임스탬프가 포함된 청크 텍스트
        
    Returns:
        Tuple[Optional[str], Optional[str]]: (시작_타임스탬프, 끝_타임스탬프)
    """
    # [mm:ss] 패턴으로 모든 타임스탬프 찾기
    timestamp_pattern = r'\[(\d{1,2}:\d{2})\]'
    timestamps = re.findall(timestamp_pattern, chunk_text)
    
    if not timestamps:
        return None, None
    
    if len(timestamps) == 1:
        return timestamps[0], timestamps[0]
    
    # 시작과 끝 타임스탬프 반환
    return timestamps[0], timestamps[-1]


def merge_consecutive_timestamps(timestamp_ranges: List[Tuple[str, str]], 
                                max_gap_seconds: int = 30) -> List[Tuple[str, str]]:
    """
    연속적인 타임스탬프 구간들을 병합합니다.
    
    Args:
        timestamp_ranges: [(시작, 끝)] 형태의 타임스탬프 범위 리스트
        max_gap_seconds: 병합할 최대 간격 (초)
        
    Returns:
        List[Tuple[str, str]]: 병합된 타임스탬프 범위 리스트
    """
    if not timestamp_ranges:
        return []
    
    # 시작 시간 기준으로 정렬
    sorted_ranges = sorted(timestamp_ranges, 
                          key=lambda x: parse_timestamp_to_seconds(x[0]))
    
    merged = []
    current_start, current_end = sorted_ranges[0]
    current_end_seconds = parse_timestamp_to_seconds(current_end)
    
    for start, end in sorted_ranges[1:]:
        start_seconds = parse_timestamp_to_seconds(start)
        end_seconds = parse_timestamp_to_seconds(end)
        
        # 현재 구간과 연결 가능한지 확인
        if start_seconds - current_end_seconds <= max_gap_seconds:
            # 병합: 끝 시간을 더 늦은 시간으로 업데이트
            current_end_seconds = max(current_end_seconds, end_seconds)
            current_end = seconds_to_timestamp(current_end_seconds)
        else:
            # 새로운 구간 시작
            merged.append((current_start, current_end))
            current_start, current_end = start, end
            current_end_seconds = end_seconds
    
    # 마지막 구간 추가
    merged.append((current_start, current_end))
    
    return merged


def format_timestamp_range(start: str, end: str) -> str:
    """
    타임스탬프 범위를 보기 좋게 포맷팅합니다.
    
    Args:
        start: 시작 타임스탬프
        end: 끝 타임스탬프
        
    Returns:
        str: 포맷된 타임스탬프 범위
    """
    if start == end:
        return f"[{start}]"
    else:
        return f"[{start}-{end}]"


def clean_and_merge_sources(retrieved_docs: List[Dict], 
                           max_sources: int = 5,
                           merge_gap_seconds: int = 30) -> List[Dict]:
    """
    검색된 문서들의 타임스탬프를 정리하고 병합합니다.
    
    Args:
        retrieved_docs: 검색된 문서 리스트
        max_sources: 최대 표시할 소스 개수
        merge_gap_seconds: 병합할 최대 간격 (초)
        
    Returns:
        List[Dict]: 정리된 소스 정보 리스트
    """
    if not retrieved_docs:
        return []
    
    # 각 문서에서 타임스탬프 범위 추출
    timestamp_ranges = []
    doc_info = {}
    
    for i, doc in enumerate(retrieved_docs[:max_sources]):
        content = doc.get('content', '')
        metadata = doc.get('metadata', {})
        
        # 청크에서 타임스탬프 범위 추출
        start_ts, end_ts = extract_timestamp_range_from_chunk(content)
        
        if start_ts:
            if not end_ts:
                end_ts = start_ts
                
            timestamp_ranges.append((start_ts, end_ts))
            
            # 문서 정보 저장 (타임스탬프를 키로 사용)
            key = f"{start_ts}-{end_ts}"
            doc_info[key] = {
                'content': content[:150] + "..." if len(content) > 150 else content,
                'metadata': metadata,
                'start_timestamp': start_ts,
                'end_timestamp': end_ts
            }
    
    # 연속적인 타임스탬프 병합
    merged_ranges = merge_consecutive_timestamps(timestamp_ranges, merge_gap_seconds)
    
    # 병합된 범위에 해당하는 문서들 찾기
    cleaned_sources = []
    
    for merged_start, merged_end in merged_ranges[:max_sources]:
        # 병합된 범위에 포함되는 원본 문서들 찾기
        relevant_content = []
        
        for start_ts, end_ts in timestamp_ranges:
            start_seconds = parse_timestamp_to_seconds(start_ts)
            end_seconds = parse_timestamp_to_seconds(end_ts)
            merged_start_seconds = parse_timestamp_to_seconds(merged_start)
            merged_end_seconds = parse_timestamp_to_seconds(merged_end)
            
            # 겹치는 구간이 있는지 확인
            if (start_seconds <= merged_end_seconds and 
                end_seconds >= merged_start_seconds):
                
                key = f"{start_ts}-{end_ts}"
                if key in doc_info:
                    relevant_content.append(doc_info[key]['content'])
        
        # 대표 컨텐츠 선택 (가장 긴 것)
        representative_content = max(relevant_content, key=len) if relevant_content else ""
        
        cleaned_sources.append({
            'timestamp_range': format_timestamp_range(merged_start, merged_end),
            'start_timestamp': merged_start,
            'end_timestamp': merged_end,
            'content': representative_content,
            'topic': extract_topic_from_content(representative_content),
            'meaningful_content': extract_meaningful_content(representative_content, max_length=80)
        })
    
    return cleaned_sources


def extract_meaningful_content(content: str, max_length: int = 80) -> str:
    """
    컨텐츠에서 의미있는 내용을 추출합니다.
    
    Args:
        content: 분석할 텍스트
        max_length: 최대 내용 길이
        
    Returns:
        str: 추출된 의미있는 내용
    """
    if not content:
        return "내용 없음"
    
    # 타임스탬프 제거
    clean_content = re.sub(r'\[\d{1,2}:\d{2}\]', '', content).strip()
    
    # 불필요한 공백 정리
    clean_content = re.sub(r'\s+', ' ', clean_content)
    
    # 의미있는 부분 찾기 (문장 단위로)
    sentences = clean_content.split('.')
    
    # 가장 긴 문장이나 의미있는 문장 선택
    meaningful_sentence = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) > 10:  # 최소 10글자 이상
            meaningful_sentence = sentence
            break
    
    # 문장이 없으면 전체 내용에서 앞부분 사용
    if not meaningful_sentence:
        meaningful_sentence = clean_content
    
    # 길이 제한 적용
    if len(meaningful_sentence) > max_length:
        meaningful_sentence = meaningful_sentence[:max_length-3] + "..."
    
    return meaningful_sentence if meaningful_sentence else "관련 내용"


def extract_topic_from_content(content: str, max_length: int = 30) -> str:
    """
    컨텐츠에서 주제를 추출합니다.
    
    Args:
        content: 분석할 텍스트
        max_length: 최대 주제 길이
        
    Returns:
        str: 추출된 주제
    """
    if not content:
        return "내용 없음"
    
    # 타임스탬프 제거
    clean_content = re.sub(r'\[\d{1,2}:\d{2}\]', '', content).strip()
    
    # 첫 문장이나 의미있는 구문 추출
    sentences = clean_content.split('.')
    if sentences and sentences[0].strip():
        topic = sentences[0].strip()
        if len(topic) > max_length:
            topic = topic[:max_length-3] + "..."
        return topic
    
    # 첫 문장이 없으면 처음 몇 단어 사용
    words = clean_content.split()[:5]
    topic = " ".join(words)
    if len(topic) > max_length:
        topic = topic[:max_length-3] + "..."
    
    return topic if topic else "관련 내용"


def format_sources_for_display(sources: List[Dict]) -> str:
    """
    소스들을 사용자에게 보기 좋게 포맷팅합니다.
    
    Args:
        sources: 정리된 소스 정보 리스트
        
    Returns:
        str: 포맷된 소스 문자열
    """
    if not sources:
        return ""
    
    formatted_lines = []
    for source in sources:
        timestamp_range = source.get('timestamp_range', '[00:00]')
        topic = source.get('topic', '관련 내용')
        
        formatted_lines.append(f"  {timestamp_range} {topic}")
    
    return "\n".join(formatted_lines)