"""
포맷팅 유틸리티 함수들

이 모듈은 텍스트 포맷팅, 시간 변환 등의 유틸리티 함수를 제공합니다.
"""

import re
from typing import List, Dict
from datetime import timedelta


def format_subscriber_count(count: int) -> str:
    """구독자 수를 보기 좋게 포맷팅"""
    if count >= 1000000:
        return f"{count/1000000:.1f}M"
    elif count >= 1000:
        return f"{count/1000:.1f}K"
    else:
        return str(count)


def format_duration(seconds: float) -> str:
    """
    초 단위 시간을 mm:ss 형식으로 변환합니다.
    
    Args:
        seconds: 변환할 초 단위 시간
        
    Returns:
        str: mm:ss 형식의 문자열
    """
    try:
        td = timedelta(seconds=int(seconds))
        total_seconds = int(td.total_seconds())
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        else:
            return f"{minutes:02d}:{seconds:02d}"
    except (ValueError, TypeError):
        return "00:00"


def parse_timestamp(timestamp_str: str) -> int:
    """
    타임스탬프 문자열을 초 단위로 변환합니다.
    
    Args:
        timestamp_str: "mm:ss" 또는 "hh:mm:ss" 형식의 문자열
        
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


def clean_text(text: str) -> str:
    """
    텍스트에서 불필요한 문자를 제거하고 정리합니다.
    
    Args:
        text: 정리할 텍스트
        
    Returns:
        str: 정리된 텍스트
    """
    if not text:
        return ""
    
    # 줄바꿈 문자를 공백으로 변경
    text = text.replace('\n', ' ').replace('\r', ' ')
    
    # 연속된 공백을 하나로 줄임
    text = re.sub(r'\s+', ' ', text)
    
    # 앞뒤 공백 제거
    text = text.strip()
    
    return text


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    텍스트를 지정된 길이로 자릅니다.
    
    Args:
        text: 자를 텍스트
        max_length: 최대 길이
        suffix: 자를 때 추가할 접미사
        
    Returns:
        str: 잘린 텍스트
    """
    if not text or len(text) <= max_length:
        return text
    
    return text[:max_length-len(suffix)] + suffix


def format_channel_for_display(channel: Dict) -> str:
    """채널 정보를 드롭다운용으로 포맷팅"""
    title = channel.get('title', 'Unknown Channel')
    subscriber_count = channel.get('subscriber_count', 0)
    video_count = channel.get('video_count', 0)
    
    # Format subscriber count
    sub_text = format_subscriber_count(subscriber_count)
    
    # Create display string
    display_text = f"📺 {title}"
    if subscriber_count > 0:
        display_text += f" | 👥 {sub_text} | 🎬 {video_count} videos"
    
    return display_text


def format_channel_info(channel: Dict) -> str:
    """
    채널 정보를 보기 좋게 포맷팅합니다.
    
    Args:
        channel: 채널 정보 딕셔너리
        
    Returns:
        str: 포맷팅된 채널 정보
    """
    title = channel.get('title', 'Unknown Channel')
    subscriber_count = channel.get('subscriber_count', 0)
    video_count = channel.get('video_count', 0)
    
    # 구독자 수 포맷팅
    sub_text = format_subscriber_count(subscriber_count)
    
    formatted = f"📢 {title}"
    if subscriber_count > 0:
        formatted += f" (구독자 {sub_text}명, 영상 {video_count:,}개)"
    
    # 설명 추가 (있는 경우)
    description = channel.get('description', '')
    if description:
        desc_preview = truncate_text(description, 80)
        formatted += f"\n   {desc_preview}"
    
    return formatted


def format_video_info(video: Dict) -> str:
    """
    영상 정보를 보기 좋게 포맷팅합니다.
    
    Args:
        video: 영상 정보 딕셔너리
        
    Returns:
        str: 포맷팅된 영상 정보
    """
    title = video.get('title', 'Unknown Video')
    published_at = video.get('published_at', '')
    
    formatted = f"🎬 {title}"
    
    if published_at:
        # 간단한 날짜 포맷팅
        try:
            # ISO 형식의 날짜를 간단하게 표시
            date_part = published_at.split('T')[0]  # YYYY-MM-DD 부분만
            formatted += f" (업로드: {date_part})"
        except:
            pass
    
    return formatted


def format_transcript_segment(segment: Dict) -> str:
    """
    자막 세그먼트를 포맷팅합니다.
    
    Args:
        segment: 자막 세그먼트 딕셔너리
        
    Returns:
        str: 포맷팅된 자막 세그먼트
    """
    text = segment.get('text', '')
    start_time = segment.get('start', 0)
    
    timestamp = format_duration(start_time)
    clean_segment_text = clean_text(text)
    
    return f"[{timestamp}] {clean_segment_text}"


def highlight_search_terms(text: str, search_terms: List[str]) -> str:
    """
    텍스트에서 검색어를 강조표시합니다.
    
    Args:
        text: 원본 텍스트
        search_terms: 강조할 검색어 목록
        
    Returns:
        str: 강조표시된 텍스트
    """
    if not text or not search_terms:
        return text
    
    highlighted = text
    for term in search_terms:
        if term and len(term.strip()) > 0:
            # 대소문자 구분 없이 검색어 강조
            pattern = re.compile(re.escape(term.strip()), re.IGNORECASE)
            highlighted = pattern.sub(f"**{term}**", highlighted)
    
    return highlighted


def format_channel_card(channel: Dict, index: int) -> str:
    """Format channel info as a card for selection with improved readability"""
    title = channel.get('title', 'Unknown Channel')
    subscriber_count = channel.get('subscriber_count', 0)
    thumbnail_url = channel.get('thumbnail', '')
    
    # Format subscriber count
    sub_text = format_subscriber_count(subscriber_count)
    
    # Create a clean, readable card with image, title, and subscriber count
    if thumbnail_url:
        card = f"""
<div style="display: flex; align-items: center; padding: 16px; border: 1px solid #ddd; border-radius: 8px; margin-bottom: 12px; background: #f9f9f9;">
    <img src="{thumbnail_url}" alt="{title}" style="width: 64px; height: 64px; border-radius: 50%; margin-right: 16px; object-fit: cover;">
    <div>
        <h3 style="margin: 0 0 8px 0; font-size: 18px; font-weight: 600; color: #1a1a1a;">{index + 1}. {title}</h3>
        <p style="margin: 0; font-size: 14px; color: #666; font-weight: 500;">👥 구독자 {sub_text}</p>
    </div>
</div>
"""
    else:
        card = f"""
<div style="display: flex; align-items: center; padding: 16px; border: 1px solid #ddd; border-radius: 8px; margin-bottom: 12px; background: #f9f9f9;">
    <div style="width: 64px; height: 64px; border-radius: 50%; margin-right: 16px; background: #e0e0e0; display: flex; align-items: center; justify-content: center; font-size: 24px; color: #999;">📺</div>
    <div>
        <h3 style="margin: 0 0 8px 0; font-size: 18px; font-weight: 600; color: #1a1a1a;">{index + 1}. {title}</h3>
        <p style="margin: 0; font-size: 14px; color: #666; font-weight: 500;">👥 구독자 {sub_text}</p>
    </div>
</div>
"""
    return card


def create_channel_selection_markdown(channels: List[Dict]) -> str:
    """Create markdown for channel selection"""
    if not channels:
        return "검색 결과가 없습니다."
    
    markdown = "## 📺 채널 검색 결과\n\n"
    
    for i, channel in enumerate(channels):
        markdown += format_channel_card(channel, i)
    
    markdown += "\n<p style='margin-top: 20px; padding: 12px; background: #e7f3ff; border-radius: 6px; font-weight: 500;'>💡 아래 드롭다운에서 원하는 채널을 선택하세요.</p>"
    
    return markdown