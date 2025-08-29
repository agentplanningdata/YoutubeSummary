"""
캐시 매니저

이 모듈은 YouTube 영상의 자막, 청킹, 요약 등을 캐싱하여
동일한 영상에 대한 중복 처리를 방지합니다.
"""

import os
import json
import hashlib
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class VideoCache:
    """YouTube 영상 데이터 캐싱 클래스"""
    
    def __init__(self, cache_dir: str = "./cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        # 캐시 디렉토리 구조
        self.transcript_dir = self.cache_dir / "transcripts"
        self.chunks_dir = self.cache_dir / "chunks" 
        self.summaries_dir = self.cache_dir / "summaries"
        self.metadata_dir = self.cache_dir / "metadata"
        
        # 디렉토리 생성
        for dir_path in [self.transcript_dir, self.chunks_dir, self.summaries_dir, self.metadata_dir]:
            dir_path.mkdir(exist_ok=True)
        
        logger.info(f"캐시 매니저 초기화: {self.cache_dir}")
    
    def _get_video_cache_key(self, video_id: str, video_title: str = "") -> str:
        """영상에 대한 고유 캐시 키 생성"""
        # video_id + title의 해시값으로 고유키 생성
        content = f"{video_id}_{video_title}"
        return hashlib.md5(content.encode()).hexdigest()[:16]
    
    def _get_cache_metadata(self, cache_key: str) -> Optional[Dict]:
        """캐시 메타데이터 가져오기"""
        metadata_file = self.metadata_dir / f"{cache_key}.json"
        
        if metadata_file.exists():
            try:
                with open(metadata_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"메타데이터 로드 실패 {cache_key}: {e}")
        
        return None
    
    def _save_cache_metadata(self, cache_key: str, video_info: Dict):
        """캐시 메타데이터 저장"""
        metadata = {
            "video_id": video_info.get("video_id"),
            "title": video_info.get("title", ""),
            "cached_at": datetime.now().isoformat(),
            "cache_key": cache_key
        }
        
        metadata_file = self.metadata_dir / f"{cache_key}.json"
        try:
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"메타데이터 저장 실패 {cache_key}: {e}")
    
    def _is_cache_valid(self, cache_key: str, max_age_days: int = 7) -> bool:
        """캐시가 유효한지 확인 (기본 7일)"""
        metadata = self._get_cache_metadata(cache_key)
        
        if not metadata:
            return False
        
        try:
            cached_at = datetime.fromisoformat(metadata["cached_at"])
            expiry_date = cached_at + timedelta(days=max_age_days)
            return datetime.now() < expiry_date
        except Exception:
            return False
    
    # === 자막 캐싱 ===
    def get_cached_transcript(self, video_info: Dict) -> Optional[List[Dict]]:
        """캐시된 자막 가져오기"""
        cache_key = self._get_video_cache_key(video_info["video_id"], video_info.get("title", ""))
        
        if not self._is_cache_valid(cache_key):
            return None
        
        transcript_file = self.transcript_dir / f"{cache_key}.json"
        
        if transcript_file.exists():
            try:
                with open(transcript_file, 'r', encoding='utf-8') as f:
                    transcript = json.load(f)
                    logger.info(f"✅ 캐시된 자막 로드: {video_info['video_id']}")
                    return transcript
            except Exception as e:
                logger.warning(f"자막 캐시 로드 실패 {cache_key}: {e}")
        
        return None
    
    def save_transcript_cache(self, video_info: Dict, transcript: List[Dict]):
        """자막을 캐시에 저장"""
        cache_key = self._get_video_cache_key(video_info["video_id"], video_info.get("title", ""))
        transcript_file = self.transcript_dir / f"{cache_key}.json"
        
        try:
            with open(transcript_file, 'w', encoding='utf-8') as f:
                json.dump(transcript, f, ensure_ascii=False, indent=2)
            
            # 메타데이터도 저장
            self._save_cache_metadata(cache_key, video_info)
            logger.info(f"💾 자막 캐시 저장: {video_info['video_id']}")
        except Exception as e:
            logger.error(f"자막 캐시 저장 실패 {cache_key}: {e}")
    
    # === 청킹 캐싱 ===
    def get_cached_chunks(self, video_info: Dict) -> Optional[List[Dict]]:
        """캐시된 청크 가져오기"""
        cache_key = self._get_video_cache_key(video_info["video_id"], video_info.get("title", ""))
        
        if not self._is_cache_valid(cache_key):
            return None
        
        chunks_file = self.chunks_dir / f"{cache_key}.json"
        
        if chunks_file.exists():
            try:
                with open(chunks_file, 'r', encoding='utf-8') as f:
                    chunks = json.load(f)
                    logger.info(f"✅ 캐시된 청크 로드: {video_info['video_id']}")
                    return chunks
            except Exception as e:
                logger.warning(f"청크 캐시 로드 실패 {cache_key}: {e}")
        
        return None
    
    def save_chunks_cache(self, video_info: Dict, chunks: List[Dict]):
        """청크를 캐시에 저장"""
        cache_key = self._get_video_cache_key(video_info["video_id"], video_info.get("title", ""))
        chunks_file = self.chunks_dir / f"{cache_key}.json"
        
        try:
            with open(chunks_file, 'w', encoding='utf-8') as f:
                json.dump(chunks, f, ensure_ascii=False, indent=2)
            
            # 메타데이터도 저장
            self._save_cache_metadata(cache_key, video_info)
            logger.info(f"💾 청크 캐시 저장: {video_info['video_id']}")
        except Exception as e:
            logger.error(f"청크 캐시 저장 실패 {cache_key}: {e}")
    
    # === 요약 캐싱 ===
    def get_cached_summaries(self, video_info: Dict) -> Optional[List[Dict]]:
        """캐시된 요약 가져오기"""
        cache_key = self._get_video_cache_key(video_info["video_id"], video_info.get("title", ""))
        
        if not self._is_cache_valid(cache_key):
            return None
        
        summaries_file = self.summaries_dir / f"{cache_key}.json"
        
        if summaries_file.exists():
            try:
                with open(summaries_file, 'r', encoding='utf-8') as f:
                    summaries = json.load(f)
                    logger.info(f"✅ 캐시된 요약 로드: {video_info['video_id']}")
                    return summaries
            except Exception as e:
                logger.warning(f"요약 캐시 로드 실패 {cache_key}: {e}")
        
        return None
    
    def save_summaries_cache(self, video_info: Dict, summaries: List[Dict]):
        """요약을 캐시에 저장"""
        cache_key = self._get_video_cache_key(video_info["video_id"], video_info.get("title", ""))
        summaries_file = self.summaries_dir / f"{cache_key}.json"
        
        try:
            with open(summaries_file, 'w', encoding='utf-8') as f:
                json.dump(summaries, f, ensure_ascii=False, indent=2)
            
            # 메타데이터도 저장
            self._save_cache_metadata(cache_key, video_info)
            logger.info(f"💾 요약 캐시 저장: {video_info['video_id']}")
        except Exception as e:
            logger.error(f"요약 캐시 저장 실패 {cache_key}: {e}")
    
    # === 벡터 스토어 캐싱 확인 ===
    def is_vector_store_cached(self, video_info: Dict) -> bool:
        """벡터 스토어가 이미 생성되어 있는지 확인"""
        cache_key = self._get_video_cache_key(video_info["video_id"], video_info.get("title", ""))
        
        # 청킹과 요약이 모두 캐시되어 있다면 벡터 스토어도 준비된 것으로 간주
        return (self.get_cached_chunks(video_info) is not None and 
                self.get_cached_summaries(video_info) is not None and
                self._is_cache_valid(cache_key))
    
    # === 캐시 관리 ===
    def clear_video_cache(self, video_info: Dict):
        """특정 영상의 캐시 삭제"""
        cache_key = self._get_video_cache_key(video_info["video_id"], video_info.get("title", ""))
        
        files_to_remove = [
            self.transcript_dir / f"{cache_key}.json",
            self.chunks_dir / f"{cache_key}.json", 
            self.summaries_dir / f"{cache_key}.json",
            self.metadata_dir / f"{cache_key}.json"
        ]
        
        removed_count = 0
        for file_path in files_to_remove:
            if file_path.exists():
                try:
                    file_path.unlink()
                    removed_count += 1
                except Exception as e:
                    logger.warning(f"캐시 파일 삭제 실패 {file_path}: {e}")
        
        logger.info(f"🗑️ 캐시 삭제 완료: {video_info['video_id']} ({removed_count}개 파일)")
    
    def clear_all_cache(self):
        """모든 캐시 삭제"""
        removed_count = 0
        
        for cache_subdir in [self.transcript_dir, self.chunks_dir, self.summaries_dir, self.metadata_dir]:
            for file_path in cache_subdir.glob("*.json"):
                try:
                    file_path.unlink()
                    removed_count += 1
                except Exception as e:
                    logger.warning(f"캐시 파일 삭제 실패 {file_path}: {e}")
        
        logger.info(f"🗑️ 전체 캐시 삭제 완료: {removed_count}개 파일")
    
    def get_cache_stats(self) -> Dict[str, int]:
        """캐시 통계 정보"""
        return {
            "transcripts": len(list(self.transcript_dir.glob("*.json"))),
            "chunks": len(list(self.chunks_dir.glob("*.json"))),
            "summaries": len(list(self.summaries_dir.glob("*.json"))),
            "metadata": len(list(self.metadata_dir.glob("*.json"))),
        }


# 전역 캐시 인스턴스
video_cache = VideoCache()