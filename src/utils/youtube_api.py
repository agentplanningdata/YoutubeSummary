import os
import re
from typing import List, Dict, Optional, Tuple
from youtube_transcript_api import YouTubeTranscriptApi
from googleapiclient.discovery import build
from pytube import Channel
import logging
import re
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)

class YouTubeAPI:
    def __init__(self, api_key: Optional[str] = None):
        # .env 파일을 명시적으로 로드
        from dotenv import load_dotenv
        load_dotenv()
        
        self.api_key = api_key or os.getenv("YOUTUBE_API_KEY")
        self.youtube = None
        self.quota_used = 0  # 할당량 추적
        self.daily_limit = 10000  # YouTube API 일일 할당량
        
        logger.info(f"Initializing YouTube API...")
        logger.info(f"API key present: {bool(self.api_key)}")
        if self.api_key:
            logger.info(f"API key length: {len(self.api_key)}")
        
        if self.api_key:
            try:
                self.youtube = build('youtube', 'v3', developerKey=self.api_key)
                logger.info("✅ YouTube API initialized successfully")
            except Exception as e:
                logger.error(f"❌ Failed to initialize YouTube API: {e}")
                self.youtube = None
        else:
            logger.error("❌ YouTube API key not found in environment variables")
    
    def _check_quota(self, cost: int) -> bool:
        """할당량 확인"""
        if self.quota_used + cost > self.daily_limit:
            logger.warning(f"⚠️ Quota limit reached. Used: {self.quota_used}, Requested: {cost}, Limit: {self.daily_limit}")
            return False
        return True
    
    def _add_quota_cost(self, cost: int):
        """할당량 사용량 추가"""
        self.quota_used += cost
        logger.info(f"📊 Quota used: {self.quota_used}/{self.daily_limit} (Cost: {cost})")
    
    def search_channels(self, query: str, max_results: int = 5) -> List[Dict]:
        """Search for YouTube channels with subscriber count"""
        if not self.youtube:
            logger.warning("YouTube API not initialized, checking API key...")
            # API 키 재확인
            if not self.api_key:
                logger.error("YouTube API key not found. Please set YOUTUBE_API_KEY in .env file")
                return self._fallback_channel_search(query)
            else:
                logger.error(f"YouTube API key exists but initialization failed. Key starts with: {self.api_key[:10]}...")
                return self._fallback_channel_search(query)
        
        try:
            logger.info(f"Searching channels for query: {query}")
            
            # Search for channels
            search_request = self.youtube.search().list(
                part="snippet",
                q=query,
                type="channel",
                maxResults=max_results
            )
            search_response = search_request.execute()
            
            logger.info(f"Search response received: {len(search_response.get('items', []))} items")
            
            if not search_response.get('items'):
                logger.warning("No channels found in search response")
                return self._fallback_channel_search(query)
            
            # Get channel IDs to fetch statistics
            channel_ids = [item['id']['channelId'] for item in search_response['items']]
            logger.info(f"Fetching statistics for channel IDs: {channel_ids}")
            
            # Get channel statistics (subscriber count)
            stats_request = self.youtube.channels().list(
                part="statistics,snippet",
                id=','.join(channel_ids)
            )
            stats_response = stats_request.execute()
            
            # Create channel dict with subscriber counts
            channel_stats = {}
            for item in stats_response.get('items', []):
                channel_id = item['id']
                # 구독자 수가 숨겨진 경우 처리
                subscriber_count_str = item['statistics'].get('subscriberCount', '0')
                try:
                    subscriber_count = int(subscriber_count_str)
                except (ValueError, TypeError):
                    subscriber_count = 0
                    
                channel_stats[channel_id] = {
                    'subscriber_count': subscriber_count,
                    'video_count': int(item['statistics'].get('videoCount', 0)),
                    'view_count': int(item['statistics'].get('viewCount', 0))
                }
            
            # Combine search results with statistics
            channels = []
            for item in search_response['items']:
                channel_id = item['id']['channelId']
                stats = channel_stats.get(channel_id, {'subscriber_count': 0, 'video_count': 0, 'view_count': 0})
                
                # thumbnail URL 안전하게 가져오기
                thumbnail_url = ''
                if 'thumbnails' in item['snippet']:
                    if 'default' in item['snippet']['thumbnails']:
                        thumbnail_url = item['snippet']['thumbnails']['default']['url']
                    elif 'medium' in item['snippet']['thumbnails']:
                        thumbnail_url = item['snippet']['thumbnails']['medium']['url']
                
                channel_info = {
                    'channel_id': channel_id,
                    'title': item['snippet']['title'],
                    'description': item['snippet'].get('description', ''),
                    'thumbnail': thumbnail_url,
                    'subscriber_count': stats['subscriber_count'],
                    'video_count': stats['video_count'],
                    'view_count': stats['view_count'],
                    'published_at': item['snippet'].get('publishedAt', '')
                }
                channels.append(channel_info)
            
            # Sort by subscriber count (descending)
            channels.sort(key=lambda x: x['subscriber_count'], reverse=True)
            
            logger.info(f"Successfully found {len(channels)} channels via YouTube API")
            return channels
            
        except Exception as e:
            logger.error(f"YouTube API search failed: {e}")
            logger.info("Falling back to sample data")
            return self._fallback_channel_search(query)
        
    @staticmethod
    def get_channel_by_url_or_id(url_or_id: str) -> Optional[Dict]:
        """채널 URL 또는 ID로 직접 채널 정보 가져오기"""
        try:
            # URL에서 채널 ID 추출
            if url_or_id.startswith('http'):
                # https://www.youtube.com/channel/UCxxxxx 형태
                channel_id_match = re.search(r'/channel/([a-zA-Z0-9_-]+)', url_or_id)
                # https://www.youtube.com/@username 형태
                username_match = re.search(r'/@([a-zA-Z0-9_-]+)', url_or_id)
                # https://www.youtube.com/c/channelname 형태
                custom_match = re.search(r'/c/([a-zA-Z0-9_-]+)', url_or_id)
                
                if channel_id_match:
                    channel_id = channel_id_match.group(1)
                elif username_match:
                    # @username의 경우 실제 채널 ID를 찾아야 함
                    channel_id = username_match.group(1)
                elif custom_match:
                    channel_id = custom_match.group(1)
                else:
                    logger.warning(f"Could not extract channel ID from URL: {url_or_id}")
                    return None
            else:
                # 직접 채널 ID가 제공된 경우
                channel_id = url_or_id
            
            # 기본 채널 정보 반환
            return {
                'channel_id': channel_id,
                'title': f'Direct Channel: {channel_id}',
                'description': 'Channel accessed directly by URL/ID',
                'thumbnail': '',
                'subscriber_count': 0,
                'video_count': 0,
                'view_count': 0,
                'published_at': ''
            }
            
        except Exception as e:
            logger.error(f"Error processing channel URL/ID: {e}")
            return None
    
    def _fallback_channel_search(self, query: str) -> List[Dict]:
        """Fallback method without API key - use enhanced search"""
        
        # URL이나 채널 ID가 직접 입력된 경우
        if query.startswith('http') or (len(query) > 20 and query.startswith('UC')):
            channel = self.get_channel_by_url_or_id(query)
            return [channel] if channel else []
        else:
            return {"title": query, "description": "Channel accessed directly by URL/ID", "thumbnail": "", "subscriber_count": 0, "video_count": 0, "view_count": 0, "published_at": ""}
        
    
    def get_latest_video(self, channel_id: str) -> Optional[Dict]:
        """Get the latest video from a channel"""
        if not self.youtube:
            logger.warning("YouTube API not initialized, using fallback method")
            return self._get_latest_video_fallback(channel_id)
        
        try:
            logger.info(f"Getting latest video for channel: {channel_id}")
            
            # 방법 1: 채널의 최신 영상을 직접 검색
            search_request = self.youtube.search().list(
                part="snippet",
                channelId=channel_id,
                maxResults=1,
                order='date',
                type='video'
            )
            search_response = search_request.execute()
            
            if search_response.get('items'):
                item = search_response['items'][0]
                video_info = {
                    'video_id': item['id']['videoId'],
                    'title': item['snippet']['title'],
                    'description': item['snippet'].get('description', ''),
                    'published_at': item['snippet']['publishedAt'],
                    'thumbnail': item['snippet']['thumbnails']['default']['url'] if 'thumbnails' in item['snippet'] and 'default' in item['snippet']['thumbnails'] else ''
                }
                logger.info(f"Found latest video: {video_info['title']}")
                return video_info
            
            # 방법 2: uploads playlist 방식 (백업)
            channel_response = self.youtube.channels().list(
                part="contentDetails",
                id=channel_id
            ).execute()
            
            if not channel_response.get('items'):
                logger.warning(f"Channel not found: {channel_id}")
                return None
            
            uploads_playlist_id = channel_response['items'][0]['contentDetails']['relatedPlaylists']['uploads']
            
            # Get latest video from uploads playlist
            playlist_response = self.youtube.playlistItems().list(
                part="snippet",
                playlistId=uploads_playlist_id,
                maxResults=1
            ).execute()
            
            if not playlist_response.get('items'):
                logger.warning(f"No videos found in uploads playlist for channel: {channel_id}")
                return None
            
            item = playlist_response['items'][0]
            video_info = {
                'video_id': item['snippet']['resourceId']['videoId'],
                'title': item['snippet']['title'],
                'description': item['snippet'].get('description', ''),
                'published_at': item['snippet']['publishedAt'],
                'thumbnail': item['snippet']['thumbnails']['default']['url'] if 'thumbnails' in item['snippet'] and 'default' in item['snippet']['thumbnails'] else ''
            }
            logger.info(f"Found latest video via playlist: {video_info['title']}")
            return video_info
            
        except Exception as e:
            logger.error(f"YouTube API error getting latest video: {e}")
            logger.info("Falling back to alternative method")
            return self._get_latest_video_fallback(channel_id)
    
    def _get_latest_video_fallback(self, channel_identifier: str) -> Optional[Dict]:
        """Fallback method using pytube"""
        try:
            # Handle channel URL or ID
            if channel_identifier.startswith('http'):
                channel = Channel(channel_identifier)
            else:
                channel = Channel(f'https://www.youtube.com/channel/{channel_identifier}')
            
            # Get the first (latest) video
            videos = list(channel.video_urls)
            if not videos:
                return None
            
            latest_video_url = videos[0]
            video_id = self._extract_video_id(latest_video_url)
            
            return {
                'video_id': video_id,
                'title': 'Latest Video',
                'description': '',
                'published_at': '',
                'thumbnail': ''
            }
        except Exception as e:
            logger.error(f"Error in fallback method: {e}")
            return None
    
    def _extract_video_id(self, url: str) -> str:
        """Extract video ID from YouTube URL"""
        pattern = r'(?:youtube\.com/watch\?v=|youtu\.be/)([^&\n?#]+)'
        match = re.search(pattern, url)
        return match.group(1) if match else url
    
    def get_transcript(self, video_id: str, languages: List[str] = ['ko', 'en']) -> List[Dict]:
        """Get transcript for a video with timestamps (Korean first, then auto-generated)"""
        try:
            from youtube_transcript_api import TranscriptsDisabled, NoTranscriptFound
            
            logger.info(f"Getting transcript for video: {video_id}")
            
            # YouTube API 인스턴스 생성
            api = YouTubeTranscriptApi()
            
            # 언어별로 시도
            fetched_transcript = None
            used_language = None
            
            for lang in languages:
                try:
                    # fetch 메소드를 사용하여 스크립트 가져오기
                    fetched_transcript = api.fetch(video_id, languages=[lang])
                    used_language = lang
                    logger.info(f"✅ Found transcript in language: {used_language}")
                    break
                except (TranscriptsDisabled, NoTranscriptFound):
                    continue
                except Exception as e:
                    logger.debug(f"Error getting transcript for language {lang}: {e}")
                    continue
            
            if not fetched_transcript:
                logger.error("❌ No transcript available for this video")
                return []
            
            # FetchedTranscript 객체에서 실제 데이터 추출
            segments_data = fetched_transcript.to_raw_data()
            
            # 스크립트 데이터를 기존 형식으로 변환
            formatted_transcript = []
            
            for item in segments_data:
                text = item['text'].strip()
                if text:  # 빈 텍스트 제외
                    # 줄바꿈 문자 정리
                    text = text.replace('\n', ' ').replace('\r', ' ')
                    formatted_transcript.append({
                        'text': text,
                        'start': float(item['start']),
                        'duration': float(item['duration'])
                    })
            
            if formatted_transcript:
                logger.info(f"✅ Successfully extracted {len(formatted_transcript)} transcript segments using language: {used_language}")
                return formatted_transcript
            else:
                logger.error("❌ Transcript data was empty after processing")
                return []
            
        except TranscriptsDisabled:
            logger.error(f"❌ Transcripts are disabled for video {video_id}")
            return []
        except NoTranscriptFound:
            logger.error(f"❌ No transcript found for video {video_id}")
            return []
        except Exception as e:
            logger.error(f"❌ Error getting transcript for video {video_id}: {e}")
            return []
    
    def format_transcript_with_timestamps(self, transcript: List[Dict]) -> str:
        """Format transcript as a single string with timestamp markers"""
        formatted_text = ""
        for entry in transcript:
            start_time = int(entry['start'])
            minutes = start_time // 60
            seconds = start_time % 60
            timestamp = f"[{minutes:02d}:{seconds:02d}]"
            formatted_text += f"{timestamp} {entry['text']} "
        
        return formatted_text.strip()



# Global instance
youtube_api = YouTubeAPI()