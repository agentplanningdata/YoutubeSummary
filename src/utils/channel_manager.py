from typing import List, Dict, Optional
from src.utils.youtube_api import youtube_api
import logging

logger = logging.getLogger(__name__)

class ChannelManager:
    def __init__(self):
        self.search_results: List[Dict] = []
        self.selected_channel: Optional[Dict] = None
    
    def search_channels(self, query: str, max_results: int = 10) -> List[Dict]:
        """Search channels and store results"""
        self.search_results = youtube_api.search_channels(query, max_results)
        return self.search_results
    
    def get_channel_display_info(self, channel: Dict) -> str:
        """Format channel info for display"""
        subscriber_count = channel.get('subscriber_count', 0)
        video_count = channel.get('video_count', 0)
        
        # Format subscriber count
        if subscriber_count >= 1000000:
            sub_text = f"{subscriber_count/1000000:.1f}M"
        elif subscriber_count >= 1000:
            sub_text = f"{subscriber_count/1000:.1f}K"
        else:
            sub_text = str(subscriber_count)
        
        # Create display string
        display_text = f"{channel['title']}"
        if subscriber_count > 0:
            display_text += f" ({sub_text} subscribers, {video_count} videos)"
        
        # Add description preview (first 100 chars)
        description = channel.get('description', '')
        if description:
            preview = description[:100] + "..." if len(description) > 100 else description
            display_text += f"\n{preview}"
        
        return display_text
    
    def get_channel_options(self) -> List[str]:
        """Get formatted channel options for dropdown"""
        if not self.search_results:
            return ["No channels found"]
        
        options = []
        for i, channel in enumerate(self.search_results):
            display_info = self.get_channel_display_info(channel)
            options.append(f"{i}: {display_info}")
        
        return options
    
    def select_channel_by_index(self, index: int) -> Optional[Dict]:
        """Select channel by index"""
        if 0 <= index < len(self.search_results):
            self.selected_channel = self.search_results[index]
            return self.selected_channel
        return None
    
    def get_selected_channel(self) -> Optional[Dict]:
        """Get currently selected channel"""
        return self.selected_channel
    
    def clear_selection(self):
        """Clear current selection"""
        self.selected_channel = None
        self.search_results = []

# Global instance
channel_manager = ChannelManager()