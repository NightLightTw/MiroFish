"""
文本处理服务
"""

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional
from ..utils.file_parser import FileParser, split_text_into_chunks

# A line of its own that starts a story section, for example
# <!-- episode: ITNS1E1 reference_time: 2025-10-04 -->
# reference_time is optional and takes an ISO 8601 date or datetime.
STORY_MARKER = re.compile(
    r"^[ \t]*<!--[ \t]*episode:[ \t]*(?P<episode_id>\S+?)"
    r"(?:[ \t]+reference_time:[ \t]*(?P<reference_time>\S+?))?[ \t]*-->[ \t]*$",
    re.MULTILINE,
)


@dataclass(frozen=True)
class SeedSection:
    """Chunks of one story section, in document order."""

    episode_id: Optional[str]
    # RFC 3339 UTC story time sent to Zep as the episode created_at.
    reference_time: Optional[str]
    chunks: List[str]


def _normalize_reference_time(value: str, episode_id: str) -> str:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(
            f"Story marker for episode {episode_id} has an invalid "
            f"reference_time {value!r}; use an ISO 8601 date or datetime"
        ) from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class TextProcessor:
    """文本处理器"""
    
    @staticmethod
    def extract_from_files(file_paths: List[str]) -> str:
        """从多个文件提取文本"""
        return FileParser.extract_from_multiple(file_paths)
    
    @staticmethod
    def split_text(
        text: str,
        chunk_size: int = 500,
        overlap: int = 50
    ) -> List[str]:
        """
        分割文本
        
        Args:
            text: 原始文本
            chunk_size: 块大小
            overlap: 重叠大小
            
        Returns:
            文本块列表
        """
        return split_text_into_chunks(text, chunk_size, overlap)
    
    @staticmethod
    def split_sections(
        text: str,
        chunk_size: int = 500,
        overlap: int = 50
    ) -> List[SeedSection]:
        """Split on story markers, then chunk each section on its own.

        Text without markers comes back as one section with no story time,
        holding the same chunks as split_text.
        """
        markers = list(STORY_MARKER.finditer(text))
        if not markers:
            return [SeedSection(None, None, split_text_into_chunks(text, chunk_size, overlap))]

        bounds = [(None, None, 0, markers[0].start())]
        for index, marker in enumerate(markers):
            end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
            episode_id = marker.group("episode_id")
            reference_time = marker.group("reference_time")
            if reference_time:
                reference_time = _normalize_reference_time(reference_time, episode_id)
            bounds.append((episode_id, reference_time, marker.end(), end))

        sections = []
        for episode_id, reference_time, start, end in bounds:
            body = text[start:end].strip()
            if body:
                sections.append(SeedSection(
                    episode_id,
                    reference_time,
                    split_text_into_chunks(body, chunk_size, overlap),
                ))
        return sections

    @staticmethod
    def preprocess_text(text: str) -> str:
        """
        预处理文本
        - 移除多余空白
        - 标准化换行
        
        Args:
            text: 原始文本
            
        Returns:
            处理后的文本
        """
        import re
        
        # 标准化换行
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # 移除连续空行（保留最多两个换行）
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # 移除行首行尾空白
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)
        
        return text.strip()
    
    @staticmethod
    def get_text_stats(text: str) -> dict:
        """获取文本统计信息"""
        return {
            "total_chars": len(text),
            "total_lines": text.count('\n') + 1,
            "total_words": len(text.split()),
        }

