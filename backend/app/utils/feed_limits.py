"""
Keep the feed an agent reads each round from growing with the run.

OASIS attaches every comment of every post it shows (refresh, search and
trend share ``PlatformUtils._add_comments_to_posts``, on Twitter and Reddit
alike), so a feed grows with each round of discussion. It then renders the
feed with ``json.dumps`` defaults, which turn each CJK character into a
six-character ``\\uXXXX`` escape and roughly double the token count.

``limit_feeds`` patches both at class level, the way ``agent_memory`` wraps
camel, so the installed package stays untouched.
"""

from __future__ import annotations

import json
import os

from oasis.social_agent.agent_environment import SocialEnvironment
from oasis.social_platform.platform_utils import PlatformUtils

COMMENTS_PER_POST_ENV = "SIM_FEED_COMMENTS_PER_POST"
DEFAULT_COMMENTS_PER_POST = 5

_add_all_comments = PlatformUtils._add_comments_to_posts


def _add_recent_comments(self, posts_results):
    cap = max(0, int(os.environ.get(COMMENTS_PER_POST_ENV) or DEFAULT_COMMENTS_PER_POST))
    posts = _add_all_comments(self, posts_results)
    for post in posts:
        # Comments come back in insertion order, so the tail is the newest.
        omitted = len(post["comments"]) - cap
        if omitted > 0:
            post["comments"] = post["comments"][omitted:]
            post["earlier_comments_not_shown"] = omitted
    return posts


async def _get_posts_env(self) -> str:
    posts = await self.action.refresh()
    if not posts["success"]:
        return "After refreshing, there are no existing posts."
    return self.posts_env_template.substitute(
        posts=json.dumps(posts["posts"], indent=4, ensure_ascii=False)
    )


def limit_feeds() -> int:
    """Cap comments per post and render feeds unescaped. Returns the cap. Safe to call twice."""
    PlatformUtils._add_comments_to_posts = _add_recent_comments
    SocialEnvironment.get_posts_env = _get_posts_env
    return max(0, int(os.environ.get(COMMENTS_PER_POST_ENV) or DEFAULT_COMMENTS_PER_POST))
