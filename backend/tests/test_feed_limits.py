"""The feed an agent reads stays bounded, through the real OASIS platform and prompt path."""

import asyncio

import pytest
from oasis.social_agent.agent_environment import SocialEnvironment
from oasis.social_platform.platform import Platform
from oasis.social_platform.platform_utils import PlatformUtils

from app.utils.feed_limits import COMMENTS_PER_POST_ENV, DEFAULT_COMMENTS_PER_POST, limit_feeds

COMMENTS = 12


@pytest.fixture
def limited(monkeypatch):
    # Restore the OASIS originals afterwards so other tests see the stock classes.
    monkeypatch.setattr(PlatformUtils, "_add_comments_to_posts", PlatformUtils._add_comments_to_posts)
    monkeypatch.setattr(SocialEnvironment, "get_posts_env", SocialEnvironment.get_posts_env)
    monkeypatch.delenv(COMMENTS_PER_POST_ENV, raising=False)
    limit_feeds()


@pytest.fixture(params=["reddit", "twitter"])
def platform(request, tmp_path):
    platform = Platform(db_path=str(tmp_path / "sim.db"), recsys_type=request.param, refresh_rec_post_count=5)
    db = platform.db
    db.execute("INSERT INTO user (user_id, agent_id, user_name) VALUES (0, 0, 'reader')")
    db.execute("INSERT INTO post (post_id, user_id, content) VALUES (1, 0, '熱門貼文')")
    db.execute("INSERT INTO post (post_id, user_id, content) VALUES (2, 0, '冷門貼文')")
    db.executemany("INSERT INTO rec (user_id, post_id) VALUES (0, ?)", [(1,), (2,)])
    db.executemany(
        "INSERT INTO comment (post_id, user_id, content) VALUES (1, 0, ?)",
        [(f"留言 {n}",) for n in range(COMMENTS)],
    )
    db.execute("INSERT INTO comment (post_id, user_id, content) VALUES (2, 0, '唯一留言')")
    db.commit()
    yield platform
    db.close()


def feed(platform):
    result = asyncio.run(platform.refresh(0))
    assert result["success"], result
    return {post["post_id"]: post for post in result["posts"]}


def test_stock_oasis_attaches_every_comment(platform):
    assert len(feed(platform)[1]["comments"]) == COMMENTS


def test_feed_keeps_only_the_newest_comments_and_says_how_many_it_hid(limited, platform):
    posts = feed(platform)

    shown = [comment["content"] for comment in posts[1]["comments"]]
    assert shown == [f"留言 {n}" for n in range(COMMENTS - DEFAULT_COMMENTS_PER_POST, COMMENTS)]
    assert posts[1]["earlier_comments_not_shown"] == COMMENTS - DEFAULT_COMMENTS_PER_POST


def test_post_under_the_cap_is_untouched(limited, platform):
    quiet = feed(platform)[2]

    assert [comment["content"] for comment in quiet["comments"]] == ["唯一留言"]
    assert "earlier_comments_not_shown" not in quiet


@pytest.mark.parametrize("cap, shown", [("2", 2), ("0", 0), ("100", COMMENTS)])
def test_cap_follows_the_env_var(limited, platform, monkeypatch, cap, shown):
    monkeypatch.setenv(COMMENTS_PER_POST_ENV, cap)

    assert len(feed(platform)[1]["comments"]) == shown


def test_prompt_shows_cjk_as_written_instead_of_escapes(limited, platform):
    class Action:
        async def refresh(self):
            return await platform.refresh(0)

    prompt = asyncio.run(SocialEnvironment(Action()).get_posts_env())

    assert prompt.startswith("After refreshing, you see some posts")
    assert "熱門貼文" in prompt and "\\u" not in prompt
