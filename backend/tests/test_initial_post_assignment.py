from app.services.simulation_config_generator import (
    AgentActivityConfig,
    EventConfig,
    SimulationConfigGenerator,
)


def agent(agent_id, name, etype="StoryGamePlayer"):
    return AgentActivityConfig(agent_id=agent_id, entity_uuid=str(agent_id), entity_name=name, entity_type=etype)


def assign(posts, agents):
    generator = SimulationConfigGenerator.__new__(SimulationConfigGenerator)
    config = EventConfig(initial_posts=posts, scheduled_events=[], hot_topics=[], narrative_direction="")
    return generator._assign_initial_post_agents(config, agents).initial_posts


def test_named_poster_gets_their_own_post_even_out_of_type_order():
    agents = [agent(0, "陳柏宇"), agent(1, "林語晴")]
    posts = [{"content": "竹科工程師的觀點", "poster_type": "StoryGamePlayer", "poster_name": "林語晴"}]

    assert assign(posts, agents)[0]["poster_agent_id"] == 1


def test_unknown_name_falls_back_to_type_rotation():
    agents = [agent(0, "陳柏宇"), agent(1, "林語晴")]
    posts = [
        {"content": "a", "poster_type": "StoryGamePlayer", "poster_name": "不存在"},
        {"content": "b", "poster_type": "StoryGamePlayer"},
    ]

    assert [p["poster_agent_id"] for p in assign(posts, agents)] == [0, 1]


def test_scheduled_event_goes_to_its_named_poster_and_keeps_its_round():
    generator = SimulationConfigGenerator.__new__(SimulationConfigGenerator)
    agents = [agent(0, "陳柏宇"), agent(1, "林語晴")]
    config = EventConfig(
        initial_posts=[{"content": "開場", "poster_type": "StoryGamePlayer", "poster_name": "陳柏宇"}],
        scheduled_events=[{"round": 5, "content": "轉折", "poster_type": "StoryGamePlayer", "poster_name": "林語晴"}],
        hot_topics=[],
        narrative_direction="",
    )

    event = generator._assign_initial_post_agents(config, agents).scheduled_events[0]

    assert (event["poster_agent_id"], event["round"]) == (1, 5)


def test_non_object_scheduled_events_are_dropped_at_parse():
    generator = SimulationConfigGenerator.__new__(SimulationConfigGenerator)
    parsed = generator._parse_event_config({"scheduled_events": ["bad", {"round": 1, "content": "ok"}]})

    assert parsed.scheduled_events == [{"round": 1, "content": "ok"}]
