"""Tests for the prompt builder functions."""

from pathlib import Path

from tests.conftest import SECTORS
from sector_classifier.prompts.classify import build_user_prompt, build_system_prompt


class TestBuildUserPrompt:
    def test_contains_description(self) -> None:
        prompt = build_user_prompt("A meme token on Ethereum.")
        assert "A meme token on Ethereum." in prompt

    def test_always_the_same_for_the_same_input(self) -> None:
        assert build_user_prompt("foo") == build_user_prompt("foo")


class TestBuildSystemPrompt:
    def test_contains_all_valid_sector_names(self, sectors_yaml: str) -> None:
        prompt = build_system_prompt(Path(sectors_yaml), SECTORS)
        for sector in SECTORS:
            assert sector in prompt

    def test_contains_sector_definitions(self, sectors_yaml: str) -> None:
        prompt = build_system_prompt(Path(sectors_yaml), SECTORS)
        # conftest writes "Definition of <sector>" as the body
        assert "Definition of Memecoins" in prompt

    def test_no_few_shot_section_when_examples_are_none(
        self, sectors_yaml: str
    ) -> None:
        prompt = build_system_prompt(
            Path(sectors_yaml), SECTORS, few_shot_examples=None
        )
        assert "LABELLED EXAMPLES" not in prompt

    def test_few_shot_section_appears_when_examples_provided(
        self, sectors_yaml: str
    ) -> None:
        examples = [
            {"description": "A dog-themed coin.", "sectors": ["Memecoins"]},
            {
                "description": "A lending vault.",
                "sectors": ["DeFi Lending (Money Markets)"],
            },
        ]
        prompt = build_system_prompt(
            Path(sectors_yaml), SECTORS, few_shot_examples=examples
        )
        assert "LABELLED EXAMPLES" in prompt
        assert "A dog-themed coin." in prompt
        assert "A lending vault." in prompt

    def test_few_shot_sectors_appear_in_examples_block(self, sectors_yaml: str) -> None:
        examples = [{"description": "desc", "sectors": ["GameFi", "NFTs"]}]
        prompt = build_system_prompt(
            Path(sectors_yaml), SECTORS, few_shot_examples=examples
        )
        assert "GameFi" in prompt
        assert "NFTs" in prompt

    def test_valid_sectors_list_is_embedded_in_prompt(self, sectors_yaml: str) -> None:
        prompt = build_system_prompt(Path(sectors_yaml), SECTORS)
        assert "VALID SECTORS" in prompt
