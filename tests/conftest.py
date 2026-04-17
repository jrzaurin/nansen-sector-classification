"""Shared pytest fixtures."""

import numpy as np
import pandas as pd
import pytest

SECTORS = ["DeFi Lending (Money Markets)", "Memecoins", "NFTs", "Stablecoin", "GameFi"]


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    """Small DataFrame that mimics the structure of ground_truth.pq."""
    rows = [
        (1, "A meme token inspired by Shiba Inu.", np.array(["Memecoins"])),
        (
            2,
            "A decentralised lending protocol.",
            np.array(["DeFi Lending (Money Markets)"]),
        ),
        (3, "An NFT marketplace.", np.array(["NFTs"])),
        (4, "A stablecoin pegged to the US dollar.", np.array(["Stablecoin"])),
        (5, "A play-to-earn gaming token.", np.array(["GameFi"])),
        (6, "A meme token with NFT staking.", np.array(["Memecoins", "NFTs"])),
        (
            7,
            "Yield-bearing lending vault.",
            np.array(["DeFi Lending (Money Markets)", "Stablecoin"]),
        ),
        (8, "A casual mobile game with NFT items.", np.array(["GameFi", "NFTs"])),
        (9, "Dog-themed memecoin.", np.array(["Memecoins"])),
        (10, "An algorithmic stablecoin.", np.array(["Stablecoin"])),
    ]
    return pd.DataFrame(rows, columns=["token_id", "token_description", "sectors"])


@pytest.fixture()
def sectors_yaml(tmp_path) -> str:
    """Write a minimal sectors.yaml and return its path as a string."""
    content = "\n".join(f"{sector}: Definition of {sector}." for sector in SECTORS)
    path = tmp_path / "sectors.yaml"
    path.write_text(content, encoding="utf-8")
    return str(path)
