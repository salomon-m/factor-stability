"""Shared synthetic fixtures for the offline test suite."""

from __future__ import annotations

import numpy as np
import pytest

from factor_stability.validation import simulate_factor_panel


@pytest.fixture
def synthetic_panel():
    """A five-factor, three-portfolio synthetic panel with known parameters."""
    betas = np.array(
        [
            [1.0, 0.3, 0.2, 0.1, 0.0],
            [0.9, -0.2, 0.4, 0.2, -0.1],
            [1.2, 0.0, -0.3, 0.0, 0.2],
        ]
    )
    factors, portfolios, truth = simulate_factor_panel(
        n_months=180,
        betas=betas,
        alphas=[0.002, -0.001, 0.0],
        factor_means=[0.005, 0.001, 0.002, 0.001, 0.001],
        factor_cov=np.diag([0.0025, 0.0009, 0.0009, 0.0004, 0.0004]),
        residual_sd=[0.02, 0.025, 0.03],
        seed=123,
    )
    return factors, portfolios, truth
