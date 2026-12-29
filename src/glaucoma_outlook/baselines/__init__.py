"""M4: reference predictors every model must beat (progression forecasts, PoPLR, onset risk)."""

from glaucoma_outlook.baselines.trend import PoPLR, ols, poplr

__all__ = ["PoPLR", "ols", "poplr"]
