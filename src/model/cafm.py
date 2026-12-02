"""
Condition-Aware Feature Modulation (CAFM) using FiLM.

FiLM: Feature-wise Linear Modulation (Perez et al., 2018)
  output = γ(z) ⊙ features + β(z)

Where z is the condition severity vector [fog, rain, low_light, glare]
produced by the ConditionEstimator.  γ and β are learned from small MLPs
so the backbone features are shifted/scaled to undo the effect of the
degradation — without touching pixels at all.

One CAFM module is inserted after each of the 4 backbone stages:
  Stage 1 (small receptive field)  → fine-grained texture restoration
  Stage 2                           → mid-level feature correction
  Stage 3                           → semantic-level adjustment
  Stage 4 (SPPF / global context)  → holistic condition adaptation
"""

import torch
import torch.nn as nn


class CAFM(nn.Module):
    """
    Feature-wise Linear Modulation conditioned on the weather severity vector.

    Args:
        feature_channels: C — number of channels in the feature map to modulate
        condition_dim:    D — length of condition vector z (default 4)
        hidden_dim:       hidden layer size of the γ / β MLPs
    """

    def __init__(
        self,
        feature_channels: int,
        condition_dim: int = 4,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.feature_channels = feature_channels

        # γ(z): scale (initialised to 1 → identity at startup)
        self.gamma_net = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_channels),
        )

        # β(z): bias/shift (initialised to 0 → identity at startup)
        self.beta_net = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feature_channels),
        )

        # Identity initialisation so the network starts as a no-op
        nn.init.zeros_(self.gamma_net[-1].weight)
        nn.init.ones_(self.gamma_net[-1].bias)   # γ starts at 1
        nn.init.zeros_(self.beta_net[-1].weight)
        nn.init.zeros_(self.beta_net[-1].bias)   # β starts at 0

    def forward(
        self,
        features: torch.Tensor,
        condition_vector: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            features:         [B, C, H, W]
            condition_vector: [B, D]  — severity estimates from ConditionEstimator
        Returns:
            modulated features [B, C, H, W]
        """
        B, C, H, W = features.shape

        gamma = self.gamma_net(condition_vector).view(B, C, 1, 1)  # [B, C, 1, 1]
        beta  = self.beta_net(condition_vector).view(B, C, 1, 1)   # [B, C, 1, 1]

        return gamma * features + beta


class MultiStageCAFM(nn.Module):
    """
    Convenience wrapper holding one CAFM per backbone stage.

    Args:
        channel_list:  list of feature_channels for each stage,
                       e.g. [64, 128, 256, 256] for YOLOv8n
        condition_dim: length of condition vector
        hidden_dim:    shared hidden dim across all CAFM sub-modules
    """

    def __init__(
        self,
        channel_list: list,
        condition_dim: int = 4,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.cafm_layers = nn.ModuleList(
            [CAFM(ch, condition_dim, hidden_dim) for ch in channel_list]
        )

    def forward(
        self,
        feature_list: list,
        condition_vector: torch.Tensor,
    ) -> list:
        """
        Args:
            feature_list:     list of feature tensors, one per stage
            condition_vector: [B, D]
        Returns:
            list of modulated feature tensors
        """
        return [
            cafm(feat, condition_vector)
            for cafm, feat in zip(self.cafm_layers, feature_list)
        ]
