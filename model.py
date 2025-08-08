import torch
import torch.nn as nn

# MODEL
class CNNActorCritic(nn.Module):
    def __init__(self, in_channels, n_actions):
        super().__init__()
        # Input expected: (N, C, H, W)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten()
        )
        # compute conv output size for 84x84
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 84, 84)
            conv_out = self.conv(dummy).shape[1]
        self.fc = nn.Sequential(nn.Linear(conv_out, 512), nn.ReLU())
        self.policy = nn.Linear(512, n_actions)
        self.value  = nn.Linear(512, 1)

    def forward(self, x):
        # x: float tensor (N, C, H, W)
        h = self.conv(x)
        h = self.fc(h)
        return self.policy(h), self.value(h).squeeze(-1)
