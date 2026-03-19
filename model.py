import torch
import torch.nn as nn
import torch.nn.functional as F

class Basic_C2D_Block(nn.Module):
    def __init__(self, in_dim, out_dim, k_size, stride, is_BN):
        super(Basic_C2D_Block, self).__init__()
        self.conv_1 = nn.Conv2d(
            in_dim, out_dim, kernel_size=k_size, stride=stride, padding=k_size // 2
        )
        self.bn_1 = nn.BatchNorm2d(out_dim) if is_BN else nn.Identity()
        self.lrelu = nn.LeakyReLU(inplace=False)

    def forward(self, x):
        y = self.conv_1(x)
        y = self.bn_1(y)
        return self.lrelu(y)

class Res_C2D_Block(nn.Module):
    def __init__(self, in_dim, out_dim, num_blocks, stride=1):
        super(Res_C2D_Block, self).__init__()
        layers = []
        for i in range(num_blocks):
            layers.append(
                Basic_C2D_Block(
                    in_dim=in_dim if i == 0 else out_dim,
                    out_dim=out_dim,
                    k_size=3,
                    stride=stride if i == 0 else 1, 
                    is_BN=False,
                )
            )
        self.blocks = nn.Sequential(*layers)
        self.adjust_residual = None
        if in_dim != out_dim or stride != 1:
            self.adjust_residual = nn.Sequential(
                nn.Conv2d(in_dim, out_dim, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_dim),
            )

    def forward(self, x):
        residual = x
        if self.adjust_residual:
            residual = self.adjust_residual(x)
        y = self.blocks(x)
        y += residual
        return nn.LeakyReLU(inplace=False)(y)

class CustomCNN(nn.Module):
    def __init__(self, input_shape, num_actions):
        super(CustomCNN, self).__init__()

        channels, _, _ = input_shape

        # 特徵提取層
        self.basic = Basic_C2D_Block(channels, 24, k_size=4, stride=4, is_BN=False)
        self.res1  = Res_C2D_Block(24, 48, num_blocks=2, stride=2)
        self.res2  = Res_C2D_Block(48, 96, num_blocks=2, stride=2)
        
        self.flatten = nn.Flatten()

        # 根據 84x84 輸入計算特徵大小: 96 * 6 * 6 = 3456
        feature_size = 96 * 6 * 6 

        # Dueling Network Layers
        # 1. Advantage Stream
        self.fc_adv = nn.Linear(feature_size, 512)
        self.adv_out = nn.Linear(512, num_actions)

        # 2. Value Stream
        self.fc_val = nn.Linear(feature_size, 512)
        self.val_out = nn.Linear(512, 1)

        # 初始化權重
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            # ★ 修正：先檢查 bias 是否存在
            if m.bias is not None:
                m.bias.data.fill_(0.01)
        elif isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight)
            # bias 是否存在 
            if m.bias is not None:
                m.bias.data.fill_(0.01)

    def forward(self, x):
        x = self.basic(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.flatten(x)

        # Dueling Logic
        adv = F.relu(self.fc_adv(x))
        adv = self.adv_out(adv)

        val = F.relu(self.fc_val(x))
        val = self.val_out(val)

        # Q = V + (A - mean(A))
        q_value = val + (adv - adv.mean(dim=1, keepdim=True))
        
        return q_value