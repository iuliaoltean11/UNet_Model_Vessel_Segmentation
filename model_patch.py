import torch
import torch.nn as nn

class AttentionGate(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.gating = nn.Conv2d(in_c, out_c, kernel_size=1, bias=False)
        self.skip = nn.Conv2d(in_c, out_c, kernel_size=1, bias=False)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(out_c)
        self.sigmoid = nn.Sigmoid()

    def forward(self, gating, skip):
        g = self.gating(gating)
        s = self.skip(skip)
        x = self.relu(g + s)
        x = self.bn(x)
        x = self.sigmoid(x)
        return x * skip

class VAFEBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        # Anisotropic convolutions to capture vessel-like structures
        self.conv_v = nn.Conv2d(in_c, out_c, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.conv_h = nn.Conv2d(in_c, out_c, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.bn_v = nn.BatchNorm2d(out_c)
        self.bn_h = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU()

        # Lightweight attention to emphasize vessel features
        self.attention = nn.Sequential(
            nn.Conv2d(out_c * 2, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Apply anisotropic convolutions
        v = self.conv_v(x)
        v = self.bn_v(v)
        v = self.relu(v)

        h = self.conv_h(x)
        h = self.bn_h(h)
        h = self.relu(h)

        # Combine and apply attention
        combined = torch.cat([v, h], dim=1)
        attention = self.attention(combined)
        v = v * attention
        h = h * attention

        # Sum the enhanced features
        out = v + h
        return out

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU()
        )
        self.dropout = nn.Dropout2d(dropout)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c)
        ) if in_c != out_c else nn.Identity()

    def forward(self, inputs):
        x = self.conv1(inputs)
        x = self.dropout(x)
        shortcut = self.shortcut(inputs)
        return x + shortcut

class DilatedConvBlock(nn.Module):
    def __init__(self, in_c, out_c, dropout=0.3):
        super().__init__()
        self.conv_d1 = nn.Sequential(
            nn.Conv2d(in_c, out_c // 4, kernel_size=3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(out_c // 4),
            nn.ReLU()
        )
        self.conv_d2 = nn.Sequential(
            nn.Conv2d(in_c, out_c // 4, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(out_c // 4),
            nn.ReLU()
        )
        self.conv_d4 = nn.Sequential(
            nn.Conv2d(in_c, out_c // 4, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(out_c // 4),
            nn.ReLU()
        )
        self.conv_d8 = nn.Sequential(
            nn.Conv2d(in_c, out_c // 4, kernel_size=3, padding=8, dilation=8, bias=False),
            nn.BatchNorm2d(out_c // 4),
            nn.ReLU()
        )
        self.conv_combine = nn.Sequential(
            nn.Conv2d(out_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU()
        )
        self.dropout = nn.Dropout2d(dropout)
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c)
        ) if in_c != out_c else nn.Identity()

    def forward(self, inputs):
        d1 = self.conv_d1(inputs)
        d2 = self.conv_d2(inputs)
        d4 = self.conv_d4(inputs)
        d8 = self.conv_d8(inputs)
        x = torch.cat([d1, d2, d4, d8], dim=1)
        x = self.conv_combine(x)
        x = self.dropout(x)
        shortcut = self.shortcut(inputs)
        return x + shortcut

class EncoderBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = ConvBlock(in_c, out_c)
        self.vafe = VAFEBlock(out_c, out_c)
        self.pool = nn.MaxPool2d((2, 2))

    def forward(self, inputs):
        x = self.conv(inputs)
        x = self.vafe(x)
        p = self.pool(x)
        return x, p

class DecoderBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)
        self.attention = AttentionGate(out_c, out_c)
        self.conv = ConvBlock(out_c * 2, out_c)

    def forward(self, inputs, skip):
        x = self.up(inputs)
        skip = self.attention(x, skip)
        x = torch.cat([x, skip], axis=1)
        x = self.conv(x)
        return x

class AttentionUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = EncoderBlock(3, 64)
        self.e2 = EncoderBlock(64, 128)
        self.e3 = EncoderBlock(128, 256)
        self.e4 = EncoderBlock(256, 512)
        self.b = DilatedConvBlock(512, 1024)
        self.d1 = DecoderBlock(1024, 512)
        self.d2 = DecoderBlock(512, 256)
        self.d3 = DecoderBlock(256, 128)
        self.d4 = DecoderBlock(128, 64)
        self.outputs = nn.Conv2d(64, 1, kernel_size=1, padding=0)

    def forward(self, inputs):
        s1, p1 = self.e1(inputs)
        s2, p2 = self.e2(p1)
        s3, p3 = self.e3(p2)
        s4, p4 = self.e4(p3)
        b = self.b(p4)
        d1 = self.d1(b, s4)
        d2 = self.d2(d1, s3)
        d3 = self.d3(d2, s2)
        d4 = self.d4(d3, s1)
        outputs = self.outputs(d4)
        return outputs