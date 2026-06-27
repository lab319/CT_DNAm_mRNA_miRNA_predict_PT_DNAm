import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.shrinkage = Shrinkage(out_channels, gap_size=1)
        # residual function
        self.residual_function = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels * BasicBlock.expansion, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels * BasicBlock.expansion),
            self.shrinkage
        )
        # shortcut
        self.shortcut = nn.Sequential()

        # the shortcut output dimension is not the same with residual function
        # use 1*1 convolution to match the dimension
        if stride != 1 or in_channels != BasicBlock.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels * BasicBlock.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels * BasicBlock.expansion)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.residual_function(x) + self.shortcut(x))


class Shrinkage(nn.Module):
    def __init__(self, channel, gap_size):
        super(Shrinkage, self).__init__()
        self.gap = nn.AdaptiveAvgPool1d(gap_size)

        self.fc = nn.Sequential(
            nn.Linear(channel, channel),
            nn.BatchNorm1d(channel),
            nn.ReLU(inplace=True),
            nn.Linear(channel, channel),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x_raw = x
        x = torch.abs(x)
        x_abs = x
        x = self.gap(x)
        x = torch.flatten(x, 1)
        average = x
        x = self.fc(x)
        x = torch.mul(average, x)
        x = x.unsqueeze(2)

        # Hyper - Trim Thresholding
        threshold = x

        HyperTrim_threshold = torch.where(x_abs < threshold, torch.zeros_like(x_abs), torch.tanh(x_abs))
        HyperTrim_threshold = torch.mul(torch.sign(x_raw), HyperTrim_threshold)

        return HyperTrim_threshold


class RSNet(nn.Module):


    def __init__(self, block, num_block, num_classes=100):
        super().__init__()

        self.in_channels = 4

        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(4),
            nn.ReLU(inplace=True))
        # we use a different inputsize than the original paper
        # so conv2_x's stride is 1
        self.conv2_x = self._make_layer(block, 4, num_block[0], 1)
        self.conv3_x = self._make_layer(block, 8, num_block[1], 2)
        self.conv4_x = self._make_layer(block, 16, num_block[2], 2)
        self.conv5_x = self._make_layer(block, 32, num_block[3], 2)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(32 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        """make rsnet layers(by layer i didnt mean this 'layer' was the
        same as a neuron netowork layer, ex. conv layer), one layer may
        contain more than one residual shrinkage block

        Args:
            block: block type, basic block or bottle neck block
            out_channels: output depth channel number of this layer
            num_blocks: how many blocks per layer
            stride: the stride of the first block of this layer

        Return:
            return a rsnet layer
        """

        # we have num_block blocks per layer, the first block
        # could be 1 or 2, other blocks would always be 1
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        output1 = self.conv2_x(x)
        output2 = self.conv3_x(output1)
        output3 = self.conv4_x(output2)
        output4 = self.conv5_x(output3)
        output5 = self.avg_pool(output4)
        output5 = output5.view(output5.size(0), -1)
        output5 = self.fc(output5)

        return output1, output2, output3, output4, output5

class centralnet_rsnet(nn.Module):
    def __init__(self):
        super().__init__()

        self.rsnet1 = RSNet(BasicBlock, [2, 2, 2, 2])
        self.rsnet2 = RSNet(BasicBlock, [2, 2, 2, 2])
        self.rsnet3 = RSNet(BasicBlock, [2, 2, 2, 2])
        self.rsnet_mid = RSNet(BasicBlock, [2, 2, 2, 2])


        self.ww = nn.Parameter(torch.randn(12), requires_grad=True)

    def forward(self, x1, x2, x3):
        output1, output2, output3, output4, output_1 = self.rsnet1(x1)
        output11, output22, output33, output44, output_2 = self.rsnet2(x2)
        output111, output222, output333, output444, output_3 = self.rsnet3(x3)

        output_mid = self.ww[0] * output1 + self.ww[1] * output11 + self.ww[2] * output111
        output_mid = self.rsnet_mid.conv3_x(output_mid) * self.ww[3] + self.ww[4] * output2 + self.ww[5] * output22
        output_mid = self.rsnet_mid.conv4_x(output_mid) * self.ww[6] + self.ww[7] * output3 + self.ww[8] * output33
        output_mid = self.rsnet_mid.conv5_x(output_mid) * self.ww[9] + self.ww[10] * output4 + self.ww[11] * output44

        output_mid = self.rsnet_mid.avg_pool(output_mid)
        output_mid = output_mid.view(output_mid.size(0), -1)
        output_mid = self.rsnet_mid.fc(output_mid)

        output_all = output_mid
        return output_all


def Centralnet_rsnet():
    """ return a RSNetrsnetrsnet 18 object
    """
    return centralnet_rsnet()


def rsnet34():
    """ return a RSNet 34 object
    """
    return RSNet(BasicBlock, [3, 4, 6, 3])
