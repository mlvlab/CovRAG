import torch.nn as nn
import torch.nn.functional as F

class SimpleCameraPoseEncoder(nn.Module):
    def __init__(self, c_in, c_out, hidden_dim=128, downsample_method='avgpool'):
        super(SimpleCameraPoseEncoder, self).__init__()
        self.conv1 = nn.Conv2d(c_in, hidden_dim, kernel_size=1)
        self.relu1 = nn.ReLU()
        
        self.conv2 = nn.Conv2d(hidden_dim, c_out, kernel_size=2, stride=2)
        self.relu2 = nn.ReLU()
        
        self.downsample_method = downsample_method
        
    def forward(self, x, return_intermediate=False):
        x = self.conv1(x)
        x = self.relu1(x)
        
        intermediate = self.conv2(x)
        intermediate = self.relu2(intermediate)
        
        if self.downsample_method == 'avgpool':
            output = F.avg_pool2d(intermediate, kernel_size=2, stride=2)
        elif self.downsample_method == 'maxpool':
            output = F.max_pool2d(intermediate, kernel_size=2, stride=2)
        elif self.downsample_method == 'interpolate':
            output = F.interpolate(intermediate, scale_factor=0.5, mode='bilinear', align_corners=False)
        else:
            raise ValueError(f"Unknown downsample method: {self.downsample_method}")
        
        if return_intermediate:
            return intermediate, output
        return output

