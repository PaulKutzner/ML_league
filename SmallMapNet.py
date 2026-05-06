import torch
import torch.nn as nn
import torch.nn.functional as F

class SmallMapNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.enc1 = nn.Sequential(
            nn.Conv2d(3,16,kernel_size=3, padding=1),
            nn.ReLU()
                )
        self.pool1=nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(16,32,kernel_size=3, padding=1),
            nn.ReLU()
                )
        self.pool2=nn.MaxPool2d(2)

        self.enc3=nn.Sequential(
            nn.Conv2d(32,64,kernel_size=3, padding=1),
            nn.ReLU()           
                )
        self.pool3=nn.MaxPool2d(2)

    
        self.dec1 = nn.Sequential(
            nn.Conv2d(64,32,kernel_size=3, padding=1),
            nn.ReLU()
                )

        self.dec2 = nn.Sequential(    

            nn.Conv2d(32,16,kernel_size=3, padding=1),
            nn.ReLU()
        )
            
        self.final_conv = nn.Conv2d(16,2, kernel_size=1)
                       
        

    def forward(self, x):
        input_size = x.shape[2:]

        x1 = self.enc1(x)
        x2 = self.enc2(self.pool1(x1))
        x3 = self.enc3(self.pool2(x2))
        x4 = self.pool3(x3)

        # Decoder avec skip connections
        x = F.interpolate(x4, size=x3.shape[2:], mode='bilinear', align_corners=False)
        x = self.dec1(x + x3)

        x = F.interpolate(x, size=x2.shape[2:], mode='bilinear', align_corners=False)
        x = self.dec2(x + x2)

        x = self.final_conv(x)
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=False)

        return x

##TEST

model = SmallMapNet()

for H, W in [(64, 64), (128, 96), (45, 73)]:
    x = torch.randn(1, 3, H, W)
    y = model(x)
    print(f"Input: {x.shape} → Output: {y.shape}")