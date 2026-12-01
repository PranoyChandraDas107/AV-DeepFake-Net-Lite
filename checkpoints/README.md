# Trained weights

`best.pt` is the trained AV-DeepFake-Net Lite model (PyTorch state dict, 1,005,069 parameters).

```python
import sys, torch
sys.path.insert(0, "src")
from config import ModelCfg, DataCfg
from model import AVDeepFakeNetLite

model = AVDeepFakeNetLite(ModelCfg(), DataCfg())
model.load_state_dict(torch.load("checkpoints/best.pt", map_location="cpu"))
model.eval()
```
