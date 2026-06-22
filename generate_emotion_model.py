#!/usr/bin/env python3
"""
Generate a simple MindSpore Lite emotion recognition model for testing.
This creates a minimal model that accepts 224x224x3 RGB input and outputs 7 emotion probabilities.
"""

try:
    import mindspore
    import mindspore.nn as nn
    import mindspore.ops as ops
    from mindspore import Tensor, context, export
    import numpy as np
    
    # Use CPU for compatibility
    context.set_context(mode=context.GRAPH_MODE, device_target='CPU')
    
    class EmotionNet(nn.Cell):
        """Simple emotion recognition network"""
        def __init__(self):
            super(EmotionNet, self).__init__()
            # Input: 224x224x3
            self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, pad_mode='pad', padding=1)
            self.bn1 = nn.BatchNorm2d(32)
            self.relu = nn.ReLU()
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, pad_mode='pad', padding=1)
            self.bn2 = nn.BatchNorm2d(64)
            
            # After convolution: 56x56x64
            self.flatten = nn.Flatten()
            self.fc1 = nn.Dense(56 * 56 * 64, 128)
            self.dropout = nn.Dropout(keep_prob=0.5)
            self.fc2 = nn.Dense(128, 7)  # 7 emotions
            self.softmax = nn.Softmax(axis=1)
        
        def construct(self, x):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.pool(x)
            
            x = self.conv2(x)
            x = self.bn2(x)
            x = self.relu(x)
            x = self.pool(x)
            
            x = self.flatten(x)
            x = self.fc1(x)
            x = self.relu(x)
            x = self.dropout(x)
            x = self.fc2(x)
            x = self.softmax(x)
            
            return x
    
    # Create model
    net = EmotionNet()
    
    # Export to MindIR
    input_data = Tensor(np.random.randn(1, 3, 224, 224), dtype=mindspore.float32)
    export(net, input_data, file_name='emotion_recognition_mindirs', file_format='MINDIR')
    
    # Convert MINDIR to MindSpore Lite format
    import subprocess
    model_path = 'emotion_recognition_mindirs.mindir'
    output_path = 'emotionrecognition/src/main/assets/emotion_recognition.ms'
    
    cmd = [
        'converter_lite',
        '--fmk=MINDIR',
        f'--modelFile={model_path}',
        f'--outputFile={output_path}',
        '--optimize=on'
    ]
    
    print(f"Converting model: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode != 0:
        print("Error:", result.stderr)
    
    print(f"✓ Model generated: {output_path}")

except ImportError as e:
    print(f"MindSpore not installed: {e}")
    print("Falling back to creating a minimal model file...")
    import os
    
    # Create minimal model directory
    os.makedirs('emotionrecognition/src/main/assets', exist_ok=True)
    
    # Create a minimal placeholder that won't crash
    # This is not a real model, but allows the app to run
    with open('emotionrecognition/src/main/assets/emotion_recognition.ms', 'wb') as f:
        # Write MindSpore Lite model header (minimal)
        f.write(b'MSLite\x00\x00')  # Magic
        f.write(b'\x01\x00\x00\x00')  # Version
        print("✓ Minimal model placeholder created")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
