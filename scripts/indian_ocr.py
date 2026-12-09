from pathlib import Path

import albumentations as A
import cv2
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from huggingface_hub import hf_hub_download


class CRNN(nn.Module):
    """Improved CRNN Model with deeper architecture for Indian number plate OCR"""
    def __init__(self, vocab_size, hidden_size=256, img_height=32, img_width=160):
        super(CRNN, self).__init__()
        
        # Deeper CNN with more capacity
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            
            # Block 2
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            
            # Block 3
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),
            nn.Dropout2d(0.2),
            
            # Block 4
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),
            nn.Dropout2d(0.2),
            
            # Block 5 - reduce height to 1
            nn.Conv2d(512, 512, (2, 1), 1, 0), nn.BatchNorm2d(512), nn.ReLU(True),
        )
        
        # Calculate feature size dynamically
        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, img_height, img_width)
            cnn_out = self.cnn(dummy_input)
            b, c, h, w = cnn_out.size()
            self.feature_size = c * h
            self.seq_len = w

        # Bidirectional LSTM with more layers
        self.rnn = nn.LSTM(
            self.feature_size, 
            hidden_size, 
            bidirectional=True, 
            num_layers=3,
            batch_first=True, 
            dropout=0.3
        )
        
        # Attention mechanism (must match saved model)
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
        
        # Output layer with dropout
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x):
        # CNN feature extraction
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        conv = conv.view(b, c * h, w)
        conv = conv.permute(0, 2, 1)  # (B, W, C*H)
        
        # RNN sequence modeling
        rnn_out, _ = self.rnn(conv)
        
        # Apply dropout and classifier
        rnn_out = self.dropout(rnn_out)
        output = self.classifier(rnn_out)
        
        return output.log_softmax(2).permute(1, 0, 2)  # (T, B, vocab_size)


def decode_predictions(outputs, idx_map):
    """Greedy CTC decoding"""
    _, max_indices = torch.max(outputs, 2)
    decoded = []
    for i in range(max_indices.size(1)):
        raw = max_indices[:, i].cpu().numpy()
        chars = []
        prev = -1
        for idx in raw:
            if idx != 0 and idx != prev:  # not blank and not repeated
                chars.append(idx_map.get(idx, ''))
            prev = idx
        decoded.append(''.join(chars))
    return decoded


class OCRModel:
    """OCR Model wrapper for Indian Number Plate recognition"""
    
    HF_MODEL_REPO = "zenitsu09/indian-plate-ocr-model"
    HF_MODEL_FILE = "best_plate_ocr_model.pth"
    
    def __init__(self, model_path=None, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        
        checkpoint_path = model_path
        if model_path is None or (not Path(model_path).is_file() and Path(model_path).name == self.HF_MODEL_FILE):
            checkpoint_path = hf_hub_download(repo_id=self.HF_MODEL_REPO, filename=self.HF_MODEL_FILE)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)

        # Load config and character maps
        self.config = checkpoint.get('config', {'img_height': 32, 'img_width': 160})
        self.char_map = checkpoint['char_map']
        self.idx_map = checkpoint['idx_map']
        vocab_size = checkpoint.get('vocab_size', len(self.char_map) + 1)

        # Initialize model with correct dimensions
        self.model = CRNN(
            vocab_size, 
            img_height=self.config.get('img_height', 32),
            img_width=self.config.get('img_width', 160)
        ).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        # Use albumentations for transforms (same as training)
        self.transform = A.Compose([
            A.Resize(self.config.get('img_height', 32), self.config.get('img_width', 160)),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        print(f"OCR Model loaded successfully on {self.device}")
        print(f"  - Vocab size: {vocab_size}")
        print(f"  - Image size: {self.config.get('img_height', 32)}x{self.config.get('img_width', 160)}")
        if 'char_accuracy' in checkpoint:
            print(f"  - Recorded validation character accuracy: {checkpoint['char_accuracy']:.2%}")

    def predict(self, image_np):
        return self.predict_scored(image_np)[0]

    @torch.inference_mode()
    def predict_scored(self, image_np):
        """Return a transcription and the mean probability of its emitted CTC tokens."""
        # Ensure image is RGB
        if len(image_np.shape) == 2:  # Grayscale
            image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
        elif image_np.shape[2] == 4:  # RGBA
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)
        
        # Apply transforms
        augmented = self.transform(image=image_np)
        image_tensor = augmented['image'].unsqueeze(0).to(self.device)
        
        logits = self.model(image_tensor)[:, 0]
        log_prob, tokens = logits.max(dim=1)
        emitted = tokens != 0
        emitted[1:] &= tokens[1:] != tokens[:-1]
        text = "".join(self.idx_map[int(i)] for i in tokens[emitted].tolist())
        confidence = log_prob[emitted].exp().mean().item() if text else 0.0
        return text, confidence
