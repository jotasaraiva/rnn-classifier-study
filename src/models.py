import torch.nn as nn

class BaseRNNClassifier(nn.Module):
    
    def __init__(
        self,
        rnn_type,
        input_size,
        hidden_size,
        num_layers,
        num_classes,
        dropout=0.0
    ) -> None:
        super().__init__()
        
        self.rnn = rnn_type(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1.0 else 0.0,
        )
        
        self.classifier = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        output, hidden = self.rnn(x)
        
        if isinstance(hidden, tuple):
            hidden = hidden[0]
            
        last_hidden = hidden[-1]
        logits = self.classifier(last_hidden)
        
        return logits
    
class RNNClassifier(BaseRNNClassifier):
    def __init__(self, **kwargs):
        super().__init__(nn.RNN, **kwargs)


class LSTMClassifier(BaseRNNClassifier):
    def __init__(self, **kwargs):
        super().__init__(nn.LSTM, **kwargs)


class GRUClassifier(BaseRNNClassifier):
    def __init__(self, **kwargs):
        super().__init__(nn.GRU, **kwargs)