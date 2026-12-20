import torch

def repeated_tokens(batch, seq_len, vocab=500):
    # random half, then the exact same half again: [A B C D | A B C D]
    half = torch.randint(0, vocab, (batch, seq_len))
    return torch.cat([half, half], dim=1)

if __name__ == "__main__":
    x = repeated_tokens(2, 8)
    print(x)
    