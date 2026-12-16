"""Building blocks for the cloud Vision Transformer."""

import math

import torch
from torch import nn


class PatchEmbedding(nn.Module):
    """Split images into non-overlapping patches and project each patch."""

    def __init__(self, patch_size=16, in_channels=3, embedding_dim=128):
        super().__init__()
        if patch_size < 1:
            raise ValueError("Patch size must be positive.")
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.projection = nn.Linear(in_channels * patch_size**2, embedding_dim)

    def patchify(self, images):
        """Return flattened patches in left-to-right, top-to-bottom order."""
        if images.ndim != 4 or images.shape[1] != self.in_channels:
            raise ValueError(f"Expected images shaped [B, {self.in_channels}, H, W].")
        _, _, height, width = images.shape
        size = self.patch_size
        if height % size or width % size:
            raise ValueError("Image height and width must be divisible by patch size.")

        # [batch, channels, grid rows, grid columns, patch height, patch width]
        patches = images.unfold(2, size, size).unfold(3, size, size)
        patches = patches.permute(0, 2, 3, 1, 4, 5)
        return patches.flatten(1, 2).flatten(2)

    def forward(self, images):
        return self.projection(self.patchify(images))


class TokenEmbedding(nn.Module):
    """Add a learned class token and position vectors to patch embeddings."""

    def __init__(self, num_patches=64, embedding_dim=128):
        super().__init__()
        self.class_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.position_embeddings = nn.Parameter(
            torch.empty(1, num_patches + 1, embedding_dim)
        )
        nn.init.normal_(self.position_embeddings, std=0.02)

    def forward(self, patch_embeddings):
        batch_size = patch_embeddings.shape[0]
        class_tokens = self.class_token.expand(batch_size, -1, -1)
        tokens = torch.cat((class_tokens, patch_embeddings), dim=1)
        if tokens.shape[1:] != self.position_embeddings.shape[1:]:
            raise ValueError("Patch count and width must match the position embeddings.")
        return tokens + self.position_embeddings


class MultiHeadSelfAttention(nn.Module):
    """Let each token combine information from all tokens in the image."""

    def __init__(self, embedding_dim=128, num_heads=4):
        super().__init__()
        if num_heads < 1 or embedding_dim % num_heads:
            raise ValueError("Embedding width must be divisible by a positive head count.")
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.scale = math.sqrt(self.head_dim)
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.projection = nn.Linear(embedding_dim, embedding_dim)

    def split_heads(self, tokens):
        batch_size, num_tokens, _ = tokens.shape
        return tokens.reshape(
            batch_size, num_tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)

    def attention(self, tokens):
        queries = self.split_heads(self.query(tokens))
        keys = self.split_heads(self.key(tokens))
        values = self.split_heads(self.value(tokens))

        # For each query, normalize scores across all keys.
        scores = (queries @ keys.transpose(-2, -1)) / self.scale
        weights = scores.softmax(dim=-1)
        attended = (weights @ values).transpose(1, 2).flatten(2)
        return self.projection(attended), weights

    def forward(self, tokens):
        output, _ = self.attention(tokens)
        return output


class TransformerEncoderBlock(nn.Module):
    """Update tokens with self-attention and a feed-forward network."""

    def __init__(self, embedding_dim=128, num_heads=4, mlp_dim=256, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attention = MultiHeadSelfAttention(embedding_dim, num_heads)
        self.attention_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens):
        tokens = tokens + self.attention_dropout(self.attention(self.norm1(tokens)))
        return tokens + self.mlp(self.norm2(tokens))


class ConvolutionalPatchEmbedding(nn.Module):
    """Extract local features and produce an 8 × 8 token grid."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=5, stride=4, padding=2),
        )

    def forward(self, images):
        return self.stem(images).flatten(2).transpose(1, 2)


class VisionTransformer(nn.Module):
    """Predict cloud classes from the final class token."""

    def __init__(self, num_classes=11, depth=4, dropout=0.1, conv_stem=False):
        super().__init__()
        self.patch_embedding = ConvolutionalPatchEmbedding() if conv_stem else PatchEmbedding()
        self.token_embedding = TokenEmbedding()
        self.encoder = nn.Sequential(
            *(TransformerEncoderBlock(dropout=dropout) for _ in range(depth))
        )
        self.norm = nn.LayerNorm(128)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, images):
        if images.shape[-2:] != (128, 128):
            raise ValueError("VisionTransformer expects 128 × 128 images.")
        patches = self.patch_embedding(images)
        tokens = self.token_embedding(patches)
        encoded = self.encoder(tokens)
        class_token = self.norm(encoded[:, 0])
        return self.classifier(class_token)


def main():
    """Show the full model's input and output shapes for one batch."""
    from torch.utils.data import DataLoader

    from .data import CloudDataset, load_splits

    dataset = CloudDataset(load_splits()["train"])
    images, _ = next(iter(DataLoader(dataset, batch_size=32)))
    model = VisionTransformer().eval()

    with torch.no_grad():
        logits = model(images)

    print("Input images:", tuple(images.shape))
    print("Cloud class logits:", tuple(logits.shape))


if __name__ == "__main__":
    main()
