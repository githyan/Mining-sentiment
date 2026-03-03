import torch.nn as nn
import torch.nn.functional as F
import torch


class CNNW2V(nn.Module):
    def __init__(
        self,
        embedding_weights=None,
        num_classes=3,
        filter_size=(2, 3, 4),
        num_filters=128,
        dropout=0.3,
    ) -> None:
        super(CNNW2V, self).__init__()
        vocab_size, embed_dim = embedding_weights.shape
        self.embedding = nn.Embedding.from_pretrained(embedding_weights, freeze=False)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=embed_dim, out_channels=num_filters, kernel_size=fs
                )
                for fs in filter_size
            ]
        )
        self.batchNoms = nn.ModuleList(
            [nn.BatchNorm1d(num_filters) for _ in filter_size]
        )
        self.dropout = nn.Dropout(dropout)
        combined_dim = num_filters * len(filter_size)
        self.fc = nn.Linear(combined_dim, num_classes)
        # self.fc = nn.Sequential(
        #     nn.Linear(combined_dim, 256),
        #     nn.BatchNorm1d(256),
        #     nn.ReLU(),
        #     nn.Dropout(dropout),
        #     nn.Linear(256, num_classes),
        # )

    def forward(self, input_indices):
        x = self.embedding(input_indices)

        x = x.permute(0, 2, 1)
        convs = []
        for conv, bn in zip(self.convs, self.batchNoms):
            c = conv(x)
            c = F.relu(bn(c))
            p = F.max_pool1d(c, c.size(2)).squeeze(2)
            convs.append(p)

        cat = torch.cat(convs, dim=1)
        logits = self.fc(self.dropout(cat))

        return logits
