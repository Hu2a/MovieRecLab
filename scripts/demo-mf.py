"""Day04 synthetic demo. Run from backend; no service/database required."""
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

from moviereclab.recsys.data.sampling import sample_negative
from moviereclab.recsys.recall.mf import MF, score_all, train_epoch


def main():
    torch.manual_seed(42)
    negatives = sample_negative([7, 9], {10, 20, 30}, {7: {10}, 9: {20}}, 42)
    print('raw negative IDs:', negatives)
    model = MF(2, 3, 8)
    optimizer = torch.optim.Adam(model.parameters(), lr=.03)
    loader = DataLoader(TensorDataset(torch.tensor([0, 1]), torch.tensor([0, 1]),
                                     torch.tensor([2, 2])), batch_size=2)
    for epoch in range(30):
        loss = train_epoch(model, loader, optimizer)
        if epoch in (0, 29):
            print('epoch', epoch+1, 'loss', loss)
    print('known user scores:', score_all(model, 0))
    print('cold empty:', score_all(model, None, []))


if __name__ == '__main__':
    try:
        main()
    except NotImplementedError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from None
