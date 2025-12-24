from typing import Optional

from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, random_split
from src.data.dataset import collate_trim

class SpeechEnhancementDataModule(LightningDataModule):
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 32,
        val_split: float = 0.2,
        num_workers: int = 4,
    ):
        super().__init__()
        self.dataset = dataset
        self.batch_size = batch_size
        self.val_split = val_split
        self.num_workers = num_workers

    def setup(self, stage: Optional[str] = None) -> None:
        val_size = int(len(self.dataset) * self.val_split)
        train_size = len(self.dataset) - val_size
        self.train_dataset, self.val_dataset = random_split(self.dataset, [train_size, val_size])

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=collate_trim,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_trim,
        )
    
    def test_dataloader(self):
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_trim,
        )
