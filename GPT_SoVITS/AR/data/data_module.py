from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader

from AR.data.bucket_sampler import DistributedBucketSampler
from AR.data.dataset import Text2SemanticDataset
from AR.data.samples import load_samples
from tools.training.sample_split import fill_to_minimum, split_validation


class Text2SemanticDataModule(LightningDataModule):
    def __init__(self, config, semantic_path, phoneme_path):
        super().__init__()
        self.config = config
        self.semantic_path = semantic_path
        self.phoneme_path = phoneme_path
        self.num_workers = self.config["data"]["num_workers"]

    def setup(self, stage=None):
        samples = load_samples(self.phoneme_path, self.semantic_path, self.config["data"]["max_sec"])
        train, val = split_validation(
            samples, self.config["early_stopping"]["val_ratio"], self.config["train"]["seed"],
        )
        self._train_dataset = self._make_dataset(fill_to_minimum(train))
        self._val_dataset = self._make_dataset(val)

    def _make_dataset(self, samples):
        return Text2SemanticDataset(
            samples, pad_val=self.config["data"]["pad_val"], bert_dir=self.config["data"].get("bert_dir"),
        )

    def train_dataloader(self):
        batch_size = (
            self.config["train"]["batch_size"] // 2
            if self.config["train"].get("if_dpo", False) is True
            else self.config["train"]["batch_size"]
        )
        batch_size = max(min(batch_size, len(self._train_dataset) // 4), 1)
        sampler = DistributedBucketSampler(self._train_dataset, batch_size=batch_size)
        return DataLoader(
            self._train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=self._train_dataset.collate,
            num_workers=self.num_workers,
            persistent_workers=True,
            prefetch_factor=16,
        )

    def val_dataloader(self):
        return DataLoader(
            self._val_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=self._val_dataset.collate,
            num_workers=self.num_workers,
            persistent_workers=True,
            prefetch_factor=16,
        )
