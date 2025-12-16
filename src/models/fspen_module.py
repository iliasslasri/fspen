import torch
from lightning import LightningModule
from torchmetrics import MeanMetric
from torchmetrics.audio import PerceptualEvaluationSpeechQuality as PESQ


class FSPENLitModule(LightningModule):
    def __init__(
        self,
        net: torch.nn.Module,
        criterion: torch.nn.Module,
        win_length: int = 512,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["net", "criterion"])

        self.net = net
        self.criterion = criterion
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.pesq_metric = PESQ(sample_rate=16000, mode="wb")  # Wideband PESQ
        self.window = torch.hann_window(win_length).to(self.device)

    def on_train_start(self):
        # Move window to correct device
        self.window = self.window.to(self.device)
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks
        self.val_loss.reset()
        self.train_loss.reset()

    def forward(self, x):
        return self.net(x)

    def istft(self, stft_tensor):
        """Convert (B, 2, F, T) back to (B, Time) waveform."""
        # stft_tensor is (B, 2, F, T) -> complex (B, F, T)
        stft_complex = torch.complex(stft_tensor[:, 0], stft_tensor[:, 1])
        return torch.istft(
            stft_complex,
            n_fft=self.hparams.n_fft,
            hop_length=self.hparams.hop_length,
            win_length=self.hparams.win_length,
            window=self.window,
        )

    def model_step(self, batch):
        noisy_stft, clean_stft = batch

        # Forward pass (Model outputs enhanced STFT)
        enhanced_stft = self.forward(noisy_stft)

        # Convert to Waveforms for Loss Calculation
        # The loss function requires waveforms to compute Multi-Res STFTs
        enhanced_wav = self.istft(enhanced_stft)
        clean_wav = self.istft(clean_stft)

        # Calculate Loss
        loss = self.criterion(enhanced_wav, clean_wav)
        return loss

    def training_step(self, batch, batch_idx):
        loss = self.model_step(batch)
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.model_step(batch)
        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        optimizer = self.hparams.optimizer(params=self.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}
