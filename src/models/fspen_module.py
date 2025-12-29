import torch
from lightning import LightningModule
from torchmetrics import MeanMetric
from torchmetrics.audio import PerceptualEvaluationSpeechQuality as PESQ
from torchmetrics.audio import ShortTimeObjectiveIntelligibility as STOI

class FSPENLitModule(LightningModule):
    def __init__(
        self,
        net: torch.nn.Module,
        criterion: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler = None,
        compile: bool = False,
        n_fft: int = 512,
        hop_length: int = 128,  # Matches your dataset config
        win_length: int = 512,
    ):
        super().__init__()
        # Save arguments to self.hparams (e.g. self.hparams.optimizer)
        self.save_hyperparameters(logger=False, ignore=["net", "criterion"])

        self.net = net
        self.criterion = criterion

        # Optional: Compile model for PyTorch 2.0+ speedup
        if compile:
            self.net = torch.compile(self.net)

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.val_pesq = MeanMetric()
        self.val_stoi = MeanMetric()

        # Register window as a buffer so it automatically moves to the correct device
        window = torch.hann_window(win_length)
        self.register_buffer("window", window)

        self.pesq_metric = PESQ(fs=16000, mode="wb")  # Wideband PESQ
        self.stoi_metric = STOI(fs=16000, extended=False)

        # test
        self.test_pesq_mean = MeanMetric()
        self.test_stoi_mean = MeanMetric()

    def forward(self, x):
        return self.net(x)

    def istft(self, stft_tensor):
        """Convert (B, 2, F, T) back to (B, Time) waveform."""
        # stft_tensor is (B, 2, F, T) -> complex (B, F, T)
        stft_complex = torch.complex(stft_tensor[:, 0], stft_tensor[:, 1])

        # Determine original length to match input dimensions if necessary,
        # but standard istft is usually sufficient.
        return torch.istft(
            stft_complex,
            n_fft=self.hparams.n_fft,
            hop_length=self.hparams.hop_length,
            win_length=self.hparams.win_length,
            window=self.window,  # Uses the registered buffer
        )

    def model_step(self, batch):
        noisy_stft, clean_stft = batch

        enhanced_stft = self.forward(noisy_stft)

        enhanced_wav = self.istft(enhanced_stft)
        clean_wav = self.istft(clean_stft.permute(0, 2, 3, 1))

        # Ensure lengths match (sometimes iSTFT can be slightly off due to padding)
        min_len = min(enhanced_wav.shape[-1], clean_wav.shape[-1])
        enhanced_wav = enhanced_wav[..., :min_len]
        clean_wav = clean_wav[..., :min_len]

        loss = self.criterion(enhanced_wav, clean_wav)
        return loss, enhanced_wav, clean_wav

    def training_step(self, batch, batch_idx):
        loss, _, _ = self.model_step(batch)
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, enhanced_wav, clean_wav = self.model_step(batch)
        self.val_loss(loss)

        # metrics to monitor during training
        try:
            self.val_pesq(self.pesq_metric(enhanced_wav, clean_wav))
        except Exception as e:
            print(f"Error computing PESQ: {e}")
        self.log("val/pesq", self.val_pesq, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)

        try:
            self.val_stoi(self.stoi_metric(enhanced_wav, clean_wav))
        except Exception as e:
            print(f"Error computing STOI: {e}")
        self.log("val/stoi", self.val_stoi, on_step=False, on_epoch=True, prog_bar=True)

        if batch_idx == 0:
            idx = torch.randint(0, enhanced_wav.shape[0], (1,)).item()
            self.logger.experiment.add_audio(
                "audio/enhanced",
                enhanced_wav[idx],
                self.current_epoch,
                sample_rate=16000,
            )
            self.logger.experiment.add_audio(
                "audio/clean",
                clean_wav[idx],
                self.current_epoch,
                sample_rate=16000,
            )
            noisy_stft, _ = batch
            noisy_wav = self.istft(noisy_stft.permute(0, 2, 3, 1)[idx : idx + 1])
            self.logger.experiment.add_audio(
                "audio/noisy",
                noisy_wav[0],
                self.current_epoch,
                sample_rate=16000,
            )

    def configure_optimizers(self):
        # Instantiate optimizer from the partial definition in YAML
        optimizer = self.hparams.optimizer(params=self.parameters())

        if self.hparams.scheduler is not None:
            # Instantiate scheduler from partial definition
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                    # If val/loss is missing, don't crash, just skip the step
                    "strict": False,
                },
            }
        return {"optimizer": optimizer}
    
    def test_step(self, batch, batch_idx):
        """
        This is called by trainer.test() in eval.py
        """
        loss, enhanced_wav, clean_wav = self.model_step(batch)

        # PESQ
        try:
            pesq_score = self.pesq_metric(enhanced_wav, clean_wav)
            self.test_pesq_mean(pesq_score)
            self.log("test/pesq", self.test_pesq_mean, on_step=False, on_epoch=True)
        except Exception as e:
            pass # PESQ can fail on silence/errors

        # STOI
        try:
            stoi_score = self.stoi_metric(enhanced_wav, clean_wav)
            self.test_stoi_mean(stoi_score)
            self.log("test/stoi", self.test_stoi_mean, on_step=False, on_epoch=True)
        except Exception as e:
            print(f"STOI Error: {e}")

        self.log("test/loss", loss, on_step=False, on_epoch=True)
