import torch
import torch.optim as TO
from torch.utils.data import Dataset, DataLoader
import soundfile as sf
import numpy as np
import os
from tqdm import tqdm
from multiprocessing import freeze_support
try:
    import torch_directml  # type: ignore
except Exception:
    torch_directml = None

from data import train_pairs, val_pairs
from stft_and_isft import stft_multich, istft_batch, SR
from model import MaskNet, mvdr_beamform

MAX_LEN_SEC = 2.0
MAX_LEN = int(MAX_LEN_SEC * SR)

# Set True to force CPU even if CUDA/DirectML is available.
force_cpu = True

#ROOT = ""

def si_sdr_loss(est, ref, eps=1e-8):
    ref = ref - ref.mean(dim=-1, keepdim=True)
    est = est - est.mean(dim=-1, keepdim=True)
    proj = torch.sum(est * ref, dim=-1, keepdim=True) * ref
    proj = proj / (torch.sum(ref ** 2, dim=-1, keepdim=True) + eps)
    noise = est - proj
    ratio = torch.sum(proj ** 2, dim=-1) / (torch.sum(noise ** 2, dim=-1) + eps)
    return -10.0 * torch.log10(ratio + eps).mean()

class PairDataset(Dataset):
    def __init__(self, pairs, max_len_sec=4.0):
        self.pairs = pairs
        self.max_len = int(max_len_sec * SR)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        noisy_path, clean_path = self.pairs[idx]
        noisy, sr1 = sf.read(noisy_path, always_2d=True)  # (T,2)
        clean, sr2 = sf.read(clean_path)                  # (T,)
        assert sr1 == sr2 == SR

        # crop or pad both noisy and clean to exactly self.max_len
        T = min(len(clean), noisy.shape[0], self.max_len)

        noisy = noisy[:T]        # (T,2)
        clean = clean[:T]        # (T,)
        # pad at the end if shorter than max_len
        if T < self.max_len:
            pad_len = self.max_len - T
            noisy = np.pad(noisy, ((0, pad_len), (0, 0)), mode="constant")
            clean = np.pad(clean, (0, pad_len), mode="constant")

        noisy = noisy.T          # (2, max_len)
        return torch.from_numpy(noisy).float(), torch.from_numpy(clean).float()

def main():
    os.makedirs("checkpoints", exist_ok=True)
    train_ds = PairDataset(train_pairs, max_len_sec=MAX_LEN_SEC)
    val_ds = PairDataset(val_pairs, max_len_sec=MAX_LEN_SEC)

    train_dl = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=2, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2, drop_last=False)

    if not force_cpu and torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("Device: cuda:0")
        gpu_name = torch.cuda.get_device_name(0)
        total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {gpu_name} | Total VRAM: {total_mem_gb:.2f} GB")
    elif not force_cpu and torch_directml is not None:
        device = torch_directml.device()
        print("Device: DirectML (AMD GPU)")
    else:
        device = torch.device("cpu")
        print("Device: cpu")
    net = MaskNet().to(device)
    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"Trainable params: {total_params:,}")
    opt = TO.Adam(net.parameters(), lr=1e-3)

    num_epochs = 20
    for epoch in range(num_epochs):
        net.train()
        running = 0.0
        for noisy, clean in tqdm(train_dl, desc=f"Epoch {epoch+1}/{num_epochs}"):
            noisy = noisy.to(device)  # (B,2,T_fixed)
            clean = clean.to(device)  # (B,T_fixed)

            Y = stft_multich(noisy)   # (B,2,F,Tf)
            Y_ref = Y[:, 0]
            M_s = net(Y_ref)
            Z   = mvdr_beamform(Y, M_s, ref_channel=0)
            enh = istft_batch(Z)      # (B,Te)

            # crop to min length between enh and clean (should be very close)
            L = min(enh.shape[-1], clean.shape[-1])
            enh   = enh[:, :L]
            clean_ = clean[:, :L]

            loss = si_sdr_loss(enh, clean_)
            opt.zero_grad()
            loss.backward()
            opt.step()

            running += loss.item()
        print(f"Epoch {epoch+1}, loss: {running/len(train_dl):.4f}")
        ckpt_path = os.path.join("checkpoints", f"masknet_epoch_{epoch+1:02d}.pt")
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state": net.state_dict(),
                "optimizer_state": opt.state_dict(),
            },
            ckpt_path,
        )


if __name__ == "__main__":
    freeze_support()
    main()
