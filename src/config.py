"""Central configuration for AV-DeepFake-Net Lite (Explainable, Lightweight AV DeepFake Detection)."""
from dataclasses import dataclass, asdict, field


@dataclass
class DataCfg:
    T: int = 48                 # frames per clip (25 fps -> 1.92 s)
    size: int = 96              # face crop size (as in the base paper)
    fps: float = 25.0
    sr: int = 16000             # audio sample rate
    n_mels: int = 64
    hop: int = 160              # 10 ms hop -> 4 mel frames per video frame
    n_fft: int = 400


@dataclass
class ModelCfg:
    use_video: bool = True
    use_audio: bool = True
    fusion: str = "attn"        # "avg" | "attn"
    use_uncertainty: bool = True
    use_bidir: bool = True      # bidirectional start/end boundary module + temporal gate
    use_cmdm: bool = True       # cross-modal discrepancy minimisation loss
    width: int = 128            # encoder feature dim C_f
    unc_lambda: float = 2.0     # lambda in alpha = exp(-lambda * H)
    tau_init: float = 0.1       # soft top-k temperature init


@dataclass
class TrainCfg:
    epochs: int = 15
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 5
    num_workers: int = 2
    amp: bool = True
    seed: int = 42
    lam_frame: float = 0.5
    lam_map: float = 0.5
    lam_mod: float = 0.5
    lam_bd: float = 0.5
    lam_bi: float = 0.1
    lam_c: float = 0.1          # CMDM consistency weight (lambda_c)
    lam_d: float = 0.1          # CMDM disagreement weight (lambda_d)
    margin: float = 0.3         # CMDM margin m
    p_noise: float = 0.3        # probability of audio-noise augmentation per training clip
    snr_range: tuple = (0.0, 20.0)
    p_drop: float = 0.1         # probability of dropping each modality (modality dropout, AV models only)


# Ablation ladder (mirrors Table II of the base paper) + single-modality runs
ABLATIONS = {
    "V_only":            dict(use_audio=False, fusion="avg", use_uncertainty=False, use_bidir=False, use_cmdm=False),
    "A_only":            dict(use_video=False, fusion="avg", use_uncertainty=False, use_bidir=False, use_cmdm=False),
    "AV_avg":            dict(fusion="avg", use_uncertainty=False, use_bidir=False, use_cmdm=False),
    "AV_attn":           dict(fusion="attn", use_uncertainty=False, use_bidir=False, use_cmdm=False),
    "AV_attn_bidir":     dict(fusion="attn", use_uncertainty=False, use_bidir=True, use_cmdm=False),
    "AV_attn_bidir_unc": dict(fusion="attn", use_uncertainty=True, use_bidir=True, use_cmdm=False),
    "FULL":              dict(fusion="attn", use_uncertainty=True, use_bidir=True, use_cmdm=True),
}


def model_cfg_for(name: str) -> ModelCfg:
    cfg = ModelCfg()
    for k, v in ABLATIONS[name].items():
        setattr(cfg, k, v)
    return cfg


def to_dict(*cfgs):
    out = {}
    for c in cfgs:
        out[type(c).__name__] = asdict(c)
    return out
