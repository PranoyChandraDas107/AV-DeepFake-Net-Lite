import torch
import torch.nn.functional as F


def wbce(p, t, pos_w=5.0):
    p = p.float().clamp(1e-6, 1 - 1e-6)
    w = 1 + (pos_w - 1) * t
    return (-(w * (t * p.log() + (1 - t) * (1 - p).log()))).mean()


def cmdm_loss(out, batch, margin):
    """Cross-modal discrepancy minimisation (Eq. 23-24).
    Consistency for real clips: modality scores agree with the fused score.
    Disagreement for fake clips whose manipulation is confined to ONE modality (a genuine
    cross-modal inconsistency exists): |s_a - s_v| >= margin."""
    s_av, s_v, s_a = out["s_av"].float(), out["s_v"].float(), out["s_a"].float()
    real = (batch["y"] == 0).float()
    single = ((batch["y_v"] + batch["y_a"]) == 1).float()
    cons = (real * ((s_a - s_av) ** 2 + (s_v - s_av) ** 2)).sum() / real.sum().clamp(min=1)
    dis = (single * F.relu(margin - (s_a - s_v).abs())).sum() / single.sum().clamp(min=1)
    return cons, dis


def total_loss(out, batch, mcfg, tcfg):
    L = {}
    prob = lambda x: torch.nan_to_num(x.float(), nan=0.5).clamp(1e-6, 1 - 1e-6)
    L["clip"] = F.binary_cross_entropy(prob(out["s_av"]), batch["y"])
    fr, mp, md = 0.0, 0.0, 0.0
    for k, lab, clab in (("v", "yv", "y_v"), ("a", "ya", "y_a")):
        if f"Y_{k}" in out:
            fr = fr + F.binary_cross_entropy_with_logits(out[f"Y_{k}"].float(), batch[lab])
            mp = mp + F.binary_cross_entropy_with_logits(out[f"M_{k}"].float(), batch[lab])
            md = md + F.binary_cross_entropy(prob(out[f"s_{k}"]), batch[clab])
    mp = mp + F.binary_cross_entropy(prob(out["P_f"]), batch["yf"])
    L["frame"], L["map"], L["mod"] = fr, mp, md
    total = L["clip"] + tcfg.lam_frame * fr + tcfg.lam_map * mp + tcfg.lam_mod * md
    if mcfg.use_bidir and "S" in out:
        L["bd"] = wbce(out["S"], batch["ys"]) + wbce(out["E"], batch["ye"])
        bi = 0.0
        for k in ("v", "a"):
            if f"S_f_{k}" in out:
                bi = bi + F.mse_loss(out[f"S_f_{k}"].float(), out[f"S_b_{k}"].float()) + \
                     F.mse_loss(out[f"E_f_{k}"].float(), out[f"E_b_{k}"].float())
        L["bi"] = bi
        total = total + tcfg.lam_bd * L["bd"] + tcfg.lam_bi * bi
    if mcfg.use_cmdm and "s_v" in out and "s_a" in out:
        L["cons"], L["dis"] = cmdm_loss(out, batch, tcfg.margin)
        total = total + tcfg.lam_c * L["cons"] + tcfg.lam_d * L["dis"]
    L["total"] = total
    return total, {k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in L.items()}
