"""contact arm, eval-time ablation: contact features zeroed (does the trained model use them?)"""
import sys, torch
sys.path.insert(0, "eval")
import wm_points as M
f0 = M.contact_feats
M.contact_feats = lambda x, s13, pb: torch.zeros_like(f0(x, s13, pb))
M.fit("contact", sys.argv[1], sys.argv[2])
