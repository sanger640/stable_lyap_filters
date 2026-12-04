"""C10g with world-model imagination (eval/wm_imag.py install) for models trained with the 50 resized w-layouts registered (their
per-layout static table has 170 rows; the filter process has 120). The extra rows are fixed static features of w-layouts appended at the
END, so the first rows are identical (asserted) and are kept: exact for A-E and clutter. argv: tag seed0 n [procs]; env WMI_MODEL"""
import os, sys
sys.path.insert(0, "/home/corey/wksp/stable_lyap_filters/eval")
os.environ.pop("WMI_RUN", None)
import torch
import wm_imag as WI


def load_wm(path=WI.MODEL, dev="cpu"):
    S, toknet, WMc = WI.arch()
    net = toknet(8, out_obj=12).to(dev); sd = torch.load(path, map_location=dev); n = net.st.shape[0]
    assert torch.equal(sd["st"][:n].float().cpu(), net.st.detach().float().cpu()), "layout tables differ"
    sd["st"] = sd["st"][:n]; net.load_state_dict(sd); net.eval()
    for q in net.parameters():
        q.requires_grad_(False)
    return WMc(net)


WI.load_wm = load_wm
R = WI.install()
if __name__ == "__main__":
    a = sys.argv[1:]
    print("world model", WI.MODEL, flush=True)
    R.I.J.C1.run(a[0], int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 6)
