import json, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import offline as o

o.DEV = torch.device("cpu")

def main():
    ckpt = torch.load(o.CKPT, map_location="cpu", weights_only=False)
    mc = o.ModelConfig(**ckpt["config"]["model"])
    model = o.DormouseModel(mc)
    model.load_state_dict(ckpt["model"], strict=False)
    model = model.float().eval()
    res = {"weights": o.analyze_weights(model)}
    # embed direct from tensors
    import torch as T
    a = ckpt["model"]["embed.a"].float()
    b = ckpt["model"]["embed.b"].float()
    rank = a.shape[-1]
    methods = {}
    for kind, blk in o.rot_specs(rank):
        sn = o.spec_name(kind, blk)
        if kind == "id":
            ar, br = a, b
        else:
            blocks = o.get_blocks(rank, kind, blk)
            if blocks is None:
                continue
            ar = o.apply_blocks(a, blocks)
            br = o.apply_blocks(b.t(), blocks).t()
        ah = o.nvfp4_roundtrip(ar)
        # b quant along rows (rank); transpose to [d_model, rank]
        bh_rows = o.nvfp4_roundtrip(br.t().contiguous())
        if kind != "id":
            ah = o.apply_blocks(ah, blocks, inverse=True)
            bh_rows = o.apply_blocks(bh_rows, blocks, inverse=True)
        bh = bh_rows.t()
        methods[sn] = {
            "a": {**o.metrics(a, ah), "kurt_excess": o.kurtosis(ar)},
            "b": {**o.metrics(b, bh), "kurt_excess": o.kurtosis(br)},
            "kurt_a_full": o.kurtosis(ar),
        }
    res["embed"] = {"a_shape": list(a.shape), "b_shape": list(b.shape), "methods": methods}
    (HERE / "recheck_weights.json").write_text(json.dumps(res, indent=1))
    for cat, d in res["weights"].items():
        ms = d["methods"]
        rows = sorted(ms.items(), key=lambda kv: kv[1]["rel_pct"])
        print(f"{cat:38s} in={d['in_dim']:4d} id:{ms['id']['rel_pct']:.2f}% kurt={ms['id']['kurt_excess']:.2f} | "
              + " ".join(f"{k}:{v['rel_pct']:.2f}%" for k, v in rows[:4]))
    print("--- embed")
    for k, v in sorted(methods.items(), key=lambda kv: kv[1]["a"]["rel_pct"]):
        print(f"  {k:16s} a={v['a']['rel_pct']:.2f}% (kurt {v['kurt_excess']:.2f}) b={v['b']['rel_pct']:.2f}% kurt_full={v['kurt_a_full']:.2f}")

if __name__ == "__main__":
    main()
