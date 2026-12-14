"""Training loop (single GPU, or DDP via torchrun).

- Data: uint16 .bin memmap, random-offset batches (nanoGPT style)
- AdamW with warmup + cosine schedule, gradient clipping, gradient accumulation, bf16 autocast
- Input corruption modes (--aug): none, replace, mask, replace_mark, replace_unigram,
  replace_unigram_mark, replace_placebo, replace_rtd, mix
- Saves checkpoints and a metrics.jsonl with validation loss

Examples:
  # tiny sanity run (CPU/MPS)
  python train.py --data-dir data_bin --overfit --max-iters 200 \
      --n-layer 4 --n-embd 256 --n-head 8 --n-kv-head 2 --ffn-hidden 704 --block-size 128 --batch 8
  # multi-GPU: torchrun --nproc_per_node=4 train.py --data-dir ... --max-iters ...
"""
import argparse, json, math, os, time
import numpy as np
import torch
from model import GPT, GPTConfig


def get_batch(data, block, batch, device, fixed=None):
    if fixed is not None:
        ix = fixed
    else:
        ix = torch.randint(len(data) - block - 1, (batch,))
    x = torch.stack([torch.from_numpy(data[i:i + block].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)

def lr_at(it, warmup, max_iters, lr, min_lr, schedule="cosine"):
    # warmup (shared by all schedules)
    if it < warmup:
        return lr * (it + 1) / warmup
    if schedule == "constant":          # constant learning rate
        return lr
    if schedule == "anneal":            # linear decay to 0
        r = min(1.0, (it - warmup) / max(1, (max_iters - warmup)))
        return lr * (1 - r)
    # cosine (default)
    if it >= max_iters:
        return min_lr
    r = (it - warmup) / max(1, (max_iters - warmup))
    return min_lr + 0.5 * (1 + math.cos(math.pi * r)) * (lr - min_lr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="ckpt")
    # model
    ap.add_argument("--vocab-size", type=int, default=64000)
    ap.add_argument("--n-layer", type=int, default=24)
    ap.add_argument("--n-embd", type=int, default=1024)
    ap.add_argument("--n-head", type=int, default=16)
    ap.add_argument("--n-kv-head", type=int, default=4)
    ap.add_argument("--ffn-hidden", type=int, default=2816)
    ap.add_argument("--block-size", type=int, default=2048)
    # optim
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--max-iters", type=int, default=20000)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-interval", type=int, default=1000)
    ap.add_argument("--log-interval", type=int, default=20)
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--keep-checkpoints", action="store_true", help="keep ckpt_iter{N}.pt at every evaluation")
    ap.add_argument("--keep-every", type=int, default=0, help="with --keep-checkpoints, keep only at multiples of this iteration (0 = every evaluation)")
    ap.add_argument("--save-best", action="store_true", help="overwrite ckpt_best.pt whenever the validation loss reaches a new minimum")
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "constant", "anneal"])
    ap.add_argument("--init-from", default=None, help="start from the model weights of this checkpoint (fresh optimizer)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=1337, help="training seed (initialization and batch order); the data is fixed")
    # training-time input corruption; the default (none) leaves training unchanged
    ap.add_argument("--aug", default="none", choices=["none", "replace", "mask", "replace_mark", "mix", "replace_unigram", "replace_unigram_mark", "replace_placebo", "replace_rtd"],
                    help="none / replace (random-token replacement of inputs) / mask (inputs replaced by a mask token, targets unchanged) / "
                         "replace_mark (same replacement plus a learned marker vector at corrupted positions) / "
                         "mix (same replacement positions and tokens as replace, a fraction --mask-frac of them set to the mask token) / "
                         "replace_unigram (same positions as replace, replacement tokens drawn from the training unigram distribution) / "
                         "replace_unigram_mark (replace_unigram plus the marker vector) / "
                         "replace_placebo (replace plus the marker vector at random positions unrelated to the corruption, same rate) / "
                         "replace_rtd (replace plus an auxiliary loss that predicts which inputs were replaced, --rtd-lambda)")
    ap.add_argument("--mask-frac", type=float, default=0.5, help="mix: fraction of corrupted positions set to the mask token (0 = replace, 1 = mask)")
    ap.add_argument("--aug-p", type=float, default=0.15, help="fraction of input positions corrupted")
    ap.add_argument("--rtd-lambda", type=float, default=1.0, help="replace_rtd: weight of the replaced-token prediction loss")
    ap.add_argument("--mir-mask-id", type=int, default=64000,
                    help="id of the mask token; must be an id that never occurs in the data (an unused embedding row)")
    args = ap.parse_args()

    # DDP
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP
        dist.init_process_group("nccl")
        rank = int(os.environ["RANK"]); local = int(os.environ["LOCAL_RANK"])
        world = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{local}"; torch.cuda.set_device(device)
        master = rank == 0
    else:
        world = 1; master = True
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    torch.manual_seed(args.seed + (int(os.environ.get("RANK", 0))))
    dtype = torch.bfloat16 if (device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32
    ctx = torch.autocast(device_type="cuda", dtype=dtype) if device.startswith("cuda") else torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=False)

    train_data = np.memmap(os.path.join(args.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_path = os.path.join(args.data_dir, "val.bin")
    val_data = np.memmap(val_path, dtype=np.uint16, mode="r") if os.path.exists(val_path) and os.path.getsize(val_path) > 0 else None

    cfg = GPTConfig(vocab_size=args.vocab_size, n_layer=args.n_layer, n_embd=args.n_embd,
                    n_head=args.n_head, n_kv_head=args.n_kv_head, ffn_hidden=args.ffn_hidden,
                    max_seq_len=args.block_size, grad_checkpoint=args.grad_checkpoint,
                    corrupt_marker=args.aug in ("replace_mark", "replace_unigram_mark", "replace_placebo"),
                    rtd_head=args.aug == "replace_rtd", rtd_lambda=args.rtd_lambda)
    model = GPT(cfg).to(device)
    if args.init_from:
        sd = torch.load(args.init_from, map_location="cpu")["model"]  # load on CPU to keep GPU memory free
        model.load_state_dict(sd)
        del sd
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        if master:
            print(f"init-from {args.init_from} (fresh optimizer)")
    if master:
        print(f"params {model.num_params()/1e6:.1f}M | device {device} | dtype {dtype} | world {world} | schedule {args.schedule}")
    if args.compile:
        model = torch.compile(model)
    raw = model
    if ddp:
        model = DDP(model, device_ids=[local]); raw = model.module

    optim = torch.optim.AdamW(raw.parameters(), lr=args.lr, betas=(0.9, 0.95),
                              weight_decay=args.weight_decay)

    fixed = torch.randint(len(train_data) - args.block_size - 1, (args.batch,)) if args.overfit else None
    # extra random draws of mix / replace_unigram use a separate generator, so batch order and replacement positions match a replace run
    aux_gen = torch.Generator(device=device).manual_seed(args.seed + 7919) if args.aug in ("mix", "replace_unigram", "replace_unigram_mark", "replace_placebo") else None
    unigram = None
    if args.aug in ("replace_unigram", "replace_unigram_mark"):
        cnt = np.bincount(np.asarray(train_data), minlength=args.vocab_size).astype(np.float64)
        unigram = torch.tensor(cnt / cnt.sum(), dtype=torch.float32, device=device)

    @torch.no_grad()
    def est_val():
        if val_data is None:
            return None
        model.eval(); losses = []
        for _ in range(20):
            x, y = get_batch(val_data, args.block_size, args.batch, device)
            with ctx:
                _, l = model(x, y)
            losses.append(l.item())
        model.train()
        return sum(losses) / len(losses)

    if master:
        os.makedirs(args.out_dir, exist_ok=True)
    model.train()
    t0 = time.time()
    best_vl = float("inf")
    for it in range(args.max_iters + 1):
        lr = lr_at(it, args.warmup, args.max_iters, args.lr, args.min_lr, args.schedule)
        for g in optim.param_groups:
            g["lr"] = lr

        if it % args.eval_interval == 0 and master:
            vl = est_val()
            print(f"[{it}] val_loss {vl}")
            # append and flush so the log can be read while training runs
            os.makedirs(args.out_dir, exist_ok=True)
            with open(os.path.join(args.out_dir, "metrics.jsonl"), "a") as mf:
                mf.write(json.dumps({"iter": it, "val_loss": vl, "aug": args.aug}) + "\n")
                mf.flush()
            if it > 0:
                blob = {"model": raw.state_dict(), "cfg": cfg.__dict__, "iter": it}
                torch.save(blob, os.path.join(args.out_dir, "ckpt.pt"))  # latest checkpoint
                if args.keep_checkpoints and (args.keep_every == 0 or it % args.keep_every == 0):  # keep per-iteration copy
                    torch.save(blob, os.path.join(args.out_dir, f"ckpt_iter{it}.pt"))
                if args.save_best and vl is not None and vl < best_vl:
                    best_vl = vl
                    torch.save(blob, os.path.join(args.out_dir, "ckpt_best.pt"))

        for micro in range(args.grad_accum):
            x, y = get_batch(train_data, args.block_size, args.batch, device, fixed=fixed)
            marks = None
            if args.aug == "replace_mark" and args.aug_p > 0:   # same random-call order as replace: with the same seed, positions and tokens match a replace run
                marks = torch.rand(x.shape, device=device) < args.aug_p
                x = torch.where(marks, torch.randint(0, args.vocab_size, x.shape, device=device, dtype=x.dtype), x)
            if args.aug == "mix" and args.aug_p > 0:   # same random calls as replace (same positions and tokens); a separate generator picks the part set to the mask token
                m = torch.rand(x.shape, device=device) < args.aug_p
                x = torch.where(m, torch.randint(0, args.vocab_size, x.shape, device=device, dtype=x.dtype), x)
                mm = m & (torch.rand(x.shape, device=device, generator=aux_gen) < args.mask_frac)
                x = torch.where(mm, torch.full_like(x, args.mir_mask_id), x)
            if args.aug in ("replace_unigram", "replace_unigram_mark") and args.aug_p > 0:   # positions use the same random calls as replace; tokens are drawn from the unigram with a separate generator
                m = torch.rand(x.shape, device=device) < args.aug_p
                _ = torch.randint(0, args.vocab_size, x.shape, device=device, dtype=x.dtype)  # keep random consumption equal to replace
                u = torch.multinomial(unigram, x.numel(), replacement=True, generator=aux_gen).view(x.shape).to(x.dtype)
                x = torch.where(m, u, x)
                if args.aug == "replace_unigram_mark":   # same positions and tokens as replace_unigram with the same seed; only the marker is added
                    marks = m
            rtd_t = None
            if args.aug in ("replace_placebo", "replace_rtd") and args.aug_p > 0:   # same random calls as replace: positions and tokens match a replace run with the same seed
                m = torch.rand(x.shape, device=device) < args.aug_p
                x = torch.where(m, torch.randint(0, args.vocab_size, x.shape, device=device, dtype=x.dtype), x)
                if args.aug == "replace_placebo":   # marker positions come from a separate generator (unrelated to the corruption, same rate)
                    marks = torch.rand(x.shape, device=device, generator=aux_gen) < args.aug_p
                else:
                    rtd_t = m
            if args.aug == "replace" and args.aug_p > 0:   # replace part of the input tokens with random tokens; targets stay original
                m = torch.rand(x.shape, device=device) < args.aug_p
                x = torch.where(m, torch.randint(0, args.vocab_size, x.shape, device=device, dtype=x.dtype), x)
            if args.aug == "mask" and args.aug_p > 0:   # replace part of the input tokens with the mask token; targets stay original (no auxiliary loss)
                m = torch.rand(x.shape, device=device) < args.aug_p
                x = torch.where(m, torch.full_like(x, args.mir_mask_id), x)
            with ctx:
                if rtd_t is not None:
                    _, loss = model(x, y, rtd_targets=rtd_t)
                else:
                    _, loss = model(x, y, marks=marks) if marks is not None else model(x, y)
                loss = loss / args.grad_accum
            if ddp:
                model.require_backward_grad_sync = (micro == args.grad_accum - 1)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(raw.parameters(), args.grad_clip)
        optim.step(); optim.zero_grad(set_to_none=True)

        if it % args.log_interval == 0 and master:
            dt = time.time() - t0; t0 = time.time()
            print(f"[{it}] train_loss {loss.item()*args.grad_accum:.4f} lr {lr:.2e} {dt/args.log_interval*1000:.0f}ms/it")

    if ddp:
        import torch.distributed as dist; dist.destroy_process_group()


if __name__ == "__main__":
    main()
