"""Single-fit training and held-out evaluation with externally supplied weights."""

import json
import os

from PIL import Image

from .study import (DEVELOPMENT, MASKS, MODELS, REGIONS, RUNS, SETS, VIEWS, binary, check,
                    fresh, save_json, sha, write)
from .validation import is_better
from .views import bounds, construct, image_records


def model_for(name, initial=None):
    """Load the pretrained head before replacing it, preserving initialization order."""
    import torch
    import torchvision.models as models
    from torch import nn

    check(name in MODELS, "Unknown classifier")
    if name == "fastvit_sa24":
        import timm
        check(timm.__version__ == "1.0.15", "FastViT requires timm 1.0.15")
        model = timm.create_model("fastvit_sa24.apple_in1k", pretrained=False, num_classes=1000)
    else:
        model = getattr(models, name)(weights=None)
    if initial is not None:
        if name == "fastvit_sa24":
            from safetensors.torch import load_file
            state = load_file(str(initial), device="cpu")
        else:
            state = torch.load(initial, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    if name == "fastvit_sa24":
        model.head.fc = nn.Linear(model.head.fc.in_features, 2)
    elif name == "efficientnet_v2_s":
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    elif name == "densenet121":
        model.classifier = nn.Linear(model.classifier.in_features, 2)
    else:
        model.fc = nn.Linear(model.fc.in_features, 2)
    return model


class Examples:
    def __init__(self, records, split, view, size):
        from .training_core import build_transform
        self.rows = sorted((r for r in records if r["split"] == split), key=lambda r: r["image_id"])
        self.view = view
        self.transform = build_transform(split == "A_train", size)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        with Image.open(r["source"]) as image:
            canvas = construct(image.convert("RGB"), r["box"], self.view)
        return self.transform(canvas), binary(r["label"]), r["image_id"]


def recipe(args):
    check(args.view not in MASKS or args.size == 224, "Mask controls use 224 pixels only")
    return dict(architecture=args.model, view=args.view, seed=args.seed, resolution=args.size)


def train(args, rows, output):
    import torch
    from torch.utils.data import DataLoader
    from . import training_core as core
    from .memory_mode import enable

    train_set = Examples(rows, "A_train", args.view, args.size)
    val_set = Examples(rows, "A_validation", args.view, args.size)
    core.seed_everything(args.seed)
    train_gen, val_gen = [torch.Generator().manual_seed(args.seed) for _ in range(2)]
    params = dict(batch_size=32, num_workers=4, pin_memory=True, worker_init_fn=core.seed_worker)
    training = DataLoader(train_set, shuffle=True, generator=train_gen, **params)
    validation = DataLoader(val_set, shuffle=False, generator=val_gen, **params)
    model = model_for(args.model, args.weights)
    if args.size == 448 and args.model != "resnet50":
        enable(model, args.model)
    model.cuda()
    counts = [sum(binary(r["label"]) == n for r in train_set.rows) for n in (0, 1)]
    check(counts == [318, 266], "Incorrect A training class counts")
    weights = torch.tensor([584 / (2 * n) for n in counts], device="cuda")
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=3, min_lr=1e-7)
    best, best_epoch = None, None
    history = []
    for epoch in range(1, 51):
        model.train()
        total = 0.
        for x, y, _ in training:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.cuda())
            loss = loss_fn(logits, y.cuda())
            check(torch.isfinite(loss) and torch.isfinite(logits).all(), "Nonfinite training result")
            loss.backward()
            check(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()),
                  "Nonfinite gradient")
            optimizer.step()
            total += loss.item()
        metrics, pred, *bad = core.validate(model, validation, loss_fn, torch.device("cuda"))
        check(not any(bad), "Nonfinite validation result")
        history.append(dict(epoch=epoch, train_loss=total / len(training), **metrics))
        if is_better(metrics, best, epoch, best_epoch):
            best, best_epoch = metrics, epoch
            torch.save({k: t.detach().cpu() for k, t in model.state_dict().items()}, output / "best.pt")
            selected = pred
        scheduler.step(metrics["macro_f1"])
        if epoch >= 8 and epoch - best_epoch >= 10:
            break
    write(output / "validation_predictions.csv", selected)
    write(output / "epochs.csv", history)
    result = dict(**recipe(args), selected_epoch=best_epoch, validation=best,
                  pretrained_sha256=args.sha256, sha256=sha(output / "best.pt"))
    save_json(output / "selection.json", result)
    print(f"Selected epoch {best_epoch} on A validation.")


def check_selection(args, selected):
    spec = recipe(args)
    check(all(selected[k] == v for k, v in spec.items()), "Wrong selection for requested fit")
    check(1 <= int(selected["selected_epoch"]) <= 50, "Invalid selected epoch")
    check(sha(args.weights) == selected["sha256"], "Weight digest mismatch")


def evaluation_view(args):
    test = getattr(args, "test_view", None)
    if test is None:
        return args.view
    check(args.view in VIEWS and test in VIEWS, "Unsupported cross-view pair")
    return test


def decision(empty, loaded):
    return int(loaded > empty)


def crossed_export(args, rows, predictions, output):
    """Attach the inference view separately from the training recipe."""
    regions = dict(zip(VIEWS, REGIONS, strict=True))
    key = (args.model, args.seed, args.size, regions[args.view])
    cid = f"C{RUNS.index(key) + 1:03d}"
    cases = {r["image_id"]: r for r in rows}
    for r in predictions:
        case = cases[r["image_id"]]
        with Image.open(case["source"]) as image:
            same = bounds(case["box"], "exp050", *image.size) == [0, 0, *image.size]
        r.pop("region")
        r.update(train_view=args.view, test_view=args.test_view, cluster_id=case["group"],
                 checkpoint_id=cid, identical=same)
    checkpoint = dict(checkpoint_id=cid, architecture=args.model, seed=args.seed,
                      resolution=args.size, train_view=args.view, sha256=sha(args.weights))
    write(output / "checkpoints.csv", [checkpoint])


def infer(args, rows, output):
    import torch
    from torch.utils.data import DataLoader
    from .training_core import seed_everything

    seed_everything(args.seed)
    model = model_for(args.model)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval()
    region = dict(zip(VIEWS, REGIONS, strict=True)).get(args.view, args.view)
    test_view = evaluation_view(args)
    predictions = []
    with torch.inference_mode():
        for split in SETS:
            data = Examples(rows, split, test_view, args.size)
            for x, y, ids in DataLoader(data, batch_size=32, shuffle=False):
                logits = model(x.cuda()).cpu()
                check(logits.dtype == torch.float32 and logits.shape == (len(ids), 2)
                      and torch.isfinite(logits).all(), "Invalid evaluation logits")
                for i, t, (empty, loaded) in zip(ids, y.tolist(), logits.tolist(), strict=True):
                    predictions.append(dict(split=split, image_id=i, architecture=args.model,
                                            seed=args.seed, resolution=args.size, region=region,
                                            prediction=decision(empty, loaded), label=t,
                                            logit_empty=empty, logit_loaded=loaded))
    check(len(predictions) == 541, "Incomplete evaluation")
    if getattr(args, "test_view", None) is not None:
        crossed_export(args, rows, predictions, output)
    write(output / "predictions.csv", predictions)
    print("Evaluated one selected checkpoint on A test and B416.")


def run(args):
    training = args.command == "train"
    if args.size == 448 and args.model != "resnet50":
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    torch.set_num_threads(4)
    check(torch.cuda.is_available(), "Model execution requires compatible CUDA hardware")
    if training:
        recipe(args)
        check(sha(args.weights) == args.sha256, "Weight digest mismatch")
    else:
        check_selection(args, json.loads(args.selection.read_text(encoding="utf-8")))
    rows = image_records(args.cases, args.images, expected=DEVELOPMENT if training else SETS)
    output = fresh(args.output, args.images)
    (train if training else infer)(args, rows, output)
