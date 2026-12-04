# ==============================================================================
# File: config/train_classifier.py
# Purpose: Train Stage 2 Classifier on ground-truth crops (crops/train, crops/val)
#          Fully dynamic to any taxonomy JSON configuration.
#
# 2026-12-04  Species head trained as p(species | genus): its cross-entropy is
#             computed only over the TRUE genus's species slots (other slots
#             masked to -inf), so it learns exactly the conditional that the
#             cascade's genus-conditioned decoding and the calibration use.
#             Genus-only boxes (species_id -100: cancer_sp, henricia,
#             sclerasterias) train the genus head only. Validation reports
#             genus accuracy, species accuracy given the true genus, and
#             end-to-end leaf accuracy (macro over leaves, so rare taxa count);
#             the best checkpoint is chosen on macro leaf accuracy by default.
#             --class_balance sqrt samples crops with weight 1/sqrt(n_leaf).
# ==============================================================================

import argparse
import json
import os
from pathlib import Path
from PIL import Image

from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import timm

# parse_taxonomy_config now lives in taxonomy_utils.py so every script (this
# one, eval_two_stage_predictions.py, eval_yolo_detections_hung_multi.py)
# shares one implementation instead of each keeping its own copy that can
# drift out of sync. Re-imported here under the same name so existing
# `from train_classifier import parse_taxonomy_config` calls keep working.
from taxonomy_utils import parse_taxonomy_config

torch.multiprocessing.set_sharing_strategy('file_system')


class TaxonomicCropDataset(Dataset):
    def __init__(self, root_dir: Path, taxonomy_config: dict, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []

        classes = taxonomy_config.get("classes", {})
        for class_id, info in classes.items():
            folder_name = info["name"]
            folder_path = self.root_dir / folder_name
            
            if not folder_path.exists():
                continue

            genus_id = info["genus_id"]
            species_id = info["species_id"]

            for img_path in folder_path.glob("*.png"):
                self.samples.append((
                    str(img_path),
                    torch.tensor(genus_id, dtype=torch.long),
                    torch.tensor(species_id, dtype=torch.long)
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, genus_target, species_target = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, genus_target, species_target


class HierarchicalTaxonomicClassifier(nn.Module):
    def __init__(self, backbone_name: str, num_genera: int, num_species: int, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        in_features = self.backbone.num_features

        self.genus_head = nn.Linear(in_features, num_genera)
        self.species_head = nn.Linear(in_features, num_species)

    def forward(self, x):
        feats = self.backbone(x)
        genus_logits = self.genus_head(feats)
        species_logits = self.species_head(feats)
        return genus_logits, species_logits


def genus_species_mask(taxonomy_config: dict, num_genera: int, num_species: int) -> torch.Tensor:
    """[num_genera, num_species] bool: True where a species slot belongs to a genus.
    Genus-only classes (species_id -100) contribute no slot."""
    mask = torch.zeros(num_genera, num_species, dtype=torch.bool)
    for info in taxonomy_config.get("classes", {}).values():
        g, sp = int(info["genus_id"]), int(info.get("species_id", -100))
        if sp >= 0:
            mask[g, sp] = True
    return mask


def conditional_species_logits(species_logits, genus_ids, mask):
    """Species logits with every slot outside the given genus set to -inf,
    so a softmax over them is p(species | that genus)."""
    allowed = mask.to(species_logits.device)[genus_ids]            # [B, num_species]
    return species_logits.masked_fill(~allowed, float("-inf"))


class ConditionalHierarchicalLoss(nn.Module):
    """Genus cross-entropy + species cross-entropy within the true genus.

    Samples whose species target is -100 (genus-only labels), or whose true
    genus has a single species slot (nothing to choose), add no species loss.
    """
    def __init__(self, mask: torch.Tensor, ignore_species_idx: int = -100):
        super().__init__()
        self.mask = mask
        self.ignore_species_idx = ignore_species_idx
        self.genus_criterion = nn.CrossEntropyLoss()
        self.species_criterion = nn.CrossEntropyLoss(reduction="sum")

    def forward(self, genus_logits, species_logits, genus_targets, species_targets):
        loss_genus = self.genus_criterion(genus_logits, genus_targets)
        n_slots = self.mask.to(genus_targets.device)[genus_targets].sum(dim=1)
        valid = (species_targets != self.ignore_species_idx) & (n_slots > 1)
        if valid.any():
            cond = conditional_species_logits(species_logits[valid], genus_targets[valid], self.mask)
            loss_species = self.species_criterion(cond, species_targets[valid]) / valid.sum()
        else:
            loss_species = torch.zeros((), device=genus_logits.device)
        return loss_genus + loss_species


class MaskedHierarchicalLoss(nn.Module):
    def __init__(self, ignore_species_idx: int = -100):
        super().__init__()
        self.ignore_species_idx = ignore_species_idx
        self.genus_criterion = nn.CrossEntropyLoss()
        self.species_criterion = nn.CrossEntropyLoss(ignore_index=ignore_species_idx, reduction='sum')

    def forward(self, genus_logits, species_logits, genus_targets, species_targets):
        loss_genus = self.genus_criterion(genus_logits, genus_targets)
        valid_mask = (species_targets != self.ignore_species_idx)
        n_valid = valid_mask.sum().item()

        if n_valid > 0:
            loss_species = self.species_criterion(species_logits, species_targets) / n_valid
        else:
            loss_species = torch.tensor(0.0, device=genus_logits.device)

        return loss_genus + loss_species


def get_transforms(img_size: int = 224, is_train: bool = True):
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for images, genus_targets, species_targets in loader:
        images, genus_targets, species_targets = images.to(device), genus_targets.to(device), species_targets.to(device)

        optimizer.zero_grad()
        genus_logits, species_logits = model(images)
        loss = criterion(genus_logits, species_logits, genus_targets, species_targets)
        
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


def leaf_of(genus_id: int, species_id: int):
    """The finest label a box carries: (genus, species) or (genus, None)."""
    return (int(genus_id), int(species_id) if int(species_id) >= 0 else None)


def decode(genus_logits, species_logits, mask):
    """Genus-conditioned decoding: top genus, then top species within it
    (None when that genus has no species slot)."""
    g = genus_logits.argmax(dim=1)
    cond = conditional_species_logits(species_logits, g, mask)
    has_slot = mask.to(g.device)[g].any(dim=1)
    sp = torch.where(has_slot, cond.argmax(dim=1), torch.full_like(g, -100))
    return g, sp


@torch.no_grad()
def evaluate(model, loader, criterion, device, mask):
    """Loss, genus accuracy, species accuracy given the true genus, and
    end-to-end leaf accuracy (micro and macro over leaves)."""
    model.eval()
    running_loss = 0.0
    genus_ok = genus_n = 0
    cond_ok = cond_n = 0
    leaf_hits, leaf_counts = Counter(), Counter()

    for images, genus_targets, species_targets in loader:
        images, genus_targets, species_targets = images.to(device), genus_targets.to(device), species_targets.to(device)
        genus_logits, species_logits = model(images)
        running_loss += criterion(genus_logits, species_logits, genus_targets, species_targets).item() * images.size(0)

        genus_ok += (genus_logits.argmax(dim=1) == genus_targets).sum().item()
        genus_n += genus_targets.numel()

        valid = species_targets != -100
        if valid.any():
            cond = conditional_species_logits(species_logits[valid], genus_targets[valid], mask)
            cond_ok += (cond.argmax(dim=1) == species_targets[valid]).sum().item()
            cond_n += valid.sum().item()

        g_pred, sp_pred = decode(genus_logits, species_logits, mask)
        for gt_g, gt_s, pg, ps in zip(genus_targets.tolist(), species_targets.tolist(),
                                      g_pred.tolist(), sp_pred.tolist()):
            truth = leaf_of(gt_g, gt_s)
            # a genus-only truth is matched at genus level; a species truth needs both
            hit = (pg == truth[0]) and (truth[1] is None or ps == truth[1])
            leaf_counts[truth] += 1
            leaf_hits[truth] += int(hit)

    per_leaf = {k: leaf_hits[k] / leaf_counts[k] for k in leaf_counts}
    return {
        "loss": running_loss / len(loader.dataset),
        "genus_acc": genus_ok / genus_n if genus_n else 0.0,
        "species_given_genus_acc": cond_ok / cond_n if cond_n else 0.0,
        "leaf_acc": sum(leaf_hits.values()) / sum(leaf_counts.values()) if leaf_counts else 0.0,
        "leaf_macro_acc": sum(per_leaf.values()) / len(per_leaf) if per_leaf else 0.0,
        "per_leaf": per_leaf,
    }


def balanced_sampler(dataset, mode: str):
    """None, or a sampler drawing each crop with weight 1/sqrt(size of its leaf)."""
    if mode == "none":
        return None
    leaves = [leaf_of(int(g), int(s)) for _, g, s in dataset.samples]
    counts = Counter(leaves)
    weights = [1.0 / counts[l] ** 0.5 for l in leaves]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def main():
    parser = argparse.ArgumentParser(description="Train Stage 2 Classifier")
    parser.add_argument("--crop_dir", required=True)
    parser.add_argument("--taxonomy_json", required=True)
    parser.add_argument("--backbone", default="convnext_tiny")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--out_weights", required=True)
    parser.add_argument("--class_balance", choices=["none", "sqrt"], default="none",
                        help="sqrt: sample crops with weight 1/sqrt(crops of their leaf label)")
    parser.add_argument("--select_on", choices=["leaf_macro_acc", "leaf_acc", "species_given_genus_acc"],
                        default="leaf_macro_acc", help="validation metric that picks the saved checkpoint")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    with open(args.taxonomy_json, "r") as f:
        taxonomy_config = json.load(f)

    genus_id_map, species_id_map = parse_taxonomy_config(taxonomy_config)
    num_genera, num_species = len(genus_id_map), len(species_id_map)

    print(f"\n================ TAXONOMY INITIALIZATION ================")
    print(f"Dataset Name    : {taxonomy_config.get('dataset_name', 'Taxa')}")
    print(f"Genera Head     : {num_genera} classes ({list(genus_id_map.values())})")
    print(f"Species Head    : {num_species} classes ({list(species_id_map.values())})")
    print(f"=========================================================\n")

    train_dataset = TaxonomicCropDataset(Path(args.crop_dir) / "train", taxonomy_config, get_transforms(224, is_train=True))
    val_dataset = TaxonomicCropDataset(Path(args.crop_dir) / "val", taxonomy_config, get_transforms(224, is_train=False))

    sampler = balanced_sampler(train_dataset, args.class_balance)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = HierarchicalTaxonomicClassifier(backbone_name=args.backbone, num_genera=num_genera, num_species=num_species).to(device)
    mask = genus_species_mask(taxonomy_config, num_genera, num_species)
    criterion = ConditionalHierarchicalLoss(mask, ignore_species_idx=-100)
    leaf_counts = Counter(leaf_of(int(g), int(sp)) for _, g, sp in train_dataset.samples)
    print("Train crops per leaf: " + ", ".join(
        f"{genus_id_map[g]}{'/' + species_id_map[sp] if sp is not None else ' (genus only)'}: {n}"
        for (g, sp), n in sorted(leaf_counts.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1]))))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    print(f"Training Stage 2 ({args.backbone}) on {len(train_dataset)} crops | Val: {len(val_dataset)} crops")

    best_score = -1.0
    Path(args.out_weights).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        m = evaluate(model, val_loader, criterion, device, mask)

        print(f"Epoch {epoch+1:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {m['loss']:.4f} | "
              f"Genus {m['genus_acc']*100:.2f}% | Species|genus {m['species_given_genus_acc']*100:.2f}% | "
              f"Leaf {m['leaf_acc']*100:.2f}% | Leaf macro {m['leaf_macro_acc']*100:.2f}%")

        if m[args.select_on] >= best_score:
            best_score = m[args.select_on]
            torch.save(model.state_dict(), args.out_weights)
            print(f"  --> Saved new best model ({args.select_on} {best_score*100:.2f}%) to {args.out_weights}")
            per_leaf = ", ".join(
                f"{genus_id_map[g]}{'/' + species_id_map[sp] if sp is not None else ''} {acc*100:.1f}%"
                for (g, sp), acc in sorted(m["per_leaf"].items(), key=lambda kv: str(kv[0])))
            print(f"      per leaf: {per_leaf}")

    print("Stage 2 Training Complete.")


if __name__ == "__main__":
    main()