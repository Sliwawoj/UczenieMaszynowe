import pandas as pd
import pickle
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
import umtools
from umtools.datasets import load_cats
import torch
import torch.nn as nn
import torch.optim as optim
from umtools.utils import save_image
from umtools.datasets import load_beer
from umtools.datasets import BeerClassificationDataset, BeerLocalizationDataset
from torch.utils.data import DataLoader, random_split, Subset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchmetrics.classification import MulticlassAccuracy
from umtools.datasets import load_beer_test, BeerClassificationDataset
from umtools.models import Localizer, Reinforcer
from umtools.viz import Visualizer, Progress, Game
from torchmetrics.classification import AUROC
from torchmetrics.detection import IntersectionOverUnion
from umtools.utils import to_coco

if torch.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


weights = ConvNeXt_Tiny_Weights.DEFAULT
categories = weights.meta["categories"]
preprocess = weights.transforms()

model = convnext_tiny(weights=weights).eval().to(device)

cats = load_cats()

imgs, labels = cats

target_things = [categories.index(label) for label in labels]
target_indx = torch.tensor(target_things).to(device)

tensor_imgs = torch.tensor(imgs)
tensor_imgs = tensor_imgs.permute(0, 3, 1, 2)

input_imgs = preprocess(tensor_imgs).to(device)

for param in model.parameters():
    param.requires_grad = False

input_imgs.requires_grad = True

optimizer = torch.optim.Adam([input_imgs], lr=0.01)
criterion = nn.CrossEntropyLoss()

for epoch in range(2000):

    simulated_input = umtools.utils.simulate_png(input_imgs, normalized=True)
    output_test = model(simulated_input)
    prediction = output_test.argmax(dim=1)

    optimizer.zero_grad()

    if (prediction == target_indx).all():
        print(f"Sukces w epoce {epoch}!")
        break

    output_learn = model(input_imgs)
    loss = criterion(output_learn, target_indx)

    loss.backward()
    optimizer.step()


not_cats = input_imgs.detach().cpu()

for i in range(len(not_cats)):
    cat = not_cats[i]
    filename = f"not_cat_{i}.png"
    save_image(cat, filename, normalized=True)


beer = load_beer()

transform = A.Compose(
    [
        A.Rotate(limit=90),
        A.RandomCrop(width=224, height=224),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Blur(p=0.1),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ]
)

transform_normalize = A.Compose(
    [A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()]
)


base_model = convnext_tiny(weights=weights).to(device)

dataset = BeerClassificationDataset(beer, transform=transform)

train_split, val_split = random_split(dataset, [0.8, 0.2])

train_set = Subset(
    BeerClassificationDataset(beer, transform=transform), train_split.indices
)
val_set = Subset(
    BeerClassificationDataset(beer, transform=transform_normalize), val_split.indices
)

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
val_loader = DataLoader(val_set, batch_size=32, shuffle=False)

for param in base_model.parameters():
    param.requires_grad = False

base_model.classifier[2] = nn.Linear(in_features=768, out_features=5).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(base_model.classifier.parameters(), lr=0.01)

for param in base_model.classifier.parameters():
    param.requires_grad_(True)

metric = MulticlassAccuracy(num_classes=len(beer.categories)).to(device)

best_val_acc = 0.0
acc_history = []

for epoch in range(25):
    base_model.train()
    running_loss = 0.0

    for imgs, labels in train_loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = base_model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    base_model.eval()

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = base_model(imgs)
            metric.update(outputs, labels)

    val_acc = metric.compute().item()

    if epoch % 3 == 0:
        print(f"Epoch {epoch}: Validation Accuracy = {val_acc:.4f}")
    metric.reset()

    avg_train_loss = running_loss / len(train_loader)
    acc_history.append(val_acc)

with open("clf_acc.pkl", "wb") as f:
    pickle.dump(acc_history, f)

beer_test = load_beer_test()

loader = DataLoader(
    BeerClassificationDataset(beer_test, transform=transform_normalize), batch_size=32
)

all_logits = []
base_model.eval()

# Przywrócona pętla pobierająca predykcje, której brakowało w Twoim wklejeniu
with torch.no_grad():
    for imgs, _ in loader:
        all_logits.append(base_model(imgs.to(device)).cpu())

loc_transform = A.Compose(
    [
        A.Rotate(limit=90),
        A.RandomCrop(width=224, height=224),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Blur(p=0.1),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ],
    bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]),
)


loc_transform_normalize = A.Compose(
    [A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()],
    bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]),
)


# Zabezpieczony zapis
if len(all_logits) > 0:
    pd.to_pickle(torch.cat(all_logits), "clf_preds.pkl")


class BeerLocalizer(Localizer):
    def __init__(self, backbone, class_map, val_transform):
        super().__init__(
            class_map, bbox_format="xyxy", predict_preprocess=val_transform
        )
        self.backbone = backbone
        self.backbone.classifier[2] = nn.Identity()
        self.cls_head = nn.Linear(768, len(class_map))
        self.box_head = nn.Sequential(nn.Linear(768, 4), nn.Sigmoid())
        self.conf_head = nn.Linear(768, 1)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.cls_head(features)
        bbox = self.box_head(features)
        conf = self.conf_head(features)
        return logits, bbox, conf


loc_base_dataset = BeerLocalizationDataset(beer)
loc_train_split, loc_val_split = random_split(loc_base_dataset, [0.8, 0.2])

loc_train_set = Subset(
    BeerLocalizationDataset(beer, transform=loc_transform), loc_train_split.indices
)
loc_val_set = Subset(
    BeerLocalizationDataset(beer, transform=loc_transform_normalize),
    loc_val_split.indices,
)

loc_train_loader = DataLoader(loc_train_set, batch_size=32, shuffle=True)
loc_val_loader = DataLoader(loc_val_set, batch_size=32, shuffle=False)

backbone_loc = convnext_tiny(weights=weights).to(device)
for param in backbone_loc.parameters():
    param.requires_grad_(False)

loc_model = BeerLocalizer(backbone_loc, beer.categories, transform_normalize).to(device)

optimizer_loc = optim.Adam(
    [
        *loc_model.cls_head.parameters(),
        *loc_model.box_head.parameters(),
        *loc_model.conf_head.parameters(),
    ],
    lr=0.001,
)

cls_criterion = nn.CrossEntropyLoss()
box_criterion = nn.MSELoss()
conf_criterion = nn.BCEWithLogitsLoss()

acc_metric_loc = MulticlassAccuracy(num_classes=len(beer.categories)).to(device)
iou_metric = IntersectionOverUnion().to(device)
auroc_metric = AUROC(task="binary").to(device)

loc_metrics = []

for epoch in range(25):
    loc_model.train()
    for imgs, targets in loc_train_loader:
        imgs = imgs.to(device)
        labels = targets["class_id"].to(device)
        boxes = targets["bbox"].to(device)

        optimizer_loc.zero_grad()
        logits, pred_box, conf = loc_model(imgs)

        is_positive = labels >= 0
        loss_conf = conf_criterion(conf, is_positive.float().unsqueeze(1))

        loss_cls = 0
        loss_box = 0
        if is_positive.any():
            loss_cls = cls_criterion(logits[is_positive], labels[is_positive])
            loss_box = box_criterion(pred_box[is_positive], boxes[is_positive])

        total_loss = loss_cls + loss_box + loss_conf
        total_loss.backward()
        optimizer_loc.step()

    loc_model.eval()
    with torch.no_grad():
        for imgs, targets in loc_val_loader:
            imgs = imgs.to(device)
            labels = targets["class_id"].to(device)
            boxes = targets["bbox"].to(device)

            logits, pred_box, conf = loc_model(imgs)
            pred_box.clamp_(0, 1)

            pred_labels = logits.argmax(1)
            scores = conf.sigmoid().squeeze(1)
            is_positive = labels >= 0

            if is_positive.any():
                acc_metric_loc.update(pred_labels[is_positive], labels[is_positive])

            iou_metric.update(
                to_coco(pred_box, pred_labels, is_positive, scores=scores),
                to_coco(boxes, labels, is_positive),
            )
            auroc_metric.update(scores, is_positive.float())

    try:
        val_acc = acc_metric_loc.compute().item()
    except:
        val_acc = 0.0

    val_iou = iou_metric.compute()["iou"].item()
    val_auroc = auroc_metric.compute().item()

    acc_metric_loc.reset()
    iou_metric.reset()
    auroc_metric.reset()

    loc_metrics.append({"Accuracy": val_acc, "IoU": val_iou, "ROCAUC": val_auroc})

with open("loc_metrics.pkl", "wb") as f:
    pickle.dump(loc_metrics, f)

results = loc_model.predict(beer.X[:16], conf_threshold=0.5)
results.save("prediction.png")

# Podmieniony transform na loc_transform_normalize
test_loader_loc = DataLoader(
    BeerLocalizationDataset(beer_test, transform=loc_transform_normalize), batch_size=32
)

all_logits_loc, all_bbox_loc, all_conf_loc = [], [], []
loc_model.eval()
with torch.no_grad():
    for imgs, _ in test_loader_loc:
        logits, bbox, conf = loc_model(imgs.to(device))
        all_logits_loc.append(logits.cpu())
        all_bbox_loc.append(bbox.cpu())
        all_conf_loc.append(conf.cpu())

# Zabezpieczony zapis z pd.to_pickle
if len(all_logits_loc) > 0:
    pd.to_pickle(
        (torch.cat(all_logits_loc), torch.cat(all_bbox_loc), torch.cat(all_conf_loc)),
        "loc_preds.pkl",
    )


class BreakoutAgent(Reinforcer):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.model = nn.Sequential(
            nn.Flatten(), nn.LazyLinear(128), nn.ReLU(), nn.LazyLinear(self.n_actions)
        )

    def forward(self, x):
        return self.model(x)


agent = BreakoutAgent(
    algorithm="ddqn", gamma=0.99, batch_size=128, eps_decay_horizon=50000
).to(device)

agent.fit(steps=100000, optimizer=torch.optim.Adam, lr=3e-4)

torch.save(agent, "breakout.pt")

rewards = agent.play(n_episodes=1000, fps=0)

with open("rewards.pkl", "wb") as f:
    pickle.dump(rewards, f)

watch = Game(agent)
agent.play(n_episodes=3, watch=watch, fps=10)
watch.save_gif("gamer.gif", fps=10)
