"""Same steps as the training notebooks: preprocessing -> U-Net head mask -> crop -> EfficientNet-B0 (5 folds)."""
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F, timm
import segmentation_models_pytorch as smp

MODEL_DIR = Path(__file__).parent / "models"
CLASSES = ["anold-chiari-malformation", "arachnoid-cyst", "cerebellah-hypoplasia", "colphocephaly",
           "encephalocele", "intracranial-hemorrdge", "m-magna", "mild-ventriculomegaly",
           "moderate-ventriculomegaly", "normal", "polencephaly", "severe-ventriculomegaly"]
NAMES = ["Arnold-Chiari malformation", "Arachnoid cyst", "Cerebellar hypoplasia", "Colpocephaly",
         "Encephalocele", "Intracranial hemorrhage", "Mega cisterna magna", "Mild ventriculomegaly",
         "Moderate ventriculomegaly", "Normal", "Porencephaly", "Severe ventriculomegaly"]
MEAN = np.array((0.485, 0.456, 0.406), np.float32)
STD = np.array((0.229, 0.224, 0.225), np.float32)
CROP_MARGIN, SEG_SIZE, CLS_SIZE = 0.10, 256, 288

# ---------- preprocessing (fetal_brain_preprocessing.ipynb) ----------
def to_gray(img):
    if img.ndim == 2: return img
    return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)

def crop_to_content(g, thresh=15, min_frac=0.2):
    _, m = cv2.threshold(g, thresh, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return g
    x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    return g if w * h < min_frac * g.size else g[y:y+h, x:x+w]

def remove_overlays(g, white_thresh=235, max_frac=0.03):
    mask = (g >= white_thresh).astype(np.uint8) * 255
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 400: clean[lab == i] = 255
    if clean.mean() / 255 > max_frac: return g
    return cv2.inpaint(g, cv2.dilate(clean, np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA)

def resize_pad(g, size=SEG_SIZE):
    h, w = g.shape; s = size / max(h, w)
    g = cv2.resize(g, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    top, left = (size - g.shape[0]) // 2, (size - g.shape[1]) // 2
    return cv2.copyMakeBorder(g, top, size - g.shape[0] - top, left, size - g.shape[1] - left,
                              cv2.BORDER_CONSTANT, value=0)

def preprocess(img):
    g = remove_overlays(crop_to_content(to_gray(img)))
    g = cv2.bilateralFilter(g, d=5, sigmaColor=30, sigmaSpace=5)
    return resize_pad(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g))

def to_tensor(g):
    x = (np.repeat(g[..., None], 3, 2).astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())[None]

# ---------- models ----------
def load_models():
    load = lambda f: torch.load(MODEL_DIR / f, map_location="cpu", weights_only=True)
    unet = smp.Unet("efficientnet-b0", encoder_weights=None, in_channels=3, classes=1)
    unet.load_state_dict(load("unet_effb0_hc18.pt")); unet.eval()
    clfs = []
    for k in range(5):
        m = timm.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=len(CLASSES))
        m.load_state_dict(load(f"effnet_b0_fold{k}.pt")); clfs.append(m.eval())
    return unet, clfs

# ---------- head segmentation + quality check (segmentation notebook) ----------
@torch.no_grad()
def segment(unet, g):
    x = to_tensor(g)
    prob = ((torch.sigmoid(unet(x)) + torch.sigmoid(unet(x.flip(3))).flip(3)) / 2)[0, 0].numpy()
    m = (prob > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1: return np.zeros_like(m), False
    m = (lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    m = np.zeros_like(m); cv2.drawContours(m, cnts, -1, 1, -1)
    c = max(cnts, key=cv2.contourArea)
    solidity = cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1)
    e = np.zeros_like(m)
    if len(c) >= 5: cv2.ellipse(e, cv2.fitEllipse(c), 1, -1)
    eiou = (e & m).sum() / max((e | m).sum(), 1)
    ok = 0.08 <= m.mean() <= 0.90 and solidity > 0.85 and eiou > 0.75 and prob[m > 0].mean() > 0.7
    return m, bool(ok)

def crop_head(g, m):
    k = 2 * int(CROP_MARGIN * SEG_SIZE) + 1
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ys, xs = np.where(m > 0)
    return resize_pad((g * m)[ys.min():ys.max() + 1, xs.min():xs.max() + 1])

# ---------- classification + Grad-CAM ----------
def classify(clfs, crop):
    x = to_tensor(cv2.resize(crop, (CLS_SIZE, CLS_SIZE), interpolation=cv2.INTER_LINEAR))
    with torch.no_grad():
        per_model = torch.stack([(m(x).softmax(1) + m(x.flip(3)).softmax(1))[0] / 2 for m in clfs])
    return per_model.mean(0).numpy(), per_model.argmax(1).tolist()

def gradcam(clfs, crop, cls):
    """Average Grad-CAM of the five models for one class, 0..1, same size as the crop."""
    x = to_tensor(cv2.resize(crop, (CLS_SIZE, CLS_SIZE), interpolation=cv2.INTER_LINEAR))
    total = 0
    for m in clfs:
        store = {}
        h = m.conv_head.register_forward_hook(lambda mod, i, o: store.update(a=o))
        with torch.enable_grad():
            out = m(x.clone().requires_grad_(True))
            grad, = torch.autograd.grad(out[0, cls], store["a"])
        h.remove()
        cam = F.relu((grad.mean((2, 3), keepdim=True) * store["a"]).sum(1, keepdim=True)).detach()
        cam = F.interpolate(cam, size=crop.shape, mode="bilinear")[0, 0]
        total = total + (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return (total / len(clfs)).numpy()

def overlay(crop, cam, alpha=0.4):
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB) + alpha * heat)
