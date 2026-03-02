import torch, clip, faiss, json
from PIL import Image
from tqdm import tqdm
from pathlib import Path



# ---------------- CONFIG ----------------

def load_config():
    cfg = {}
    with open(".config") as f:
        for line in f:
            if "=" in line:
                k, v = line.strip().split("=", 1)
                cfg[k] = v

    root_dirs = [Path(p.strip()) for p in cfg["ROOT_DIRS"].split(",")]

    return {
        "ROOT_DIRS": root_dirs,
        "INDEX_FILE": cfg["INDEX_FILE"],
        "PATHS_FILE": cfg["PATHS_FILE"]
    }

cfg = load_config()
ROOT_DIRS = cfg["ROOT_DIRS"]

INDEX_FILE = Path(cfg["INDEX_FILE"])
PATHS_FILE = Path(cfg["PATHS_FILE"])

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BATCH_SIZE = 32
# EMBED_DIM = 512 for ViT-L/14

device = "cuda" if torch.cuda.is_available() else "cpu"

# model, preprocess = clip.load("ViT-B/32", device=device) # for low end gpu
model, preprocess = clip.load("ViT-L/14", device=device)
# model, preprocess = clip.load("ViT-H/12", device=device)

def scan_images(dirs):
    images = []
    for root in dirs:
        images.extend(
            str(p) for p in root.rglob("*")
            if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file()
        )
    return images


def load_image(path):
    try:
        return preprocess(Image.open(path).convert("RGB"))
    except Exception:
        return None


if __name__ == "__main__":
    image_paths = scan_images(ROOT_DIRS)
    print("Total images:", len(image_paths))

    index = None
    stored_paths = []

    batch_imgs, batch_paths = [], []

    for path in tqdm(image_paths):
        img = load_image(path)
        if img is None:
            continue

        batch_imgs.append(img)
        batch_paths.append(path)

        if len(batch_imgs) == BATCH_SIZE:
            batch = torch.stack(batch_imgs).to(device)
            with torch.no_grad():
                emb = model.encode_image(batch)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            
            if index is None:
                index = faiss.IndexFlatIP(emb.shape[1])

            index.add(emb.cpu().numpy())
            stored_paths.extend(batch_paths)
            batch_imgs.clear()
            batch_paths.clear()

    if batch_imgs:
        batch = torch.stack(batch_imgs).to(device)
        with torch.no_grad():
            emb = model.encode_image(batch)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        index.add(emb.cpu().numpy())
        stored_paths.extend(batch_paths)

    faiss.write_index(index, str(INDEX_FILE))
    with open(PATHS_FILE, "w") as f:
        json.dump(stored_paths, f)

    print("Index size:", index.ntotal)
