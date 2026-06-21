"""
Step 8: 构建手册图片视觉索引（DINOv2 图嵌入 + dHash），供在线"图到图"检索定位产品/章节。

输出 knowledge_base/image_index.pkl：
  { "model": 模型名,
    "image_ids": [image_id, ...],            # 与 emb/dhash 行对齐
    "emb": np.float32[N,768] (已L2归一化),    # DINOv2 CLS 向量
    "dhash": np.uint64[N],                    # 差值感知哈希（精确/近似命中兜底）
    "id2meta": { image_id: {manual_id, lang, chunk_id} } }  # 图 → 所属手册/语言/章节

运行: PYTHONIOENCODING=utf-8 D:\\anaconda\\envs\\agent\\python.exe scripts/step8_build_image_index.py
"""
import os, sys, glob, json, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HOME", r"C:\Users\Administrator\.cache\huggingface")
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoImageProcessor
from config.settings import IMAGES_DIR, KB_DIR, CHUNKS_FILE

MODEL_NAME = "facebook/dinov2-base"


def load_id2meta():
    """从 data/processed/chunks.json 建 image_id -> {manual_id, lang, chunk_id}（手册图的章节归属）。
    metadata.language 已是规整的 'en'/'zh'，直接用于锚定对应语言索引。"""
    m = {}
    for c in json.load(open(CHUNKS_FILE, encoding="utf-8")):
        md = c.get("metadata", {})
        lang = md.get("language", "")
        for pid in md.get("pic_ids", []):
            if pid not in m:
                m[pid] = {"manual_id": md.get("manual_id", ""), "lang": lang,
                          "chunk_id": md.get("chunk_id", "")}
    return m


def dhash(img, hs=8):
    """差值哈希：缩到 (hs+1)x hs 灰度，逐行相邻比较 → 64bit。对再保存/缩放鲁棒。"""
    g = img.convert("L").resize((hs + 1, hs))
    a = np.asarray(g, dtype=np.int16)
    diff = (a[:, 1:] > a[:, :-1]).flatten()
    bits = 0
    for b in diff:
        bits = (bits << 1) | int(b)
    return np.uint64(bits)


def main():
    t0 = time.time()
    proc = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to("cuda").eval()
    id2meta = load_id2meta()
    print(f"[idx] image->章节 映射: {len(id2meta)} 张被 chunk 引用")

    files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        files += glob.glob(str(IMAGES_DIR / ext))
    files = sorted(set(files))
    print(f"[idx] 待嵌入图片: {len(files)} 张")

    ids, embs, dmap = [], [], {}
    batch_imgs, batch_ids = [], []

    def flush():
        if not batch_imgs:
            return
        x = proc(images=batch_imgs, return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = model(**x)
        v = torch.nn.functional.normalize(o.last_hidden_state[:, 0], dim=-1)
        v = v.cpu().numpy().astype("float32")
        for i, iid in enumerate(batch_ids):
            ids.append(iid)
            embs.append(v[i])
        batch_imgs.clear()
        batch_ids.clear()

    for f in files:
        iid = os.path.splitext(os.path.basename(f))[0]
        try:
            im = Image.open(f).convert("RGB")
        except Exception as e:
            print(f"[idx] 跳过损坏图 {iid}: {e}")
            continue
        dmap[iid] = dhash(im)
        batch_imgs.append(im)
        batch_ids.append(iid)
        if len(batch_imgs) >= 32:
            flush()
    flush()

    emb = np.vstack(embs).astype("float32")
    dh = np.array([dmap[i] for i in ids], dtype=np.uint64)
    out = {"model": MODEL_NAME, "image_ids": ids, "emb": emb, "dhash": dh, "id2meta": id2meta}
    path = KB_DIR / "image_index.pkl"
    pickle.dump(out, open(path, "wb"))
    mapped = sum(1 for i in ids if i in id2meta)
    print(f"[idx] 完成: {len(ids)} 张, emb {emb.shape}, {time.time()-t0:.1f}s -> {path}")
    print(f"[idx] 有手册/章节归属的: {mapped}/{len(ids)}（其余为无 chunk 引用的孤图）")


if __name__ == "__main__":
    main()
