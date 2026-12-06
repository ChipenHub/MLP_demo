"""Read image classification archives in memory and retain supplied partitions."""
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

PARTS = {"train":"train", "test":"test", "val":"val", "valid":"val", "validation":"val"}


def read_images(blob):
    images, labels, groups, errors = [], [], [], []
    try:
        with ZipFile(BytesIO(blob)) as archive:
            entries = []
            for item in archive.infolist():
                path = PurePosixPath(item.filename.replace(chr(92), "/"))
                if any(p.startswith(".") or p == "__MACOSX" for p in path.parts):
                    continue
                if not item.is_dir() and path.suffix.lower() in {".jpg",".jpeg",".png",".bmp",".webp"}:
                    entries.append((item, path.parts))
            if not entries or len(entries) > 20000 or sum(i.file_size for i,_ in entries) > 1024**3:
                raise ValueError("请上传包含 1～20000 张图片、解压后图片总量不超过 1 GB 的 ZIP。")
            paths = [parts for _,parts in entries]
            while min(map(len,paths)) > 2 and len({p[0] for p in paths}) == 1:
                paths = [p[1:] for p in paths]
            for (item,_), path in zip(entries,paths):
                if len(path)==2:
                    group,label = "",path[0]
                elif len(path)==3 and path[0].lower() in PARTS:
                    group,label = PARTS[path[0].lower()],path[1]
                else:
                    raise ValueError("请使用 类别/图片 或 train、valid、test/类别/图片 的一致目录结构。")
                try:
                    if item.file_size > 32*1024**2:
                        raise ValueError()
                    with archive.open(item) as stream, Image.open(stream) as im:
                        if im.width * im.height > 20000000:
                            raise ValueError()
                        pixels = ImageOps.pad(im.convert("L"), (32,32))
                        images.append(np.array(pixels))
                except (OSError, ValueError, Image.DecompressionBombError, BadZipFile):
                    errors.append(item.filename)
                    continue
                labels.append(label)
                groups.append(group)
    except (BadZipFile, RuntimeError, NotImplementedError) as exc:
        raise ValueError("无法读取 ZIP，请检查压缩包是否完整或加密。") from exc
    if len(set(labels)) < 2:
        raise ValueError("至少需要两个包含有效图片的类别。")
    kinds = set(groups)
    if kinds not in ({""},{"train","test"},{"train","val","test"}):
        raise ValueError("划分目录不完整或混用了两种目录结构。")
    for group in kinds:
        if set(l for l,g in zip(labels,groups) if g==group) != set(labels):
            raise ValueError(f"{group} 中的类别与其他集合不一致。")
    images = np.stack(images)
    features = [f"p{i}" for i in range(1024)]
    table = pd.DataFrame(images.reshape(-1,1024),columns=features)
    table["类别"] = labels
    return dict(clean=table,features=features,target="类别",classes=sorted(set(labels)),images=images,
                groups=np.asarray(groups) if kinds!={""} else None, errors=errors)


def class_split(labels, tr, va, seed, groups=None):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    parts = [[],[],[]]
    if groups is not None and "val" in groups:
        return tuple(torch.from_numpy(np.flatnonzero(groups==g)) for g in ("train","val","test"))
    for label in sorted(set(labels)):
        idx = np.flatnonzero(labels==label)
        if groups is not None:
            parts[2].extend(idx[groups[idx]=="test"])
            idx=idx[groups[idx]=="train"]
        idx=rng.permutation(idx)
        n=len(idx)
        if n < (3 if groups is None else 2):
            raise ValueError(f"类别 {label} 样本不足，无法分到每个集合。")
        end=max(1,min(n-(2 if groups is None else 1), round(n*tr/100)))
        middle=max(end+1,min(n-1,round(n*(tr+va)/100))) if groups is None else n
        for dst, chunk in zip(parts,np.split(idx,[end,middle])):
            dst.extend(chunk)
    return tuple(torch.tensor(rng.permutation(p),dtype=torch.long) for p in parts)
