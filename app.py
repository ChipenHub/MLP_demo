from time import perf_counter
from evaluation import evaluate_page
from base64 import b64encode
from pathlib import Path
from io import BytesIO
from html import escape

import altair as alt

import numpy as np
import pandas as pd
import streamlit as st
import torch

from train import DATA, TARGET, fit, split_rows


st.set_page_config(page_title="DeepLearn Studio · 神经网络训练台", layout="wide")
s = st.session_state
MAX_HIDDEN_LAYERS = 8
WIDTH_KEYS = tuple(f"width{i}" for i in range(MAX_HIDDEN_LAYERS))
DEMO = "内置演示"
CUSTOM = "实际操作"
s.setdefault("active_entry", CUSTOM if s.get("cfg0", {}).get("uploaded") else DEMO)
s.setdefault("step", 0)
s.setdefault("unlocked", max([s.step] + [i + 1 for i in range(3) if f"cfg{i}" in s]))
titles = ["数据导入", "数据划分", "网络配置", "模型训练", "评估和预测"]


def invalidate(step):
    s.unlocked = min(s.unlocked, step)
    for i in range(step + 1, 4):
        for prefix in ("cfg", "sig", "draft"):
            s.pop(f"{prefix}{i}", None)
    s.pop("result", None)


def navigate(destination):
    if destination == s.step or destination > s.unlocked:
        return
    keys = {1: ("tr", "va", "seed"), 2: ("depth", *WIDTH_KEYS),
            3: ("epochs", "lr")}
    for key in keys.get(s.step, ()):
        if key in s:
            s.setdefault(f"draft{s.step}", {})[key] = s[key]
    for key, value in s.get(f"draft{destination}", {}).items():
        s[key] = value
    s.step = destination


def commit(step, signature, value):
    if s.get(f"sig{step}") != signature:
        invalidate(step)
    s[f"sig{step}"] = signature
    s[f"cfg{step}"] = value
    s.unlocked = max(s.unlocked, step + 1)
    navigate(step + 1)


def data_editor():
    previous = s.get("cfg0", {})
    uploaded = s.entry == CUSTOM
    if uploaded:
        st.file_uploader("上传数值回归数据（CSV，UTF-8 或 GBK）", type=["csv"],
                         key="csv_file", on_change=replace_csv)
        if "csv_source" not in s:
            preview_panel.info("上传 CSV 后，可在这里预览数据并选择预测目标。")
            return
        name, blob = s.csv_source
        if not name.lower().endswith(".csv"):
            st.error("请选择 .csv 文件。")
            return
    else:
        st.caption("房价预测 · 内置模拟样本")
        blob, name = DATA.read_bytes(), DATA.name
    try:
        try:
            table = pd.read_csv(BytesIO(blob))
        except UnicodeDecodeError:
            table = pd.read_csv(BytesIO(blob), encoding="gb18030")
    except (ValueError, UnicodeError) as err:
        st.error(f"无法读取 CSV：{err}")
        return
    with preview_panel:
        st.subheader("数据预览")
        st.caption(f"{name}　·　{len(table)} 行　·　{len(table.columns)} 列")
        st.dataframe(table.head(8), hide_index=True, width="stretch")
    cols = table.columns.tolist()
    if len(cols) < 2:
        st.warning("至少需要两列，分别用于输入和预测目标。")
        return
    same = blob == previous.get("blob")
    default_target = previous["target"] if same else (TARGET if TARGET in cols else cols[-1])
    target = st.selectbox("预测目标", cols, index=cols.index(default_target), key="target_field", on_change=invalidate, args=(0,))
    options = [c for c in cols if c != target]
    default_features = previous["features"] if same else options
    if any(c not in options for c in s.get("feature_fields", [])):
        s.feature_fields = [c for c in s.feature_fields if c in options]
    features = st.multiselect("输入特征", options, key="feature_fields", default=[c for c in default_features if c in options], on_change=invalidate, args=(0,))
    numeric = table[features + [target]].apply(pd.to_numeric, errors="coerce")
    clean = numeric.replace([np.inf, -np.inf], np.nan).dropna()
    removed = len(table) - len(clean)
    st.caption(f"原始 {len(table)} 行 · 有效 {len(clean)} 行 · 缺失或非数值 {removed} 行")
    agreed = not removed or st.checkbox(f"删除这 {removed} 行后训练", key="drop_missing", value=same and previous.get("removed") == removed, on_change=invalidate, args=(0,))
    valid = bool(features) and len(clean) >= 3 and agreed
    if len(clean) < 3:
        st.warning("所选列至少需要三行有效数值，请调整字段或文件。")
    config = dict(name=name, blob=blob, target=target, features=features, uploaded=uploaded,
                  removed=removed, clean=clean)
    signature = (name, blob, target, tuple(features), uploaded)
    st.button("确认数据，进入划分", disabled=not valid, type="primary",
              on_click=commit, args=(0, signature, config))

    if not uploaded:
        st.button("使用默认配置进入训练", disabled=not valid, on_click=demo_preset, args=(signature, config))


def demo_preset(signature, config):
    commit(0, signature, config)
    ids = split_rows(len(config["clean"]), 70, 15, 42)
    commit(1, (70,15,42), dict(tr=70, va=15, seed=42, ids=ids, counts=list(map(len, ids))))
    widths = [len(config["features"]), 32, 16, 1]
    commit(2, tuple(widths), dict(widths=widths, structure=" → ".join(map(str,widths)),
                                  params=sum((a+1)*b for a,b in zip(widths,widths[1:]))))


def replace_csv():
    invalidate(0)
    for k in ("csv_source","cfg0","sig0","target_field","feature_fields","drop_missing"):
        s.pop(k,None)
    file = s.get("csv_file")
    if file is not None:
        s.csv_source = (file.name,file.getvalue())


def switch_entry():
    keys = ["step","unlocked","result","csv_source","target_field","feature_fields","drop_missing",
            "tr","va","seed","depth",*WIDTH_KEYS,"epochs","lr"]
    keys += [f"{prefix}{i}" for prefix in ("cfg","sig","draft") for i in range(4)]
    workspaces = s.setdefault("entry_states", {})
    workspaces[s.active_entry] = {k:s[k] for k in keys if k in s}
    for k in keys + ["csv_file"]:
        s.pop(k,None)
    s.update(workspaces.get(s.entry, {"step":0,"unlocked":0}))
    s.active_entry = s.entry


def split_editor():
    n = len(s.cfg0["clean"])
    old = s.get("cfg1", {})
    a, b, c = st.columns(3)
    tr = a.number_input("训练集（%）",1,98,old.get("tr",70),key="tr",on_change=invalidate,args=(1,))
    va = b.number_input("验证集（%）",1,98,old.get("va",15),key="va",on_change=invalidate,args=(1,))
    seed = c.number_input("随机种子",0,2147483647,old.get("seed",42),key="seed",on_change=invalidate,args=(1,))
    if tr + va >= 100:
        st.warning("请为测试集保留至少 1%。")
        return
    ids = split_rows(n,tr,va,seed)
    counts = list(map(len, ids))
    preview_panel.subheader("样本分布")
    preview_panel.bar_chart(pd.Series(counts, index=["训练集", "验证集", "测试集"], name="样本数"), horizontal=True, color="#0969bb", height=210)
    st.info(f"训练 {counts[0]} 行　·　验证 {counts[1]} 行　·　测试 {counts[2]} 行")
    if min(counts) == 0:
        st.warning("当前划分有空集，请调整比例。")
    config = dict(ids=ids, tr=tr, va=va, seed=seed, counts=counts)
    st.button("确认划分，进入建模", type="primary", disabled=min(counts) == 0,
              on_click=commit, args=(1, (tr, va, seed), config))


def network_editor():
    old = s.get("cfg2", {}).get("widths", [0,32,16,1])[1:-1]
    depth = st.select_slider("隐藏层数量", list(range(1, MAX_HIDDEN_LAYERS + 1)), value=len(old), key="depth", on_change=invalidate, args=(2,))
    widths = [len(s.cfg0["features"])]
    for i in range(depth):
        if i % 2 == 0:
            columns = st.columns(2)
        col = columns[i % 2]
        widths.append(col.number_input(f"隐藏层 {i+1} · 神经元", 1, 256, old[i] if i < len(old) else 16, key=f"width{i}", on_change=invalidate, args=(2,)))
    widths.append(1)
    params = sum((a + 1) * b for a, b in zip(widths, widths[1:]))
    structure = " → ".join(map(str, widths))
    st.info(f"{structure}　｜　{params:,} 个参数　｜　ReLU")
    with preview_panel:
        topology(widths)
    config = dict(widths=widths, params=params, structure=structure)
    st.button("确认网络，进入训练", type="primary",
              on_click=commit, args=(2, tuple(widths), config))


def loss_frame(history):
    return pd.DataFrame(history, columns=["轮次", "训练损失", "验证损失"]).set_index("轮次")


def training():
    cfg = s.cfg2
    st.subheader("神经网络结构（MLP）")
    rows([("隐藏层结构", cfg["structure"]), ("网络参数量", f"{cfg['params']:,}"), ("激活函数", "ReLU")])
    st.subheader("训练参数配置")
    a, b = st.columns(2)
    epochs = a.number_input("训练轮数", 1, 1000, 150, key="epochs")
    lr = b.number_input("学习率", 0.00001, 0.1, 0.001, step=0.0001, format="%.5f", key="lr")
    rows([("优化器", "Adam"), ("Batch Size", "32"), ("损失函数", "MSELoss")])
    start = st.button("开始训练", type="primary", width="stretch")
    with preview_panel:
        with st.container(key="topology_card"):
            topology(s.cfg2["widths"])
        loss_panel = st.container(key="loss_card")
        loss_panel.subheader("训练集与验证集 Loss 收敛曲线")
        if not start and "result" not in s:
            loss_panel.caption("等待训练 · 开始后显示逐轮损失")
    if start:
        s.pop("result", None)
        s.unlocked = 3
        render_time = 0.0
        progress = loss_panel.progress(0)
        live = loss_panel.empty()

        def update(history):
            nonlocal render_time
            tick = perf_counter()
            epoch = len(history)
            if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 40) == 0:
                progress.progress(epoch / epochs, text=f"训练中 · {epoch} / {epochs} 轮")
                live.altair_chart(loss_chart(history), use_container_width=True)
            render_time += perf_counter()-tick

        data = s.cfg0
        table = data["clean"]
        x = torch.tensor(table[data["features"]].to_numpy(), dtype=torch.float32)
        y = torch.tensor(table[[data["target"]]].to_numpy(), dtype=torch.float32)
        split = s.cfg1
        torch.manual_seed(split["seed"])
        torch.set_num_threads(1)
        try:
            started = perf_counter()
            _, state, history, predictions = fit(x, y, split["ids"], data["features"],
                                                  s.cfg2["widths"], epochs, lr, update)
            train_seconds = perf_counter()-started-render_time
        except ValueError as err:
            st.error(str(err))
            return
        finally:
            progress.empty()
            live.empty()
        truth = y[split["ids"][2]]
        comparison = pd.DataFrame({"实际值": truth.flatten().tolist(), "预测值": predictions.flatten().tolist()})
        s.result = dict(history=history, best=state["epoch"], mae= (truth-predictions).abs().mean().item(),
                        comparison=comparison, epochs=epochs, lr=lr)
        config = {"网络结构":cfg["widths"],"激活函数":"ReLU","优化器":"Adam","批大小":32,
                  "学习率":lr,"训练轮数":epochs,"最佳轮次":state["epoch"],"随机种子":split["seed"],
                  "数据文件":data["name"],"数据划分（%）":[split["tr"],split["va"],100-split["tr"]-split["va"]],
                  "样本数":split["counts"],"输入特征":data["features"],"预测目标":data["target"]}
        s.result["record"] = dict(state=state,config=config,seconds=train_seconds)
        s.unlocked = 4
    if "result" in s:
        r = s.result
        curve, stats = loss_panel.columns([2.6, 1])
        curve.altair_chart(loss_chart(r["history"], r["best"]), use_container_width=True)
        with stats:
            rows([("训练轮数", str(r["epochs"])), ("Train Loss", f"{r['history'][-1][1]:.4f}"),
                  ("Val Loss", f"{r['history'][-1][2]:.4f}"), ("最佳轮次", str(r["best"])),
                  ("测试 MAE", format(r["mae"], ".4f"))])
        if "record" in r:
            st.button("进入评估和预测", type="primary", on_click=navigate,args=(4,))
        else:
            st.info("请重新训练一次以生成可保存的模型。")


def topology(widths):
    st.subheader("神经网络结构可视化")
    st.caption(" → ".join(map(str, widths)) + "　 ·　全连接 MLP")
    layers = []
    markup = []
    for i, width in enumerate(widths):
        x = 83 + 470 * i / (len(widths) - 1)
        count = min(width, 6)
        nodes = [(x, 78 + (j - (count - 1) / 2) * 19) for j in range(count)]
        layers.append(nodes)
        label = "Input" if i == 0 else "Output" if i == len(widths)-1 else f"Hidden {i}"
        if len(widths) > 6 and 0 < i < len(widths)-1:
            label = f"H{i}"
        markup.append(f'<text x="{x}" y="158" text-anchor="middle" fill="#30465c">{label} ({width})</text>')
    labels = {"area_m2":"面积 (㎡)", "age_years":"楼龄 (年)", "rooms":"房间数", "metro_km":"距地铁 (km)"}
    for name, (x, y) in zip(s.cfg0["features"], layers[0]):
        text = labels.get(name, name) if not s.cfg0["uploaded"] else name
        markup.append(f'<text x="{x-10}" y="{y+4}" text-anchor="end" fill="#666" font-size="10"><title>{escape(name)}</title>{escape(text[:12])}</text>')
    for left, right in zip(layers, layers[1:]):
        for x, y in left:
            for u, v in right:
                markup.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="#c9dbea" stroke-width="1"/>')
    for layer in layers:
        for x, y in layer:
            markup.append(f'<circle cx="{x}" cy="{y}" r="5.7" stroke="#0874be" stroke-width="1.6" fill="white"/>')
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 178" style="font:12px Arial,Microsoft YaHei,sans-serif">' + "".join(markup) + "</svg>"
    encoded = b64encode(svg.encode("utf8")).decode("ascii")
    st.html(f'<img alt="神经网络层级连接示意图" style="display:block;width:100%;height:190px" src="data:image/svg+xml;base64,{encoded}">')
    st.caption("每层最多展示 6 个节点，括号内为实际神经元数量。")


def loss_chart(history, best=None):
    frame = loss_frame(history).reset_index().melt("轮次", var_name="数据集", value_name="损失")
    chart = alt.Chart(frame).mark_line(strokeWidth=2).encode(
        x=alt.X("轮次:Q", title="Epoch"), y="损失:Q",
        color=alt.Color("数据集:N", scale=alt.Scale(domain=["训练损失","验证损失"], range=["#076cc2","#5998cb"]),
                        legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("数据集:N", legend=None),
        tooltip=["轮次", "数据集", "损失"])
    if best is not None:
        mark = alt.Chart(pd.DataFrame({"轮次":[best], "损失":[history[best-1][2]]})).mark_point(
            size=55, color="#173f69", filled=True).encode(x="轮次:Q", y="损失:Q", tooltip=["轮次","损失"])
        chart = chart + mark
    return chart.properties(height=145).configure_axis(labelFont="Arial", titleFont="Arial", labelColor="#476883", gridColor="#e4eef7", titleColor="#355670").configure_view(stroke=None)


def rows(items):
    content = "".join(f"<div><span>{escape(k)}</span><b>{escape(v)}</b></div>" for k, v in items)
    st.html(f'<div class="facts">{content}</div>')


st.html(Path(__file__).with_name("studio.css").read_text(encoding="utf8"))
st.radio("工作模式", [DEMO,CUSTOM], index=int(s.active_entry == CUSTOM), key="entry", horizontal=True, on_change=switch_entry)
headings = ["数据导入与字段配置", "数据分析与样本划分", "神经网络配置与可视化", "模型训练", "多模型评估和交互预测"]
english = ["DATA IMPORT", "DATA ANALYSIS & PARTITION", "NEURAL NETWORK CONFIGURATION", "MODEL TRAINING", "MODEL EVALUATION & PREDICTION"]
descriptions = ["选择结构化数据，预览样本并指定输入特征与预测目标。",
                "设置训练集、验证集与测试集比例，查看样本分布。",
                "配置 MLP 网络层级与神经元数量，查看网络拓扑结构。",
                "查看 MLP 网络结构与训练参数，观察训练集和验证集的收敛过程。","对比同一测试集上的模型表现，输入特征进行单样本预测。"]
st.html(f'<header class="chapter"><small>{s.step+1:02} / {english[s.step]}</small><h1>{headings[s.step]}</h1><p>{descriptions[s.step]}</p></header>')
data = s.get("cfg0") if s.step > 0 else None
with st.container(key="studio"):
    with st.container(key="toolbar"):
        brand, *tabs, info = st.columns([1.5, 1, 1, 1, 1, 1.3, 1.6], gap="small", vertical_alignment="center")
        brand.html('<div class="brand"><i></i>DeepLearn Studio</div>')
        for i, title in enumerate(titles):
            tabs[i].button(f"{i+1}．{title}", key=f"nav{i}", disabled=i > s.unlocked,
                           type="primary" if i == s.step else "secondary",
                           on_click=navigate, args=(i,))
        context = f"{data['name']} · {len(data['clean'])} 行 · 回归任务" if data else ("房价预测" if s.entry == DEMO else "自定义 CSV · 数值回归")
        info.html(f'<div class="context">{escape(context)}</div>')
    left, right = st.columns([1.8, 1] if s.step == 4 else [1, 2], gap="small")
    preview_panel = right.container(key="preview")
    with left.container(key="settings"):
        if data:
            st.caption("输入特征　" + "、".join(data["features"]) + "　｜　目标　" + data["target"])
        if s.step >= 2:
            split = s.cfg1
            st.caption(f"数据划分　种子 {split['seed']}　·　{' / '.join(map(str,split['counts']))} 行")
        if s.step < 3:
            st.subheader(["数据导入设置", "数据划分设置", "神经网络结构（MLP）"][s.step])
        if s.step == 4:
            evaluate_page(s, preview_panel)
        else:
            [data_editor, split_editor, network_editor, training][s.step]()

