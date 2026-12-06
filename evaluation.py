"""Regression model comparison on a shared split and local experiment storage."""
import hashlib
import json
import sqlite3
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import streamlit as st
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from train import build_model, predict

DATABASE = Path(__file__).resolve().parent / "runs" / "experiments.sqlite3"


def experiment_key(data, split):
    digest = hashlib.sha256(data["blob"])
    digest.update(json.dumps([data["features"], data["target"],split["seed"]]).encode())
    for indices in split["ids"]:
        digest.update(b"|")
        digest.update(indices.numpy().tobytes())
    return digest.hexdigest()


def store(key, name, record):
    DATABASE.parent.mkdir(exist_ok=True)
    payload = BytesIO()
    torch.save(record, payload)
    with sqlite3.connect(DATABASE) as db:
        db.execute("CREATE TABLE IF NOT EXISTS models (scope TEXT, name TEXT, model BLOB, PRIMARY KEY(scope,name))")
        db.execute("INSERT INTO models VALUES (?,?,?)",(key,name,payload.getvalue()))


def saved_records(key):
    if not DATABASE.exists():
        return {}
    with sqlite3.connect(DATABASE) as db:
        return {name:torch.load(BytesIO(blob),weights_only=True,map_location="cpu")
                for name,blob in db.execute("SELECT name,model FROM models WHERE scope=? ORDER BY rowid",(key,))}


@st.cache_resource(max_entries=4, show_spinner=False)
def baselines(key, _x, _y, _ids, seed):
    train, _, test = (part.numpy() for part in _ids)
    result = {}
    models = {"线性回归":LinearRegression(), "KNN":KNeighborsRegressor(n_neighbors=min(5,len(train))),
              "决策树":DecisionTreeRegressor(random_state=seed),
              "随机森林":RandomForestRegressor(n_estimators=100,random_state=seed,n_jobs=1)}
    for name, estimator in models.items():
        model = make_pipeline(StandardScaler(),estimator)
        start = perf_counter()
        model.fit(_x[train],_y[train])
        elapsed = perf_counter()-start
        result[name] = (model, model.predict(_x[test]),elapsed)
    return result


def infer(record, values):
    state = record["state"]
    model = build_model(state["widths"])
    model.load_state_dict(state["weights"])
    return predict(model,state,torch.as_tensor(values,dtype=torch.float32)).flatten().numpy()


def evaluate_page(s, panel):
    data, split, current = s.cfg0, s.cfg1, s.result["record"]
    key = experiment_key(data,split)
    x = data["clean"][data["features"]].to_numpy(dtype=float)
    y = data["clean"][data["target"]].to_numpy(dtype=float)
    test = split["ids"][2].numpy()
    with st.spinner("正在拟合传统回归模型…"):
        classic = baselines(key,x,y,split["ids"],split["seed"])
    with panel:
        st.subheader("保存本次 MLP")
        with st.form("save_model"):
            name = st.text_input("模型名称",max_chars=80,placeholder="例如：双隐藏层 · 小学习率").strip()
            save = st.form_submit_button("保存模型")
        if save:
            if not name:
                st.warning("请输入模型名称。")
            else:
                try:
                    store(key,name,current)
                    st.success(f"已保存：{name}")
                except sqlite3.IntegrityError:
                    st.warning("当前实验已有同名模型，请换一个名称。")
        saved = saved_records(key)
        if saved:
            selected = st.selectbox("查看已保存 MLP 的配置",list(saved))
            st.json(saved[selected]["config"],expanded=True)
        st.divider()
        st.subheader("交互式预测")
        st.caption("输入原始特征值，输出单位与目标列一致。")
        with st.form("predict_"+key):
            values = [st.number_input(col,value=float(np.median(x[split["ids"][0].numpy(),i])),format="%.6f",key=f"{key}_value_{i}")
                      for i,col in enumerate(data["features"])]
            run = st.form_submit_button("计算预测",type="primary")

    predictions = {name:out for name,(_,out,_) in classic.items()}
    times = {name:t for name,(_,_,t) in classic.items()}
    nets = {"本次 MLP":current, **{"已存 MLP · "+name:r for name,r in saved.items()}}
    for name,r in nets.items():
        predictions[name] = infer(r,x[test])
        times[name] = r["seconds"]
    if run:
        sample = np.array([values])
        outputs = {n:m.predict(sample)[0] for n,(m,_,_) in classic.items()}
        outputs.update({n:infer(r,sample)[0] for n,r in nets.items()})
        with panel:
            st.dataframe(pd.DataFrame({"模型":outputs.keys(),data["target"]+" · 预测值":outputs.values()}),hide_index=True)
    st.subheader("模型评估对比")
    st.caption(f"同一训练集与测试集 · 测试样本 {len(test)} 条 · 目标 {data['target']}")
    records = []
    truth = y[test]
    spread = np.sum((truth-truth.mean())**2)
    for name,values in predictions.items():
        error = values-truth
        records.append({"模型":name,"R²":1-np.sum(error**2)/spread if spread>0 else None,
                        "RMSE":np.sqrt(np.mean(error**2)),"MAE":np.mean(np.abs(error)),"训练耗时（秒）":times[name]})
    scores = pd.DataFrame(records).sort_values("MAE")
    st.dataframe(scores,hide_index=True,width="stretch")
    st.bar_chart(scores.set_index("模型")["MAE"],color="#2473ae",horizontal=True,height=220)
    st.subheader("实际值与预测值")
    choice = st.selectbox("查看模型",list(nets)+list(classic))
    comparison = pd.DataFrame({"实际值":truth,"预测值":predictions[choice]})
    import altair as alt
    limits = [comparison.min().min(),comparison.max().max()]
    guide = alt.Chart(pd.DataFrame({"实际值":limits,"预测值":limits})).mark_line(strokeDash=[4,4],color="#93b1ca")
    dots = alt.Chart(comparison).mark_circle(color="#0969bb",size=45).encode(tooltip=["实际值","预测值"])
    st.altair_chart((guide+dots).encode(x=alt.X("实际值:Q",scale=alt.Scale(zero=False)),y=alt.Y("预测值:Q",scale=alt.Scale(zero=False))),use_container_width=True)
    with st.expander("查看测试集明细"):
        st.dataframe(comparison,hide_index=True,width="stretch")
