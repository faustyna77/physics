"""UpsilonNet: demonstracja sieci neuronowej na danych CMS.   streamlit run app.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from src.evaluate import CENTERS, EDGES, bump_hunt
from src.inference import load, score, shapley
from src.model import ARCHITECTURES
from src.physics import UPSILON_MASSES
from src.preprocessing import FEATURE_LABELS, FEATURES, SAMPLES, SR, folds, in_sr, select, to_inputs
from src.train import CONFIG, DATA, fit_one, predict

ROOT = Path(__file__).parent
METRICS = ROOT / "results/metrics"
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#b4b4b4", "#191919", "#666666"
CFG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 3}}
torch.set_num_threads(1)
st.set_page_config("UpsilonNet", "⚛️", layout="wide")


# ---------- dane i sieci ----------
@st.cache_data
def sample(name):
    return select(pd.read_parquet(DATA), name)


@st.cache_resource
def networks():
    return load()


@st.cache_data
def scored(name, arch):
    """Przebieg w przód wszystkich sieci zespołu na wybranej próbce."""
    return score(networks()[arch], sample(name), out_of_fold=name == "os")


@st.cache_data
def results():
    return json.loads((METRICS / "results.json").read_text())


@st.cache_data
def history():
    return json.loads((METRICS / "history.json").read_text())


# ---------- pomocnicze ----------
def num(v, d=0):
    return "–" if v is None or not np.isfinite(v) else f"{v:,.{d}f}".replace(",", "\u202f").replace(".", ",")


def style(fig, height=380, x=None, y=None, **kw):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(color=MUTED, size=13), separators=", ", bargap=0.06,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), **kw)
    fig.update_xaxes(title=x, showgrid=False, linecolor=GRAY)
    fig.update_yaxes(title=y, gridcolor="#ececec", zeroline=False)
    return fig


def spectrum(r, title, height=400):
    c, b = r["counts"], r["bkg"]
    fig = go.Figure()
    fig.add_vrect(*SR, fillcolor="#efefef", line_width=0, layer="below")
    fig.add_bar(x=CENTERS, y=c, width=np.diff(EDGES) * .94, name="Dane CMS", marker_color=BLUE, opacity=.75,
                error_y=dict(type="data", array=np.sqrt(c), thickness=1, width=0, color=INK),
                hovertemplate="%{x:.2f} GeV<br>%{y:.0f} zdarzeń<extra></extra>")
    fig.add_scatter(x=CENTERS, y=b, name="Tło dopasowane w pasmach bocznych", mode="lines",
                    line=dict(color=ORANGE, width=2.5), hovertemplate="tło: %{y:.1f}<extra></extra>")
    for i, (n, mass) in enumerate(UPSILON_MASSES.items()):
        fig.add_vline(mass, line=dict(color=MUTED, width=1, dash="dot"))
        fig.add_annotation(x=mass, y=1 - .07 * i, yref="paper", text=n, showarrow=False,
                           xanchor="left", xshift=3, font=dict(size=11, color=INK))
    top = max(c.max(), np.nanmax(b) if np.isfinite(b).any() else 0, 1)
    fig.update_yaxes(range=[0, 1.35 * top])
    style(fig, height, "Masa niezmiennicza pary mionów [GeV]", "Zdarzenia / przedział")
    fig.update_layout(title=dict(text=title, font=dict(size=15, color=INK), y=.99), margin_t=75)
    return fig


def arch_picker(key):
    return st.selectbox("Architektura", list(ARCHITECTURES), index=2, key=key,
                        format_func=lambda a: f"{a}: {' → '.join(map(str, ARCHITECTURES[a]))}")


# ---------- strony ----------
def page_detection():
    st.title("Detekcja sygnału Υ → μ⁺μ⁻")
    st.write("Sieć ocenia rzeczywiste zderzenia protonów z detektora CMS (2016, 13 TeV). "
             "**Nie zna masy pary mionów**, a mimo to możesz sprawdzić, czy po selekcji w masie Υ pojawia się pik.")
    a, b, c = st.columns([1.3, 1.2, 2])
    name = a.selectbox("Próbka", list(SAMPLES), format_func=SAMPLES.get)
    with b:
        arch = arch_picker("det_arch")
    cut = c.slider("Próg selekcji: odrzuć tyle tła", 0, 99, 90, format="%d%%") / 100
    df = sample(name)
    p, rej = scored(name, arch)
    keep = rej >= cut
    before, after = bump_hunt(df.mass), bump_hunt(df.mass[keep])
    m = st.columns(5)
    m[0].metric("Wybrane zdarzenia", num(keep.sum()), f"z {num(len(df))}", delta_color="off", delta_arrow="off")
    m[1].metric("Sygnał S", num(after["S"]), f"± {num(after['S_err'])}", delta_color="off", delta_arrow="off")
    m[2].metric("Tło B w regionie Υ", num(after["B"]), f"± {num(after['B_err'])}", delta_color="off", delta_arrow="off")
    m[3].metric("S/B", num(after["SB_ratio"], 3), f"przed: {num(before['SB_ratio'], 3)}", delta_color="off", delta_arrow="off")
    m[4].metric("Istotność", num(after["Z"], 2) + " σ", f"przed: {num(before['Z'], 2)} σ", delta_color="off", delta_arrow="off")
    l, r = st.columns(2)
    l.plotly_chart(spectrum(before, f"Przed selekcją: {num(before['Z'], 1)} σ"), config=CFG, key="before")
    r.plotly_chart(spectrum(after, f"Po selekcji sieci: {num(after['Z'], 1)} σ"), config=CFG, key="after")
    notes = {"os": "Każde zdarzenie oceniają tylko sieci, które nie widziały go w treningu (5-krotna walidacja krzyżowa).",
             "ss": "Miony o tym samym znaku nie mogą pochodzić z rozpadu Υ. Pik w tej próbce oznaczałby, że sieć go sztucznie tworzy.",
             "iso": "Zdarzenia spoza próbki treningowej: Υ jest tu dobrze widoczny już bez sieci, "
                    "więc można dokładniej zmierzyć, ile sygnału przepuszcza."}
    st.info(notes[name])
    st.caption("Szare pole: region sygnałowy 9,0–10,6 GeV. S to nadwyżka ponad tło interpolowane z pasm bocznych, więc może być ujemna. "
               "Przesuwanie progu w poszukiwaniu największej istotności zawyża wynik; w badaniu próg 90% ustalono z góry.")
    table = df.assign(wynik_sieci=p, odrzucone_tlo=rej)[keep]
    with st.expander("Wybrane zdarzenia (tabela)"):
        st.dataframe(table.sort_values("odrzucone_tlo", ascending=False).head(500), hide_index=True)
        st.download_button("Pobierz wszystkie wybrane (CSV)", table.to_csv(index=False), "upsilonnet_zdarzenia.csv")


RANGES = {"dimu_pt": (10., 200.), "mu0_ip3d": (.0003, .5), "mu1_ip3d": (.0003, .5)}
STEPS = {f: [float(v) for v in np.geomspace(*r, 300)] for f, r in RANGES.items()}   # suwaki logarytmiczne


def snap(f, v):
    return min(STEPS[f], key=lambda s: abs(np.log(s / max(v, 1e-6))))


def set_event(i):
    row = sample("os").iloc[i]
    st.session_state.event = int(i)
    for f in FEATURES:
        st.session_state[f"f_{f}"] = snap(f, row[f])


def network_figure(net, x, acts, p):
    """Neurony jako punkty (jasność = aktywacja), linie = najsilniejsze połączenia w->a."""
    z = ((x - net.mean) / net.std)[0].numpy()
    layers = [z] + [a[0].numpy() for a in acts] + [np.array([p])]
    linear = [m for m in net.net if isinstance(m, torch.nn.Linear)]
    pos, gx = [], 0.
    for v in layers:
        rows = 16 if len(v) > 3 else len(v)
        cols = int(np.ceil(len(v) / rows))
        step = 1 if len(v) > 3 else 5
        px = gx + (np.arange(len(v)) // rows) * .16
        pos.append((px, -((np.arange(len(v)) % rows) - (rows - 1) / 2) * step))
        gx = px.max() + 1
    fig = go.Figure()
    lx, ly = [], []
    for k, lin in enumerate(linear):
        c = np.abs(lin.weight.detach().numpy() * layers[k][None, :])
        for j in np.argsort(c, None)[::-1][:40]:
            o, i = np.unravel_index(j, c.shape)
            if c[o, i] > 0:
                lx += [pos[k][0][i], pos[k + 1][0][o], None]
                ly += [pos[k][1][i], pos[k + 1][1][o], None]
    fig.add_scatter(x=lx, y=ly, mode="lines", line=dict(color="rgba(120,120,120,.25)", width=1), hoverinfo="skip")
    for k in range(1, len(layers) - 1):
        v = layers[k]
        fig.add_scatter(x=pos[k][0], y=pos[k][1], mode="markers", customdata=v,
                        marker=dict(size=13, color=v / max(v.max(), 1e-9), cmin=0, cmax=1,
                                    colorscale=[[0, "#ffffff"], [.01, "#cce3fd"], [.5, "#519ced"], [1, "#0e3d7e"]],
                                    line=dict(color=GRAY, width=1)),
                        hovertemplate=f"warstwa {k}, neuron %{{pointNumber}}<br>aktywacja %{{customdata:.3f}}<extra></extra>")
        fig.add_annotation(x=pos[k][0].mean(), y=9.2, text=f"Warstwa {k}<br>{len(v)} neuronów, aktywne: {(v > 0).sum()}",
                           showarrow=False, font=dict(size=12, color=INK))
    names = ["pT pary", "IP3D μ1", "IP3D μ2"]
    fig.add_scatter(x=pos[0][0], y=pos[0][1], mode="markers+text", text=names, textposition="top center",
                    marker=dict(size=20, color=AQUA), customdata=z, textfont=dict(color=INK),
                    hovertemplate="wejście po standaryzacji: %{customdata:.2f}<extra></extra>")
    fig.add_scatter(x=pos[-1][0], y=pos[-1][1], mode="markers+text", text=[f"wynik<br>{p:.3f}".replace(".", ",")],
                    textposition="top center", marker=dict(size=26, color=ORANGE), textfont=dict(color=INK, size=14), hoverinfo="skip")
    style(fig, 520, showlegend=False)
    fig.update_xaxes(visible=False, range=[-.4, pos[-1][0][0] + .4])
    fig.update_yaxes(visible=False, range=[-9, 10.5])
    return fig


def page_network():
    st.title("Wnętrze sieci")
    st.write("Wybierz zderzenie i zobacz, jak sygnał przechodzi przez neurony. "
             "Możesz też zmienić cechy suwakami i sprawdzić reakcję sieci.")
    df = sample("os")
    if "event" not in st.session_state:
        set_event(0)
    a, b, c, d = st.columns([1.4, 1, 1, 1], vertical_alignment="bottom")
    with a:
        arch = arch_picker("net_arch")
    _, rej = scored("os", arch)
    sr = in_sr(df.mass)
    top = np.flatnonzero(sr & (rej >= .97))
    low = np.flatnonzero(sr & (rej <= .10))
    rng = np.random.default_rng()
    b.button("Losuj podobne do Υ", on_click=set_event, args=(int(rng.choice(top)),), width="stretch")
    c.button("Losuj podobne do tła", on_click=set_event, args=(int(rng.choice(low)),), width="stretch")
    d.button("Losuj dowolne", on_click=set_event, args=(int(rng.integers(len(df))),), width="stretch")
    i = st.session_state.event
    for f in FEATURES:   # stan suwaków ginie po przejściu na inną stronę
        st.session_state.setdefault(f"f_{f}", snap(f, df[f].iloc[i]))
        st.session_state[f"f_{f}"] = st.session_state[f"f_{f}"]
    left, right = st.columns([1, 2.6])
    with left:
        st.subheader(f"Zdarzenie {i}")
        st.write(f"Masa pary: **{num(df.mass.iloc[i], 2)} GeV** (sieć jej nie widzi)")
        vals = {}
        for f in FEATURES:
            vals[f] = st.select_slider(FEATURE_LABELS[f], STEPS[f], key=f"f_{f}",
                                       format_func=lambda v, d=1 if f == "dimu_pt" else 4: num(v, d))
        # sieci, które nie widziały tego zdarzenia
        fold = folds(len(df), CONFIG["k"])
        nets = [s[fold[i]] for s in networks()[arch]]
        x = torch.from_numpy(to_inputs(pd.DataFrame([vals])))
        ps = [float(predict(n, x)[0]) for n in nets]
        mask = (fold == fold[i]) & ~sr
        ref = scored("os", arch)[0][mask]
        st.metric("Bardziej podobne do Υ niż", f"{num(100 * (ref < np.mean(ps)).mean())}% tła",
                  help="Porównanie średniego wyniku 5 sieci ze zdarzeniami z pasm bocznych")
    with right:
        acts, p = nets[0].activations(x)
        st.plotly_chart(network_figure(nets[0], x, acts, float(p)), config=CFG)
        st.caption("Ciemniejszy neuron = silniejsza aktywacja (względem najsilniejszej w warstwie), biały = nieaktywny. "
                   "Linie: 40 najsilniejszych połączeń między warstwami. Pokazano jedną z 5 sieci zespołu.")
    st.subheader("Co zdecydowało o wyniku?")
    bg = to_inputs(df.iloc[np.random.default_rng(0).choice(np.flatnonzero(fold != fold[i]), 1000, False)])
    phi, base = shapley(lambda z: np.mean([predict(n, z) for n in nets], 0), x.numpy()[0], bg)
    fig = go.Figure(go.Bar(y=[FEATURE_LABELS[f] for f in FEATURES], x=phi, orientation="h", width=.5,
                           marker_color=[BLUE if v > 0 else "#ec4647" for v in phi],
                           text=[f"{v:+.3f}".replace(".", ",") for v in phi], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:+.4f}<extra></extra>"))
    fig.add_vline(0, line=dict(color=MUTED, width=1))
    span = max(np.abs(phi).max() * 1.35, .01)
    style(fig, 230, "Wpływ na wynik sieci (wartości Shapleya)")
    fig.update_xaxes(range=[-span, span])
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, config=CFG)
    st.caption(f"Niebieski przesuwa wynik w stronę Υ, czerwony w stronę tła. Średni wynik: {num(base, 3)}, "
               f"to zdarzenie: {num(np.mean(ps), 3)}. Wynik blisko 0,5 jest normalny: sieć uczy się na etykietach regionów, "
               "w których sygnał to tylko niewielka część zdarzeń, więc liczy się kolejność zdarzeń, a nie sama wartość.")


def loss_figure(h):
    fig = go.Figure()
    ep = np.arange(1, len(h["train"]) + 1)
    for key, name, col in (("train", "Trening", BLUE), ("val", "Walidacja", ORANGE)):
        fig.add_scatter(x=ep, y=h[key], name=name, line=dict(color=col, width=2),
                        hovertemplate="epoka %{x}: %{y:.4f}<extra></extra>")
    fig.add_hline(np.log(2), line=dict(color=MUTED, dash="dot", width=1),
                  annotation_text="zgadywanie (ln 2)", annotation_position="bottom right")
    if h.get("best_epoch"):
        fig.add_vline(h["best_epoch"], line=dict(color=MUTED, width=1), annotation_text=f"zapisana epoka {h['best_epoch']}")
    return style(fig, 400, "Epoka", "Binary cross entropy")


def page_training():
    st.title("Trening")
    st.write("CWoLa: sieć uczy się odróżniać region masy Υ od pasm bocznych. Nikt nie podaje jej, które zdarzenie jest sygnałem.")
    live, saved = st.tabs(["Trenuj na żywo", "Zapisane treningi"])
    with live:
        a, b, c = st.columns([1.4, 1, 1], vertical_alignment="bottom")
        with a:
            arch = arch_picker("live_arch")
        seed = b.number_input("Ziarno losowości", 0, 9999, 7)
        epochs = c.slider("Epoki", 5, 50, 30)
        if st.button("Trenuj sieć na danych CMS", type="primary"):
            df = sample("os")
            x, mass, f = to_inputs(df), df.mass.to_numpy(), folds(len(df), CONFIG["k"])
            box, bar = st.empty(), st.progress(0.)

            def show(e, h):
                bar.progress(e / epochs, f"Epoka {e} z {epochs}")
                box.plotly_chart(loss_figure(h), config=CFG, key=f"live{e}")
            net, h = fit_one(x[f != 0], mass[f != 0], ARCHITECTURES[arch], int(seed), CONFIG | {"epochs": epochs}, show)
            box.plotly_chart(loss_figure(h), config=CFG, key="live_done")
            bar.empty()
            r = predict(net, x[f == 0])
            side = ~in_sr(mass[f == 0])
            cut = np.quantile(r[side], .5)
            z0, z1 = bump_hunt(mass[f == 0])["Z"], bump_hunt(mass[f == 0][r >= cut])["Z"]
            st.success(f"Gotowe. Na {num((f == 0).sum())} zdarzeniach testowych istotność przed selekcją: {num(z0, 2)} σ, "
                       f"po odrzuceniu 50% tła: {num(z1, 2)} σ.")
            st.caption("To jedna sieć i jedna piąta danych, więc wynik mocno się waha między ziarnami. "
                       "Pełny wynik łączy 25 sieci i wszystkie zdarzenia.")
    with saved:
        a, b, c = st.columns(3)
        with a:
            arch2 = arch_picker("hist_arch")
        s = b.selectbox("Inicjalizacja", range(CONFIG["n_seeds"]), format_func=lambda k: str(k + 1))
        k = c.selectbox("Fold", range(CONFIG["k"]), format_func=lambda k: str(k + 1))
        st.plotly_chart(loss_figure(history()["os"][arch2][s][k]), config=CFG, key="hist")
        st.caption("Strata tylko nieznacznie spada poniżej ln 2 ≈ 0,693. Tak ma być: oba regiony składają się głównie z tego samego tła.")


def page_data():
    st.title("Dane CMS")
    cf = json.loads((METRICS / "cutflow.json").read_text())
    n = {s: len(sample(s)) for s in SAMPLES}
    st.dataframe(pd.DataFrame([
        ("Zderzenia w zbiorze DoubleMuon, Run2016H", cf["events"]), ("Co najmniej 2 miony tight ID", cf["two_tight"]),
        ("Wyzwalacz TrkMu15_DoubleTrkMu5", cf["trigger"]), ("Masa 5–16 GeV, pT > 17 i > 8 GeV", cf["mass_and_pt"]),
        ("Nieizolowane, przeciwne znaki (trening i test)", n["os"]), ("Nieizolowane, te same znaki (kontrola)", n["ss"]),
    ], columns=["Etap selekcji", "Zdarzenia"]).assign(Zdarzenia=lambda d: d["Zdarzenia"].map(num)), hide_index=True)
    a, b = st.columns(2)
    name = a.selectbox("Próbka", list(SAMPLES), format_func=SAMPLES.get, key="data_sample")
    feat = b.selectbox("Cecha", FEATURES, format_func=FEATURE_LABELS.get)
    df = sample(name)
    v, sr = df[feat].to_numpy(), in_sr(df.mass)
    bins = np.geomspace(*np.quantile(v, [.001, .999]), 40)
    fig = go.Figure()
    for mask, lab, col in ((sr, "Region Υ (9,0–10,6 GeV)", BLUE), (~sr, "Pasma boczne", ORANGE)):
        h = np.histogram(v[mask], bins)[0] / mask.sum()
        fig.add_scatter(x=np.sqrt(bins[1:] * bins[:-1]), y=h, name=lab, line=dict(color=col, width=2, shape="hvh"),
                        hovertemplate="%{y:.2%}<extra></extra>")
    style(fig, 380, FEATURE_LABELS[feat], "Ułamek zdarzeń", hovermode="x unified")
    fig.update_xaxes(type="log")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, config=CFG)
    st.caption("Różnice między liniami są małe, bo w regionie Υ też dominuje tło. To właśnie je wykorzystuje sieć.")
    with st.expander("Tabela zdarzeń"):
        st.dataframe(df.head(1000), hide_index=True)
    st.markdown("Źródło: R. Mastandrea i in., [Zenodo 10.5281/zenodo.14618719](https://zenodo.org/records/14618719), CC BY 4.0, "
                "na podstawie CMS Open Data. Metoda odniesienia: "
                "[Phys. Rev. Lett. 135, 021902](https://arxiv.org/abs/2502.14036).")


def page_results():
    st.title("Wyniki badań")
    R = results()
    wp = R["working_point"]
    at = lambda s: next(x for x in s if x["cut"] == wp)
    st.write(f"Punkt pracy ustalony z góry: odrzucenie {num(100 * wp)}% tła. Wszystkie wyniki pochodzą ze zdarzeń niewidzianych w treningu.")
    pm = lambda x, s, d=0: f"{num(x, d)} ± {num(s, d)}"

    def row(name, r):
        return {"Metoda": name, "S": pm(r["S"], r["S_err"]), "B": pm(r["B"], r["B_err"]),
                "S/B": num(r["SB_ratio"], 3), "Istotność [σ]": num(r["Z"], 2)}
    st.subheader("E1 i E2: sieć a proste cięcia")
    st.dataframe(pd.DataFrame([row("Bez selekcji", R["E1"]["bez selekcji"][0])]
                              + [row(f"Cięcie: {k}", at(v)) for k, v in R["E1"].items() if len(v) > 1]
                              + [row("Sieć MLP-3 (zespół)", at(R["NN_os"]["MLP-3"]["ensemble"]))]), hide_index=True)
    a, b = st.columns(2)
    with a:
        st.subheader("E3: architektura")
        fig = go.Figure()
        for j, (arch, v) in enumerate(R["NN_os"].items()):
            zs = [at(s)["Z"] for s in v["seeds"]]
            fig.add_scatter(x=[arch] * len(zs), y=zs, mode="markers", name="Pojedyncza inicjalizacja", showlegend=j == 0,
                            legendgroup="s", marker=dict(color=BLUE, size=9, opacity=.6), hovertemplate="%{y:.2f} σ<extra></extra>")
            fig.add_scatter(x=[arch], y=[at(v["ensemble"])["Z"]], mode="markers", name="Zespół 5 inicjalizacji", showlegend=j == 0,
                            legendgroup="e", marker=dict(color=ORANGE, size=14, symbol="diamond"),
                            hovertemplate="zespół: %{y:.2f} σ<extra></extra>")
        style(fig, 400, None, "Istotność [σ]")
        fig.update_yaxes(rangemode="tozero")
        st.plotly_chart(fig, config=CFG)
    with b:
        st.subheader("E4: próg decyzyjny")
        fig = go.Figure()
        for lab, s, col, dash in (("Sieć MLP-3", R["NN_os"]["MLP-3"]["ensemble"], BLUE, "solid"),
                                  ("Cięcie na IP3D μ1", R["E1"]["IP3D μ1"], ORANGE, "solid"),
                                  ("Kontrola μ±μ±", R["NN_ss"]["MLP-3"]["ensemble"], AQUA, "dash")):
            fig.add_scatter(x=[x["cut"] for x in s], y=[x["Z"] for x in s], name=lab, mode="lines+markers",
                            line=dict(color=col, width=2, dash=dash), hovertemplate="%{y:.2f} σ<extra></extra>")
        style(fig, 400, "Odrzucone tło", "Istotność [σ]", hovermode="x unified")
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(fig, config=CFG)
    st.subheader("Czy sieć nie tworzy sztucznego piku?")
    checks = [("Kontrola μ±μ±, sieć trenowana na niej", R["NN_ss"]["MLP-3"]["ensemble"]),
              ("Kontrola μ±μ±, sieć z próbki sygnałowej", R["transfer_ss"]["MLP-3"]),
              ("Niezależna próbka izolowana (Υ jest w danych)", R["transfer_iso"]["MLP-3"])]
    st.dataframe(pd.DataFrame([{"Test": k, "Przed [σ]": num(s[0]["Z"], 2), "Po selekcji [σ]": num(at(s)["Z"], 2),
                                "S/B przed": num(s[0]["SB_ratio"], 3), "S/B po": num(at(s)["SB_ratio"], 3)} for k, s in checks]), hide_index=True)
    q, own = np.array(R["perm_Z"]), np.mean([at(x)["Z"] for x in R["NN_os"]["MLP-3"]["seeds"]])
    st.write(f"**Trening z wymieszaną masą** ({len(q)} pojedynczych sieci, etykiety bez żadnej informacji): średnio {num(q.mean(), 2)} σ, "
             f"najwięcej {num(q.max(), 2)} σ. Pojedyncza sieć z prawdziwymi etykietami osiąga średnio {num(own, 2)} σ.")
    st.subheader("Czy przewaga sieci przekracza fluktuacje danych?")
    st.dataframe(pd.DataFrame([{"Porównanie": f"Sieć − {k}", "Różnica istotności [σ]": f"{v['diff']:+.1f}".replace(".", ","),
                                "95% przedział (bootstrap)": f"{v['lo']:+.1f} do {v['hi']:+.1f}".replace(".", ",")}
                               for k, v in R["bootstrap"].items()]), hide_index=True)
    st.subheader("Wpływ modelu tła")
    st.dataframe(pd.DataFrame([{"Stopień wielomianu": g, "Przed [σ]": num(v["before"]["Z"], 2), "Po selekcji [σ]": num(v["after"]["Z"], 2),
                                "χ²/ndf przed": num(v["before"]["chi2_ndf"], 2), "χ²/ndf po": num(v["after"]["chi2_ndf"], 2)}
                               for g, v in R["degree"].items()]), hide_index=True)
    if (ROOT / "results/wnioski.md").exists():
        st.markdown((ROOT / "results/wnioski.md").read_text())
    st.download_button("Pobierz wszystkie wyniki (JSON)", json.dumps(R), "upsilonnet_wyniki.json")


st.navigation([
    st.Page(page_detection, title="Detekcja sygnału", icon=":material/monitoring:", default=True),
    st.Page(page_network, title="Wnętrze sieci", icon=":material/hub:"),
    st.Page(page_training, title="Trening", icon=":material/model_training:"),
    st.Page(page_data, title="Dane CMS", icon=":material/database:"),
    st.Page(page_results, title="Wyniki badań", icon=":material/science:"),
]).run()
