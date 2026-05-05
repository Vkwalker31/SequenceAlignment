"""Веб-панель Streamlit: сравнение Смита-Ватермана и профильной HMM."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import List

import pandas as pd
import streamlit as st
from Bio import SeqIO

try:
    import plotly.express as px
except ImportError:  # pragma: no cover
    px = None

from benchmark import BenchmarkRunner
from engines.profile_hmm import ProfileHMMEngine
from engines.smith_waterman import SmithWatermanEngine
from utils.io_utils import create_result_bundle
from utils.report_gen import export_markdown_report


_ALGO_TO_RU = {
    "Smith-Waterman": "Смита–Ватермана",
    "Profile-HMM": "Профильная HMM",
}


def _inject_custom_css() -> None:
    st.markdown(
        """
<style>
:root {
  --sa-bg-deep: #0f1419;
  --sa-accent: #3ecf8e;
  --sa-accent-alt: #5b8def;
  --sa-card-bg: rgba(255,255,255,0.05);
  --sa-card-border: rgba(255,255,255,0.12);
  --sa-text-muted: rgba(255,255,255,0.72);
}

.stApp {
  background: linear-gradient(160deg, #0f1419 0%, #1a2233 42%, #0d1820 100%);
}

.hero-wrap {
  background: linear-gradient(135deg, rgba(62, 207, 142, 0.15), rgba(91, 141, 239, 0.12));
  border: 1px solid var(--sa-card-border);
  border-radius: 16px;
  padding: 1.5rem 1.75rem;
  margin-bottom: 1.25rem;
  box-shadow: 0 12px 40px rgba(0,0,0,0.35);
}
.hero-title {
  font-size: 1.75rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  margin: 0 0 0.35rem 0;
  background: linear-gradient(90deg, #e8f5ef, #c8dbf7);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero-sub {
  color: var(--sa-text-muted);
  font-size: 0.95rem;
  margin: 0;
}

[data-testid="stSidebarNav"] {
  display: none;
}

section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #121a26 0%, #0f1419 100%);
  border-right: 1px solid var(--sa-card-border);
}

.stTabs [data-baseweb="tab-list"] {
  gap: 8px;
  background: transparent;
}

.stTabs [data-baseweb="tab"] {
  padding: 0.55rem 1rem;
  border-radius: 10px;
}

div[data-testid="stVerticalBlockBorderWrapper"] > div {
  border-color: var(--sa-card-border) !important;
}

.metric-card-zone {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 12px;
  margin-bottom: 1rem;
}

.kpi-mini {
  background: var(--sa-card-bg);
  border: 1px solid var(--sa-card-border);
  border-radius: 12px;
  padding: 0.9rem;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def _hero() -> None:
    st.markdown(
        """
<div class="hero-wrap">
  <div class="hero-title">🔗 Выравнивание последовательностей: Смита–Ватермана vs профильная HMM</div>
  <p class="hero-sub">Семестровая работа по АиСД · детерминистический DP против вероятностного профиля · обучение, выравнивание, бенчмарк</p>
</div>
        """,
        unsafe_allow_html=True,
    )


def _translate_summary_for_display(summary_df: pd.DataFrame) -> pd.DataFrame:
    out = summary_df.copy()
    if "algorithm" in out.columns:
        out["algorithm"] = out["algorithm"].map(lambda x: _ALGO_TO_RU.get(str(x), str(x)))
    return out.rename(
        columns={
            "algorithm": "Алгоритм",
            "sequence_length": "Длина последовательности",
            "mutation_rate": "Доля мутаций",
            "time_ms": "Время, мс",
            "peak_memory_kb": "Память, КБ",
            "accuracy": "Точность",
            "sp": "SP-балл",
            "q": "Q-балл",
        }
    )


def _plotly_benchmark_charts(summary_df: pd.DataFrame) -> None:
    if px is None:
        st.line_chart(summary_df.pivot_table(index="sequence_length", columns="algorithm", values="time_ms"))
        st.line_chart(summary_df.pivot_table(index="mutation_rate", columns="algorithm", values="accuracy"))
        return

    plot_df = summary_df.copy()
    plot_df["Алгоритм"] = plot_df["algorithm"].map(lambda x: _ALGO_TO_RU.get(str(x), str(x)))

    fig_time = px.line(
        plot_df,
        x="sequence_length",
        y="time_ms",
        color="Алгоритм",
        markers=True,
        color_discrete_sequence=["#3ecf8e", "#5b8def"],
    )
    fig_time.update_layout(
        title="Время выполнения vs длина последовательности",
        xaxis_title="Длина",
        yaxis_title="Мс",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8eaed"),
        legend_title_text="",
    )
    st.plotly_chart(fig_time, use_container_width=True)

    fig_acc = px.line(
        plot_df,
        x="mutation_rate",
        y="accuracy",
        color="Алгоритм",
        markers=True,
        color_discrete_sequence=["#3ecf8e", "#5b8def"],
    )
    fig_acc.update_layout(
        title="Точность vs доля мутаций",
        xaxis_title="Доля мутаций",
        yaxis_title="Точность",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e8eaed"),
        legend_title_text="",
    )
    st.plotly_chart(fig_acc, use_container_width=True)


def _parse_fasta_text(raw_text: str) -> List[str]:
    handle = StringIO(raw_text)
    return [str(rec.seq).upper() for rec in SeqIO.parse(handle, "fasta")]


def _get_uploaded_sequences(uploaded_file) -> List[str]:
    if uploaded_file is None:
        return []
    content = uploaded_file.getvalue().decode("utf-8")
    if content.lstrip().startswith(">"):
        return _parse_fasta_text(content)
    return [line.strip().upper() for line in content.splitlines() if line.strip()]


def _init_state(default_states: int) -> None:
    if "hmm_engine" not in st.session_state:
        st.session_state.hmm_engine = ProfileHMMEngine(num_match_states=default_states)
    if "training_export" not in st.session_state:
        st.session_state.training_export = {}
    if "benchmark_export" not in st.session_state:
        st.session_state.benchmark_export = {}


def _tab_single(sw_engine: SmithWatermanEngine, hmm_engine: ProfileHMMEngine) -> None:
    st.markdown("##### Одиночное выравнивание")
    st.caption("Сравниваем локальный SW и траекторию Витерби для профильной HMM.")

    col1, col2 = st.columns(2)
    with col1:
        query = st.text_input("Запрос (query)", value="ACGTACGT")
    with col2:
        target = st.text_input("Эталон / цель (reference)", value="ACGTCGTT")

    if st.button("Выполнить выравнивание", type="primary", use_container_width=True):
        sw_result = sw_engine.align(query, target)
        hmm_engine.consensus = target
        hmm_result = hmm_engine.align(query)

        with st.container():
            st.markdown(f"###### Смита–Ватермана · балл **`{sw_result.score:.4f}`**")
            st.code(f"{sw_result.aligned_target}\n{sw_result.aligned_query}", language="text")
            sw_df = pd.DataFrame(sw_result.matrix)
            if px is not None:
                st.plotly_chart(
                    px.imshow(
                        sw_df,
                        aspect="auto",
                        color_continuous_scale="Viridis",
                        title="Матрица динамического программирования (SW)",
                    ).update_layout(
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e8eaed"),
                    ),
                    use_container_width=True,
                )
            else:
                st.dataframe(sw_df, use_container_width=True)

            st.markdown(f"###### Профильная HMM (Витерби) · log-балл **`{hmm_result.score:.4f}`**")
            st.code(f"{hmm_result.aligned_target}\n{hmm_result.aligned_query}", language="text")
            path_df = pd.DataFrame(
                {"Шаг": list(range(len(hmm_result.state_path))), "Состояние": hmm_result.state_path}
            )
            if px is not None:
                st.plotly_chart(
                    px.scatter(
                        path_df,
                        x="Шаг",
                        y="Состояние",
                        color="Состояние",
                        title="Наиболее вероятная цепочка состояний (Витерби)",
                    ).update_layout(
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#e8eaed"),
                    ),
                    use_container_width=True,
                )
            else:
                st.dataframe(path_df, use_container_width=True)


def _tab_training(hmm_states: int, baum_welch_iter: int) -> None:
    st.markdown("##### Обучение профильной HMM")
    st.caption("Алгоритм Баума–Велха на невыровненных последовательностях.")

    train_file = st.file_uploader(
        "Загрузить FASTA или текст (одна строка — одна последовательность)",
        type=["fasta", "fa", "txt"],
        key="train",
        help="Формат FASTA начинается с символа `>`. Альтернатива — текст без заголовков, по одному ряду нуклеотидов.",
    )
    train_sequences = _get_uploaded_sequences(train_file)

    if train_sequences:
        st.success(f"Загружено последовательностей: **{len(train_sequences)}**")
    else:
        st.info("Загрузите FASTA или текст для обучения модели.")

    if st.button("Обучить HMM", type="primary", use_container_width=True, disabled=not train_sequences):
        st.session_state.hmm_engine = ProfileHMMEngine(num_match_states=hmm_states)
        progress = st.progress(0.0, text="Обучение…")
        status_box = st.empty()

        def _on_iter(iteration: int, log_likelihood: float) -> None:
            progress.progress(
                min(iteration / baum_welch_iter, 1.0),
                text=f"Эпоха {iteration}/{baum_welch_iter}",
            )
            status_box.markdown(f"Текущий лог-правдоподобие: **`{log_likelihood:.4f}`**")

        train_info = st.session_state.hmm_engine.train(
            train_sequences,
            max_iter=baum_welch_iter,
            on_iteration=_on_iter,
        )
        progress.progress(1.0, text="Готово")
        st.balloons()
        st.success(f"Обучение завершено за **{train_info['iterations']}** итераций.")
        default_model_path = Path("trained_profile_hmm.pkl")
        st.session_state.hmm_engine.save_model(str(default_model_path))
        st.session_state.training_export["model_path"] = str(default_model_path)
        st.session_state.training_export["model_bytes"] = default_model_path.read_bytes()

    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    with c1:
        model_path = st.text_input("Путь сохранения модели", value="trained_profile_hmm.pkl")
        if st.button("Сохранить на диск", use_container_width=True):
            st.session_state.hmm_engine.save_model(model_path)
            st.success(f"Модель записана в `{model_path}`")
    with c2:
        load_path = st.text_input("Путь загрузки модели", value="trained_profile_hmm.pkl")
        if st.button("Загрузить с диска", use_container_width=True):
            st.session_state.hmm_engine = ProfileHMMEngine.load_model(load_path)
            st.success(f"Загружено из `{load_path}`")
    with c3:
        out_dir = st.text_input("Папка для тепловых карт", value="outputs")
        if st.button("Экспорт тепловых карт", use_container_width=True):
            paths = st.session_state.hmm_engine.export_heatmaps(out_dir, prefix="trained_hmm")
            st.success("Тепловые карты сохранены.")
            st.json(paths)
            st.session_state.training_export["heatmaps"] = paths

    st.markdown("##### Экспорт результатов")
    model_bytes = st.session_state.training_export.get("model_bytes")
    if model_bytes is not None:
        st.download_button(
            "Скачать обученную модель (.pkl)",
            data=model_bytes,
            file_name="trained_profile_hmm.pkl",
            mime="application/octet-stream",
            use_container_width=True,
        )
    else:
        st.info("Сначала обучите модель — затем можно скачать `.pkl`.")


def _tab_benchmark(sw_engine: SmithWatermanEngine, hmm_states: int, baum_welch_iter: int) -> None:
    st.markdown("##### Бенчмарк на синтетике")
    st.caption("Сравнение времени и метрик качества на генерируемых данных.")

    lengths = st.multiselect(
        "Длины последовательностей",
        [20, 40, 60, 80, 100, 120],
        default=[40, 80, 120],
    )
    mutation_rates = st.multiselect(
        "Доли мутаций",
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        default=[0.0, 0.2, 0.4, 0.5],
        help="Доля позиций синтетической последовательности, где возможны mismatches или indels.",
    )
    n_sequences = st.slider("Число последовательностей на каждую настройку", 1, 20, 5)

    if st.button("Запустить бенчмарк", type="primary", use_container_width=True, disabled=not lengths or not mutation_rates):
        prog = st.progress(0.0, text="Выполнение…")
        status = st.empty()
        all_parts: List[pd.DataFrame] = []
        total = len(lengths) * len(mutation_rates)
        done = 0

        for length in lengths:
            for rate in mutation_rates:
                hmm_engine = ProfileHMMEngine(num_match_states=hmm_states)
                runner = BenchmarkRunner(sw_engine=sw_engine, hmm_engine=hmm_engine)
                chunk = runner.run(
                    sequence_lengths=[length],
                    mutation_rates=[rate],
                    n_sequences=n_sequences,
                    hmm_train_iter=baum_welch_iter,
                )
                all_parts.append(chunk)
                done += 1
                prog.progress(done / total, text=f"{done}/{total}")
                status.markdown(f"Настройка: длина **{length}**, мутации **{rate}**")

        raw_df = pd.concat(all_parts, ignore_index=True)
        summary_df = BenchmarkRunner.summarize(raw_df)
        st.dataframe(_translate_summary_for_display(summary_df), use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Точность (среднее)",
            f"{summary_df['accuracy'].mean():.4f}",
            help="Процент совпадений символов в выравнивании относительно эталонного (Ground Truth).",
        )
        m2.metric(
            "SP-балл (среднее)",
            f"{summary_df['sp'].mean():.4f}",
            help="Sum-of-Pairs Score: мера того, насколько хорошо выравнивание сохраняет попарные соответствия из обучающей выборки.",
        )
        m3.metric(
            "Q-балл (среднее)",
            f"{summary_df['q'].mean():.4f}",
            help="Quality Score: доля правильно выровненных колонок (residue-level accuracy).",
        )

        _plotly_benchmark_charts(summary_df)

        raw_path = Path("benchmark_raw.csv")
        summary_path = Path("benchmark_summary.csv")
        raw_df.to_csv(raw_path, index=False)
        summary_df.to_csv(summary_path, index=False)
        plot_paths = BenchmarkRunner.plot_results(summary_df, output_prefix="ui_benchmark")
        report_path = export_markdown_report(summary_df, output_path="report.md", plot_paths=plot_paths)
        st.session_state.benchmark_export = {
            "raw_path": str(raw_path),
            "summary_path": str(summary_path),
            "raw_bytes": raw_path.read_bytes(),
            "summary_bytes": summary_path.read_bytes(),
            "report_path": report_path,
            "report_bytes": Path(report_path).read_bytes(),
            "time_plot_path": plot_paths["time_plot"],
            "acc_plot_path": plot_paths["accuracy_plot"],
            "time_plot_bytes": Path(plot_paths["time_plot"]).read_bytes(),
            "acc_plot_bytes": Path(plot_paths["accuracy_plot"]).read_bytes(),
            "plot_paths": [plot_paths["time_plot"], plot_paths["accuracy_plot"]],
        }
        st.success(f"Сводка сохранена: `{summary_path}`, отчёт: `{report_path}`")

    st.markdown("##### Скачивание файлов")
    bench = st.session_state.benchmark_export
    if bench:
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "Отчёт (report.md)",
                data=bench["report_bytes"],
                file_name="report.md",
                mime="text/markdown",
                use_container_width=True,
            )
            st.download_button(
                "benchmark_raw.csv",
                data=bench["raw_bytes"],
                file_name="benchmark_raw.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.download_button(
                "График времени (PNG)",
                data=bench["time_plot_bytes"],
                file_name=Path(bench["time_plot_path"]).name,
                mime="image/png",
                use_container_width=True,
            )
        with c2:
            st.download_button(
                "benchmark_summary.csv",
                data=bench["summary_bytes"],
                file_name="benchmark_summary.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.download_button(
                "График точности (PNG)",
                data=bench["acc_plot_bytes"],
                file_name=Path(bench["acc_plot_path"]).name,
                mime="image/png",
                use_container_width=True,
            )

        if st.button("Собрать полный архив", use_container_width=True):
            zip_path = create_result_bundle(
                [
                    bench["report_path"],
                    bench["raw_path"],
                    bench["summary_path"],
                    *bench["plot_paths"],
                ],
                "alignment_results_full.zip",
            )
            st.session_state.benchmark_export["zip_path"] = zip_path
            st.session_state.benchmark_export["zip_bytes"] = Path(zip_path).read_bytes()
            st.success(f"Архив создан: `{zip_path}`")

        zb = st.session_state.benchmark_export.get("zip_bytes")
        if zb is not None:
            st.download_button(
                "Скачать всё (.zip)",
                data=zb,
                file_name="alignment_results_full.zip",
                mime="application/zip",
                use_container_width=True,
            )
    else:
        st.info("Сначала выполните бенчмарк — появятся кнопки загрузки.")


def _tab_about() -> None:
    st.markdown("##### Быстрый старт")
    st.markdown(
        """
1. **FASTA** — во вкладке «Обучение» загрузите файл: строки с `>` — заголовки записей.
2. **Доля мутаций** — в бенчмаркe это доля синтетических позиций, где моделируются замены/indels (**не** мутационный спектр в геноме).
3. **Точность vs SP-балл**:
   - **Точность** — совпадение колонок с эталонным выравниванием.
   - **SP-балл** — насколько верно восстановлены пары позиций (резидуальных соответствий).
"""
    )
    st.markdown("##### Рекуррентность Витерби")
    st.markdown(r"$$v_t(j) = \max_i [v_{t-1}(i) \cdot a_{ij}] \cdot b_j(o_t)$$")
    st.info("Подробнее о модели: файл `docs/MODEL_USAGE_RU.md` или раздел README «Документация модели».")


def main() -> None:
    st.set_page_config(
        page_title="Выравнивание последовательностей · БГУИР",
        page_icon="🔗",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    _hero()

    st.sidebar.markdown("### Параметры")
    match_score = st.sidebar.slider(
        "Бонус совпадения (SW)",
        1,
        10,
        2,
        help="За каждое совпадение символов в матрице SW начисляется этот балл.",
    )
    mismatch_penalty = st.sidebar.slider(
        "Штраф несовпадения (SW)",
        -10,
        0,
        -1,
        help="Отрицательный вклад при mismatch в ячейке $$H_{i,j}$$.",
    )
    gap_open = st.sidebar.slider(
        "Штраф открытия разрыва (SW)",
        1,
        15,
        3,
        help="Affine gaps: штраф за начало вставки/удаления (gap opening).",
    )
    gap_extend = st.sidebar.slider(
        "Штраф продолжения разрыва (SW)",
        0,
        10,
        1,
        help="Affine gaps: штраф за продолжение уже начатого разрыва (gap extension).",
    )
    hmm_states = st.sidebar.slider(
        "Число match-состояний HMM",
        2,
        120,
        32,
        help="Количество узлов в профиле. Обычно сопоставимо со средней длиной последовательностей семейства.",
    )
    baum_welch_iter = st.sidebar.slider(
        "Итерации Баума–Велха",
        1,
        50,
        10,
        help="Сколько циклов EM при обучении матриц переходов и эмиссий.",
    )
    st.sidebar.file_uploader(
        "Отложенная загрузка FASTA (опционально)",
        type=["fasta", "fa", "txt"],
        key="sidebar_upload",
        help="Можно выбрать файл заранее; основное обучение — во вкладке «Обучение».",
    )
    with st.sidebar.expander("Справка", expanded=False):
        st.markdown(
            """
- Выравнивание SW: локальный максимум в матрице $$H_{i,j}$$.
- HMM учится без эталона выравнивания; затем Витерби даёт траекторию по состояниям.
"""
        )

    _init_state(hmm_states)
    sw_engine = SmithWatermanEngine(
        match_score=match_score,
        mismatch_penalty=mismatch_penalty,
        gap_open=gap_open,
        gap_extend=gap_extend,
    )

    tabs = st.tabs(["Одиночное выравнивание", "Обучение HMM", "Бенчмарк", "О программе"])
    with tabs[0]:
        _tab_single(sw_engine, st.session_state.hmm_engine)
    with tabs[1]:
        _tab_training(hmm_states, baum_welch_iter)
    with tabs[2]:
        _tab_benchmark(sw_engine, hmm_states, baum_welch_iter)
    with tabs[3]:
        _tab_about()


if __name__ == "__main__":
    main()
