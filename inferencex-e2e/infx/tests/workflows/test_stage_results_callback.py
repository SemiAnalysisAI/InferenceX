from urllib.parse import urlencode

from hypothesis import given, strategies as st

from infx.workflows import stage_results_callback

SITE = "https://staging.example"
SELECTOR = st.text("abcdefghijklmnopqrstuvwxyz0123456789-_.", min_size=1, max_size=12)
LABEL = st.text(st.characters(blacklist_characters="\r\n"), min_size=1, max_size=20).filter(
    str.strip
)


@st.composite
def app_chart_link(draw, run_id):
    query = {key: draw(SELECTOR) for key in ("g_model", "i_seq", "i_prec", "i_gpus")}
    day = draw(st.dates()).isoformat()
    query["i_dates"] = f"{day}~r{run_id}"
    return {"label": draw(LABEL), "url": f"{SITE}/infx/inference?{urlencode(query)}"}


@given(st.data(), st.integers(1, 10**12).map(str))
def test_every_app_inference_chart_link_for_the_staged_run_is_rendered(data, run_id):
    links = data.draw(st.lists(app_chart_link(run_id), min_size=1, max_size=4))
    rendered = stage_results_callback.chart_links(
        {"chart-links": links}, run_id, "2026-11-01", SITE
    )
    assert len(rendered) == len(links)
    assert all(line.startswith("- [") and f"~r{run_id}" in line for line in rendered)
