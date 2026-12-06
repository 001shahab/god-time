"""All API routes, under /api.

Each route validates its inputs, calls pure model code from backend.models and
returns JSON. Bad input gives HTTP 400 with a clear message.
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Mapping

from flask import Blueprint, Response, current_app, jsonify, request, stream_with_context

from .guide import parse_request
from .jobs import JobQueueFull, runner
from .models import (ark, bible_code, doomsday, fine_tuning, game_theory, growth,
                     lifespans, networks, numbers, prophecy, relativity,
                     time_mapping)
from .validation import (ApiError, get_choice, get_float, get_int,
                         json_body)

__all__ = ["api", "ApiError"]

api = Blueprint("api", __name__)

# A job handler is a pair: a function that validates the raw input and returns
# clean parameters, and a function that runs the simulation.
JobHandler = tuple[Callable[[Mapping[str, Any]], dict[str, Any]],
                   Callable[[dict[str, Any], Callable[[float], None]], Any]]
JOB_HANDLERS: dict[str, JobHandler] = {}


@api.get("/health")
def health():
    """Simple liveness check."""
    return jsonify({"status": "ok"})


# ---------------------------------------------------------------------------
# The guide ("Explain this")
# ---------------------------------------------------------------------------

@api.get("/guide/status")
def guide_status():
    """Say whether the guide can answer here, and whether it can see the book."""
    return jsonify(current_app.extensions["guide"].status())


@api.post("/guide/explain")
def guide_explain():
    """Explain one part of a page. The answer is streamed, one JSON event per line."""
    guide = current_app.extensions["guide"]
    ask = parse_request(json_body(request.get_json(silent=True)))
    forwarded = request.headers.get("X-Forwarded-For", "")
    client = forwarded.split(",")[0].strip() or request.remote_addr or "unknown"
    events = guide.open(ask, client)

    def lines():
        for event in events:
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return Response(stream_with_context(lines()), mimetype="application/x-ndjson",
                    headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

@api.post("/jobs/<module>")
def start_job(module: str):
    """Start a long simulation. Returns {job_id}."""
    handler = JOB_HANDLERS.get(module)
    if handler is None:
        raise ApiError(f"Unknown job type '{module}'.", status=404)
    validate, run = handler
    params = validate(json_body(request.get_json(silent=True)))
    try:
        job_id = runner.submit(module, params, run)
    except JobQueueFull as error:
        raise ApiError(str(error), status=429) from None
    return jsonify({"job_id": job_id}), 202


@api.get("/jobs/<job_id>")
def job_status(job_id: str):
    """Return {status, progress, result} for a job."""
    job = runner.get(job_id)
    if job is None:
        raise ApiError("Unknown or expired job.", status=404)
    return jsonify(job)


# ---------------------------------------------------------------------------
# Module 1. Six Days and Thirteen Billion Years
# ---------------------------------------------------------------------------

def _time_params(source: Mapping[str, Any]) -> tuple[float, float]:
    """Read the cosmic age A (Gyr) and the ratio r shared by the time routes."""
    age = get_float(source, "A", time_mapping.DEFAULT_AGE_GYR, *time_mapping.AGE_RANGE)
    ratio = get_float(source, "r", time_mapping.DEFAULT_RATIO, *time_mapping.RATIO_RANGE)
    return round(age, 3), round(ratio, 3)


@api.get("/time/constants")
def time_constants():
    return jsonify(time_mapping.constants(*_time_params(request.args)))


@api.get("/time/mapping")
def time_mapping_route():
    return jsonify(time_mapping.mapping(*_time_params(request.args)))


@api.post("/time/convert")
def time_convert():
    body = json_body(request.get_json(silent=True))
    age, ratio = _time_params(body)
    has_divine = body.get("divine_days") is not None
    has_cosmic = body.get("cosmic_gyr") is not None
    if has_divine == has_cosmic:
        raise ApiError("Send exactly one of 'divine_days' or 'cosmic_gyr'.")
    if has_divine:
        value = get_float(body, "divine_days", None, 0.0, float(time_mapping.N_DAYS))
        return jsonify(time_mapping.convert("divine_to_cosmic", value, age, ratio))
    value = get_float(body, "cosmic_gyr", None, 0.0, age)
    return jsonify(time_mapping.convert("cosmic_to_divine", value, age, ratio))


@api.get("/time/curve")
def time_curve():
    return jsonify(time_mapping.curve(*_time_params(request.args)))


@api.get("/time/events")
def time_events():
    return jsonify(time_mapping.events(*_time_params(request.args)))


# ---------------------------------------------------------------------------
# Module 2. A Thousand Years as One Day
# ---------------------------------------------------------------------------

@api.get("/relativity/twin")
def relativity_twin():
    beta = get_float(request.args, "v", 0.8, 0.0, relativity.MAX_BETA)
    years = get_float(request.args, "T", 10.0, 0.001, relativity.MAX_YEARS)
    return jsonify(relativity.twin(beta, years))


@api.get("/relativity/gamma-curve")
def relativity_gamma_curve():
    return jsonify({"points": relativity.gamma_curve()})


@api.get("/relativity/verse")
def relativity_verse():
    return jsonify(relativity.thousand_years_as_one_day())


@api.get("/relativity/gps")
def relativity_gps():
    return jsonify(relativity.gps())


# ---------------------------------------------------------------------------
# Module 3. The Lifespans of the Patriarchs
# ---------------------------------------------------------------------------

@api.get("/lifespans")
def lifespans_route():
    return jsonify(lifespans.analysis())


# ---------------------------------------------------------------------------
# Module 4. The Ark
# ---------------------------------------------------------------------------

@api.get("/ark/stability")
def ark_stability():
    a = request.args
    length = get_float(a, "L", 300.0, 10.0, 2000.0)
    breadth = get_float(a, "B", 50.0, 2.0, 1000.0)
    depth = get_float(a, "D", 30.0, 2.0, 1000.0)
    draft = get_float(a, "T", depth / 2.0, 0.1, 1000.0)
    if draft >= depth:
        raise ApiError("The draft 'T' must be less than the depth 'D'.")
    cubit = get_float(a, "cubit", ark.CUBIT_PRESETS["common"], 0.3, 0.7)
    kg = get_float(a, "kg", 0.5, 0.0, 1.5)
    density = get_float(a, "rho", 1025.0, 900.0, 1100.0)
    return jsonify(ark.stability(round(length, 3), round(breadth, 3), round(depth, 3),
                                 round(draft, 3), round(cubit, 5), round(kg, 4),
                                 round(density, 2)))


@api.get("/ark/heatmap")
def ark_heatmap():
    a = request.args
    length = get_float(a, "L", 300.0, 10.0, 2000.0)
    draft_fraction = get_float(a, "draft", 0.5, 0.05, 0.95)
    kg = get_float(a, "kg", 0.5, 0.0, 1.5)
    cubit = get_float(a, "cubit", ark.CUBIT_PRESETS["common"], 0.3, 0.7)
    return jsonify(ark.heatmap(round(length, 3), round(draft_fraction, 4), round(kg, 4),
                               round(cubit, 5)))


# ---------------------------------------------------------------------------
# Module 5. Fine-Tuning and Bayes
# ---------------------------------------------------------------------------

LOG_F_RANGE = (-300.0, 0.0)
LOG_N_RANGE = (0.0, 500.0)


@api.get("/fine-tuning/posterior")
def fine_tuning_posterior():
    a = request.args
    prior_c = get_float(a, "pc", 0.49, 0.0, 1.0)
    prior_d = get_float(a, "pd", 0.50, 0.0, 1.0)
    prior_m = get_float(a, "pm", 0.01, 0.0, 1.0)
    if prior_c + prior_d + prior_m <= 0.0:
        raise ApiError("At least one prior must be greater than zero.")
    log_f = get_float(a, "lf", -10.0, *LOG_F_RANGE)
    log_n = get_float(a, "lN", 100.0, *LOG_N_RANGE)
    log_ped = get_float(a, "lped", math.log10(0.5), -300.0, 0.0)
    wording = get_choice(a, "w", "some", fine_tuning.WORDINGS)
    return jsonify(fine_tuning.posterior(prior_c, prior_d, prior_m, log_f, log_n, log_ped,
                                         wording))


@api.get("/fine-tuning/presets")
def fine_tuning_presets():
    a = request.args
    log_f = get_float(a, "lf", -10.0, *LOG_F_RANGE)
    log_n = get_float(a, "lN", 100.0, *LOG_N_RANGE)
    return jsonify(fine_tuning.presets(log_f, log_n))


# ---------------------------------------------------------------------------
# Module 6. Prophecy and Probability
# ---------------------------------------------------------------------------

@api.get("/prophecy/presets")
def prophecy_presets():
    return jsonify(prophecy.presets())


@api.post("/prophecy/bayes")
def prophecy_bayes():
    body = json_body(request.get_json(silent=True))
    prior = get_float(body, "prior", None, prophecy.PRIOR_MIN, prophecy.PRIOR_MAX)
    raw = body.get("passages")
    if not isinstance(raw, list) or not 1 <= len(raw) <= prophecy.MAX_PASSAGES:
        raise ApiError(f"'passages' must be a list of 1 to {prophecy.MAX_PASSAGES} items.")
    passages = []
    for item in raw:
        if not isinstance(item, dict):
            raise ApiError("Each passage must be an object.")
        name = item.get("name")
        passages.append({
            "name": str(name)[:60] if name else None,
            "p_e_given_h": get_float(item, "p_e_given_h", None, 1e-12, 1.0),
            "p_e_given_not_h": get_float(item, "p_e_given_not_h", None, 1e-12, 1.0),
        })
    return jsonify(prophecy.bayes(prior, passages))


@api.get("/prophecy/cromwell")
def prophecy_cromwell():
    total = get_float(request.args, "db", 20.0, -300.0, 300.0)
    return jsonify({"total_decibans": total, "rows": prophecy.cromwell(total)})


@api.get("/prophecy/independence")
def prophecy_independence():
    a = request.args
    k = get_int(a, "k", 8, 1, 200)
    p = get_float(a, "p", 0.1, 1e-9, 1.0)
    rho = get_float(a, "rho", 0.0, 0.0, 1.0)
    return jsonify(prophecy.independence(k, p, rho))


@api.get("/prophecy/passages")
def prophecy_passages():
    a = request.args
    m = get_int(a, "M", 300, 1, 100_000)
    p = get_float(a, "p", 0.01, 1e-9, 1.0)
    return jsonify(prophecy.many_passages(m, p))


# ---------------------------------------------------------------------------
# Module 7. The Numbers of Scripture
# ---------------------------------------------------------------------------

@api.get("/numbers/properties")
def numbers_properties():
    n = get_int(request.args, "n", 153, 1, numbers.MAX_N)
    return jsonify(numbers.properties(n))


@api.get("/numbers/census")
def numbers_census():
    limit = get_int(request.args, "limit", 1000, 10, numbers.MAX_N)
    return jsonify(numbers.census(limit))


@api.get("/numbers/birthday")
def numbers_birthday():
    a = request.args
    group = get_int(a, "n", 23, 1, 100)
    trials = get_int(a, "trials", 20_000, 100, 200_000)
    seed = get_int(a, "seed", 1, 0, 2**31 - 1)
    return jsonify(numbers.birthday(group, trials, seed))


@api.get("/numbers/littlewood")
def numbers_littlewood():
    a = request.args
    rate = get_float(a, "rate", 1.0, 0.01, 100.0)
    hours = get_float(a, "hours", 8.0, 0.5, 24.0)
    one_in = get_float(a, "odds", 1e6, 10.0, 1e12)
    return jsonify(numbers.littlewood(rate, hours, one_in))


@api.get("/numbers/large-numbers")
def numbers_large():
    a = request.args
    log_p = get_float(a, "lp", -6.0, -15.0, 0.0)
    log_pop = get_float(a, "lN", 9.0, 0.0, 12.0)
    return jsonify(numbers.large_numbers(log_p, log_pop))


# ---------------------------------------------------------------------------
# Module 8. The Bible Code Test
# ---------------------------------------------------------------------------

def _bible_code_params(body: Mapping[str, Any]) -> dict[str, Any]:
    raw = body.get("words", ["TORAH", "MOSES"])
    if isinstance(raw, str):
        raw = raw.replace(",", " ").split()
    if not isinstance(raw, list) or not all(isinstance(word, str) for word in raw):
        raise ApiError("'words' must be a list of words.")
    words: list[str] = []
    for word in raw:
        try:
            cleaned = bible_code.clean_word(word)
        except ValueError as error:
            raise ApiError(str(error)) from None
        if cleaned not in words:
            words.append(cleaned)
    if not 1 <= len(words) <= bible_code.MAX_WORDS:
        raise ApiError(f"Enter between 1 and {bible_code.MAX_WORDS} words.")
    skip_min = get_int(body, "skip_min", 2, 1, bible_code.MAX_SKIP)
    skip_max = get_int(body, "skip_max", 500, 1, bible_code.MAX_SKIP)
    if skip_min > skip_max:
        raise ApiError("'skip_min' must not be larger than 'skip_max'.")
    if len(words) * (skip_max - skip_min + 1) > bible_code.MAX_WORK:
        raise ApiError("That search is too large. Use fewer words or a narrower skip range "
                       f"(words times skips must stay under {bible_code.MAX_WORK:,}).")
    seed = get_int(body, "seed", 1, 0, 2**31 - 1)
    return {"words": words, "skip_min": skip_min, "skip_max": skip_max, "seed": seed}


def _bible_code_run(params: dict[str, Any], progress: Callable[[float], None]) -> Any:
    return bible_code.run(params["words"], params["skip_min"], params["skip_max"],
                          params["seed"], progress)


JOB_HANDLERS["bible-code"] = (_bible_code_params, _bible_code_run)


@api.get("/bible-code/texts")
def bible_code_texts():
    return jsonify(bible_code.info())


@api.get("/bible-code/grid")
def bible_code_grid():
    a = request.args
    text_id = get_choice(a, "text", "genesis", bible_code.TEXT_IDS)
    start = get_int(a, "start", 0, 0, 10**7)
    skip = get_int(a, "skip", 2, -bible_code.MAX_SKIP, bible_code.MAX_SKIP)
    length = get_int(a, "len", 5, bible_code.MIN_WORD, bible_code.MAX_WORD)
    seed = get_int(a, "seed", 1, 0, 2**31 - 1)
    columns = get_int(a, "cols", 21, 5, 41)
    try:
        return jsonify(bible_code.grid(text_id, start, skip, length, seed, columns))
    except ValueError as error:
        raise ApiError(str(error)) from None


# ---------------------------------------------------------------------------
# Module 9. Forgiveness Wins
# ---------------------------------------------------------------------------

def _forgiveness_params(body: Mapping[str, Any]) -> dict[str, Any]:
    payoffs = [get_float(body, name, default, 0.0, 100.0)
               for name, default in (("T", 5.0), ("R", 3.0), ("P", 1.0), ("S", 0.0))]
    if not game_theory.valid_payoffs(*payoffs):
        raise ApiError("The payoffs must satisfy T > R > P > S and 2R > T + S.")
    raw = body.get("strategies", list(game_theory.DEFAULT_STRATEGIES))
    if isinstance(raw, str):
        raw = raw.replace(",", " ").split()
    if not isinstance(raw, list) or not all(isinstance(name, str) for name in raw):
        raise ApiError("'strategies' must be a list of strategy names.")
    chosen = [name.upper() for name in raw]
    unknown = [name for name in chosen if name not in game_theory.STRATEGIES]
    if unknown:
        raise ApiError(f"Unknown strategy '{unknown[0]}'. Choose from: "
                       + ", ".join(game_theory.STRATEGIES) + ".")
    if len(set(chosen)) != len(chosen) or len(chosen) < 2:
        raise ApiError("Choose at least two different strategies.")
    # Keep one fixed order, so the same set always gives the same result.
    strategies = [name for name in game_theory.STRATEGIES if name in chosen]
    q = None if body.get("q") is None else get_float(body, "q", 1.0 / 3.0, 0.0, 1.0)
    return {
        "strategies": strategies,
        "payoffs": payoffs,
        "eps": get_float(body, "eps", 0.05, 0.0, 0.5),
        "rounds": get_int(body, "rounds", 200, 10, 1000),
        "reps": get_int(body, "reps", 5000, 100, 20_000),
        "seed": get_int(body, "seed", game_theory.DEFAULT_SEED, 0, 2**31 - 1),
        "q": q,
        "generations": get_int(body, "generations", 1000, 10, 5000),
    }


def _forgiveness_run(params: dict[str, Any], progress: Callable[[float], None]) -> Any:
    return game_theory.tournament(
        params["strategies"], tuple(params["payoffs"]), params["eps"], params["rounds"],
        params["reps"], params["seed"], params["q"], params["generations"], progress=progress)


JOB_HANDLERS["forgiveness"] = (_forgiveness_params, _forgiveness_run)


# ---------------------------------------------------------------------------
# Module 10. The Parables, Counted
# ---------------------------------------------------------------------------

@api.get("/parables/talents")
def parables_talents():
    a = request.args
    rate = get_float(a, "rate", 0.1, 0.0, 1.0)
    periods = get_int(a, "periods", 8, 1, 100)
    return jsonify(networks.talents(rate, periods))


def _network_params(body: Mapping[str, Any]) -> dict[str, Any]:
    m = get_int(body, "m", 1, 1, 5)
    return {
        "nodes": get_int(body, "nodes", 100_000, max(100, m + 1), 100_000),
        "m": m,
        "seed": get_int(body, "seed", networks.DEFAULT_NETWORK_SEED, 0, 2**31 - 1),
    }


def _network_run(params: dict[str, Any], progress: Callable[[float], None]) -> Any:
    progress(0.1)
    return networks.network(params["nodes"], params["m"], params["seed"])


JOB_HANDLERS["network"] = (_network_params, _network_run)


@api.get("/parables/sheep")
def parables_sheep():
    a = request.args
    flock = get_int(a, "flock", 100, 2, 10_000)
    lost = get_int(a, "lost", 1, 0, flock)
    return jsonify(networks.sheep(flock, lost))


@api.get("/parables/mite")
def parables_mite():
    a = request.args
    rich_wealth = get_float(a, "wealth", 100_000.0, 10.0, 1e9)
    rich_gift = get_float(a, "gift", 1000.0, 1.0, 1e9)
    if rich_gift > rich_wealth:
        raise ApiError("'gift' must not be larger than 'wealth'.")
    return jsonify(networks.mite(rich_gift=rich_gift, rich_wealth=rich_wealth))


# ---------------------------------------------------------------------------
# Module 11. The Mustard Seed
# ---------------------------------------------------------------------------

@api.get("/growth/curves")
def growth_curves():
    a = request.args
    doubling = get_float(a, "td", 1.0, 0.1, 1000.0)
    capacity = get_float(a, "K", 1e6, 10.0, 1e12)
    return jsonify(growth.growth_curves(doubling, capacity))


@api.get("/growth/folding")
def growth_folding():
    return jsonify(growth.folding(get_int(request.args, "k", 42, 0, 60)))


def _ancestors_params(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n": get_int(body, "n", 2000, 50, 20_000),
        "seed": get_int(body, "seed", growth.DEFAULT_ANCESTOR_SEED, 0, 2**31 - 1),
    }


def _ancestors_run(params: dict[str, Any], progress: Callable[[float], None]) -> Any:
    return growth.ancestors(params["n"], params["seed"], progress)


JOB_HANDLERS["ancestors"] = (_ancestors_params, _ancestors_run)


# ---------------------------------------------------------------------------
# Module 12. The Doomsday Argument
# ---------------------------------------------------------------------------

@api.get("/doomsday/gott")
def doomsday_gott():
    a = request.args
    t_past = get_float(a, "t_past", 200_000.0, 1e-6, 1e15)
    confidence = get_float(a, "c", 0.95, 0.01, 0.999)
    return jsonify(doomsday.gott(t_past, confidence))


@api.get("/doomsday/coverage")
def doomsday_coverage():
    a = request.args
    confidence = get_float(a, "c", 0.95, 0.01, 0.999)
    window = get_float(a, "window", 1.0, 0.01, 1.0)
    trials = get_int(a, "trials", 100_000, 1000, 500_000)
    seed = get_int(a, "seed", doomsday.DEFAULT_SEED, 0, 2**31 - 1)
    return jsonify(doomsday.coverage(confidence, window, trials, seed))


@api.get("/doomsday/examples")
def doomsday_examples():
    return jsonify(doomsday.examples())
