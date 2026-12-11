"""Video Game Sales Predictor: web app.

Run:  python web/app.py   ->   http://127.0.0.1:5000
"""
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from predictor import MODEL_INFO, REFERENCE_INFO, REFERENCE_MODEL, Predictor

app = Flask(__name__)
app.json.sort_keys = False  # keep the model order of MODEL_INFO
predictor = Predictor()


def bad_request(message):
    return jsonify({"error": message}), 400


@app.get("/")
def index():
    """Analysis dashboard (presentation)."""
    return render_template("index.html")


@app.get("/product")
def product():
    """Product page: enter a game, get a forecast from every model."""
    return render_template("product.html")


@app.get("/api/meta")
def meta():
    pre = predictor.pre
    publishers = predictor.games["Publisher"].value_counts()
    return jsonify({
        "regions": predictor.regions,
        "platforms": pre["platforms"],
        "genres": pre["genres"],
        "top_publishers": predictor.top_publishers,
        "all_publishers": publishers.index.tolist(),
        "year_min": pre["year_min"], "year_max": pre["year_max"],
        "models": MODEL_INFO,
        "reference": {"key": REFERENCE_MODEL, **REFERENCE_INFO},
        "metrics": predictor.metrics,
        "nn_config": predictor.nn_config,
    })


@app.post("/api/predict")
def predict():
    body = request.get_json(silent=True) or {}
    try:
        year = int(body.get("year"))
    except (TypeError, ValueError):
        return bad_request("Year must be a number.")
    platform, genre = body.get("platform"), body.get("genre")
    publisher = (body.get("publisher") or "Other").strip()
    if platform not in predictor.pre["platforms"]:
        return bad_request(f"Unknown platform: {platform}")
    if genre not in predictor.pre["genres"]:
        return bad_request(f"Unknown genre: {genre}")

    rows = pd.DataFrame([{"Year": year, "Platform": platform, "Genre": genre, "Publisher": publisher}])
    response = {
        "input": {"year": year, "platform": platform, "genre": genre, "publisher": publisher,
                  "publisher_group": predictor.publisher_group(publisher)},
        "predictions": predictor.predict_rows(rows)[0],
        "game": None,
    }
    game_id = body.get("game_id")
    if game_id is not None and int(game_id) in predictor.games.index:
        game = predictor.game_record(int(game_id))
        # only attach the real result when the inputs still describe that game
        if (game["year"], game["platform"], game["genre"], game["publisher"]) == (year, platform, genre, publisher):
            response["game"] = game
    return jsonify(response)


@app.get("/api/search")
def search():
    return jsonify(predictor.search(request.args.get("q", "")))


@app.get("/api/random")
def random_game():
    split = request.args.get("split", "test")
    game_id = predictor.sample_ids(1, split=split)[0]
    return jsonify(predictor.game_record(game_id))


@app.get("/api/batch")
def batch():
    n = max(1, min(int(request.args.get("n", 25)), 500))
    split = request.args.get("split", "test")
    if split not in ("test", "train", "all"):
        return bad_request("split must be test, train or all")
    ids = predictor.sample_ids(n, split=split)
    games = [predictor.game_record(i) for i in ids]
    rows = pd.DataFrame([{"Year": g["year"], "Platform": g["platform"], "Genre": g["genre"],
                          "Publisher": g["publisher"]} for g in games])
    preds = predictor.predict_rows(rows)

    keys = list(MODEL_INFO) + [REFERENCE_MODEL]
    actual = np.array([g["actual"]["global"] for g in games])
    summary = {}
    for k in keys:
        pred = np.array([p[k]["global"] for p in preds])
        err = pred - actual
        summary[k] = {
            "mae": float(np.abs(err).mean()),
            "median_ae": float(np.median(np.abs(err))),
            "bias": float(err.mean()),
            "wins": 0,
        }
    # how often each main model is the closest to the real Global value
    # (identical predictions, e.g. multivariate vs per-region LR, share the win)
    for p, a in zip(preds, actual):
        errors = {k: abs(p[k]["global"] - a) for k in MODEL_INFO}
        best = min(errors.values())
        for k, e in errors.items():
            if e - best < 1e-9:
                summary[k]["wins"] += 1

    return jsonify({"games": games, "predictions": preds, "summary": summary, "split": split})


if __name__ == "__main__":
    import sys
    import threading
    import webbrowser

    url = "http://127.0.0.1:5000"
    print(f"\n  Analysis dashboard  ->  {url}/")
    print(f"  Product page        ->  {url}/product\n")
    if "--open" in sys.argv:
        page = "/product" if "--product" in sys.argv else "/"
        threading.Timer(1.0, lambda: webbrowser.open(url + page)).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
