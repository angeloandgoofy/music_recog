import os
import threading

from flask import Flask, jsonify, request
from flask_cors import CORS

from audio_fingerprint import (
    get_db,
    get_all_songs,
    get_db_stats,
    delete_song,
    ingest_from_bytes,
    identify_from_bytes,
)

app  = Flask(__name__)
CORS(app)

DB_PATH = os.environ.get("FP_DB", "fingerprints.db")
_db_lock = threading.Lock()
_conn    = None


def get_conn():
    global _conn
    if _conn is None:
        _conn = get_db(DB_PATH)
    return _conn



def ok(data: dict, status: int = 200):
    return jsonify({"ok": True, **data}), status


def err(msg: str, status: int = 400):
    return jsonify({"ok": False, "error": msg}), status


def require_file(request):
    """Return (bytes, filename) or (None, None)."""
    f = request.files.get("file")
    if not f:
        return None, None
    return f.read(), f.filename or "audio"



@app.get("/api/songs")
def list_songs():
    with _db_lock:
        songs = get_all_songs(get_conn())
    return ok({"songs": songs})


@app.get("/api/stats")
def stats():
    with _db_lock:
        data = get_db_stats(get_conn())
    return ok(data)


@app.post("/api/songs/ingest")
def ingest():
    raw, fname = require_file(request)
    if raw is None:
        return err("No file uploaded. Send audio as multipart field 'file'.")

    name   = request.form.get("name", "").strip()
    artist = request.form.get("artist", "").strip()
    album  = request.form.get("album",  "").strip()

    if not name:
        return err("'name' form field is required.")

    try:
        with _db_lock:
            result = ingest_from_bytes(get_conn(), raw, name, artist, album,
                                       filename=fname)
    except Exception as e:
        return err(f"Ingest failed: {e}", 500)

    return ok({"message": f"Registered '{name}'", **result}, 201)


@app.post("/api/identify")
def identify():
    raw, fname = require_file(request)
    if raw is None:
        return err("No file uploaded. Send audio as multipart field 'file'.")

    try:
        with _db_lock:
            data = identify_from_bytes(get_conn(), raw, top_n=5,
                                       filename=fname)
    except Exception as e:
        return err(f"Identification failed: {e}", 500)

    if not data["results"]:
        return ok({"match": None, "elapsed_s": data["elapsed_s"],
                   "message": "No match found."})

    top = data["results"][0]
    return ok({
        "match":        top,
        "alternatives": data["results"][1:],
        "elapsed_s":    data["elapsed_s"],
    })


@app.delete("/api/songs/<int:song_id>")
def remove_song(song_id: int):
    with _db_lock:
        conn = get_conn()
        row  = conn.execute("SELECT name FROM songs WHERE id=?", (song_id,)).fetchone()
        if not row:
            return err("Song not found.", 404)
        delete_song(conn, song_id)
    return ok({"message": f"Deleted song id={song_id} ('{row[0]}')"})


@app.get("/")
def index():
    return (
        "<h2>Audio Fingerprint API</h2>"
        "<p>Open <code>index.html</code> in your browser, or use the endpoints below.</p>"
        "<ul>"
        "<li>GET  /api/songs</li>"
        "<li>GET  /api/stats</li>"
        "<li>POST /api/songs/ingest  (file, name, artist, album)</li>"
        "<li>POST /api/identify       (file)</li>"
        "<li>DELETE /api/songs/&lt;id&gt;</li>"
        "</ul>"
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[server] Starting on http://localhost:{port}")
    print(f"[server] Database: {DB_PATH}")
    app.run(host="0.0.0.0", port=port, debug=True, use_reloader=False)