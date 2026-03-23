import hashlib
import io
import sqlite3
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.signal import spectrogram

DB_PATH          = "fingerprints.db"
SAMPLE_RATE      = 44100
WINDOW_SIZE      = 4096
HOP_SIZE         = WINDOW_SIZE // 4
N_FFT            = WINDOW_SIZE
PEAK_THRESH_DB   = -60
MIN_PEAK_FREQ_HZ = 300
MAX_PEAK_FREQ_HZ = 8000
PEAKS_PER_FRAME  = 5
FAN_VALUE        = 15
MIN_TIME_DELTA   = 0
MAX_TIME_DELTA   = 200



def get_db(path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS songs (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name       TEXT UNIQUE NOT NULL,
            artist     TEXT DEFAULT '',
            album      TEXT DEFAULT '',
            duration_s REAL DEFAULT 0,
            hash_count INTEGER DEFAULT 0,
            added_at   TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS fingerprints (
            hash    TEXT    NOT NULL,
            song_id INTEGER NOT NULL,
            offset  INTEGER NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_hash ON fingerprints(hash)")
    conn.commit()
    return conn


def get_all_songs(conn) -> list:
    cur = conn.execute(
        "SELECT id, name, artist, album, duration_s, hash_count, added_at "
        "FROM songs ORDER BY added_at DESC"
    )
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def delete_song(conn, song_id: int):
    conn.execute("DELETE FROM fingerprints WHERE song_id=?", (song_id,))
    conn.execute("DELETE FROM songs WHERE id=?", (song_id,))
    conn.commit()


def get_db_stats(conn) -> dict:
    songs  = conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0]
    hashes = conn.execute("SELECT COUNT(*) FROM fingerprints").fetchone()[0]
    return {"total_songs": songs, "total_hashes": hashes}



def _sniff_format(header: bytes, filename: str) -> str:
    """Identify format from magic bytes, fallback to extension."""
    if header[:3] == b'ID3' or header[:2] in (b'\xff\xfb', b'\xff\xf3', b'\xff\xf2'):
        return 'mp3'
    if header[:4] == b'fLaC':
        return 'flac'
    if header[:4] == b'OggS':
        return 'ogg'
    if header[:4] == b'RIFF':
        return 'wav'
    if len(header) >= 8 and header[4:8] == b'ftyp':
        return 'mp4'

    if header[:4] == b'\x1a\x45\xdf\xa3':
        return 'webm'
    ext = Path(filename).suffix.lower().lstrip('.')
    return {'m4a': 'mp4', 'aac': 'aac', 'wma': 'wma', 'webm': 'webm'}.get(ext, ext or 'wav')


def _decode_with_soundfile(raw_bytes: bytes) -> tuple:
    """Use soundfile to decode WAV / FLAC / OGG. Returns (float32 mono, sr)."""
    import soundfile as sf
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype='float32', always_2d=True)
    mono = data.mean(axis=1)          # stereo -> mono
    return mono, sr


def _decode_with_ffmpeg(raw_bytes: bytes, fmt: str) -> tuple:
    """
    Use ffmpeg subprocess to decode any format to raw 32-bit float PCM at
    SAMPLE_RATE. Does NOT require pydub. Raises RuntimeError if ffmpeg missing.
    """
    cmd = [
        'ffmpeg', '-hide_banner', '-loglevel', 'error',
        '-f', fmt,            
        '-i', 'pipe:0',       
        '-f', 'f32le',       
        '-ar', str(SAMPLE_RATE),
        '-ac', '1',           
        'pipe:1',             
    ]
    try:
        result = subprocess.run(
            cmd,
            input=raw_bytes,
            capture_output=True,
            timeout=120,
        )
    except FileNotFoundError:
        raise RuntimeError(
            "ffmpeg not found on PATH.\n"
            "Install it and restart your terminal:\n"
            "  Windows : winget install ffmpeg\n"
            "  Mac     : brew install ffmpeg\n"
            "  Linux   : sudo apt install ffmpeg"
        )

    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (code {result.returncode}):\n"
            f"{result.stderr.decode(errors='replace')}"
        )

    samples = np.frombuffer(result.stdout, dtype=np.float32)
    return samples, SAMPLE_RATE


_SOUNDFILE_FORMATS = {'wav', 'flac', 'ogg', 'aiff', 'aif'}

_FFMPEG_FMT = {
    'mp3':  'mp3',
    'mp4':  'mp4',   
    'aac':  'aac',
    'wma':  'asf',
    'opus': 'ogg',
    'webm': 'webm',  
}


def load_audio_bytes(raw_bytes: bytes, filename: str = "audio") -> tuple:
    """
    Decode audio bytes -> mono float32 numpy array resampled to SAMPLE_RATE.
    Works on Python 3.13+ without pydub.
    """
    fmt = _sniff_format(raw_bytes[:12], filename)

    if fmt in _SOUNDFILE_FORMATS:
        try:
            mono, sr = _decode_with_soundfile(raw_bytes)
            if sr != SAMPLE_RATE:
                mono = _resample(mono, sr, SAMPLE_RATE)
            return mono.astype(np.float32), SAMPLE_RATE
        except Exception as e:
            raise RuntimeError(f"soundfile could not decode '{fmt}': {e}")

    ffmpeg_fmt = _FFMPEG_FMT.get(fmt, fmt)
    return _decode_with_ffmpeg(raw_bytes, ffmpeg_fmt)


def _resample(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Basic integer-ratio resampling (good enough for 48000->44100 etc.)."""
    if orig_sr == target_sr:
        return samples
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(orig_sr, target_sr)
    up, down = target_sr // g, orig_sr // g
    return resample_poly(samples, up, down).astype(np.float32)


def load_audio(filepath: str) -> tuple:
    """Load any audio file from disk by path."""
    raw = Path(filepath).read_bytes()
    return load_audio_bytes(raw, filepath)


load_wav       = load_audio
load_wav_bytes = load_audio_bytes



def compute_spectrogram(samples: np.ndarray, sr: int):
    freqs, _, Sxx = spectrogram(
        samples, fs=sr,
        nperseg=WINDOW_SIZE, noverlap=WINDOW_SIZE - HOP_SIZE,
        nfft=N_FFT, window="hann", scaling="spectrum",
    )
    return freqs, 10 * np.log10(np.maximum(Sxx, 1e-12))


def pick_peaks(freqs: np.ndarray, Sxx_db: np.ndarray) -> list:
    mask  = (freqs >= MIN_PEAK_FREQ_HZ) & (freqs <= MAX_PEAK_FREQ_HZ)
    fidxs = np.where(mask)[0]
    peaks = []
    for t in range(Sxx_db.shape[1]):
        frame = Sxx_db[fidxs, t]
        thr   = max(frame.max() + PEAK_THRESH_DB, -120)
        above = np.where(frame >= thr)[0]
        if not len(above):
            continue
        for idx in above[np.argsort(frame[above])[::-1][:PEAKS_PER_FRAME]]:
            peaks.append((t, fidxs[idx]))
    return peaks



def generate_hashes(peaks: list) -> list:
    hashes, n = [], len(peaks)
    for i, (t1, f1) in enumerate(peaks):
        for j in range(i + 1, min(i + 1 + FAN_VALUE, n)):
            t2, f2 = peaks[j]
            dt = t2 - t1
            if MIN_TIME_DELTA <= dt <= MAX_TIME_DELTA:
                raw = struct.pack(">III", int(f1), int(f2), int(dt))
                hashes.append((hashlib.sha1(raw).hexdigest()[:20], t1))
    return hashes


def fingerprint_audio(samples: np.ndarray, sr: int) -> list:
    freqs, Sxx_db = compute_spectrogram(samples, sr)
    return generate_hashes(pick_peaks(freqs, Sxx_db))



def register_song(conn, name, artist="", album="", duration_s=0.0) -> int:
    conn.execute(
        "INSERT OR IGNORE INTO songs(name,artist,album,duration_s) VALUES(?,?,?,?)",
        (name, artist, album, duration_s),
    )
    conn.commit()
    return conn.execute("SELECT id FROM songs WHERE name=?", (name,)).fetchone()[0]


def store_fingerprints(conn, song_id: int, hashes: list):
    conn.executemany(
        "INSERT INTO fingerprints(hash,song_id,offset) VALUES(?,?,?)",
        [(h, song_id, off) for h, off in hashes],
    )
    conn.execute("UPDATE songs SET hash_count=? WHERE id=?", (len(hashes), song_id))
    conn.commit()


def _ingest(conn, samples, sr, name, artist, album) -> dict:
    duration_s = len(samples) / sr
    t0 = time.time()
    hashes = fingerprint_audio(samples, sr)
    elapsed = time.time() - t0
    song_id = register_song(conn, name, artist, album, duration_s)
    store_fingerprints(conn, song_id, hashes)
    return {
        "song_id": song_id, "name": name, "artist": artist, "album": album,
        "duration_s": round(duration_s, 2), "hash_count": len(hashes),
        "elapsed_s": round(elapsed, 3),
    }


def ingest_song(conn, filepath: str, name: str = None,
                artist: str = "", album: str = "") -> dict:
    name = name or Path(filepath).stem
    samples, sr = load_audio(filepath)
    return _ingest(conn, samples, sr, name, artist, album)


def ingest_from_bytes(conn, raw_bytes: bytes, name: str,
                      artist: str = "", album: str = "",
                      filename: str = "audio") -> dict:
    samples, sr = load_audio_bytes(raw_bytes, filename)
    return _ingest(conn, samples, sr, name, artist, album)



def identify(conn, query_samples: np.ndarray, sr: int, top_n: int = 5) -> list:
    query_hashes = fingerprint_audio(query_samples, sr)
    if not query_hashes:
        return []

    h2q   = {h: t for h, t in query_hashes}
    ph    = ",".join("?" * len(h2q))
    votes = {}

    for h, song_id, db_off in conn.execute(
        f"SELECT hash,song_id,offset FROM fingerprints WHERE hash IN ({ph})",
        list(h2q),
    ):
        delta = db_off - h2q[h]
        votes.setdefault(song_id, {})
        votes[song_id][delta] = votes[song_id].get(delta, 0) + 1

    scored = sorted(
        [(sid, max(dc.values())) for sid, dc in votes.items()],
        key=lambda x: -x[1],
    )

    results = []
    for song_id, score in scored[:top_n]:
        row = conn.execute(
            "SELECT name,artist,album,duration_s FROM songs WHERE id=?", (song_id,)
        ).fetchone()
        if not row:
            continue
        name, artist, album, duration_s = row
        results.append({
            "song_id": song_id, "name": name, "artist": artist,
            "album": album, "duration_s": duration_s, "score": score,
            "confidence": min(100, int(score / max(len(query_hashes), 1) * 1000)),
        })
    return results


def identify_from_bytes(conn, raw_bytes: bytes, top_n: int = 5,
                        filename: str = "audio") -> dict:
    t0 = time.time()
    samples, sr = load_audio_bytes(raw_bytes, filename)
    hashes  = fingerprint_audio(samples, sr)
    results = identify(conn, samples, sr, top_n=top_n)
    return {"results": results, "elapsed_s": round(time.time() - t0, 3),
            "query_hashes": len(hashes)}



if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        print("=" * 60)
        print("  Audio Fingerprinting Demo (synthetic audio)")
        print("=" * 60)
        sr = SAMPLE_RATE
        t  = np.linspace(0, 10.0, int(sr * 10.0), endpoint=False)
        song = (0.4*np.sin(2*np.pi*440*t) + 0.3*np.sin(2*np.pi*880*t)
              + 0.3*np.sin(2*np.pi*1320*t)).astype(np.float32)
        clip = song[int(2*sr):int(7*sr)].copy()
        clip += 0.08 * np.random.randn(len(clip)).astype(np.float32)
        conn = get_db(":memory:")
        sid  = register_song(conn, "Synthetic A4-A5-E6")
        store_fingerprints(conn, sid, fingerprint_audio(song, sr))
        sid2 = register_song(conn, "Decoy 600Hz")
        store_fingerprints(conn, sid2, fingerprint_audio(
            (0.5*np.sin(2*np.pi*600*t)).astype(np.float32), sr))
        print("\nIdentifying noisy 5s clip...")
        for rank, r in enumerate(identify(conn, clip, sr), 1):
            tag = " <-- CORRECT" if r["song_id"] == sid else ""
            print(f"  #{rank}  {r['name']:<35}  score={r['score']:>5}  "
                  f"confidence={r['confidence']:>3}%{tag}")
        conn.close()

    elif sys.argv[1] == "ingest" and len(sys.argv) >= 3:
        conn = get_db()
        r = ingest_song(conn, sys.argv[2],
                        sys.argv[3] if len(sys.argv) > 3 else None)
        print(f"Registered '{r['name']}' -- {r['hash_count']:,} hashes in {r['elapsed_s']}s")
        conn.close()

    elif sys.argv[1] == "identify" and len(sys.argv) >= 3:
        conn = get_db()
        samples, sr = load_audio(sys.argv[2])
        for rank, r in enumerate(identify(conn, samples, sr), 1):
            print(f"#{rank}  {r['name']}  score={r['score']}  confidence={r['confidence']}%")
        conn.close()

    else:
        print("Usage:")
        print("  python audio_fingerprint.py                       # demo")
        print("  python audio_fingerprint.py ingest  <file> [name]")
        print("  python audio_fingerprint.py identify <file>")