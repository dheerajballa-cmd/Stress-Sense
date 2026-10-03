"""
Simple Flask app to serve latest_model.pth for federated clients to fetch.

Usage (dev):
    FLASK_APP=scripts.checkpoint_server python -m flask run --port 5001

Endpoint:
    GET /latest_model -> returns binary .pth file (application/octet-stream)
"""

from flask import Flask, send_file, abort
from pathlib import Path
import os

app = Flask(__name__)

# Default checkpoint path (relative to repo root)
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / 'results' / 'best_model.pth'


@app.route('/latest_model')
def latest_model():
    path = os.environ.get('LATEST_MODEL_PATH') or str(DEFAULT_CHECKPOINT)
    p = Path(path)
    if not p.exists():
        abort(404, description=f"Checkpoint not found: {p}")
    return send_file(str(p), mimetype='application/octet-stream', as_attachment=True, attachment_filename=p.name)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5001)), debug=True)
